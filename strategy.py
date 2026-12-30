from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

NY_TZ = ZoneInfo("America/New_York")
LOOKBACK_DAYS = 14
TARGET_ANN_VOL = 0.20
MAX_LEVERAGE = 2.0
TP_2C = 0.008             # 2C 止盈 +0.8%
SL_2C = 0.004             # 2C 止损 -0.4%
MACD_FAST = 12            # 2C 动能滤网：经典 30m MACD(12, 26) DIF > 0
MACD_SLOW = 26
RSI2_THRESHOLD = 10.0     # 3A 买入阈值：日线 RSI(2) < 10


def _compute_rsi2(close_s: pd.Series) -> pd.Series:
    """Wilder RSI(2)，与回测口径完全一致"""
    delta = close_s.diff()
    avg_gain = delta.clip(lower=0.0).ewm(alpha=0.5, min_periods=2, adjust=False).mean()
    avg_loss = (-delta).clip(lower=0.0).ewm(alpha=0.5, min_periods=2, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi.loc[avg_loss == 0] = 100.0
    rsi.loc[(avg_gain == 0) & (avg_loss == 0)] = 50.0
    return rsi


def fetch_spy_data(api_key: str, secret_key: str):
    """拉取近 150 个自然日 SPY 5m 数据（足够稳定预热 RSI(2)、SMA5、14日通道与 30m MACD）"""
    now_ny = datetime.now(NY_TZ)
    client = StockHistoricalDataClient(api_key, secret_key)
    req = StockBarsRequest(
        symbol_or_symbols="SPY",
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=now_ny - timedelta(days=150),
        feed=DataFeed.IEX,
    )
    bars = client.get_stock_bars(req).df
    if bars.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, now_ny

    bars = bars.reset_index()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"]).dt.tz_convert(NY_TZ)
    df5 = bars.set_index("timestamp").rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )
    df5 = df5.between_time("09:30", "15:55")[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
    df5 = df5[~df5.index.duplicated(keep="last")]
    df5_done = df5[df5.index + pd.Timedelta(minutes=5) <= now_ny].copy()

    # 聚合 30m K线，只保留已走完的 K线
    df30 = df5.resample("30min", label="left", closed="left").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna().between_time("09:30", "15:55")
    df30_done = df30[df30.index + pd.Timedelta(minutes=30) <= now_ny].copy()

    if df30_done.empty:
        return df5, df5_done, df30_done, now_ny

    df30_done["Date"] = df30_done.index.date
    df30_done["Time"] = df30_done.index.strftime("%H:%M")

    # 30m MACD(12, 26) 快线 DIF（在剔除预热行之前计算，与长周期回测口径完全一致）
    ema_fast = df30_done["Close"].ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = df30_done["Close"].ewm(span=MACD_SLOW, adjust=False).mean()
    df30_done["MACD_DIF"] = ema_fast - ema_slow

    # 动态波动率杠杆（严格滞后 1 天防未来函数）
    daily30 = df30_done.groupby("Date").agg(Day_Open=("Open", "first"), Day_Close=("Close", "last"))
    daily30["Prev_Close"] = daily30["Day_Close"].shift(1)
    daily30["Realized_Vol"] = daily30["Day_Close"].pct_change().rolling(LOOKBACK_DAYS, min_periods=5).std().shift(1) * np.sqrt(252)
    daily30["Vol_Leverage"] = (TARGET_ANN_VOL / daily30["Realized_Vol"]).clip(0.25, MAX_LEVERAGE).fillna(1.0)
    df30_done = df30_done.merge(daily30[["Day_Open", "Prev_Close", "Vol_Leverage"]], left_on="Date", right_index=True, how="left")

    # 实时 VWAP 与动态买入线（上轨）
    tp = (df30_done["High"] + df30_done["Low"] + df30_done["Close"]) / 3.0
    df30_done["VWAP"] = (tp * df30_done["Volume"]).groupby(df30_done["Date"]).cumsum() / (
        df30_done["Volume"].groupby(df30_done["Date"]).cumsum().replace(0, np.nan)
    )
    df30_done["Abs_Move"] = (df30_done["Close"] / df30_done["Day_Open"] - 1.0).abs()
    df30_done["Sigma_t"] = df30_done.groupby("Time")["Abs_Move"].transform(
        lambda x: x.shift(1).rolling(LOOKBACK_DAYS, min_periods=5).mean()
    )
    df30_done["Upper_Band"] = np.maximum(df30_done["Day_Open"], df30_done["Prev_Close"]) * (1.0 + df30_done["Sigma_t"])
    df30_done = df30_done.dropna(subset=["Upper_Band", "VWAP"])

    return df5, df5_done, df30_done, now_ny


def _get_exec_price(df5_all: pd.DataFrame, target_ts: pd.Timestamp, fallback: float) -> float:
    nxt = df5_all[df5_all.index >= target_ts]
    if not nxt.empty:
        return float(nxt.iloc[0]["Open"])
    return float(fallback)


def evaluate_3a(df5_done: pd.DataFrame, account_capital: float, now_ny: datetime) -> dict:
    """确定性重放近 100 个交易日的 3A 状态，输出当前持仓与次日/今日开盘动作"""
    today_date = now_ny.date()
    is_closed_today = now_ny.strftime("%H:%M") >= "16:00"

    daily_all = df5_done.groupby(df5_done.index.date).agg(
        Open=("Open", "first"), Close=("Close", "last")
    ).sort_index()
    if daily_all.empty:
        return {"ready": False}

    daily_all["RSI2"] = _compute_rsi2(daily_all["Close"])
    daily_all["SMA5"] = daily_all["Close"].rolling(5).mean()

    if is_closed_today:
        daily_done = daily_all.copy()
    else:
        daily_done = daily_all[daily_all.index < today_date].copy()

    if len(daily_done) < 10:
        return {"ready": False}

    daily_done["RSI2"] = _compute_rsi2(daily_done["Close"])
    daily_done["SMA5"] = daily_done["Close"].rolling(5).mean()
    daily_done["Prev_RSI2"] = daily_done["RSI2"].shift(1)
    daily_done["Prev_Close"] = daily_done["Close"].shift(1)
    daily_done["Prev_SMA5"] = daily_done["SMA5"].shift(1)

    pos = 0
    active_entry = None
    closed_trades = []
    pos_during_day = {}
    events_on_day = {}

    for d, r in daily_done.iterrows():
        open_px = float(r["Open"])
        if pos == 0 and pd.notna(r["Prev_RSI2"]) and float(r["Prev_RSI2"]) < RSI2_THRESHOLD:
            shares = int(account_capital // open_px)
            if shares > 0:
                pos = 1
                active_entry = {"entry_date": d, "entry_px": open_px, "shares": shares}
                events_on_day[d] = ("BUY", active_entry.copy())
        elif pos == 1 and pd.notna(r["Prev_SMA5"]) and float(r["Prev_Close"]) > float(r["Prev_SMA5"]):
            pnl = (open_px - active_entry["entry_px"]) * active_entry["shares"]
            ret_pct = (open_px / active_entry["entry_px"] - 1.0) * 100.0
            trade = {
                **active_entry,
                "exit_date": d,
                "exit_px": open_px,
                "pnl": pnl,
                "ret_pct": ret_pct,
                "hold_days": (d - active_entry["entry_date"]).days,
            }
            closed_trades.append(trade)
            events_on_day[d] = ("SELL", trade)
            pos = 0
            active_entry = None
        pos_during_day[d] = pos

    last_done_date = daily_done.index[-1]
    last_row = daily_done.iloc[-1]
    last_rsi2 = float(last_row["RSI2"]) if pd.notna(last_row["RSI2"]) else np.nan
    last_close = float(last_row["Close"])
    last_sma5 = float(last_row["SMA5"]) if pd.notna(last_row["SMA5"]) else np.nan

    if pos == 0 and pd.notna(last_rsi2) and last_rsi2 < RSI2_THRESHOLD:
        next_action = "BUY_3A"
    elif pos == 1 and pd.notna(last_sma5) and last_close > last_sma5:
        next_action = "SELL_3A"
    elif pos == 1:
        next_action = "HOLD_3A"
    else:
        next_action = "FLAT_3A"

    today_has_bars = today_date in daily_all.index
    latest_price = float(df5_done.iloc[-1]["Close"])

    if is_closed_today and today_has_bars:
        today_3a_holding = pos_during_day.get(today_date, 0) == 1
        today_3a_entry = active_entry
        today_3a_event = events_on_day.get(today_date)
        action_target_label = "下一个交易日 09:30 开盘"
    elif today_has_bars:
        action_target_label = "今日 09:30 开盘（已触发）"
        today_open_px = float(daily_all.loc[today_date, "Open"])
        if next_action == "BUY_3A":
            shares = int(account_capital // today_open_px)
            today_3a_holding = True
            today_3a_entry = {"entry_date": today_date, "entry_px": today_open_px, "shares": shares}
            today_3a_event = ("BUY", today_3a_entry)
        elif next_action == "SELL_3A" and active_entry is not None:
            pnl = (today_open_px - active_entry["entry_px"]) * active_entry["shares"]
            ret_pct = (today_open_px / active_entry["entry_px"] - 1.0) * 100.0
            trade = {
                **active_entry,
                "exit_date": today_date,
                "exit_px": today_open_px,
                "pnl": pnl,
                "ret_pct": ret_pct,
                "hold_days": (today_date - active_entry["entry_date"]).days,
            }
            closed_trades.append(trade)
            today_3a_holding = False
            today_3a_entry = None
            today_3a_event = ("SELL", trade)
        elif next_action == "HOLD_3A":
            today_3a_holding = True
            today_3a_entry = active_entry
            today_3a_event = None
        else:
            today_3a_holding = False
            today_3a_entry = None
            today_3a_event = None
    else:
        action_target_label = "下一个交易日 09:30 开盘"
        today_3a_holding = next_action in ("BUY_3A", "HOLD_3A")
        today_3a_entry = active_entry
        today_3a_event = None

    preview_row = None
    if today_has_bars and not is_closed_today:
        tr = daily_all.loc[today_date]
        preview_row = {
            "close": float(tr["Close"]),
            "rsi2": float(tr["RSI2"]) if pd.notna(tr["RSI2"]) else np.nan,
            "sma5": float(tr["SMA5"]) if pd.notna(tr["SMA5"]) else np.nan,
        }

    floating_pnl = None
    floating_ret = None
    hold_days_now = None
    if today_3a_holding and today_3a_entry is not None:
        floating_pnl = (latest_price - today_3a_entry["entry_px"]) * today_3a_entry["shares"]
        floating_ret = (latest_price / today_3a_entry["entry_px"] - 1.0) * 100.0
        hold_days_now = (today_date - today_3a_entry["entry_date"]).days

    return {
        "ready": True,
        "today_date": today_date,
        "today_has_bars": today_has_bars,
        "is_closed_today": is_closed_today,
        "last_done_date": last_done_date,
        "last_rsi2": last_rsi2,
        "last_close": last_close,
        "last_sma5": last_sma5,
        "next_action": next_action,
        "action_target_label": action_target_label,
        "est_buy_shares": int(account_capital // last_close) if last_close > 0 else 0,
        "today_3a_holding": today_3a_holding,
        "today_3a_entry": today_3a_entry,
        "today_3a_event": today_3a_event,
        "floating_pnl": floating_pnl,
        "floating_ret": floating_ret,
        "hold_days_now": hold_days_now,
        "preview_row": preview_row,
        "pos_during_day": pos_during_day,
        "closed_trades": closed_trades,
        "daily_all": daily_all,
        "latest_price": latest_price,
    }


def replay_2c(
    df5_all: pd.DataFrame,
    df5_done: pd.DataFrame,
    df30_done: pd.DataFrame,
    session_date_str: str,
    account_capital: float,
    now_ny: datetime,
    is_today: bool = True,
    paused_by_3a: bool = False,
) -> dict:
    """按 2C+F3a 规则（30m 突破 + VWAP + 30m MACD(12,26) DIF>0 + 券商 OCO +0.8%/-0.4% + 15:30 强平）重放"""
    session_df30 = df30_done[df30_done["Date"].astype(str) == session_date_str].copy()
    session_df5 = df5_done[df5_done.index.strftime("%Y-%m-%d") == session_date_str].copy()

    if session_df30.empty:
        return {
            "date": session_date_str,
            "status": "PAUSED_3A" if paused_by_3a else "WAITING",
            "events": [],
            "macd_dif": None,
            "session_df30": session_df30,
        }

    last30 = session_df30.iloc[-1]
    latest_price = float(session_df5.iloc[-1]["Close"]) if not session_df5.empty else float(last30["Close"])
    latest_bar_time = (
        (session_df5.index[-1] + pd.Timedelta(minutes=5)).strftime("%H:%M")
        if not session_df5.empty
        else (session_df30.index[-1] + pd.Timedelta(minutes=30)).strftime("%H:%M")
    )
    buy_line = float(last30["Upper_Band"])
    vwap = float(last30["VWAP"])
    macd_dif_now = float(last30["MACD_DIF"])
    lev = float(last30["Vol_Leverage"])
    suggested_shares = int((account_capital * lev) // latest_price)

    if paused_by_3a:
        return {
            "date": session_date_str,
            "status": "PAUSED_3A",
            "events": [],
            "latest_price": latest_price,
            "latest_bar_time": latest_bar_time,
            "buy_line": buy_line,
            "vwap": vwap,
            "macd_dif": macd_dif_now,
            "leverage": lev,
            "suggested_shares": suggested_shares,
            "entry": None,
            "exit": None,
            "floating_pnl": None,
            "session_df30": session_df30,
        }

    eod_cutoff = pd.Timestamp(f"{session_date_str} 15:30").tz_localize(NY_TZ)
    entry = None
    exit_info = None
    events = []
    pos = 0
    trades_today = 0

    for bar_ts, row30 in session_df30.iterrows():
        slot_end = bar_ts + pd.Timedelta(minutes=30)
        bar_time = row30["Time"]
        # 10:00–14:30 这几根 30m K线走完（即美东 10:30–15:00 入场）
        if trades_today == 0 and "10:00" <= bar_time <= "14:30":
            c30 = float(row30["Close"])
            ub = float(row30["Upper_Band"])
            vw = float(row30["VWAP"])
            dif_val = float(row30["MACD_DIF"])
            l_val = float(row30["Vol_Leverage"])
            if c30 > ub and c30 > vw and dif_val > 0.0:
                entry_px = _get_exec_price(df5_all, slot_end, c30)
                shares = int((account_capital * l_val) // entry_px)
                if shares > 0:
                    tp_px = entry_px * (1.0 + TP_2C)
                    sl_px = entry_px * (1.0 - SL_2C)
                    entry = {
                        "price": entry_px,
                        "time_str": slot_end.strftime("%H:%M"),
                        "ts": slot_end,
                        "shares": shares,
                        "leverage": l_val,
                        "tp_price": tp_px,
                        "sl_price": sl_px,
                        "macd_dif": dif_val,
                    }
                    events.append({"id": f"2C_ENTRY_{slot_end.isoformat()}", "kind": "ENTRY", **entry})
                    pos = 1
                    trades_today = 1
                    break

    if pos == 1 and entry is not None:
        sub5 = session_df5[(session_df5.index >= entry["ts"]) & (session_df5.index < eod_cutoff)]
        for b_ts, b in sub5.iterrows():
            exit_ts = b_ts + pd.Timedelta(minutes=5)
            if float(b["Low"]) <= entry["sl_price"]:
                exit_px = min(float(b["Open"]), entry["sl_price"])
                pnl = (exit_px - entry["price"]) * entry["shares"]
                exit_info = {
                    "kind": "SL",
                    "reason_text": f"盘中触及止损价 ${entry['sl_price']:.2f}（-0.40%）",
                    "time_str": exit_ts.strftime("%H:%M"),
                    "ts": exit_ts,
                    "price": exit_px,
                    "pnl": pnl,
                }
                events.append({
                    "id": f"2C_EXIT_{exit_ts.isoformat()}",
                    "shares": entry["shares"],
                    "entry_price": entry["price"],
                    **exit_info,
                })
                pos = 0
                break
            elif float(b["High"]) >= entry["tp_price"]:
                exit_px = entry["tp_price"]
                pnl = (exit_px - entry["price"]) * entry["shares"]
                exit_info = {
                    "kind": "TP",
                    "reason_text": f"盘中触及止盈价 ${entry['tp_price']:.2f}（+0.80%）",
                    "time_str": exit_ts.strftime("%H:%M"),
                    "ts": exit_ts,
                    "price": exit_px,
                    "pnl": pnl,
                }
                events.append({
                    "id": f"2C_EXIT_{exit_ts.isoformat()}",
                    "shares": entry["shares"],
                    "entry_price": entry["price"],
                    **exit_info,
                })
                pos = 0
                break

        if pos == 1 and (not is_today or now_ny >= eod_cutoff):
            exit_px = _get_exec_price(df5_all, eod_cutoff, latest_price)
            pnl = (exit_px - entry["price"]) * entry["shares"]
            exit_info = {
                "kind": "EOD",
                "reason_text": "到达美东 15:30 尾盘清仓时间，未成交挂单请撤单并平仓",
                "time_str": "15:30",
                "ts": eod_cutoff,
                "price": exit_px,
                "pnl": pnl,
            }
            events.append({
                "id": f"2C_EXIT_{eod_cutoff.isoformat()}",
                "shares": entry["shares"],
                "entry_price": entry["price"],
                **exit_info,
            })
            pos = 0

    if pos == 1:
        status = "HOLDING"
        floating_pnl = (latest_price - entry["price"]) * entry["shares"]
    elif trades_today >= 1:
        status = "CLOSED_TODAY"
        floating_pnl = None
    else:
        status = "EMPTY"
        floating_pnl = None

    return {
        "date": session_date_str,
        "status": status,
        "events": events,
        "latest_price": latest_price,
        "latest_bar_time": latest_bar_time,
        "buy_line": buy_line,
        "vwap": vwap,
        "macd_dif": macd_dif_now,
        "leverage": lev,
        "suggested_shares": suggested_shares,
        "entry": entry,
        "exit": exit_info,
        "floating_pnl": floating_pnl,
        "session_df30": session_df30,
    }
