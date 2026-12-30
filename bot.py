import html
import json
import os
import traceback

import numpy as np
import pandas as pd
import requests

from strategy import evaluate_3a, fetch_spy_data, replay_2c

STATE_FILE = "state.json"
MAX_SENT_IDS = 200
DASHBOARD_URL = os.getenv(
    "DASHBOARD_URL",
    "https://alpha-spy-dual-rp2nmqfv4urrclnqoaxk9j.streamlit.app",
).strip()
ACTIONS_URL = "https://github.com/Griffin199803/alpha-spy-dual/actions"
LOOKBACK_DAYS = 14
TARGET_ANN_VOL = 0.20
MAX_LEVERAGE = 2.0


def _default_buttons() -> list:
    row = []
    if DASHBOARD_URL:
        row.append({"text": "📈 打开看板", "url": DASHBOARD_URL})
    row.append({"text": "⚙️ 运行日志", "url": ACTIONS_URL})
    return [row]


def send_telegram(text: str, silent: bool = False, buttons: list | None = None):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("缺少 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，请检查 GitHub Secrets。")
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_notification": silent,
        "disable_web_page_preview": True,
    }
    if buttons:
        payload["reply_markup"] = {"inline_keyboard": buttons}
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(url, json=payload, timeout=15)
    if resp.status_code != 200:
        raise RuntimeError(f"Telegram 发送失败: {resp.status_code} {resp.text}")


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            st = json.load(f)
        if isinstance(st, dict) and isinstance(st.get("sent_events"), list):
            return st
    return {"sent_events": []}


def save_state(state: dict):
    state["sent_events"] = state["sent_events"][-MAX_SENT_IDS:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _push_once(state: dict, event_id: str, message: str, silent: bool = False):
    if event_id in state["sent_events"]:
        return
    send_telegram(message, silent=silent, buttons=_default_buttons())
    state["sent_events"].append(event_id)
    mode = "静默" if silent else "响铃"
    print(f"✅ 已推送 Telegram ({mode}): {event_id}")


def _estimate_next_2c(df30_done: pd.DataFrame, ref_close: float, capital: float) -> dict:
    """用最近 14 个交易日的日内波幅，估算下一个交易日平开情况下的 2C 参考突破区间"""
    slots = df30_done[(df30_done["Time"] >= "10:00") & (df30_done["Time"] <= "14:30")]
    if slots.empty or ref_close <= 0:
        return {}
    sigmas = (
        slots.groupby("Time")["Abs_Move"]
        .apply(lambda s: s.tail(LOOKBACK_DAYS).mean() if len(s) >= 5 else np.nan)
        .dropna()
    )
    if sigmas.empty:
        return {}

    daily_close = df30_done.groupby("Date")["Close"].last().sort_index()
    if len(daily_close) >= 6:
        rv = daily_close.pct_change().dropna().tail(LOOKBACK_DAYS).std() * np.sqrt(252)
        lev = float(np.clip(TARGET_ANN_VOL / rv, 0.25, MAX_LEVERAGE)) if pd.notna(rv) and rv > 0 else 1.0
    else:
        lev = 1.0

    low_band = ref_close * (1.0 + float(sigmas.min()))
    high_band = ref_close * (1.0 + float(sigmas.max()))
    b1000 = ref_close * (1.0 + float(sigmas["10:00"])) if "10:00" in sigmas.index else None
    last_dif = float(df30_done.iloc[-1]["MACD_DIF"]) if pd.notna(df30_done.iloc[-1]["MACD_DIF"]) else None

    return {
        "lev": lev,
        "est_shares": int((capital * lev) // ref_close),
        "low_band": low_band,
        "high_band": high_band,
        "b1000": b1000,
        "last_dif": last_dif,
    }


def _rsi_status_text(rsi_val: float) -> str:
    if not pd.notna(rsi_val):
        return "数据不足"
    if rsi_val < 10.0:
        return f"<code>{rsi_val:.1f}</code>（已进入 &lt;10 抄底区）"
    gap = rsi_val - 10.0
    if rsi_val < 20.0:
        return f"<code>{rsi_val:.1f}</code>（距 &lt;10 仅差 {gap:.1f}，留意急跌）"
    return f"<code>{rsi_val:.1f}</code>（距 &lt;10 还差 {gap:.1f}，偏强）"


def _format_2c_preview(est: dict, heading: str) -> str:
    if not est:
        return f"<b>{heading}：</b>数据预热中，盘中以实时看板为准"
    dif_val = est.get("last_dif")
    dif_str = (
        f"<code>{dif_val:+.2f}</code>（{'&gt;0 偏强' if dif_val > 0 else '≤0 暂偏弱'}）"
        if dif_val is not None
        else "N/A"
    )
    line_1030 = f"• 10:30 首检参考：<code>${est['b1000']:.2f}</code>\n" if est.get("b1000") is not None else ""
    return (
        f"<b>{heading}（若平开）：</b>\n"
        f"{line_1030}"
        f"• 全天参考突破区间：<code>${est['low_band']:.2f} – ${est['high_band']:.2f}</code>\n"
        f"• 预计动态仓位：<code>{est['lev']:.2f}x</code>（约 <code>{est['est_shares']} 股</code>）\n"
        f"• 最新 30m MACD DIF：{dif_str}\n"
        "<i>注：若次日跳空高开或盘中波动变化，2C 实际买点会随开盘价和 VWAP 动态调整。</i>"
    )


def run():
    capital = float(os.getenv("ACCOUNT_CAPITAL") or "100000")

    if os.getenv("SEND_TEST", "").lower() == "true":
        send_telegram(
            "🚀 <b>Alpha-SPY 双引擎（报平安升级版）测试成功</b>\n\n"
            f"设定资金：<code>${capital:,.0f}</code>\n"
            "• <b>响铃提醒</b>：3A 买卖预告/开盘提醒、2C 买卖与清仓信号、异常告警\n"
            "• <b>静默打卡</b>：空仓/持仓期间每日 09:10 与 16:10（美东）无声报平安\n"
            "• <b>快捷按钮</b>：点下方按钮直达手机看板或运行日志",
            silent=False,
            buttons=_default_buttons(),
        )
        print("✅ 测试消息已发送。")
        return

    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise RuntimeError("缺少 ALPACA_API_KEY 或 ALPACA_SECRET_KEY，请检查 GitHub Secrets。")

    df5_all, df5_done, df30_done, now_ny = fetch_spy_data(api_key, secret_key)
    if df5_done.empty or df30_done.empty:
        print("暂无可用行情数据。")
        return

    today_str = now_ny.strftime("%Y-%m-%d")
    time_str = now_ny.strftime("%H:%M")
    state = load_state()

    res_3a = evaluate_3a(df5_done, capital, now_ny)
    if not res_3a["ready"]:
        print("历史日线不足，跳过本次巡检。")
        return

    action_3a = res_3a["next_action"]
    sig_date = str(res_3a["last_done_date"])
    est_2c = _estimate_next_2c(df30_done, res_3a["last_close"], capital)

    # ================= A. 盘后推送（美东 16:00 后，有信号响铃，无信号静默报平安） =================
    if res_3a["is_closed_today"] and res_3a["last_done_date"] == res_3a["today_date"]:
        if action_3a == "BUY_3A":
            _push_once(
                state,
                f"3A_PREVIEW_{sig_date}_BUY_3A",
                "🌙 <b>【3A 盘后预告】下一个交易日 09:30 开盘买入</b>\n\n"
                f"<b>触发原因：</b>今日({sig_date})收盘 RSI(2) = <code>{res_3a['last_rsi2']:.1f}</code>（&lt; 10，短期超卖）\n"
                f"<b>操作：</b>下一个交易日美东 <code>09:30</code> 开盘买入 SPY 约 <code>{res_3a['est_buy_shares']} 股</code>（1x 无杠杆）\n"
                f"<b>参考收盘价：</b><code>${res_3a['last_close']:.2f}</code>\n"
                "<b>提醒：</b>3A 持仓期间 <b>2C 日内策略自动暂停</b>，直到收盘站上 5 日均线后再卖出。\n"
                "<i>注：如遇法定节假日休市，顺延至下一个开市日。</i>",
                silent=False,
            )
        elif action_3a == "SELL_3A" and res_3a["today_3a_entry"] is not None:
            en = res_3a["today_3a_entry"]
            est_pnl = (res_3a["last_close"] - en["entry_px"]) * en["shares"]
            _push_once(
                state,
                f"3A_PREVIEW_{sig_date}_SELL_3A",
                "🌙 <b>【3A 盘后预告】下一个交易日 09:30 开盘卖出</b>\n\n"
                f"<b>触发原因：</b>今日({sig_date})收盘 <code>${res_3a['last_close']:.2f}</code> 已站上 5 日均线 <code>${res_3a['last_sma5']:.2f}</code>\n"
                f"<b>操作：</b>下一个交易日美东 <code>09:30</code> 开盘卖出全部 <code>{en['shares']} 股</code> SPY\n"
                f"<b>参考买入价：</b><code>${en['entry_px']:.2f}</code> | <b>预计盈亏：</b><code>${est_pnl:+.2f}</code>\n"
                "<b>提醒：</b>卖出后资金回到空仓，<b>2C 日内策略将恢复待命</b>。",
                silent=False,
            )
        elif action_3a == "HOLD_3A" and res_3a["today_3a_entry"] is not None:
            en = res_3a["today_3a_entry"]
            float_pnl = (res_3a["last_close"] - en["entry_px"]) * en["shares"]
            float_ret = (res_3a["last_close"] / en["entry_px"] - 1.0) * 100.0
            gap_sma = res_3a["last_sma5"] - res_3a["last_close"]
            _push_once(
                state,
                f"DAILY_CLOSE_{sig_date}",
                f"🟦 <b>【每日收盘报平安】{sig_date} · 3A 持仓中</b>\n\n"
                f"<b>SPY 收盘：</b><code>${res_3a['last_close']:.2f}</code> | <b>5日均线：</b><code>${res_3a['last_sma5']:.2f}</code>\n"
                f"<b>持仓：</b><code>{en['shares']} 股</code>（成本 <code>${en['entry_px']:.2f}</code>）\n"
                f"<b>参考浮盈：</b><code>${float_pnl:+.2f}</code>（<code>{float_ret:+.2f}%</code>）\n"
                f"<b>离卖出线：</b>还差 <code>${max(gap_sma, 0.0):.2f}</code> 站上 5 日均线\n"
                "<b>明日 2C：</b>继续暂停运行（静音打卡，无操作）",
                silent=True,
            )
        else:
            sma_str = f"${res_3a['last_sma5']:.2f}" if pd.notna(res_3a["last_sma5"]) else "N/A"
            _push_once(
                state,
                f"DAILY_CLOSE_{sig_date}",
                f"📋 <b>【每日收盘报平安】{sig_date} · 空仓观望</b>\n\n"
                f"<b>SPY 收盘：</b><code>${res_3a['last_close']:.2f}</code> | <b>5日均线：</b><code>{sma_str}</code>\n"
                f"<b>3A 抄底进度：</b>RSI(2) = {_rsi_status_text(res_3a['last_rsi2'])}\n\n"
                f"{_format_2c_preview(est_2c, '明日 2C 参考突破位')}\n\n"
                "<i>机器人正常运行中（静音打卡，明天无需手动操作）。</i>",
                silent=True,
            )

    # ================= B. 盘前推送（美东 09:00-09:29，有信号响铃，无信号静默早报） =================
    if now_ny.weekday() < 5 and "09:00" <= time_str <= "09:29":
        if action_3a == "BUY_3A":
            _push_once(
                state,
                f"3A_OPEN_REMIND_{today_str}_BUY_3A",
                "🔔 <b>【3A 开盘提醒】今天 09:30 立即买入 SPY</b>\n\n"
                f"<b>依据：</b>前一交易日({sig_date}) RSI(2) = <code>{res_3a['last_rsi2']:.1f}</code>（&lt; 10）\n"
                f"<b>建议买入：</b>约 <code>{res_3a['est_buy_shares']} 股</code>（1x 无杠杆，参考价 <code>${res_3a['last_close']:.2f}</code>）\n"
                "<b>今日 2C 状态：</b>暂停运行。\n"
                "<i>注：如遇美股法定节假日休市请忽略。</i>",
                silent=False,
            )
        elif action_3a == "SELL_3A" and res_3a["today_3a_entry"] is not None:
            en = res_3a["today_3a_entry"]
            _push_once(
                state,
                f"3A_OPEN_REMIND_{today_str}_SELL_3A",
                "🔔 <b>【3A 开盘提醒】今天 09:30 立即卖出 SPY</b>\n\n"
                f"<b>依据：</b>前一交易日({sig_date})收盘站上 5 日均线 <code>${res_3a['last_sma5']:.2f}</code>\n"
                f"<b>操作：</b>开盘卖出全部 <code>{en['shares']} 股</code> SPY（参考买入价 <code>${en['entry_px']:.2f}</code>）\n"
                "<b>后续：</b>卖完即恢复现金空仓，今日 10:30–15:00 如出现 2C 信号会继续推送。\n"
                "<i>注：如遇美股法定节假日休市请忽略。</i>",
                silent=False,
            )
        elif action_3a == "HOLD_3A" and res_3a["today_3a_entry"] is not None:
            en = res_3a["today_3a_entry"]
            _push_once(
                state,
                f"DAILY_OPEN_{today_str}",
                f"☀️ <b>【盘前早报】{today_str} · 3A 持仓继续</b>\n\n"
                f"今日无需开盘操作，持有 <code>{en['shares']} 股</code>（成本 <code>${en['entry_px']:.2f}</code>），2C 暂停。\n"
                f"<i>参考前日({sig_date})收盘 ${res_3a['last_close']:.2f} | 5日均线 ${res_3a['last_sma5']:.2f}</i>",
                silent=True,
            )
        else:
            _push_once(
                state,
                f"DAILY_OPEN_{today_str}",
                f"☀️ <b>【盘前早报】{today_str} · 正常待命</b>\n\n"
                f"<b>3A 状态：</b>空仓（{sig_date} RSI(2) = {_rsi_status_text(res_3a['last_rsi2'])}）\n\n"
                f"{_format_2c_preview(est_2c, '今日 2C 盘中参考')}\n\n"
                "<i>盘中 10:01–15:31 每半小时自动巡检；如遇美股法定节假日休市请忽略。</i>",
                silent=True,
            )

    # ================= C. 2C 日内信号（仅当今日开市且 3A 未持仓，全部响铃） =================
    if res_3a["today_has_bars"]:
        res_2c = replay_2c(
            df5_all,
            df5_done,
            df30_done,
            today_str,
            capital,
            now_ny,
            is_today=True,
            paused_by_3a=res_3a["today_3a_holding"],
        )
        if res_2c["status"] not in ("WAITING", "PAUSED_3A"):
            latest_px = res_2c["latest_price"]
            for ev in res_2c["events"]:
                if ev["kind"] == "ENTRY":
                    msg = (
                        "🟢 <b>【2C 日内买入】立即买 SPY + 挂 OCO 单</b>\n\n"
                        f"<b>触发时间（美东）：</b>{ev['time_str']}\n"
                        f"<b>动能确认：</b>30m MACD DIF = <code>{ev['macd_dif']:+.2f}</code>（&gt; 0）\n"
                        f"<b>参考买入价：</b><code>${ev['price']:.2f}</code>（当前最新：<code>${latest_px:.2f}</code>）\n"
                        f"<b>建议买入：</b><code>{ev['shares']} 股</code>（动态仓位 {ev['leverage']:.2f}x）\n\n"
                        "<b>买完立刻去券商挂 OCO 单（然后可关软件）：</b>\n"
                        f"• 止盈卖出（+0.80%）：<code>${ev['tp_price']:.2f}</code>\n"
                        f"• 止损卖出（-0.40%）：<code>${ev['sl_price']:.2f}</code>\n"
                        "• 未成交尾盘清仓：美东 <code>15:30</code> 撤单全卖（半日市 <code>12:30</code>）"
                    )
                else:
                    title_map = {
                        "TP": "🎯 <b>【2C 参考】已触及 +0.8% 止盈位</b>",
                        "SL": "🛑 <b>【2C 参考】已触及 -0.4% 止损位</b>",
                        "EOD": "⏰ <b>【2C 尾盘】15:30 撤单并全部卖出</b>",
                    }
                    msg = (
                        f"{title_map[ev['kind']]}\n\n"
                        f"<b>触发时间（美东）：</b>{ev['time_str']}\n"
                        f"<b>说明：</b>{ev['reason_text']}\n"
                        f"<b>买入价：</b><code>${ev['entry_price']:.2f}</code> | <b>参考卖出价：</b><code>${ev['price']:.2f}</code>\n"
                        f"<b>本笔参考盈亏：</b><code>${ev['pnl']:+.2f}</code>\n"
                        "<i>若你在券商挂好的 OCO 单已自动成交，请忽略此条。</i>"
                    )
                _push_once(state, ev["id"], msg, silent=False)
        dif_str = f"{res_2c['macd_dif']:+.2f}" if res_2c.get("macd_dif") is not None else "N/A"
        print(
            f"[{today_str} {time_str} 美东] 3A={action_3a}(持仓={res_3a['today_3a_holding']}) | "
            f"2C={res_2c['status']} | DIF={dif_str} | 现价=${res_3a['latest_price']:.2f}"
        )
    else:
        print(f"[{today_str} {time_str} 美东] 今日尚未开盘或休市 | 3A下步={action_3a} | RSI2({sig_date})={res_3a['last_rsi2']:.1f}")

    save_state(state)


def main():
    try:
        run()
    except Exception as e:
        print(f"❌ 运行异常: {e}\n{traceback.format_exc()}")
        try:
            short_err = html.escape(str(e)[:400])
            send_telegram(
                "⚠️ <b>Alpha-SPY 机器人运行异常</b>\n\n"
                f"<code>{short_err}</code>\n\n"
                "请点下方按钮查看 GitHub Actions 报错日志。",
                silent=False,
                buttons=[[{"text": "⚙️ 查看报错日志", "url": ACTIONS_URL}]],
            )
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
