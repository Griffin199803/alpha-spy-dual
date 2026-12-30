import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from strategy import SL_2C, TP_2C, evaluate_3a, fetch_spy_data, replay_2c

st.set_page_config(page_title="Alpha-SPY 双引擎看板", page_icon="📈", layout="centered")


def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


api_key = get_secret("ALPACA_API_KEY")
secret_key = get_secret("ALPACA_SECRET_KEY")
default_capital = float(get_secret("ACCOUNT_CAPITAL", "100000") or "100000")

st.title("📈 Alpha-SPY 双引擎看板")
st.caption("3A 逢大跌抄底（优先 · 1x） + 2C 日内突破（MACD>0 · 挂 OCO）")

if not api_key or not secret_key:
    st.error("尚未配置 Alpaca API Key，请在 Streamlit Cloud 的 Secrets 中填入 ALPACA_API_KEY 和 ALPACA_SECRET_KEY。")
    st.stop()

c_btn, c_cap = st.columns([1, 2])
with c_btn:
    if st.button("🔄 刷新行情", use_container_width=True):
        st.cache_data.clear()
with c_cap:
    capital = st.number_input("参考资金 ($)", min_value=1000.0, value=default_capital, step=5000.0, label_visibility="collapsed")


@st.cache_data(ttl=55, show_spinner="正在拉取 SPY 最新行情...")
def load_cached_data(key: str, secret: str):
    return fetch_spy_data(key, secret)


df5_all, df5_done, df30_done, now_ny = load_cached_data(api_key, secret_key)
if df5_done.empty or df30_done.empty:
    st.warning("暂时没有拉取到 SPY 行情数据，请稍后再试。")
    st.stop()

res_3a = evaluate_3a(df5_done, capital, now_ny)
if not res_3a["ready"]:
    st.warning("历史日线数量不足，请稍后再试。")
    st.stop()

today_str = now_ny.strftime("%Y-%m-%d")
has_today_30m = (df30_done["Date"].astype(str) == today_str).any()

if has_today_30m:
    session_date = today_str
    is_today = True
    paused_2c = res_3a["today_3a_holding"]
else:
    session_date_obj = df30_done["Date"].iloc[-1]
    session_date = str(session_date_obj)
    is_today = False
    paused_2c = res_3a["pos_during_day"].get(session_date_obj, 0) == 1

res_2c = replay_2c(
    df5_all,
    df5_done,
    df30_done,
    session_date,
    capital,
    now_ny,
    is_today=is_today,
    paused_by_3a=paused_2c,
)

# ================= 1. 顶部大白话主指令卡片 =================
na = res_3a["next_action"]
sig_d = res_3a["last_done_date"]
dif_val = res_2c.get("macd_dif")
dif_badge = (
    f"`{dif_val:+.2f}`（{'✅ >0 已满足' if dif_val > 0 else '❌ ≤0 暂不追涨'}）"
    if dif_val is not None
    else "等待开盘数据"
)

if na == "BUY_3A":
    st.success(
        f"### 🟢 3A 抄底信号：{res_3a['action_target_label']}买入\n\n"
        f"- **依据**：`{sig_d}` 收盘 `RSI(2) = {res_3a['last_rsi2']:.1f}`（`< 10` 超卖）\n"
        f"- **操作**：买入 SPY 约 **`{res_3a['est_buy_shares']} 股`**（1x 无杠杆，参考价 `${res_3a['last_close']:.2f}`）\n"
        f"- **联动状态**：**2C 日内策略已暂停**，直到收盘站上 5 日均线后再卖出"
    )
elif na == "SELL_3A" and res_3a["today_3a_entry"] is not None:
    en = res_3a["today_3a_entry"]
    st.warning(
        f"### 🟡 3A 卖出信号：{res_3a['action_target_label']}全部卖出\n\n"
        f"- **依据**：`{sig_d}` 收盘 `${res_3a['last_close']:.2f}` 已站上 5 日均线 `${res_3a['last_sma5']:.2f}`\n"
        f"- **操作**：卖出全部 **`{en['shares']} 股`**（买入价 `${en['entry_px']:.2f}`）\n"
        f"- **联动状态**：卖出后恢复空仓，**2C 日内策略将恢复待命**"
    )
elif res_3a["today_3a_holding"] and res_3a["today_3a_entry"] is not None and is_today:
    en = res_3a["today_3a_entry"]
    st.info(
        f"### 🔵 当前模式：3A 持仓中（`{en['shares']} 股`）· 2C 已暂停\n\n"
        f"- **买入**：`{en['entry_date']}` · **`${en['entry_px']:.2f}`**（已持 `{res_3a['hold_days_now']}` 天）\n"
        f"- **当前参考盈亏**：**`${res_3a['floating_pnl']:+.2f}`**（`{res_3a['floating_ret']:+.2f}%`）\n"
        f"- **何时卖出**：任意交易日收盘价高于 5 日均线（最近参考 `${res_3a['last_sma5']:.2f}`），次日开盘全卖"
    )
else:
    if res_2c["status"] == "HOLDING":
        e2 = res_2c["entry"]
        st.success(
            f"### 🟢 当前模式：2C 持仓中（`{e2['shares']} 股`）\n\n"
            f"- **买入**：美东 `{e2['time_str']}` · **`${e2['price']:.2f}`** | **参考盈亏**：**`${res_2c['floating_pnl']:+.2f}`**\n"
            f"- **券商 OCO 止盈（+0.80%）**：**`${e2['tp_price']:.2f}`**\n"
            f"- **券商 OCO 止损（-0.40%）**：**`${e2['sl_price']:.2f}`**\n"
            f"- **尾盘清仓**：美东 `15:30` 未成交请撤单全卖（半日市 `12:30`）"
        )
    elif res_2c["status"] == "CLOSED_TODAY":
        e2, x2 = res_2c["entry"], res_2c["exit"]
        st.warning(
            f"### ⚪ 今日 2C 已交易结束（空仓休息）\n\n"
            f"- **买入**：`{e2['time_str']}` · `${e2['price']:.2f}` · `{e2['shares']} 股`\n"
            f"- **卖出**：`{x2['time_str']}` · `${x2['price']:.2f}`（{x2['reason_text']}）\n"
            f"- **本笔参考盈亏**：**`${x2['pnl']:+.2f}`**"
        )
    else:
        day_tip = "今日" if is_today else f"休市/盘前（下表展示最近交易日 {session_date}）"
        st.info(
            f"### ⚪ 当前模式：3A 空仓 · 2C 待命观望\n\n"
            f"- **3A 抄底条件**：收盘 `RSI(2) < 10`（最近 `{sig_d}` 为 `{res_3a['last_rsi2']:.1f}`）\n"
            f"- **2C 买入条件（{day_tip}）**：美东 `10:30–15:00` 整点/半点 30m 收盘**同时高于 `${res_2c['buy_line']:.2f}` 和 `${res_2c['vwap']:.2f}`**，且动能 `30m MACD DIF` {dif_badge}\n"
            f"- **触发建议仓位**：约 **`{res_2c['suggested_shares']} 股`**（杠杆 `{res_2c['leverage']:.2f}x`），买完挂 `+0.8% / -0.4%` OCO 单"
        )

if res_3a["preview_row"] is not None:
    pr = res_3a["preview_row"]
    st.caption(
        f"盘中实时预估（16:00 收盘才定型）：RSI(2) ≈ {pr['rsi2']:.1f} | 5日均线 ≈ ${pr['sma5']:.2f} | 当前美东 {now_ny.strftime('%H:%M')}"
    )

# ================= 2. 手机友好 2×2 指标卡片 =================
r1c1, r1c2 = st.columns(2)
r1c1.metric("SPY 最新价", f"${res_3a['latest_price']:.2f}", f"美东 {now_ny.strftime('%H:%M')}")
r1c2.metric("3A 昨日 RSI(2)", f"{res_3a['last_rsi2']:.1f}", "< 10 触发抄底")

r2c1, r2c2 = st.columns(2)
r2c1.metric("昨日收盘 / SMA5", f"${res_3a['last_close']:.2f}", f"SMA5: ${res_3a['last_sma5']:.2f}")
r2c2.metric("2C 买入线 / VWAP", f"${res_2c['buy_line']:.2f}", f"VWAP: ${res_2c['vwap']:.2f}")

# ================= 3. 图表 1：2C 30分钟走势（标题外置，彻底防重叠） =================
if not res_2c["session_df30"].empty:
    s30 = res_2c["session_df30"]
    st.markdown(f"**2C 日内走势（{session_date} 美东）**")
    fig2c = go.Figure()
    fig2c.add_trace(go.Scatter(x=s30.index, y=s30["Close"], mode="lines+markers", line=dict(color="#FFFFFF", width=2.2), name="30m收盘"))
    fig2c.add_trace(go.Scatter(x=s30.index, y=s30["Upper_Band"], mode="lines", line=dict(color="#00E676", dash="dash"), name="2C买入线"))
    fig2c.add_trace(go.Scatter(x=s30.index, y=s30["VWAP"], mode="lines", line=dict(color="#FFD740", width=1.8), name="VWAP"))
    if res_2c["entry"] is not None:
        fig2c.add_trace(go.Scatter(
            x=[res_2c["entry"]["ts"] - pd.Timedelta(minutes=30)], y=[res_2c["entry"]["price"]],
            mode="markers", marker=dict(color="#00E676", symbol="triangle-up", size=14), name="买入"
        ))
    if res_2c["exit"] is not None:
        fig2c.add_trace(go.Scatter(
            x=[res_2c["exit"]["ts"]], y=[res_2c["exit"]["price"]],
            mode="markers", marker=dict(color="#FF5252", symbol="x", size=13), name="卖出"
        ))
    fig2c.update_layout(
        template="plotly_dark", height=320,
        margin=dict(l=10, r=10, t=38, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig2c, use_container_width=True, config={"displayModeBar": False})

# ================= 4. 图表 2：近 30 个交易日 3A 日线 + SMA5 =================
d_tail = res_3a["daily_all"].tail(30)
st.markdown("**3A 近 30 个交易日日线与 5日均线**")
fig3a = go.Figure()
fig3a.add_trace(go.Scatter(x=d_tail.index, y=d_tail["Close"], mode="lines+markers", line=dict(color="#40C4FF", width=2.0), name="SPY收盘"))
fig3a.add_trace(go.Scatter(x=d_tail.index, y=d_tail["SMA5"], mode="lines", line=dict(color="#FFD740", dash="dash"), name="5日均线"))

recent_buys = [t for t in res_3a["closed_trades"] if t["entry_date"] in d_tail.index]
recent_sells = [t for t in res_3a["closed_trades"] if t["exit_date"] in d_tail.index]
if res_3a["today_3a_entry"] and res_3a["today_3a_entry"]["entry_date"] in d_tail.index:
    recent_buys.append(res_3a["today_3a_entry"])
if recent_buys:
    fig3a.add_trace(go.Scatter(
        x=[t["entry_date"] for t in recent_buys], y=[t["entry_px"] for t in recent_buys],
        mode="markers", marker=dict(color="#00E676", symbol="triangle-up", size=13), name="3A买入"
    ))
if recent_sells:
    fig3a.add_trace(go.Scatter(
        x=[t["exit_date"] for t in recent_sells], y=[t["exit_px"] for t in recent_sells],
        mode="markers", marker=dict(color="#FF5252", symbol="triangle-down", size=13), name="3A卖出"
    ))
fig3a.update_layout(
    template="plotly_dark", height=300,
    margin=dict(l=10, r=10, t=42, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
st.plotly_chart(fig3a, use_container_width=True, config={"displayModeBar": False})

# ================= 5. 折叠详情 =================
with st.expander("📋 查看近期 3A 成交记录"):
    if res_3a["closed_trades"]:
        tdf = pd.DataFrame(res_3a["closed_trades"][-10:])
        tdf = tdf[["entry_date", "exit_date", "hold_days", "entry_px", "exit_px", "ret_pct", "pnl"]].copy()
        tdf["entry_px"] = tdf["entry_px"].map(lambda x: f"${x:.2f}")
        tdf["exit_px"] = tdf["exit_px"].map(lambda x: f"${x:.2f}")
        tdf["ret_pct"] = tdf["ret_pct"].map(lambda x: f"{x:+.2f}%")
        tdf["pnl"] = tdf["pnl"].map(lambda x: f"${x:+,.0f}")
        tdf.columns = ["买入日", "卖出日", "持有天数", "买入价", "卖出价", "收益率", "盈亏"]
        st.dataframe(tdf.reset_index(drop=True), use_container_width=True, hide_index=True)
    else:
        st.write("近 100 个交易日内暂无已平仓 3A 记录。")

with st.expander("📖 双引擎规则速查（大白话）"):
    st.markdown(
        f"- **3A（逢大跌抄底，优先级最高，1x 无杠杆）**：收盘 `RSI(2) < 10`，次日 `09:30` 开盘买入；任意日收盘高于 `5` 日均线，次日 `09:30` 开盘全部卖出。\n"
        f"- **2C（闲置资金日内挂单，最高 2x 杠杆）**：仅在 `3A` 空仓日运行；美东 `10:30–15:00` 整点/半点 30m 收盘同时高于买入线和 VWAP，且 **`30m MACD(12,26) DIF > 0`（确认上涨动能为正，过滤弱势假突破）** 时买入，挂 **OCO 止盈 `+{TP_2C*100:.1f}%` / 止损 `-{SL_2C*100:.1f}%`**，`15:30` 未成交撤单全卖（半日市 `12:30`）。"
    )
