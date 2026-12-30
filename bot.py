import json
import os
import requests

from strategy import evaluate_3a, fetch_spy_data, replay_2c

STATE_FILE = "state.json"
MAX_SENT_IDS = 200


def send_telegram(text: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("缺少 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，请检查 GitHub Secrets。")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=15,
    )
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


def _push_once(state: dict, event_id: str, message: str):
    if event_id in state["sent_events"]:
        return
    send_telegram(message)
    state["sent_events"].append(event_id)
    print(f"✅ 已推送 Telegram: {event_id}")


def main():
    capital = float(os.getenv("ACCOUNT_CAPITAL") or "100000")

    if os.getenv("SEND_TEST", "").lower() == "true":
        send_telegram(
            "🚀 <b>Alpha-SPY 双引擎（3A + 2C·动能升级版）测试成功</b>\n\n"
            f"设定资金：<code>${capital:,.0f}</code>\n"
            "• <b>3A（优先）</b>：日线 RSI(2)&lt;10 次日开盘买（1x 无杠杆），站上 SMA5 次日开盘卖\n"
            "• <b>2C（闲置资金）</b>：30m 突破+VWAP+<b>MACD(12,26) DIF&gt;0</b> 买，挂 OCO 止盈 +0.8% / 止损 -0.4%，15:30 全卖\n\n"
            "后续触发买卖信号将第一时间推送到这里。"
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

    # ================= A. 3A 盘后预告（美东 16:00 后） =================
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
            )

    # ================= B. 3A 盘前提醒（美东 09:00-09:29） =================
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
            )

    # ================= C. 2C 日内信号（仅当今日开市且 3A 未持仓） =================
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
                _push_once(state, ev["id"], msg)
        dif_str = f"{res_2c['macd_dif']:+.2f}" if res_2c.get("macd_dif") is not None else "N/A"
        print(
            f"[{today_str} {time_str} 美东] 3A={action_3a}(持仓={res_3a['today_3a_holding']}) | "
            f"2C={res_2c['status']} | DIF={dif_str} | 现价=${res_3a['latest_price']:.2f}"
        )
    else:
        print(f"[{today_str} {time_str} 美东] 今日尚未开盘或休市 | 3A下步={action_3a} | RSI2({sig_date})={res_3a['last_rsi2']:.1f}")

    save_state(state)


if __name__ == "__main__":
    main()
