"""
telegram bot interface. handles commands and natural language queries.
formats signals in plain english so you dont need to know what RSI means.
"""

import logging
import asyncio
from telegram import Update, Bot
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import config as cfg
from engine import compute_composite_score, classify_regime, fetch_regime_data, get_session
from news import get_news_sentiment, get_market_news_summary

log = logging.getLogger("openclaw.telegram")

position_manager = None  # set by main.py
_bot = None


def init_bot():
    global _bot
    _bot = Bot(token=cfg.TELEGRAM_BOT_TOKEN)


async def _send(text):
    if _bot is None:
        init_bot()
    try:
        # telegram has a 4096 char limit per message
        if len(text) > 4000:
            for i in range(0, len(text), 4000):
                await _bot.send_message(chat_id=cfg.TELEGRAM_CHAT_ID, text=text[i:i+4000], parse_mode="Markdown")
        else:
            await _bot.send_message(chat_id=cfg.TELEGRAM_CHAT_ID, text=text, parse_mode="Markdown")
    except Exception as e:
        log.error(f"telegram send failed: {e}")


def send_alert(text):
    """send from the scanner thread (sync context)"""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(_send(text))
        else:
            loop.run_until_complete(_send(text))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        loop.run_until_complete(_send(text))


# ---- plain english signal formatter ----
# the whole point is to make it readable for someone who doesnt want
# to stare at charts all day. tell them what to do and why.

def format_signal_plain(signal):
    s = signal
    score = s.score

    if score > 0.80: strength, conf = "really strong", "I'd be confident on this one"
    elif score > 0.65: strength, conf = "solid", "looks good but wait for a clean entry"
    elif score > 0.55: strength, conf = "decent", "it's okay but don't go heavy"
    else: strength, conf = "weak", "I'd probably skip this honestly"

    if s.side == "long":
        direction, emoji, action = "BUY", "🟢", "buy"
    else:
        direction, emoji, action = "SHORT", "🔴", "short"

    risk_pct = abs(s.entry - s.stop) / s.entry * 100 if s.entry > 0 else 0
    lev_risk = risk_pct * cfg.LEVERAGE

    lines = [
        f"{emoji} *{s.ticker} — {direction}* ({strength} signal)\n",
        f"💰 *Here's the play:*",
        f"• {action.title()} around *${s.entry}*",
        f"• Set stop loss at *${s.stop}* (you lose ${s.risk_dollars:.0f} if wrong)",
        f"• Take profit at *${s.target1}* (you make ~${s.potential_profit:.0f})",
        f"• Stretch target: *${s.target2}*\n",
        f"📊 *Risk/Reward:* {s.risk_reward}:1",
        f"   For every $1 you risk, you could make ${s.risk_reward:.1f}",
        f"   With {cfg.LEVERAGE}x leverage, a {risk_pct:.1f}% move = {lev_risk:.1f}% on your money\n",
    ]

    # reasons in plain english
    lines.append("📝 *Why this trade:*")
    for r in _simplify(s.reasons[:8])[:5]:
        lines.append(f"  • {r}")

    if s.fib_context:
        lines.append(f"\n📐 *Fibonacci:* {s.fib_context}")

    if s.key_levels:
        kl = s.key_levels
        lines.append(f"\n🎯 *Key levels:*")
        lines.append(f"  Support: ${kl.get('nearest_support', 0)}")
        lines.append(f"  Resistance: ${kl.get('nearest_resistance', 0)}")
        if kl.get("fib_618"):
            lines.append(f"  Fib 61.8%: ${kl['fib_618']}")

    # news
    if abs(s.news_sentiment) > 0.1:
        if s.news_sentiment > 0.3: lines.append(f"\n📰 News is *positive* — backs this up")
        elif s.news_sentiment > 0: lines.append(f"\n📰 News is *slightly positive*")
        elif s.news_sentiment < -0.3: lines.append(f"\n📰 ⚠️ News is *negative* — be careful")
        else: lines.append(f"\n📰 News is *slightly negative*")

    if s.session in ("premarket", "afterhours"):
        lines.append(f"\n⚠️ *After hours* — spreads are wider, be careful")

    if s.warnings:
        lines.append(f"\n⚠️ *Watch out:*")
        for w in s.warnings:
            lines.append(f"  • {w}")

    # verdict
    lines.append(f"\n{'─' * 25}")
    if score > 0.75 and s.risk_reward >= 2:
        lines.append(f"✅ *VERDICT: Good trade.* {conf}. Risk/reward is solid.")
    elif score > 0.75:
        lines.append(f"⚡ *VERDICT: Signal is strong but R:R is tight.* Don't size up too much.")
    elif score > 0.60:
        lines.append(f"⚡ *VERDICT: Decent setup.* {conf}. Use smaller size.")
    elif score > 0.50:
        lines.append(f"⏸ *VERDICT: Meh.* Not the best. Go small if you take it.")
    else:
        lines.append(f"❌ *VERDICT: Skip this one.* Wait for better.")

    return "\n".join(lines)


# translates technical jargon into normal english
# maps keywords in the reason string to simpler versions
REASON_MAP = [
    (("ema", "bullish"), "Short-term trend is pointing up"),
    (("ema", "bearish"), "Short-term trend is pointing down"),
    (("rsi oversold",), "Stock is beaten down — could bounce"),
    (("rsi overbought",), "Stock is overextended — could pull back"),
    (("macd", "bullish"), "Momentum is shifting upward"),
    (("macd", "bearish"), "Momentum is shifting downward"),
    (("macd accelerat",), "Momentum is picking up speed"),
    (("bollinger", "lower"), "Price hit the bottom of its normal range"),
    (("bollinger", "upper"), "Price hit the top of its normal range"),
    (("bb squeeze",), "Volatility is compressed — big move coming"),
    (("stochastic", "bullish"), "Oversold bounce signal"),
    (("stochastic", "bearish"), "Overbought reversal signal"),
    (("strong", "uptrend"), "Strong trend — go with it"),
    (("strong", "downtrend"), "Strong downtrend — go with it"),
    (("above vwap",), "Buyers in control"),
    (("below vwap",), "Sellers in control"),
    (("volume surge",), "Big volume — real money is moving"),
    (("obv", "rising"), "Smart money is buying"),
    (("obv", "falling"), "Smart money is selling"),
    (("higher highs",), "Healthy uptrend structure"),
    (("lower highs",), "Downtrend structure"),
    (("divergence", "bullish"), "🔥 Indicators say reversal coming UP"),
    (("divergence", "bearish"), "🔥 Indicators say reversal coming DOWN"),
    (("hidden", "bull"), "Hidden signal says uptrend continues"),
    (("hidden", "bear"), "Hidden signal says downtrend continues"),
    (("fibonacci", "golden"), "Price pulled back to the sweet spot"),
    (("regime", "support"), "Overall market agrees with this direction"),
    (("regime", "against"), "⚠️ Going against the market — higher risk"),
    (("engulfing", "bullish"), "Big green candle swallowed the red — bullish"),
    (("engulfing", "bearish"), "Big red candle swallowed the green — bearish"),
    (("hammer",), "Buyers stepped in hard at the low"),
    (("shooting star",), "Sellers rejected the high"),
    (("3 green",), "Three green candles — buying pressure"),
    (("3 red",), "Three red candles — selling pressure"),
]

def _simplify(reasons):
    result = []
    for r in reasons:
        low = r.lower()
        # strip timeframe prefix
        for tf in ["[1m]", "[5m]", "[15m]", "[1h]", "[1d]"]:
            low = low.replace(tf, "").strip()
            r = r.replace(tf, "").strip()

        matched = False
        for keywords, simple in REASON_MAP:
            if all(k in low for k in keywords):
                result.append(simple)
                matched = True
                break
        if not matched:
            result.append(r)

    # deduplicate
    seen = set()
    return [s for s in result if not (s in seen or seen.add(s))]


def format_no_setup(ticker, regime, news_score, headlines):
    lines = [
        f"📊 *{ticker}* — No clear trade right now\n",
        f"The chart isn't giving a strong signal either way. Better to wait.\n",
        f"*Market mood:* {regime}",
    ]
    if abs(news_score) > 0.1:
        lines.append(f"*News:* {'positive' if news_score > 0 else 'negative'} ({news_score:+.2f})")
    if headlines:
        lines.append("\n*Recent headlines:*")
        for h in headlines[:3]:
            lines.append(f"  {h}")
    lines.append("\n💡 I'll alert you if something comes up.")
    return "\n".join(lines)


def full_analysis(ticker):
    """complete analysis with news. used by /check and natural language."""
    regime_data = fetch_regime_data()
    regime = classify_regime(regime_data)
    news_score, headlines = get_news_sentiment(ticker)
    signal = compute_composite_score(ticker, regime, news_score)

    if signal is None:
        return format_no_setup(ticker, regime, news_score, headlines)

    text = format_signal_plain(signal)
    if headlines:
        text += "\n\n📰 *Latest news:*"
        for h in headlines[:4]:
            text += f"\n  {h}"
    return text


# ---- command handlers ----

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    session = get_session()
    session_txt = {"market": "🟢 Market OPEN", "premarket": "🌅 Pre-market",
                   "afterhours": "🌙 After-hours", "closed": "😴 Closed"}.get(session, "?")
    mode = "📡 Advisor (alerts only)" if cfg.ADVISOR_ONLY else "📊 Sim-tracking"

    await update.message.reply_text(
        f"🐻 *OpenClaw CFD Trading Bot*\n_{session_txt} | {mode}_\n\n"
        f"*Text me a ticker and I'll tell you if it's worth trading.*\n\n"
        f"Examples:\n• `AAPL`\n• `is NVDA a buy?`\n• `should I short TSLA?`\n\n"
        f"Commands:\n/check AAPL — analysis\n/positions — open positions\n"
        f"/pnl — trade history\n/regime — market mood\n/news AAPL — headlines\n\n"
        f"⚙️ {cfg.LEVERAGE}x leverage | {cfg.RISK_PER_TRADE_PCT}% risk/trade",
        parse_mode="Markdown")

async def cmd_help(update, ctx):
    await cmd_start(update, ctx)

async def cmd_check(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not ctx.args:
        await update.message.reply_text("give me a ticker like: /check AAPL")
        return
    ticker = ctx.args[0].upper()
    await update.message.reply_text(f"🔍 Looking at {ticker}...")
    try:
        await update.message.reply_text(full_analysis(ticker), parse_mode="Markdown")
    except Exception as e:
        log.error(f"check failed {ticker}: {e}")
        await update.message.reply_text("something went wrong, try again")

async def cmd_positions(update, ctx):
    if position_manager is None:
        await update.message.reply_text("bot still starting up")
        return
    await update.message.reply_text(position_manager.status_report(), parse_mode="Markdown")

async def cmd_pnl(update, ctx):
    if position_manager is None:
        await update.message.reply_text("bot still starting up")
        return
    await update.message.reply_text(position_manager.pnl_report(), parse_mode="Markdown")

async def cmd_regime(update, ctx):
    await update.message.reply_text("🔍 checking overall market...")
    try:
        data = fetch_regime_data()
        regime = classify_regime(data)
        labels = {
            "strong_bull": ("🟢🟢 Very bullish", "Market is ripping. Longs are your friend."),
            "bull": ("🟢 Bullish", "Healthy market. Favor longs but don't chase."),
            "neutral": ("⚪ Neutral", "Choppy. Be picky with entries."),
            "bear": ("🔴 Bearish", "Weak market. Shorts or cash."),
            "strong_bear": ("🔴🔴 Very bearish", "Market tanking. Shorts are printing."),
        }
        label, advice = labels.get(regime, ("⚪ ?", "can't tell"))
        news = get_market_news_summary()
        await update.message.reply_text(
            f"*Market Mood: {label}*\n\n💡 {advice}\n\n{news}", parse_mode="Markdown")
    except Exception as e:
        await update.message.reply_text(f"error: {e}")

async def cmd_news(update, ctx):
    if not ctx.args:
        await update.message.reply_text("give me a ticker like: /news AAPL")
        return
    ticker = ctx.args[0].upper()
    await update.message.reply_text(f"📰 checking news for {ticker}...")
    try:
        score, headlines = get_news_sentiment(ticker)
        if not headlines:
            await update.message.reply_text(f"no recent news for {ticker}")
            return

        if score > 0.3: mood, take = "🟢 Positive", "good news — supports buying"
        elif score > 0.1: mood, take = "🟢 Slightly positive", "okay, not a big factor"
        elif score < -0.3: mood, take = "🔴 Negative", "bad news — could push price down"
        elif score < -0.1: mood, take = "🔴 Slightly negative", "some negative headlines"
        else: mood, take = "⚪ Neutral", "nothing major"

        lines = [f"📰 *{ticker} News:* {mood} ({score:+.2f})\n", f"💡 {take}\n", "*Headlines:*"]
        for h in headlines: lines.append(f"  {h}")
        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
    except Exception as e:
        await update.message.reply_text(f"error: {e}")


# ---- natural language handler ----
# tries to extract a ticker from whatever the user types

IGNORE = {
    "IS", "A", "BUY", "SELL", "GOOD", "BAD", "THE", "IT", "TO",
    "SHOULD", "I", "OR", "NOT", "HOW", "WHAT", "SHORT", "LONG",
    "DO", "YOU", "THINK", "ABOUT", "CAN", "WILL", "GO", "UP",
    "DOWN", "TODAY", "NOW", "WORTH", "BUYING", "SHORTING",
    "SELLING", "CHECK", "LOOK", "AT", "ME", "TELL", "THIS",
    "THAT", "FOR", "OF", "IN", "ON", "IF", "MY", "AN", "AND",
}

async def handle_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip().upper()
    ticker = None

    # check if the whole message is just a ticker
    if len(text) <= 5 and text.isalpha() and text not in IGNORE:
        ticker = text

    # otherwise try to find a ticker in the sentence
    if ticker is None:
        for w in text.replace("?", "").replace("!", "").replace(",", "").split():
            clean = w.strip(".")
            if 1 <= len(clean) <= 5 and clean.isalpha() and clean not in IGNORE:
                ticker = clean
                break

    if ticker:
        await update.message.reply_text(f"🔍 looking at {ticker}...")
        try:
            await update.message.reply_text(full_analysis(ticker), parse_mode="Markdown")
        except Exception as e:
            log.error(f"analysis failed {ticker}: {e}")
            await update.message.reply_text(f"something broke. try /check {ticker}")
    else:
        await update.message.reply_text(
            "I need a ticker symbol.\n\nJust type:\n• `AAPL`\n• `is NVDA a buy?`\n• `/check AMD`",
            parse_mode="Markdown")


# ---- bot setup ----

def build_app():
    app = Application.builder().token(cfg.TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("check", cmd_check))
    app.add_handler(CommandHandler("positions", cmd_positions))
    app.add_handler(CommandHandler("pnl", cmd_pnl))
    app.add_handler(CommandHandler("regime", cmd_regime))
    app.add_handler(CommandHandler("news", cmd_news))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    return app

async def run_bot():
    app = build_app()
    init_bot()
    log.info("telegram bot started")
    await app.initialize()
    await app.start()
    await app.updater.start_polling()
    while True:
        await asyncio.sleep(1)
