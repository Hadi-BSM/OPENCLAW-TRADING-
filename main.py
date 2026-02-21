"""
main entry point. starts the scanner thread and telegram bot.
scanner runs in background, bot runs in the main async loop.
"""

import time
import json
import logging
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pytz

import config as cfg
from engine import (
    compute_composite_score, classify_regime,
    fetch_regime_data, get_session, ScanResult, clear_ohlc_cache,
)
from news import get_news_sentiment
from positions import PositionManager
from telegram_bot import run_bot, send_alert, format_signal_plain
import telegram_bot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("openclaw.log")],
)
log = logging.getLogger("openclaw.main")

ET = pytz.timezone("US/Eastern")
SCANNER_STATE_FILE = Path("scanner_state.json")


# ---- quote cache ----
# caches live quotes so we dont hit yfinance for every ticker every cycle.
# also detects stale quotes and skips them.

_quote_cache = {}  # ticker -> (timestamp, bid, ask)
_quote_lock = threading.Lock()

def get_live_quote(ticker):
    """
    IMPORTANT: this uses yfinance which is delayed.
    replace this with your broker API (IG, capital.com, IBKR, etc)
    for real trading. just needs to return (bid, ask).
    """
    now = time.time()

    with _quote_lock:
        if ticker in _quote_cache:
            ts, bid, ask = _quote_cache[ticker]
            if now - ts < cfg.QUOTE_CACHE_SECONDS:
                return (bid, ask)
            if now - ts > cfg.QUOTE_STALE_SECONDS:
                log.debug(f"stale quote for {ticker}")

    import yfinance as yf
    for attempt in range(cfg.QUOTE_MAX_RETRIES):
        try:
            info = yf.Ticker(ticker).fast_info
            price = info.get("lastPrice", 0) or info.get("previousClose", 0)
            if price <= 0:
                return (0, 0)

            # fake spread since yfinance doesnt give bid/ask
            # wider after hours because thats how cfds work
            session = get_session()
            spread = price * (0.001 if session == "market" else 0.003)
            bid, ask = price - spread/2, price + spread/2

            with _quote_lock:
                _quote_cache[ticker] = (now, bid, ask)
            return (bid, ask)
        except Exception as e:
            if attempt == cfg.QUOTE_MAX_RETRIES - 1:
                log.debug(f"quote failed for {ticker}: {e}")
                return (0, 0)
            time.sleep(0.5)

    return (0, 0)


# ---- scanner state persistence ----
# saves cooldowns and prev_scores so restarting doesnt spam alerts

def save_scanner_state(cooldowns, prev_scores):
    try:
        SCANNER_STATE_FILE.write_text(json.dumps({
            "cooldowns": cooldowns,
            "prev_scores": prev_scores,
            "saved_at": time.time(),
        }))
    except Exception as e:
        log.error(f"scanner state save failed: {e}")

def load_scanner_state():
    if not SCANNER_STATE_FILE.exists():
        return {}, {}
    try:
        data = json.loads(SCANNER_STATE_FILE.read_text())
        # dont load state older than 1 hour
        if time.time() - data.get("saved_at", 0) > 3600:
            return {}, {}
        cd = {k: float(v) for k, v in data.get("cooldowns", {}).items()}
        ps = {k: float(v) for k, v in data.get("prev_scores", {}).items()}
        log.info(f"loaded scanner state: {len(cd)} cooldowns, {len(ps)} scores")
        return cd, ps
    except Exception:
        return {}, {}


# ---- session check ----

def is_active():
    session = get_session()
    if not cfg.AFTER_HOURS_ENABLED:
        return session == "market"
    return session in ("market", "premarket", "afterhours")


# ---- scanner ----

def safe_scan(args):
    """scan one ticker. args is (ticker, regime). handles errors."""
    ticker, regime = args
    t0 = time.time()
    try:
        news_score = 0.0
        if cfg.NEWS_ENABLED:
            try: news_score, _ = get_news_sentiment(ticker)
            except Exception: pass  # neutral if news fails

        signal = compute_composite_score(ticker, regime, news_score)
        return ScanResult(
            ticker=ticker, score=signal.score if signal else None,
            signal=signal, latency_ms=(time.time() - t0) * 1000,
        )
    except Exception as e:
        return ScanResult(ticker=ticker, score=None, signal=None,
                         error=str(e), latency_ms=(time.time() - t0) * 1000)


def run_scanner(pm):
    cooldowns, prev_scores = load_scanner_state()
    executor = ThreadPoolExecutor(max_workers=cfg.MAX_WORKERS)
    cycle = 0

    log.info("scanner started")

    try:
        while True:
            if not is_active():
                time.sleep(60)
                continue

            t0 = time.time()
            cycle += 1
            session = get_session()
            clear_ohlc_cache()

            # get market regime
            try:
                regime_data = fetch_regime_data()
                regime = classify_regime(regime_data)
            except Exception as e:
                log.error(f"regime failed: {e}")
                regime = "neutral"

            # scan all tickers
            threshold = cfg.BASE_THRESHOLD + cfg.THRESHOLD_ADJUSTMENTS.get(regime, 0)
            scan_args = [(t, regime) for t in cfg.UNIVERSE]
            now = time.time()
            alerts = 0

            try:
                results = list(executor.map(safe_scan, scan_args, timeout=90))
            except Exception as e:
                log.error(f"scan failed: {e}")
                time.sleep(cfg.SCAN_INTERVAL_SECONDS)
                continue

            for r in results:
                if r.score is None or r.error:
                    continue

                ticker = r.ticker
                score = r.score

                # check cooldown
                if ticker in cooldowns:
                    if now - cooldowns[ticker] < cfg.COOLDOWN_SECONDS:
                        prev_scores[ticker] = score
                        continue
                    else:
                        del cooldowns[ticker]

                # does it pass?
                delta = score - prev_scores.get(ticker, 0)
                passes = (score > threshold and delta > cfg.MIN_SCORE_ACCEL) or score > cfg.HIGH_CONVICTION

                if passes and r.signal:
                    # send the alert
                    try:
                        send_alert(format_signal_plain(r.signal))
                        log.info(f"ALERT: {ticker} {r.signal.side} score={score:.2f} rr={r.signal.risk_reward}")
                    except Exception as e:
                        log.error(f"alert failed: {e}")
                    cooldowns[ticker] = now
                    alerts += 1

                prev_scores[ticker] = score

            # monitor positions (only if sim-tracking mode)
            if not cfg.ADVISOR_ONLY and pm.positions:
                for msg in pm.monitor(regime, get_live_quote):
                    try: send_alert(msg)
                    except Exception: pass

            # cleanup
            universe_set = set(cfg.UNIVERSE)
            prev_scores = {t: s for t, s in prev_scores.items() if t in universe_set}

            # save state periodically
            if cycle % cfg.STATE_SAVE_EVERY_N_CYCLES == 0:
                save_scanner_state(cooldowns, prev_scores)

            elapsed = time.time() - t0
            log.info(f"[{session}] cycle #{cycle} {elapsed:.1f}s | alerts: {alerts} | "
                     f"positions: {len(pm.positions)} | regime: {regime}")

            time.sleep(max(cfg.SCAN_INTERVAL_SECONDS - elapsed, 5))

    except KeyboardInterrupt:
        log.info("scanner stopped")
    finally:
        save_scanner_state(cooldowns, prev_scores)
        executor.shutdown(wait=False)


# ---- main ----

def main():
    mode = "ADVISOR (alerts only)" if cfg.ADVISOR_ONLY else "SIM-TRACKING"
    log.info("=" * 50)
    log.info(f"  OpenClaw CFD Trading Agent")
    log.info(f"  mode: {mode}")
    log.info(f"  leverage: {cfg.LEVERAGE}x | risk: {cfg.RISK_PER_TRADE_PCT}%/trade")
    log.info(f"  daily loss limit: {cfg.MAX_LOSS_PER_DAY_PCT}%")
    log.info(f"  universe: {len(cfg.UNIVERSE)} tickers")
    log.info(f"  after hours: {'on' if cfg.AFTER_HOURS_ENABLED else 'off'}")
    log.info(f"  news: {'on' if cfg.NEWS_ENABLED else 'off'}")
    log.info("=" * 50)

    pm = PositionManager()
    telegram_bot.position_manager = pm

    # scanner runs in background thread
    t = threading.Thread(target=run_scanner, args=(pm,), daemon=True)
    t.start()

    # telegram bot runs in main loop
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        log.info("shutting down")

if __name__ == "__main__":
    main()
