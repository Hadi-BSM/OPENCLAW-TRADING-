"""
position manager with tiered exit logic.
handles stops, trailing stops, partial closes, daily loss limits.
all state mutations are thread-safe (scanner runs in background thread).
only active when ADVISOR_ONLY is False in config.
"""

import time
import json
import logging
import threading
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
import pytz
import config as cfg

log = logging.getLogger("openclaw.positions")

PRIORITY = {"close": 3, "reduce": 2, "tighten": 1}
ET = pytz.timezone("US/Eastern")


@dataclass
class Position:
    ticker: str
    side: str
    entry: float
    stop: float
    target1: float
    target2: float
    atr: float
    size: float = 0.0
    entry_time: float = 0.0
    max_allowed_spread: float = 0.0
    closing: bool = False
    reduced: bool = False
    trail_active: bool = False
    partials_taken: int = 0
    peak_price: float = 0.0
    regime_at_entry: str = "neutral"
    score_at_entry: float = 0.0


class PositionManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.positions = {}
        self.closed_trades = []
        self.daily_pnl = 0.0
        self.daily_pnl_date = ""
        self._load_state()

    def _load_state(self):
        trades_path = Path(cfg.TRADES_LOG_FILE)
        state_path = Path(cfg.STATE_FILE)
        if trades_path.exists():
            try: self.closed_trades = json.loads(trades_path.read_text())
            except Exception: self.closed_trades = []
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text())
                self.daily_pnl = state.get("daily_pnl", 0)
                self.daily_pnl_date = state.get("daily_pnl_date", "")
            except Exception: pass

    def _save_state(self):
        """called inside lock, dont acquire again"""
        try:
            Path(cfg.TRADES_LOG_FILE).write_text(json.dumps(self.closed_trades[-500:], indent=2))
            Path(cfg.STATE_FILE).write_text(json.dumps({
                "daily_pnl": self.daily_pnl,
                "daily_pnl_date": self.daily_pnl_date,
            }))
        except Exception as e:
            log.error(f"state save failed: {e}")

    def _check_new_day(self):
        """reset daily pnl at midnight ET"""
        today = datetime.now(ET).strftime("%Y-%m-%d")
        if self.daily_pnl_date != today:
            self.daily_pnl = 0.0
            self.daily_pnl_date = today
            self._save_state()

    # -- entry --

    def can_open(self, ticker):
        with self._lock:
            if cfg.ADVISOR_ONLY:
                return False, "advisor mode"
            self._check_new_day()
            if ticker in self.positions:
                return False, "already in position"
            if len(self.positions) >= cfg.MAX_POSITIONS:
                return False, f"max {cfg.MAX_POSITIONS} positions"
            max_loss = cfg.ACCOUNT_BALANCE * (cfg.MAX_LOSS_PER_DAY_PCT / 100)
            if self.daily_pnl < -max_loss:
                return False, f"daily loss limit hit (${self.daily_pnl:.2f})"
            return True, "ok"

    def open_position(self, signal):
        with self._lock:
            if cfg.ADVISOR_ONLY:
                return None

            risk_amount = cfg.ACCOUNT_BALANCE * (cfg.RISK_PER_TRADE_PCT / 100)
            risk_per_unit = abs(signal.entry - signal.stop) * cfg.CFD_POINT_VALUE
            if risk_per_unit <= 0:
                return None

            size = risk_amount / risk_per_unit

            # cap at 30% of account as margin
            margin = (size * signal.entry * cfg.CFD_POINT_VALUE) / cfg.LEVERAGE
            if margin > cfg.ACCOUNT_BALANCE * 0.3:
                size = (cfg.ACCOUNT_BALANCE * 0.3 * cfg.LEVERAGE) / (signal.entry * cfg.CFD_POINT_VALUE)

            pos = Position(
                ticker=signal.ticker, side=signal.side,
                entry=signal.entry, stop=signal.stop,
                target1=signal.target1, target2=signal.target2,
                atr=signal.atr, size=round(size, 4),
                entry_time=time.time(),
                max_allowed_spread=signal.atr * cfg.MAX_SPREAD_MULTIPLIER,
                peak_price=signal.entry,
                regime_at_entry=signal.regime,
                score_at_entry=signal.score,
            )
            self.positions[signal.ticker] = pos
            log.info(f"OPENED {pos.side.upper()} {pos.ticker} @ ${pos.entry} | stop ${pos.stop} | size {pos.size}")
            return pos

    # -- monitoring --

    def monitor(self, global_regime, get_quote_fn):
        """run exit logic on all open positions. returns list of action messages."""
        with self._lock:
            if cfg.ADVISOR_ONLY:
                return []
            return self._monitor_inner(global_regime, get_quote_fn)

    def _monitor_inner(self, global_regime, get_quote_fn):
        now = time.time()
        messages = []

        for ticker, pos in list(self.positions.items()):
            try:
                bid, ask = get_quote_fn(ticker)
                if bid <= 0 or ask <= 0:
                    continue
                spread = ask - bid
                # use bid for long exits, ask for short exits (worst price)
                price = bid if pos.side == "long" else ask

                if pos.closing:
                    continue

                # tier 1: hard stop - get out immediately
                if self._stop_hit(price, pos):
                    messages.append(self._close(ticker, "stop_hit", price))
                    continue

                # tier 2: risk management
                actions = []
                if spread > pos.max_allowed_spread:
                    actions.append(("reduce", "spread_expansion"))
                if self._regime_conflict(pos, global_regime):
                    actions.append(("close", "regime_shift"))
                if now - pos.entry_time > cfg.MAX_HOLD_SECONDS:
                    actions.append(("close", "time_exit"))

                if actions:
                    worst = max(actions, key=lambda x: PRIORITY[x[0]])
                    if worst[0] == "close":
                        messages.append(self._close(ticker, worst[1], price))
                        continue
                    elif worst[0] == "reduce" and not pos.reduced:
                        self._reduce(ticker, worst[1], price)
                        pos.reduced = True
                    # reset reduced flag when spread normalizes
                    if spread <= pos.max_allowed_spread * 0.7:
                        pos.reduced = False

                # tier 3: profit taking
                if self._target_hit(price, pos) and pos.partials_taken < cfg.MAX_PARTIALS:
                    self._partial_close(ticker, price)
                    pos.partials_taken += 1
                    if pos.partials_taken == 1:
                        pos.stop = pos.entry  # move to breakeven
                        pos.trail_active = True
                        messages.append(f"🎯 {ticker}: Target 1 hit! Stop moved to breakeven.")
                    elif pos.partials_taken == 2:
                        pos.target1 = pos.target2

                # trailing stop
                if pos.trail_active:
                    trail = pos.atr * cfg.TRAIL_ATR_MULTIPLIER
                    if pos.side == "long":
                        pos.peak_price = max(pos.peak_price, price)
                        pos.stop = max(pos.stop, pos.peak_price - trail)
                    else:
                        pos.peak_price = min(pos.peak_price, price)
                        pos.stop = min(pos.stop, pos.peak_price + trail)

            except Exception as e:
                log.error(f"monitor error {ticker}: {e}")

        return messages

    def _stop_hit(self, price, pos):
        return price <= pos.stop if pos.side == "long" else price >= pos.stop

    def _target_hit(self, price, pos):
        return price >= pos.target1 if pos.side == "long" else price <= pos.target1

    def _regime_conflict(self, pos, regime):
        return (pos.side == "long" and regime == "strong_bear") or \
               (pos.side == "short" and regime == "strong_bull")

    def _pnl(self, pos, exit_price, size):
        diff = (exit_price - pos.entry) if pos.side == "long" else (pos.entry - exit_price)
        return diff * size * cfg.CFD_POINT_VALUE

    def _close(self, ticker, reason, price):
        pos = self.positions[ticker]
        pos.closing = True
        pnl = self._pnl(pos, price, pos.size) * cfg.LEVERAGE
        self.daily_pnl += pnl

        self.closed_trades.append({
            "ticker": pos.ticker, "side": pos.side,
            "entry": pos.entry, "exit": round(price, 2),
            "pnl": round(pnl, 2), "reason": reason,
            "entry_time": pos.entry_time, "exit_time": time.time(),
            "hold_seconds": round(time.time() - pos.entry_time),
            "leverage": cfg.LEVERAGE, "partials": pos.partials_taken,
        })
        self._save_state()
        del self.positions[ticker]

        emoji = "✅" if pnl > 0 else "❌"
        log.info(f"CLOSED {ticker} | {reason} | P&L: ${pnl:+.2f}")
        return f"{emoji} *CLOSED {ticker}*\nReason: {reason}\nP&L: ${pnl:+.2f} ({cfg.LEVERAGE}x)"

    def _partial_close(self, ticker, price):
        pos = self.positions[ticker]
        close_size = pos.size * cfg.PARTIAL_CLOSE_PCT
        pnl = self._pnl(pos, price, close_size) * cfg.LEVERAGE
        pos.size -= close_size
        self.daily_pnl += pnl

    def _reduce(self, ticker, reason, price):
        pos = self.positions[ticker]
        reduce_size = pos.size * 0.3
        pnl = self._pnl(pos, price, reduce_size) * cfg.LEVERAGE
        pos.size -= reduce_size
        self.daily_pnl += pnl

    # -- reports --

    def status_report(self):
        with self._lock:
            if cfg.ADVISOR_ONLY:
                return ("📡 *Advisor mode* — sending trade ideas only, not tracking positions.\n"
                        "Set `ADVISOR_ONLY = False` in config.py to enable sim tracking.")

            if not self.positions:
                return "📭 No open positions."

            self._check_new_day()
            lines = ["📊 *Open Positions:*\n"]
            for ticker, pos in self.positions.items():
                emoji = "🟢" if pos.side == "long" else "🔴"
                mins = int((time.time() - pos.entry_time) / 60)
                trail = "ON" if pos.trail_active else "OFF"
                lines.append(
                    f"{emoji} *{ticker}* — {pos.side.upper()}\n"
                    f"   Entry ${pos.entry} → Stop ${pos.stop}\n"
                    f"   Target: ${pos.target1} | Trail: {trail} | {mins}min | Partials: {pos.partials_taken}"
                )
            lines.append(f"\n💰 *Today's P&L:* ${self.daily_pnl:+.2f}")
            return "\n".join(lines)

    def pnl_report(self, n=15):
        with self._lock:
            if cfg.ADVISOR_ONLY:
                return ("📡 *Advisor mode* — P&L tracking off.\n"
                        "Set `ADVISOR_ONLY = False` in config.py to track simulated trades.")

            if not self.closed_trades:
                return "📭 No trades yet."

            recent = self.closed_trades[-n:]
            total = sum(t["pnl"] for t in recent)
            winners = [t for t in recent if t["pnl"] > 0]
            losers = [t for t in recent if t["pnl"] <= 0]
            wr = len(winners) / len(recent) * 100

            avg_w = sum(t["pnl"] for t in winners) / len(winners) if winners else 0
            avg_l = sum(t["pnl"] for t in losers) / len(losers) if losers else 0
            exp = (wr/100 * avg_w) + ((100-wr)/100 * avg_l)

            lines = [
                f"📈 *Last {len(recent)} Trades ({cfg.LEVERAGE}x):*\n",
                f"Total: ${total:+.2f}",
                f"Win Rate: {wr:.0f}% ({len(winners)}W / {len(losers)}L)",
                f"Avg Win: ${avg_w:+.2f} | Avg Loss: ${avg_l:+.2f}",
                f"Expectancy: ${exp:+.2f}/trade\n",
            ]
            for t in reversed(recent[-10:]):
                emoji = "✅" if t["pnl"] > 0 else "❌"
                hold = t.get("hold_seconds", 0)
                h = f"{hold//60}min" if hold < 3600 else f"{hold//3600}h"
                lines.append(f"{emoji} {t['ticker']} {t['side'].upper()} ${t['pnl']:+.2f} | {h} | {t['reason']}")
            return "\n".join(lines)
