"""Describe the latest session of each stock: ranges, unusual moves, and a trend rule.

Works on stored daily bars from the private local API. Nothing here predicts
direction. The buy/sell state is a fixed trend rule, reported together with its
own track record against buying and holding.

Writes web/data/signals.local.json for the local dashboard (ignored by Git) and
web/data/signals.json, without buy/sell, for the public one. See docs/signals.md
before publishing buy/sell states with --publish-actions.

Run: python ml/signals.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import random
from statistics import fmean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from evaluate import INDEX, EvaluationError, load

HORIZON = 5              # sessions covered by the price range
BETA_WINDOW, BETA_MIN = 250, 60
DECAY = 0.94             # daily decay of the variance used to judge a move
ALARM_LEVEL = 0.99       # share of a stock's own past sessions that counts as usual
FAST, SLOW = 50, 200     # trend rule: fast average above slow average means buy
CALIBRATION = 60         # finished dates used to size the ranges
LEVELS = (0.80, 0.95)
BUY_COST, SELL_COST = 0.0015, 0.0025  # assumed share of the trade value
SESSIONS_PER_YEAR = 245
MONITOR_POINTS = 60


def quantile(ordered, level):
    """Conformal quantile of sorted scores: the smallest score that covers `level`."""
    return ordered[min(len(ordered), math.ceil(level * (len(ordered) + 1))) - 1]


def split_moves(bars, index_returns):
    """Per session: total return, market part (beta x IHSG) and the stock's own part.

    Beta uses the sessions before the one being split, never the session itself.
    """
    pairs, rows = [], []
    for before, now in zip(bars, bars[1:]):
        total, market = now[1] / before[1] - 1, index_returns.get(now[0])
        beta = None
        if len(pairs) >= BETA_MIN:
            window = pairs[-BETA_WINDOW:]
            mx, my = fmean(p[0] for p in window), fmean(p[1] for p in window)
            spread = sum((x - mx) ** 2 for x, _ in window)
            beta = sum((x - mx) * (y - my) for x, y in window) / spread if spread else None
        known = beta is not None and market is not None
        rows.append({"date": now[0], "total": total, "beta": beta if known else None,
                     "market": beta * market if known else None,
                     "own": total - beta * market if known else None})
        if market is not None:
            pairs.append((market, total))
    return rows


def monitor(moves):
    """Control chart of each own move, scaled by the volatility known the day before.

    The limit is the stock's own past 99% quantile. Three sigma would be crossed
    several times too often, because daily returns have fat tails.
    """
    variance, start, past, points = None, [], [], []
    for row in moves:
        if row["own"] is None:
            continue
        if variance is None:
            start.append(row["own"] ** 2)
            if len(start) == 20:
                variance = fmean(start) or None
                start = []
            continue
        z = row["own"] / math.sqrt(variance)
        limit = quantile(sorted(past), ALARM_LEVEL) if len(past) >= 100 else None
        points.append({"date": row["date"], "z": z, "limit": limit, "alarm": limit is not None and abs(z) > limit})
        past.append(abs(z))
        variance = DECAY * variance + (1 - DECAY) * row["own"] ** 2
    return points


def trend(bars, alarms):
    """Rule state after each close: 1 buy, 0 sell, None while history is too short.

    On an alarm day the previous state is kept, so no trade follows a single
    unusual session.
    """
    prices, states, state = [bar[1] for bar in bars], {}, None
    for i, bar in enumerate(bars):
        if i + 1 >= SLOW:
            up = fmean(prices[i - FAST + 1:i + 1]) > fmean(prices[i - SLOW + 1:i + 1])
            if state is None or bar[0] not in alarms:
                state = int(up)
        states[bar[0]] = state
    return states


def ranges(history):
    """Price ranges for the next HORIZON sessions, and how often past ones held.

    Each move is divided by the stock's own past volatility. The width comes from
    the last CALIBRATION dates whose outcome was already known at that moment.
    """
    scores, latest = {}, {}
    for ticker, bars in history.items():
        logs = [math.log(b[1] / a[1]) for a, b in zip(bars, bars[1:])]
        for i in range(SLOW, len(bars)):
            # ponytail: rescans all history per date; fine for 50 stocks, use running sums beyond that.
            sigma = pstdev(logs[:i]) * math.sqrt(HORIZON)
            latest[ticker] = (bars[i][1], sigma)
            if sigma > 0 and i + HORIZON < len(bars):
                move = abs(math.log(bars[i + HORIZON][1] / bars[i][1]))
                scores.setdefault(bars[i][0], []).append(move / sigma)
    dates = sorted(scores)
    if len(dates) < CALIBRATION + HORIZON:
        return {}, None

    def widths(finished):
        pool = sorted(s for day in finished[-CALIBRATION:] for s in scores[day])
        return [quantile(pool, level) for level in LEVELS]

    hits, tested = [0] * len(LEVELS), 0
    for j in range(CALIBRATION + HORIZON, len(dates)):
        width = widths(dates[:j - HORIZON + 1])
        tested += len(scores[dates[j]])
        for k, w in enumerate(width):
            hits[k] += sum(s <= w for s in scores[dates[j]])
    now = widths(dates)
    result = {ticker: [[price * math.exp(-w * sigma), price * math.exp(w * sigma)] for w in now]
              for ticker, (price, sigma) in latest.items()}
    check = {"from": dates[CALIBRATION + HORIZON], "to": dates[-1], "forecasts": tested,
             "held": [h / tested for h in hits]} if tested else None
    return result, check


def summary(returns):
    value, peak, fall = 1.0, 1.0, 0.0
    for r in returns:
        value *= 1 + r
        peak = max(peak, value)
        fall = min(fall, value / peak - 1)
    return {"yearlyReturn": value ** (SESSIONS_PER_YEAR / len(returns)) - 1, "worstFall": fall}


def track_record(history, states):
    """The rule against holding the same stocks, equal weights, from the same first day.

    A state known at one close is traded at the next close, with costs.
    """
    rule, hold, trades = {}, {}, 0
    for ticker, bars in history.items():
        days, held = [bar[0] for bar in bars], 0
        first = next((i for i, day in enumerate(days) if states[ticker][day] is not None), len(days))
        for i in range(first + 2, len(bars)):
            wanted, move = states[ticker][days[i - 2]], bars[i][1] / bars[i - 1][1] - 1
            cost = BUY_COST if wanted > held else SELL_COST if wanted < held else 0
            trades += wanted != held
            rule.setdefault(days[i], []).append(wanted * move - cost)
            hold.setdefault(days[i], []).append(move - (BUY_COST if i == first + 2 else 0))
            held = wanted
    days = sorted(rule)
    if len(days) < SESSIONS_PER_YEAR:
        return None
    a, b = [fmean(rule[day]) for day in days], [fmean(hold[day]) for day in days]
    gaps, rng, block, draws = [x - y for x, y in zip(a, b)], random.Random(7), 20, []
    for _ in range(1000):
        sample = []
        while len(sample) < len(gaps):
            start = rng.randrange(len(gaps) - block + 1)
            sample += gaps[start:start + block]
        draws.append(fmean(sample[:len(gaps)]) * SESSIONS_PER_YEAR)
    draws.sort()
    return {"from": days[0], "to": days[-1], "trades": trades, "stocks": len(history),
            "buyCost": BUY_COST, "sellCost": SELL_COST, "rule": summary(a), "hold": summary(b),
            "yearlyGap95": [draws[25], draws[974]]}


def build(history, index_bars, now=None):
    history = {ticker: bars for ticker, bars in history.items() if len(bars) > SLOW}
    if not history:
        raise EvaluationError(f"Each stock needs more than {SLOW} daily bars. "
                              "Import history first: collector/sync_yahoo.py --history-from")
    index_returns = {b[0]: b[1] / a[1] - 1 for a, b in zip(index_bars, index_bars[1:])}
    as_of = max(bars[-1][0] for bars in history.values())
    price_ranges, coverage = ranges(history)
    states, stocks = {}, []
    for ticker, bars in sorted(history.items()):
        moves = split_moves(bars, index_returns)
        points = monitor(moves)
        states[ticker] = trend(bars, {p["date"] for p in points if p["alarm"]})
        last, prices = moves[-1], [bar[1] for bar in bars]
        state, since = states[ticker][bars[-1][0]], bars[-1][0]
        for day, *_ in reversed(bars):
            if states[ticker][day] != state:
                break
            since = day
        unusual = bool(points) and points[-1]["date"] == bars[-1][0] and points[-1]["alarm"]
        wait = "old_bar" if bars[-1][0] != as_of else "unusual_move" if unusual else None
        stocks.append({
            "ticker": ticker, "date": bars[-1][0], "close": prices[-1],
            "move": {key: last[key] for key in ("total", "beta", "market", "own")},
            "ranges": price_ranges.get(ticker), "monitor": points[-MONITOR_POINTS:],
            "trend": {"up": bool(state), "since": since, "fast": fmean(prices[-FAST:]), "slow": fmean(prices[-SLOW:])},
            "signal": {"action": "wait" if wait else "buy" if state else "sell", "wait": wait},
        })
    return {"schemaVersion": 1, "createdAt": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
            "asOf": as_of, "horizon": HORIZON, "levels": list(LEVELS), "fast": FAST, "slow": SLOW,
            "coverage": coverage, "trackRecord": track_record(history, states), "stocks": stocks}


def without_actions(report):
    return {**report, "stocks": [{**stock, "signal": None} for stock in report["stocks"]]}


def describe(report):
    lines = [f"Session {report['asOf']}"]
    for s in report["stocks"]:
        own = "n/a" if s["move"]["own"] is None else f"{s['move']['own']:+.2%}"
        lines.append(f"{s['ticker']:<9}{s['close']:>10,.0f}  move {s['move']['total']:+.2%}  own {own:>7}  "
                     f"{s['signal']['action']}" + (f" ({s['signal']['wait']})" if s["signal"]["wait"] else ""))
    if report["coverage"]:
        lines.append("Past ranges held: " + ", ".join(
            f"{held:.1%} for the {level:.0%} range" for level, held in zip(LEVELS, report["coverage"]["held"])))
    record = report["trackRecord"]
    if record:
        lo, hi = record["yearlyGap95"]
        for name in ("rule", "hold"):
            lines.append(f"{name:<5}{record[name]['yearlyReturn']:>8.1%} a year, worst fall {record[name]['worstFall']:.1%}")
        lines.append(f"Rule minus hold, 95% interval: {lo:+.1%} to {hi:+.1%} a year. " +
                     ("The rule earned more." if lo > 0 else "The rule earned less." if hi < 0 else "No clear difference."))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--publish-actions", action="store_true",
                        help="Also put buy/sell states in the public file; read docs/signals.md first")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "scripts"))
    from dotenv import dotenv_values
    from export_dashboard import ExportError, request_json, write_snapshot
    token = dotenv_values(ROOT / "api" / ".env", encoding="utf-8-sig").get("API_BEARER_TOKEN")
    if not token or token.startswith("replace_"):
        print("FAIL: configure the bearer token privately in api/.env.")
        return 1
    try:
        history, index_bars = load(token, request_json)
        if not index_bars:
            print("Note: IHSG has no stored daily bars, so moves cannot be split into market and own parts.")
        report = build(history, index_bars)
        write_snapshot(ROOT / "web" / "data" / "signals.local.json", report)
        write_snapshot(ROOT / "web" / "data" / "signals.json", report if args.publish_actions else without_actions(report))
    except (EvaluationError, ExportError, OSError) as exc:
        print("FAIL:", exc)
        return 1
    print(describe(report))
    print("Saved: web/data/signals.local.json (local only) and web/data/signals.json (public, "
          + ("with" if args.publish_actions else "without") + " buy/sell)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
