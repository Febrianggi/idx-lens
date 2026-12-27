import json
import random

import pytest
from conftest import ROOT, load_module
from test_model_evaluation import walk, weekdays


@pytest.fixture
def signals(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "ml"))
    return load_module("idx_test_signals", "ml/signals.py", monkeypatch)


def path(returns, start=1000.0):
    bars = [("", start, 0)]
    for value in returns:
        bars.append(("", bars[-1][1] * (1 + value), 0))
    return [(day, price, 0) for day, (_, price, _) in zip(weekdays(len(bars)), bars)]


def index_returns(bars):
    return {b[0]: b[1] / a[1] - 1 for a, b in zip(bars, bars[1:])}


def test_a_move_splits_into_a_market_part_and_an_own_part(signals):
    rng = random.Random(1)
    market = [rng.gauss(0, 0.01) for _ in range(300)]
    stock = [2 * m for m in market]
    stock[-1] += 0.05
    row = signals.split_moves(path(stock), index_returns(path(market)))[-1]
    assert row["beta"] == pytest.approx(2)
    assert row["own"] == pytest.approx(0.05)
    assert row["market"] + row["own"] == pytest.approx(row["total"])


def test_nothing_before_a_date_changes_when_the_future_changes(signals):
    bars, market = walk(1, 500), index_returns(walk(3, 500))
    shocked = bars[:400] + [(day, price * 3, volume) for day, price, volume in bars[400:]]
    cut = bars[399][0]

    def past(source):
        points = signals.monitor(signals.split_moves(source, market))
        states = signals.trend(source, {p["date"] for p in points if p["alarm"]})
        return [p for p in points if p["date"] <= cut], {d: s for d, s in states.items() if d <= cut}

    assert past(shocked) == past(bars)


def test_a_shock_raises_an_alarm_and_asks_to_wait(signals):
    rng = random.Random(4)
    market = [rng.gauss(0, 0.01) for _ in range(400)]
    stock = [m + rng.gauss(0, 0.01) for m in market]
    stock[-1] = market[-1] - 0.12
    report = signals.build({"AAAA.JK": path(stock)}, path(market))
    only = report["stocks"][0]
    assert only["monitor"][-1]["alarm"] and only["monitor"][-1]["z"] < 0
    assert only["signal"] == {"action": "wait", "wait": "unusual_move"}


def test_the_trend_rule_buys_a_rise_sells_a_fall_and_holds_still_on_alarms(signals):
    bars = path([0.002] * 250 + [-0.01] * 100)
    states = signals.trend(bars, set())
    assert states[bars[150][0]] is None
    assert states[bars[250][0]] == 1 and states[bars[-1][0]] == 0
    turn = next(day for day, *_ in bars[251:] if states[day] == 0)
    assert signals.trend(bars, {turn})[turn] == 1


def test_ranges_hold_about_as_often_as_promised_on_random_prices(signals):
    price_ranges, check = signals.ranges({f"A{i}": walk(i, 900) for i in range(4)})
    assert check["held"][0] == pytest.approx(0.80, abs=0.05)
    assert check["held"][1] == pytest.approx(0.95, abs=0.03)
    (low80, high80), (low95, high95) = price_ranges["A1"]
    assert low95 < low80 < walk(1, 900)[-1][1] < high80 < high95


def test_the_track_record_trades_one_session_later_and_pays_costs(signals):
    bars = path([0.001] * 600)
    states = {"A": signals.trend(bars, set())}
    record = signals.track_record({"A": bars}, states)
    assert record["trades"] == 1
    assert record["rule"] == record["hold"]
    assert record["rule"]["yearlyReturn"] < 1.001 ** 245 - 1
    late = {"A": {day: int(i >= 400) if i >= 199 else None for i, (day, *_) in enumerate(bars)}}
    jump = path([0.0] * 400 + [0.5] + [0.0] * 199)  # the session right after the signal cannot be earned
    assert signals.track_record({"A": jump}, late)["rule"]["yearlyReturn"] < 0


def test_missing_index_and_old_bars_are_reported_not_guessed(signals):
    history = {"AAAA.JK": walk(1, 400), "BBBB.JK": walk(2, 400)[:-3], "CCCC.JK": walk(5, 100)}
    report = signals.build(history, [])
    first, second = report["stocks"]
    assert first["move"]["own"] is None and first["monitor"] == []
    assert first["signal"]["action"] in {"buy", "sell"}
    assert second["signal"] == {"action": "wait", "wait": "old_bar"}
    json.dumps(report, allow_nan=False)
    assert report["trackRecord"] is None  # under a year of rule history
    with pytest.raises(signals.EvaluationError, match="history-from"):
        signals.build({"CCCC.JK": walk(5, 100)}, [])


def test_public_file_leaves_out_buy_and_sell_unless_asked(signals):
    report = signals.build({"AAAA.JK": walk(1, 400)}, walk(3, 400))
    public = signals.without_actions(report)
    assert public["stocks"][0]["signal"] is None and "action" not in json.dumps(public)
    assert public["stocks"][0]["trend"] == report["stocks"][0]["trend"]
    assert report["stocks"][0]["signal"]["action"] in {"buy", "sell", "wait"}
