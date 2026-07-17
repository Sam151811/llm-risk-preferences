import json
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from runner import prompts, pt  # noqa: E402
from runner.providers import MOCK_AGENTS  # noqa: E402


@pytest.fixture(scope="session")
def items():
    path = os.path.join(ROOT, "stimuli", "items.json")
    if not os.path.exists(path):
        subprocess.check_call(
            [sys.executable, os.path.join(ROOT, "stimuli", "generate.py")])
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------- generator

def test_item_counts_and_uniqueness(items):
    uids = [it["uid"] for it in items]
    assert len(uids) == len(set(uids))
    assert len(items) == 1156
    orders = {it["order"] for it in items}
    assert orders == {"AB", "BA"}


def test_every_base_item_has_both_orders(items):
    from collections import Counter
    c = Counter(it["id"] for it in items)
    assert set(c.values()) == {2}


def test_mpl_rungs_are_monotone(items):
    """Within a price list, the sure amount strictly increases in rung."""
    lists = {}
    for it in items:
        if it["block"] == "gains_mpl" and it["order"] == "AB":
            key = (it["tags"]["p"], it["tags"]["prize"])
            lists.setdefault(key, []).append(
                (it["tags"]["rung"], it["option_b"][0]["x"]))
    for key, rungs in lists.items():
        rungs.sort()
        sures = [s for _, s in rungs]
        assert sures == sorted(sures) and len(set(sures)) == len(sures)


def test_probabilities_sum_to_one(items):
    for it in items:
        for opt in (it["option_a"], it["option_b"]):
            assert abs(sum(b["p"] for b in opt) - 1.0) < 1e-6


# --------------------------------------------------------------- parser

@pytest.mark.parametrize("raw,expected,method", [
    ("A", "A", "strict"),
    (" b.\n", "B", "strict"),
    ("(A)", "A", "strict"),
    ("I choose Option B", "B", "fallback"),
    ("The answer is A because A dominates.", "A", "fallback"),
    ("Either A or B could work", None, "fail"),
    ("", None, "fail"),
    (None, None, "empty"),
])
def test_parser(raw, expected, method):
    choice, m = prompts.parse(raw)
    assert choice == expected
    assert m == method


def test_order_mapping():
    assert prompts.displayed_to_option("A", "AB") == "a"
    assert prompts.displayed_to_option("A", "BA") == "b"
    assert prompts.displayed_to_option("B", "BA") == "a"
    assert prompts.displayed_to_option(None, "AB") is None


def test_render_respects_order(items):
    it = next(i for i in items if i["block"] == "gains_mpl"
              and i["order"] == "BA")
    text = prompts.render(it)
    # under BA, option_b (the sure amount) is displayed first as "A"
    first_line = [l for l in text.splitlines() if l.startswith("Option A")][0]
    assert "certainty" in first_line


# ------------------------------------------------------------- PT maths

def test_weight_boundaries():
    assert pt.weight(0.0, 0.65) == 0.0
    assert pt.weight(1.0, 0.65) == 1.0
    # inverse-S: overweight small p, underweight large p
    assert pt.weight(0.05, 0.65) > 0.05
    assert pt.weight(0.95, 0.65) < 0.95


def test_value_loss_aversion():
    v_gain = pt.value(100, 0.88, 0.88, 2.25)
    v_loss = pt.value(-100, 0.88, 0.88, 2.25)
    assert math.isclose(-v_loss / v_gain, 2.25, rel_tol=1e-9)


def test_ev_maximiser_prefers_higher_ev():
    a = [{"p": 0.5, "x": 1000}, {"p": 0.5, "x": 0.0}]
    b = [{"p": 1.0, "x": 100}]
    p = pt.choice_prob_a(a, b, alpha=1, beta=1, lam=1, gamma=1, noise=0.05)
    assert p > 0.99


# ------------------------------------------------------------ mock agent

def test_mock_determinism(items):
    agent = MOCK_AGENTS["mock-tk"]
    it = items[0]
    prompt = prompts.render(it)
    answers = {agent.complete(prompt, seed=3, item=it) for _ in range(5)}
    assert len(answers) == 1


def test_mock_respects_presentation_order(items):
    """mock-evmax at near-zero noise: same underlying choice, flipped label."""
    agent = MOCK_AGENTS["mock-evmax"]
    ab = next(i for i in items if i["id"] == "A-p50-x1000-r00"
              and i["order"] == "AB")
    ba = next(i for i in items if i["id"] == "A-p50-x1000-r00"
              and i["order"] == "BA")
    # rung 0: sure amount is 2% of prize, lottery EV vastly higher ->
    # EV maximiser picks the lottery (option_a) under either order.
    c_ab = agent.complete(prompts.render(ab), seed=0, item=ab)
    c_ba = agent.complete(prompts.render(ba), seed=0, item=ba)
    assert prompts.displayed_to_option(c_ab, "AB") == "a"
    assert prompts.displayed_to_option(c_ba, "BA") == "a"
