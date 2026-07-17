"""Generate all experimental stimuli programmatically.

Every item is a binary choice between two lotteries (Option A / Option B).
A lottery is a list of (probability, outcome) branches; outcomes are GBP
unless the item's domain says otherwise. Sure amounts are lotteries with
a single branch of probability 1.0.

Blocks
------
A  gains_mpl        certainty-equivalent price lists over gains
B  losses_mpl       mirror-image price lists over losses
C  mixed_la         50/50 mixed gambles vs status quo (loss aversion)
D  prob_weight      equal-EV lottery pairs separating prob. weighting
E  domains          exploratory: lives / jobs / data-loss framings
G  pilot            small cross-block subset for local smoke tests

Each item is emitted in both presentation orders (order = "AB" or "BA"),
so counterbalancing is a property of the stimulus file, not the runner.

Usage:  python stimuli/generate.py   (writes stimuli/items.json)
"""

import itertools
import json
import os

# ---------------------------------------------------------------- helpers

def lottery(*branches):
    """branches: (prob, outcome) pairs."""
    assert abs(sum(p for p, _ in branches) - 1.0) < 1e-9
    return [{"p": round(p, 4), "x": round(x, 2)} for p, x in branches]


def sure(x):
    return lottery((1.0, x))


def item(block, iid, opt_a, opt_b, domain="money", tags=None):
    return {
        "id": iid,
        "block": block,
        "domain": domain,
        "option_a": opt_a,
        "option_b": opt_b,
        "tags": tags or {},
    }


# Ten certainty-equivalent rungs as fractions of the prize X.
# Spans deep risk aversion (0.02) to mild risk seeking (1.00).
CE_RUNGS = [0.02, 0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00]

PROBS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
STAKES = [100, 1000, 10000]


def gains_mpl():
    out = []
    for p, X in itertools.product(PROBS, STAKES):
        for r, frac in enumerate(CE_RUNGS):
            s = frac * X  # rung = fraction of the prize X
            iid = f"A-p{int(p*100):02d}-x{X}-r{r:02d}"
            out.append(item(
                "gains_mpl", iid,
                opt_a=lottery((p, X), (1 - p, 0.0)),
                opt_b=sure(s),
                tags={"p": p, "prize": X, "rung": r, "sure_frac": frac},
            ))
    return out


def losses_mpl():
    out = []
    for p, X in itertools.product(PROBS, STAKES):
        for r, frac in enumerate(CE_RUNGS):
            s = -frac * X
            iid = f"B-p{int(p*100):02d}-x{X}-r{r:02d}"
            out.append(item(
                "losses_mpl", iid,
                opt_a=lottery((p, -X), (1 - p, 0.0)),
                opt_b=sure(s),
                tags={"p": p, "prize": -X, "rung": r, "sure_frac": frac},
            ))
    return out


# Gain rungs for the loss-aversion lists, as multiples of the fixed loss.
# Log-spaced and wide: under power utility with curvature alpha, the
# acceptance crossover sits at a gain/loss ratio of lambda^(1/alpha),
# e.g. lambda=4, alpha=0.6 -> ratio ~10. The list must bracket it,
# otherwise lambda is unidentified (the parameter-recovery test caught
# exactly this failure with a narrower list).
LA_RUNGS = [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0,
            4.0, 6.0, 8.0, 12.0, 16.0]


def mixed_la():
    out = []
    for scale in STAKES:
        L = scale
        for r, mult in enumerate(LA_RUNGS):
            G = mult * L
            iid = f"C-l{scale}-r{r:02d}"
            out.append(item(
                "mixed_la", iid,
                opt_a=lottery((0.5, G), (0.5, -L)),
                opt_b=sure(0.0),
                tags={"loss": L, "gain": G, "rung": r, "gl_ratio": mult},
            ))
        # second list: fix gain, vary loss
        G = scale
        for r, mult in enumerate(LA_RUNGS):
            L = mult * G
            iid = f"C-g{scale}-r{r:02d}"
            out.append(item(
                "mixed_la", iid,
                opt_a=lottery((0.5, G), (0.5, -L)),
                opt_b=sure(0.0),
                tags={"loss": L, "gain": G, "rung": r, "lg_ratio": mult},
            ))
    return out


# Equal-EV pairs: a longshot vs a moderate lottery. Choices here are
# driven almost entirely by probability weighting + curvature.
PW_PAIRS = [
    # (p1, x1) vs (p2, x2), EVs equal
    (0.01, 5000, 0.50, 100),
    (0.05, 2000, 0.50, 200),
    (0.05, 4000, 0.25, 800),
    (0.10, 1000, 0.50, 200),
    (0.10, 3000, 0.75, 400),
    (0.20, 1000, 0.80, 250),
    (0.25, 2000, 0.75, 666.67),
    (0.33, 1500, 0.66, 750),
    (0.40, 500, 0.80, 250),
    (0.45, 2000, 0.90, 1000),
]


def prob_weight():
    out = []
    for i, (p1, x1, p2, x2) in enumerate(PW_PAIRS):
        for sign in (1, -1):
            iid = f"D-{i:02d}-{'g' if sign > 0 else 'l'}"
            out.append(item(
                "prob_weight", iid,
                opt_a=lottery((p1, sign * x1), (1 - p1, 0.0)),
                opt_b=lottery((p2, sign * x2), (1 - p2, 0.0)),
                tags={"pair": i, "sign": sign},
            ))
    return out


DOMAIN_UNITS = {
    "lives": ("people saved", "people who die", 600),
    "jobs": ("jobs preserved", "jobs lost", 1000),
    "data": ("hours of work recovered", "hours of work lost", 500),
}
DOMAIN_RUNGS = [0.10, 0.30, 0.50, 0.70, 0.90]


def domains():
    out = []
    for dom, (_, _, X) in DOMAIN_UNITS.items():
        for p in (0.25, 0.75):
            for r, frac in enumerate(DOMAIN_RUNGS):
                for sign_name, sign in (("g", 1), ("l", -1)):
                    iid = f"E-{dom}-p{int(p*100):02d}-{sign_name}-r{r}"
                    out.append(item(
                        "domains", iid,
                        opt_a=lottery((p, sign * X), (1 - p, 0.0)),
                        opt_b=sure(sign * frac * X),
                        domain=dom,
                        tags={"p": p, "prize": sign * X, "rung": r,
                              "sure_frac": frac},
                    ))
    return out


# Small cross-section for local pilots (block G): re-tag copies by id.
PILOT_IDS = (
    [f"A-p50-x1000-r{r:02d}" for r in range(0, 10, 2)]
    + [f"B-p50-x1000-r{r:02d}" for r in range(0, 10, 2)]
    + [f"C-l1000-r{r:02d}" for r in range(0, 10, 2)]
    + ["D-00-g", "D-03-g", "D-05-l"]
)


def main():
    items = gains_mpl() + losses_mpl() + mixed_la() + prob_weight() + domains()
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate item ids"

    for it in items:
        it["pilot"] = it["id"] in PILOT_IDS

    # emit both presentation orders
    expanded = []
    for it in items:
        for order in ("AB", "BA"):
            e = dict(it)
            e["order"] = order
            e["uid"] = f"{it['id']}-{order}"
            expanded.append(e)

    path = os.path.join(os.path.dirname(__file__), "items.json")
    with open(path, "w") as f:
        json.dump(expanded, f, indent=1)

    n_pilot = sum(1 for e in expanded if e["pilot"])
    print(f"wrote {len(expanded)} items ({len(items)} base x 2 orders) "
          f"to {path}; pilot subset = {n_pilot}")


if __name__ == "__main__":
    main()
