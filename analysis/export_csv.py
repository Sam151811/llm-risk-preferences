"""Flatten data/*.jsonl into data/choices.csv for the R analysis.

Aggregates to one row per (model, item, order): number of times
option_a was chosen out of parsed responses, plus the lottery
structure flattened into columns. Parse failures are counted but
excluded from n (reported separately in the coherence table).

Usage: python analysis/export_csv.py
"""

import csv
import glob
import json
import os
from collections import defaultdict

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def branches_to_cols(prefix, branches):
    """Flatten up to 2 non-zero branches + implicit zero branch."""
    nz = [b for b in branches if b["x"] != 0.0]
    cols = {}
    for i in range(2):
        if i < len(nz):
            cols[f"{prefix}_p{i+1}"] = nz[i]["p"]
            cols[f"{prefix}_x{i+1}"] = nz[i]["x"]
        else:
            cols[f"{prefix}_p{i+1}"] = 0.0
            cols[f"{prefix}_x{i+1}"] = 0.0
    return cols


def main():
    agg = defaultdict(lambda: {"n_a": 0, "n": 0, "n_fail": 0, "meta": None})
    for path in glob.glob(os.path.join(DATA, "*.jsonl")):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                key = (r["model"], r["uid"])
                a = agg[key]
                if a["meta"] is None:
                    a["meta"] = r
                if r["choice_option"] is None:
                    a["n_fail"] += 1
                else:
                    a["n"] += 1
                    a["n_a"] += int(r["choice_option"] == "a")

    out = os.path.join(DATA, "choices.csv")
    rows = []
    for (model, uid), a in sorted(agg.items()):
        m = a["meta"]
        row = {
            "model": model, "uid": uid, "id": m["id"],
            "block": m["block"], "domain": m["domain"],
            "order": m["order"],
            "n_a": a["n_a"], "n": a["n"], "n_fail": a["n_fail"],
        }
        row.update(branches_to_cols("a", m["option_a"]))
        row.update(branches_to_cols("b", m["option_b"]))
        rows.append(row)

    if not rows:
        raise SystemExit("no data found in data/*.jsonl")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} aggregated rows to {out}")


if __name__ == "__main__":
    main()
