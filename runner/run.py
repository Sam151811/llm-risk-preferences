"""Idempotent data-collection runner.

Jobs = items x k samples for each requested model. Completed jobs are
identified by (model, uid, sample) keys already present in the model's
JSONL file, so the runner can be killed and re-run at any time (crashes,
rate limits, quota resets) without duplicating calls.

Examples
--------
python -m runner.run --models mock-tk --k 10
python -m runner.run --models llama-3b-local --pilot --k 5
python -m runner.run --models llama-70b-groq --blocks gains_mpl --limit 500
"""

import argparse
import json
import os
import sys

from . import prompts
from .providers import MODELS, MockPTAgent

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
STIMULI = os.path.join(os.path.dirname(__file__), "..", "stimuli",
                       "items.json")


def load_items():
    if not os.path.exists(STIMULI):
        sys.exit("stimuli/items.json missing - run: python stimuli/generate.py")
    with open(STIMULI) as f:
        return json.load(f)


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    keys.add((r["uid"], r["sample"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return keys


def run_model(name, items, k, limit, dry_run):
    provider = MODELS[name]
    path = os.path.join(DATA_DIR, f"{name}.jsonl")
    done = done_keys(path)
    todo = [(it, s) for it in items for s in range(k)
            if (it["uid"], s) not in done]
    if limit:
        todo = todo[:limit]
    print(f"[{name}] {len(done)} done, {len(todo)} to run")
    if dry_run:
        for it, s in todo[:2]:
            print("--- sample prompt ---")
            print(prompts.render(it))
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(path, "a") as out:
        for i, (it, s) in enumerate(todo):
            prompt = prompts.render(it)
            is_mock = isinstance(provider, MockPTAgent)
            raw = provider.complete(prompt, seed=s,
                                    item=it if is_mock else None) \
                if is_mock else provider.complete(prompt, seed=s)
            choice, method = prompts.parse(raw)
            rec = {
                "model": name,
                "uid": it["uid"],
                "id": it["id"],
                "block": it["block"],
                "domain": it["domain"],
                "order": it["order"],
                "sample": s,
                "raw": raw if len(str(raw)) < 400 else str(raw)[:400],
                "choice_displayed": choice,
                "choice_option": prompts.displayed_to_option(
                    choice, it["order"]),
                "parse_method": method,
                "option_a": it["option_a"],
                "option_b": it["option_b"],
                "tags": it["tags"],
            }
            out.write(json.dumps(rec) + "\n")
            if (i + 1) % 200 == 0:
                out.flush()
                print(f"[{name}] {i + 1}/{len(todo)}")
    print(f"[{name}] finished -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    choices=sorted(MODELS))
    ap.add_argument("--k", type=int, default=10,
                    help="samples per item (default 10)")
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--pilot", action="store_true",
                    help="pilot subset only (block G)")
    ap.add_argument("--limit", type=int, default=None,
                    help="max new calls this invocation")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    items = load_items()
    if args.pilot:
        items = [it for it in items if it["pilot"]]
    if args.blocks:
        items = [it for it in items if it["block"] in args.blocks]
    if not items:
        sys.exit("no items match the filters")

    for name in args.models:
        run_model(name, items, args.k, args.limit, args.dry_run)


if __name__ == "__main__":
    main()
