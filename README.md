# The Risk Preferences of Language Models

Fitting prospect theory to LLMs by maximum likelihood — treating
language models as subjects in an experimental economics lab, and
reporting their utility curvature (α), loss aversion (λ), and
probability weighting (γ) next to the classic human estimates
(Tversky & Kahneman 1992: α ≈ 0.88, λ ≈ 2.25, γ ≈ 0.65).

Sequel to [llm-bias-study](https://github.com/Sam151811/llm-bias-study),
whose pilot found a 70B model refusing the risky option in 0 of 80
framing choices. That is a one-bit observation; this study measures the
whole preference structure it hints at.

## Why it matters

As LLMs become agents that decide under uncertainty — trading, triage,
operations — their implicit risk attitudes are an undocumented,
unchosen property of the training pipeline. Nobody selects "λ = 4" for
a deployed agent; it just ships. This study characterises that property
with the standard toolkit of structural econometrics.

## The method in one paragraph

~1,150 programmatically generated binary choices (certainty-equivalent
price lists over gains and losses, mixed gambles for loss aversion,
equal-EV pairs for probability weighting), each sampled k = 10 times at
temperature 0.7 in both presentation orders. Sampling noise is the
data, not a nuisance: choice frequencies feed a random-utility logit
model with contextual scaling, estimated by maximum likelihood in ~150
lines of dependency-free base R (`optim`, numerical Hessian, item-level
bootstrap). Full design and hypotheses: [design.md](design.md).

## Parameter recovery: verified before spending

The mock provider is not a stub — it simulates synthetic agents with
*known* prospect-theory parameters through the exact production
pipeline (same prompts, same parser, same aggregation). The estimation
code must recover those parameters before any real API call:

```
model        param       true   fitted  rel.err     ok
mock-tk      alpha      0.880    0.910     3.4%   PASS
mock-tk      lam        2.250    2.465     9.5%   PASS
mock-tk      gamma      0.650    0.645     0.7%   PASS
mock-averse  lam        4.000    4.335     8.4%   PASS
...
RECOVERY PASSED - estimation code verified against ground truth.
```

This test caught a real design flaw: with the original narrow
gain/loss ratio lists, λ was unidentified for strongly risk-averse
agents (fitted 8.5 vs true 4.0) because the acceptance crossover
λ^(1/α) fell outside the lists. The stimuli and the estimation
specification were fixed *because the recovery test failed* — which is
exactly what it is for. Details in design.md §3 and §6.

A fourth synthetic agent (`mock-random`) responds near-randomly and
correctly fails the pre-specified coherence screen: "this subject has
no measurable risk preferences" is a finding the pipeline can return.

## Quickstart

```bash
pip install -r requirements.txt          # pytest only; runner is stdlib
python stimuli/generate.py               # emit all 1,156 items

# Verify everything offline — no keys, no cost:
python -m pytest tests/
python -m runner.run --models mock-tk mock-evmax mock-averse --k 10
python analysis/export_csv.py
Rscript analysis/01_fit.R                # fit PT parameters
Rscript analysis/02_recovery.R           # must print RECOVERY PASSED
Rscript analysis/03_plots.R

# Pilot on a local model (zero quota):
ollama pull llama3.2:3b
python -m runner.run --models llama-3b-local --pilot --k 5

# Full collection (idempotent — rerun after crashes or rate limits):
cp .env.example .env                     # add free API keys
python -m runner.run --models llama-70b-groq --limit 1000
```

## Repository map

| Path | Contents |
|---|---|
| `design.md` | Pre-registration (hypotheses, design, analysis plan) |
| `stimuli/generate.py` | Programmatic stimulus generator |
| `runner/` | Providers (incl. synthetic PT agents), prompts, parser, idempotent CLI |
| `analysis/pt_functions.R` | Independent base-R implementation of PT + MLE |
| `analysis/01_fit.R` | Parameter estimates per model |
| `analysis/02_recovery.R` | Ground-truth recovery gate (CI-enforced) |
| `analysis/03_plots.R` | Value & weighting function figures |
| `tests/` | Unit tests (generator, parser, PT maths, mock determinism) |
| `data/` | Raw JSONL + aggregated CSV (gitignored) |

The simulator (Python) and estimator (R) implement the PT equations
independently — sharing code between them would make the recovery test
circular.

## Status

- [x] Stimulus generator (578 base items × 2 orders)
- [x] Runner: mock + Groq/OpenRouter/Google/Ollama providers, idempotent
- [x] Estimation code (constrained + unconstrained MLE, bootstrap)
- [x] Parameter recovery verified end-to-end (CI gate)
- [ ] Local pilot (llama3.2:3b via Ollama)
- [ ] Pre-registration freeze
- [ ] Full collection (4 models × ~11.6k calls, £0 budget)
- [ ] Analysis, figures, writeup

## License

MIT.

## Author

Samrath Arora Majoka — BSc Accounting & Finance, University of Warwick.
