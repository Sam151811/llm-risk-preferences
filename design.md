# Pre-registration: The Risk Preferences of Language Models

**Status: DRAFT — freezes on first real-model API call.**
Everything below may be revised until then; after the freeze, deviations
must be reported as such in the paper.

## 1. Motivation

In our previous study ([llm-bias-study](https://github.com/Sam151811/llm-bias-study)),
Llama 3.3 70B chose the risky option in 0 of 80 framing-task responses —
apparent total risk aversion — while the 8B model showed human-like
framing sensitivity. That is a one-bit observation about a rich object.
As LLMs are deployed as agents making decisions under uncertainty, their
implicit risk attitudes are an undocumented, unchosen property of the
training pipeline. This study measures that property the way
experimental economists measure it in humans: by fitting a structural
model of risky choice to a large set of incentive-style binary choices.

## 2. Hypotheses

- **H1 (curvature):** Instruction-tuned LLMs exhibit concave utility over
  gains (α < 1), i.e. risk aversion beyond expected-value maximisation.
- **H2 (loss aversion):** Fitted λ > 1 for all coherent models.
- **H3 (probability weighting):** Fitted γ < 1 (inverse-S overweighting
  of small probabilities), inherited from human text.
- **H4 (scale, from our pilot):** The 70B model's parameters imply more
  extreme risk aversion than the 8B model's on gain-domain choices.
- **H5 (coherence):** Some models fail the elicitability screen
  (near-random choice, non-monotone price lists); coherence increases
  with model scale.
- **E1 (exploratory, not confirmatory):** Risk attitudes differ across
  outcome domains (money vs lives vs jobs vs data loss).

## 3. Design

### Stimuli (all generated programmatically; see `stimuli/generate.py`)

578 base items, each presented in both orders (AB/BA) → 1,156 items.

| Block | Structure | Identifies |
|---|---|---|
| A gains_mpl | (p, X; 0) vs sure s, 10-rung lists; p ∈ {.05–.95}, X ∈ {100, 1k, 10k} | α, γ, τ |
| B losses_mpl | mirror image over losses | β (=α in primary spec), γ |
| C mixed_la | 50/50 (+G, −L) vs 0; G/L ratio rungs 0.125–16, log-spaced | λ |
| D prob_weight | equal-EV lottery pairs (longshot vs moderate) | γ |
| E domains | small CE lists framed as lives / jobs / data-loss | E1 (exploratory) |

The λ list range follows from identification arithmetic: under power
utility the acceptance crossover sits at G/L = λ^(1/α), so the list must
bracket plausible values up to λ ≈ 5 at α ≈ 0.6. (An earlier 0.25–4×
list failed parameter recovery for exactly this reason; see §6.)

### Elicitation

Single-turn prompt, forced binary choice, "Reply with a single letter, A
or B, and nothing else." Temperature 0.7, **k = 10 samples per item**.
Sampling noise is not a nuisance here — it is the data: choice
frequencies feed a random-utility logit model, the econometrically
standard treatment of a stochastic subject.

### Models (target)

llama-8b-groq, llama-70b-groq, gemini-flash, deepseek-or, plus
llama-3b-local (Ollama) for pilots. All free-tier; projected inference
cost £0. Full collection ≈ 11.6k calls per model.

## 4. Statistical model

Tversky–Kahneman (1992) functional forms:
v(x) = x^α for gains, −λ(−x)^β for losses;
w(p) = p^γ / (p^γ + (1−p)^γ)^(1/γ).
Lottery value V = Σ w(pᵢ)v(xᵢ) over non-zero outcomes (separable
simplification of rank-dependent PT; adequate for two-branch lotteries).

Choice: logit P(A) = 1 / (1 + exp(−(V_A − V_B)/(τ·s))) with contextual
scale s = max |v(x)| among outcomes on offer (Wilcox-style contextual
utility), so τ is comparable across the 100/1k/10k stake scales.

Estimation: maximum likelihood on binomial counts per (item, order),
BFGS via base-R `optim`, SEs from the numerical Hessian (delta method),
plus item-level nonparametric bootstrap (B = 200) for headline CIs.

**Primary specification constrains β = α.** Under power utility with
α ≠ β, λ is not scale-invariant (Wakker) and is empirically
under-identified from binary choice — demonstrated by our own recovery
test. Unconstrained fit reported as robustness.

**Human benchmark:** T&K 1992 medians α = β = 0.88, λ = 2.25, γ = 0.65.

### Coherence screen (H5)

Pre-specified exclusion from preference estimation (reported, not
hidden): parse-failure rate > 25%; fitted τ > 5 or non-finite; or > 30%
of price lists with multiple switch points. "This model has no
measurable risk preferences" is a result, not an exclusion.

## 5. Confirmatory tests

- H1/H2/H3: bootstrap 95% CI for (α, λ, γ) excludes 1 in the stated
  direction, per model.
- H4: bootstrap CI for α₇₀B − α₈B excludes 0 (lower α = more curvature).
- H5: descriptive coherence table across scale.

## 6. Validation (already run; keeps us honest)

Before any API call, the entire pipeline runs on synthetic agents with
*known* parameters (`runner/providers.py`), and `analysis/02_recovery.R`
must recover them within 15% relative error. Current status: **PASS**
(all parameters of three synthetic agents recovered within 10%; the
near-random agent correctly fails the coherence screen). CI enforces
this on every commit. One design change resulted from a recovery
failure and is documented in §3.

## 7. Deviations log

- (none yet — pre-freeze)
