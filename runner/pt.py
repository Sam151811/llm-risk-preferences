"""Prospect theory machinery (Tversky & Kahneman 1992 functional forms).

Used by (a) the synthetic mock agent that powers the parameter-recovery
test and (b) unit tests. The R estimation code implements the same
equations independently — that independence is the point of the
recovery test.
"""

import math

# T&K 1992 median human estimates — the benchmark subject.
TK92 = {"alpha": 0.88, "beta": 0.88, "lam": 2.25, "gamma": 0.65}


def value(x, alpha, beta, lam):
    """PT value function: power utility with loss aversion, v(0)=0."""
    if x > 0:
        return x ** alpha
    if x < 0:
        return -lam * ((-x) ** beta)
    return 0.0


def weight(p, gamma):
    """T&K 1992 inverse-S probability weighting; w(0)=0, w(1)=1."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    num = p ** gamma
    den = (p ** gamma + (1.0 - p) ** gamma) ** (1.0 / gamma)
    return num / den


def pt_value(branches, alpha, beta, lam, gamma):
    """Value of a lottery given as [{"p": p, "x": x}, ...].

    Separable form: V = sum_i w(p_i) v(x_i), with the zero outcome
    dropped (v(0)=0). Adequate for the two-branch lotteries used here;
    noted as a simplification of full rank-dependent PT in design.md.
    """
    return sum(
        weight(b["p"], gamma) * value(b["x"], alpha, beta, lam)
        for b in branches
        if b["x"] != 0.0
    )


def choice_prob_a(opt_a, opt_b, alpha, beta, lam, gamma, noise):
    """Logit choice probability of option A under contextual scaling.

    The value difference is normalised by the largest absolute PT value
    among the outcomes on offer, so the effective noise level is
    comparable across the 100 / 1,000 / 10,000 stake scales
    (in the spirit of Wilcox's contextual utility).
    """
    va = pt_value(opt_a, alpha, beta, lam, gamma)
    vb = pt_value(opt_b, alpha, beta, lam, gamma)
    scale = max(
        (abs(value(b["x"], alpha, beta, lam))
         for b in opt_a + opt_b if b["x"] != 0.0),
        default=1.0,
    )
    scale = max(scale, 1e-9)
    z = (va - vb) / (noise * scale)
    # clamp for numerical safety
    z = max(min(z, 60.0), -60.0)
    return 1.0 / (1.0 + math.exp(-z))
