# Prospect theory estimation in base R (no packages required).
#
# Deliberately an *independent* implementation of the same equations as
# runner/pt.py: the parameter-recovery test only means something if the
# simulator and the estimator do not share code.
#
# Model: Tversky & Kahneman (1992) functional forms
#   v(x) = x^alpha             for x >= 0
#        = -lambda * (-x)^beta for x < 0
#   w(p) = p^gamma / (p^gamma + (1-p)^gamma)^(1/gamma)
#   V(L) = sum_i w(p_i) v(x_i)   over non-zero outcomes
#
# Choice: random-utility logit with contextual scaling
#   P(A) = 1 / (1 + exp(-(V_A - V_B) / (tau * s)))
# where s = max |v(x)| over the outcomes on offer in that choice.
#
# Likelihood: binomial over aggregated counts n_a of N per item.
# Parameters are estimated on transformed (log) scales so optim works
# unconstrained; SEs come from the numerical Hessian by the delta method.

v_fun <- function(x, alpha, beta, lam) {
  ifelse(x >= 0, x^alpha, -lam * (-x)^beta)
}

w_fun <- function(p, gamma) {
  out <- p^gamma / ((p^gamma + (1 - p)^gamma)^(1 / gamma))
  out[p <= 0] <- 0
  out[p >= 1] <- 1
  out
}

# Lottery value for the flattened 2-branch representation in choices.csv
lot_value <- function(p1, x1, p2, x2, alpha, beta, lam, gamma) {
  v1 <- ifelse(x1 == 0, 0, w_fun(p1, gamma) * v_fun(x1, alpha, beta, lam))
  v2 <- ifelse(x2 == 0, 0, w_fun(p2, gamma) * v_fun(x2, alpha, beta, lam))
  v1 + v2
}

context_scale <- function(d, alpha, beta, lam) {
  vv <- cbind(
    ifelse(d$a_x1 == 0, 0, abs(v_fun(d$a_x1, alpha, beta, lam))),
    ifelse(d$a_x2 == 0, 0, abs(v_fun(d$a_x2, alpha, beta, lam))),
    ifelse(d$b_x1 == 0, 0, abs(v_fun(d$b_x1, alpha, beta, lam))),
    ifelse(d$b_x2 == 0, 0, abs(v_fun(d$b_x2, alpha, beta, lam)))
  )
  pmax(apply(vv, 1, max), 1e-9)
}

p_choose_a <- function(d, alpha, beta, lam, gamma, tau) {
  va <- lot_value(d$a_p1, d$a_x1, d$a_p2, d$a_x2, alpha, beta, lam, gamma)
  vb <- lot_value(d$b_p1, d$b_x1, d$b_p2, d$b_x2, alpha, beta, lam, gamma)
  s  <- context_scale(d, alpha, beta, lam)
  z  <- pmin(pmax((va - vb) / (tau * s), -60), 60)
  1 / (1 + exp(-z))
}

# Parameters are estimated on log scales so optim runs unconstrained.
#
# Primary specification imposes beta = alpha (as in T&K's own estimates).
# Rationale: under power utility with alpha != beta, lambda is not
# scale-invariant (Wakker's critique) and is only weakly identified from
# binary choices — our parameter-recovery test demonstrated this
# empirically before the constraint was adopted. The unconstrained fit
# is retained as a robustness check.

unpack <- function(theta, constrain_beta) {
  if (constrain_beta) {
    list(alpha = exp(theta[1]), beta = exp(theta[1]), lam = exp(theta[2]),
         gamma = exp(theta[3]), tau = exp(theta[4]))
  } else {
    list(alpha = exp(theta[1]), beta = exp(theta[2]), lam = exp(theta[3]),
         gamma = exp(theta[4]), tau = exp(theta[5]))
  }
}

nll <- function(theta, d, constrain_beta) {
  p <- unpack(theta, constrain_beta)
  pa <- p_choose_a(d, p$alpha, p$beta, p$lam, p$gamma, p$tau)
  pa <- pmin(pmax(pa, 1e-10), 1 - 1e-10)
  -sum(d$n_a * log(pa) + (d$n - d$n_a) * log(1 - pa))
}

fit_pt <- function(d, constrain_beta = TRUE, start = NULL) {
  d <- d[d$n > 0, ]
  if (is.null(start)) {
    start <- if (constrain_beta) log(c(0.9, 2, 0.7, 0.3))
             else log(c(0.9, 0.9, 2, 0.7, 0.3))
  }
  fit <- optim(start, nll, d = d, constrain_beta = constrain_beta,
               method = "BFGS", hessian = TRUE,
               control = list(maxit = 2000))
  est <- unlist(unpack(fit$par, constrain_beta))
  # Delta method: SE on natural scale = exp(theta) * SE(theta)
  se_theta <- tryCatch({
    vc <- solve(fit$hessian)
    sqrt(pmax(diag(vc), 0))
  }, error = function(e) rep(NA_real_, length(fit$par)))
  se <- if (constrain_beta) {
    c(se_theta[1], se_theta[1], se_theta[2], se_theta[3], se_theta[4])
  } else se_theta
  se <- se * est
  names(se) <- names(est)
  list(est = est, se = se, nll = fit$value,
       n_choices = sum(d$n), n_items = nrow(d),
       convergence = fit$convergence, constrained = constrain_beta)
}

# Item-level nonparametric bootstrap (resample base items, keep both orders)
boot_pt <- function(d, B = 200, seed = 1) {
  set.seed(seed)
  ids <- unique(d$id)
  out <- matrix(NA_real_, B, 5,
                dimnames = list(NULL,
                  c("alpha", "beta", "lam", "gamma", "tau")))
  for (b in seq_len(B)) {
    samp <- sample(ids, length(ids), replace = TRUE)
    db <- do.call(rbind, lapply(samp, function(i) d[d$id == i, ]))
    ft <- tryCatch(fit_pt(db), error = function(e) NULL)
    if (!is.null(ft) && ft$convergence == 0) out[b, ] <- ft$est
  }
  out
}
