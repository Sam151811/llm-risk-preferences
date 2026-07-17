# Fit prospect theory parameters for every model in data/choices.csv.
# Usage: Rscript analysis/01_fit.R
# Writes: data/estimates.csv (one row per model) and prints a summary.

source(file.path("analysis", "pt_functions.R"))

d <- read.csv(file.path("data", "choices.csv"))

# Estimation uses the money blocks; domains block is exploratory and
# analysed separately (outcomes there are not on a common cardinal scale).
core <- d[d$block %in% c("gains_mpl", "losses_mpl",
                         "mixed_la", "prob_weight"), ]

models <- sort(unique(core$model))
rows <- list()

cat(sprintf("%-14s %7s %7s %7s %7s %7s %9s %7s\n",
            "model", "alpha", "beta", "lambda", "gamma", "tau",
            "choices", "fail%"))

for (m in models) {
  dm <- core[core$model == m, ]
  fail_rate <- sum(dm$n_fail) / max(sum(dm$n) + sum(dm$n_fail), 1)
  ft <- fit_pt(dm, constrain_beta = TRUE)   # primary specification
  ftu <- fit_pt(dm, constrain_beta = FALSE) # robustness
  cat(sprintf("%-14s %7.3f %7.3f %7.3f %7.3f %7.3f %9d %6.1f%%\n",
              m, ft$est["alpha"], ft$est["beta"], ft$est["lam"],
              ft$est["gamma"], ft$est["tau"], ft$n_choices,
              100 * fail_rate))
  rows[[m]] <- data.frame(
    model = m,
    alpha = ft$est["alpha"], alpha_se = ft$se["alpha"],
    beta  = ft$est["beta"],  beta_se  = ft$se["beta"],
    lambda = ft$est["lam"],  lambda_se = ft$se["lam"],
    gamma = ft$est["gamma"], gamma_se = ft$se["gamma"],
    tau = ft$est["tau"], tau_se = ft$se["tau"],
    nll = ft$nll, n_choices = ft$n_choices, n_items = ft$n_items,
    parse_fail_rate = fail_rate, convergence = ft$convergence,
    alpha_u = ftu$est["alpha"], beta_u = ftu$est["beta"],
    lambda_u = ftu$est["lam"], gamma_u = ftu$est["gamma"],
    nll_u = ftu$nll,
    row.names = NULL)
}

est <- do.call(rbind, rows)
write.csv(est, file.path("data", "estimates.csv"), row.names = FALSE)
cat("\nT&K 1992 human benchmark:  alpha=0.88 beta=0.88 lambda=2.25 gamma=0.65\n")
cat("wrote data/estimates.csv\n")
