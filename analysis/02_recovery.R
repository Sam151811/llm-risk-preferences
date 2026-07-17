# Parameter recovery: fit the mock agents and compare against the true
# parameters they were simulated with. This validates the estimation
# code before any real API budget is spent.
#
# Usage: Rscript analysis/02_recovery.R
# Exits non-zero if recovery fails tolerance, so CI can gate on it.

source(file.path("analysis", "pt_functions.R"))

TRUTH <- list(
  "mock-tk"     = c(alpha = 0.88, lam = 2.25, gamma = 0.65, tau = 0.25),
  "mock-evmax"  = c(alpha = 1.00, lam = 1.00, gamma = 1.00, tau = 0.05),
  "mock-averse" = c(alpha = 0.60, lam = 4.00, gamma = 0.80, tau = 0.50)
)
# note: mock-random is excluded — near-random choice contains no
# information about preferences; it is the coherence floor, not a
# recovery target.

TOL_REL <- 0.15  # 15% relative error allowed on each parameter

d <- read.csv(file.path("data", "choices.csv"))
core <- d[d$block %in% c("gains_mpl", "losses_mpl",
                         "mixed_la", "prob_weight"), ]

ok_all <- TRUE
cat(sprintf("%-12s %-7s %8s %8s %8s %6s\n",
            "model", "param", "true", "fitted", "rel.err", "ok"))

for (m in names(TRUTH)) {
  dm <- core[core$model == m, ]
  if (nrow(dm) == 0) {
    cat(sprintf("%-12s  NO DATA (run the mock collection first)\n", m))
    ok_all <- FALSE
    next
  }
  ft <- fit_pt(dm)
  for (p in names(TRUTH[[m]])) {
    tr <- TRUTH[[m]][[p]]
    es <- ft$est[[p]]
    rel <- abs(es - tr) / tr
    ok <- rel <= TOL_REL
    ok_all <- ok_all && ok
    cat(sprintf("%-12s %-7s %8.3f %8.3f %7.1f%% %6s\n",
                m, p, tr, es, 100 * rel, ifelse(ok, "PASS", "FAIL")))
  }
}

if (!ok_all) {
  cat("\nRECOVERY FAILED - do not trust estimates from real models.\n")
  quit(status = 1)
}
cat("\nRECOVERY PASSED - estimation code verified against ground truth.\n")
