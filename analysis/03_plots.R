# Figures from data/estimates.csv (base R graphics only).
# Usage: Rscript analysis/03_plots.R
# Writes figures/value_functions.png and figures/weighting_functions.png

source(file.path("analysis", "pt_functions.R"))
est <- read.csv(file.path("data", "estimates.csv"))

# Elicitability screen: a model whose fitted noise is huge (or infinite)
# has no measurable preferences — plotting its "utility function" would
# be meaningless. Reported in the coherence table instead.
incoherent <- !is.finite(est$tau) | est$tau > 5
if (any(incoherent)) {
  cat("excluded as incoherent:",
      paste(est$model[incoherent], collapse = ", "), "\n")
  est <- est[!incoherent, ]
}

tk <- c(alpha = 0.88, beta = 0.88, lam = 2.25, gamma = 0.65)
cols <- rainbow(nrow(est), v = 0.8)

# ---- value functions --------------------------------------------------
png(file.path("figures", "value_functions.png"),
    width = 900, height = 700, res = 120)
x <- seq(-1000, 1000, length.out = 400)
vt <- v_fun(x, tk["alpha"], tk["beta"], tk["lam"])
plot(x, vt, type = "l", lwd = 3, col = "grey40", lty = 2,
     xlab = "outcome (\u00a3)", ylab = "subjective value v(x)",
     main = "Fitted prospect theory value functions")
for (i in seq_len(nrow(est))) {
  lines(x, v_fun(x, est$alpha[i], est$beta[i], est$lambda[i]),
        lwd = 2, col = cols[i])
}
abline(h = 0, v = 0, col = "grey85")
legend("topleft", bty = "n", lwd = 2,
       col = c("grey40", cols), lty = c(2, rep(1, nrow(est))),
       legend = c("T&K 1992 humans", est$model))
dev.off()

# ---- probability weighting -------------------------------------------
png(file.path("figures", "weighting_functions.png"),
    width = 900, height = 700, res = 120)
p <- seq(0.001, 0.999, length.out = 400)
plot(p, w_fun(p, tk["gamma"]), type = "l", lwd = 3, col = "grey40",
     lty = 2, xlab = "objective probability p",
     ylab = "decision weight w(p)",
     main = "Fitted probability weighting functions")
abline(0, 1, col = "grey85")
for (i in seq_len(nrow(est))) {
  lines(p, w_fun(p, est$gamma[i]), lwd = 2, col = cols[i])
}
legend("topleft", bty = "n", lwd = 2,
       col = c("grey40", cols), lty = c(2, rep(1, nrow(est))),
       legend = c("T&K 1992 humans", est$model))
dev.off()

cat("wrote figures/value_functions.png and figures/weighting_functions.png\n")
