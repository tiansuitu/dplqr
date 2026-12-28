# Read DPLQR training residuals from stdin and return the density at zero.
residuals <- scan("stdin", what = double(), quiet = TRUE)
stopifnot(length(residuals) >= 2L, all(is.finite(residuals)))
opts <- list(x = residuals)
if ("old.coords" %in% names(formals(stats::density.default))) opts$old.coords <- TRUE
dens <- do.call(stats::density, opts)
f0 <- stats::approx(dens$x, dens$y, xout = 0)$y
stopifnot(is.finite(f0), f0 > 0)
cat(sprintf("%.17g\n", f0))
