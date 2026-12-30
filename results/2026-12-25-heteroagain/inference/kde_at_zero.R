values <- scan("stdin", what = double(), quiet = TRUE)
kde <- stats::density(values)
f0 <- stats::approx(kde$x, kde$y, xout = 0, method = "linear")$y
cat(sprintf("%.17g\n", f0))
