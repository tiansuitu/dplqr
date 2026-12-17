# Run from the notebook directory. Use the previous library only as a read-only fallback.
local_lib <- file.path("..", "2026-09-04-homoscedastic-simulation", "_r_libs")
if (dir.exists(local_lib)) .libPaths(c(.libPaths(), local_lib))
suppressPackageStartupMessages(library(plaqr))  # attaches quantreg and splines
args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) {
    cat(R.version.string, "plaqr", as.character(packageVersion("plaqr")),
        "quantreg", as.character(packageVersion("quantreg")))
    quit(save = "no")
}

folder <- args[1]
tau <- as.numeric(args[2])
z <- paste0("z", 1:8)
train <- read.csv(file.path(folder, "fit.csv"), header = FALSE,
                  col.names = c("y", "x1", "x2", z, "resid"))
test <- read.csv(file.path(folder, "test.csv"), header = FALSE, col.names = z)

# Evaluate the historical stats::density grid at zero by linear interpolation.
opts <- list(x = train$resid)
if ("old.coords" %in% names(formals(stats::density.default))) opts$old.coords <- TRUE
dens <- do.call(stats::density, opts)
f0 <- approx(dens$x, dens$y, xout = 0)$y
train$resid <- NULL

fit <- plaqr::plaqr(y ~ ., nonlinVars = ~ z1 + z2 + z3 + z4 + z5 + z6 + z7 + z8,
                    data = train, tau = tau)
b <- unname(coef(fit)["x1"])
tab <- summary(fit, alpha = 0.05)$coefficients
if (all(c("lower bd", "upper bd") %in% colnames(tab))) {
    ci <- tab["x1", c("lower bd", "upper bd")]
} else if ("Std. Error" %in% colnames(tab)) {
    ci <- b + c(-1, 1) * qnorm(0.975) * tab["x1", "Std. Error"]
} else {
    stop("Unexpected quantreg summary format")
}

# Keep the fitted intercept and training spline bases. Remove both linear terms.
test$x1 <- test$x2 <- 0
mhat <- as.numeric(predict(fit, newdata = test))
answer <- c(f0, b, ci, mhat)
stopifnot(all(is.finite(answer)), f0 > 0, ci[1] <= ci[2], length(mhat) == nrow(test))
writeLines(sprintf("%.17g", answer), file.path(folder, "result.txt"))
