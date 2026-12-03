# EVBLM

**Empirical Variational Bayes Factorization for Longitudinal Matrix Data**

`EVBLM` is an R package for estimating low-rank structure and imputing missing values in high-dimensional longitudinal data. The model uses a common set of variable loadings and subject-specific factor scores that are correlated over time. This allows information to be shared across variables, subjects, and timepoints, including when an entire visit is missing for a subject.

The method accommodates aligned or irregular measurement times. Prior and noise parameters are estimated from the data, and the number of factors can be selected automatically using a greedy algorithm followed by joint backfitting. The package provides an efficient C++ implementation of the method described in the manuscript by Jiakun Li and Eric F. Lock.

## Installation

Install the package from GitHub:

```r
install.packages("remotes")
remotes::install_github("andyljk/EVBLM")
```

Installation requires a C++17 compiler. On Windows, use Rtools matching your R version; on macOS, install the Xcode Command Line Tools. The R dependencies `Rcpp` and `RcppArmadillo` are installed as needed.

## Usage

### Aligned timepoints

For measurements taken at the same times across subjects, `X` is an array with dimensions **variables × subjects × timepoints**, and `D` is the corresponding vector of measurement times.

The following example generates data with two underlying factors and temporally correlated scores, then estimates the signal without specifying the rank.

```r
library(EVBLM)

set.seed(714)
p <- 40
n <- 30
D <- c(0, 1, 2, 4, 6)
rank <- 2

# Generate loadings and subject scores with RBF covariance over time.
U <- matrix(rnorm(p * rank), nrow = p)
K <- exp(-outer(D, D, "-")^2 / (2 * 2^2))
V <- array(0, dim = c(n, rank, length(D)))
for (r in seq_len(rank)) {
  V[, r, ] <- matrix(rnorm(n * length(D)), nrow = n) %*% chol(K)
}

S <- array(0, dim = c(p, n, length(D)))
for (t in seq_along(D)) {
  S[, , t] <- tcrossprod(U, V[, , t])
}
X <- S + array(rnorm(length(S), sd = 0.5), dim = dim(S))

# Select the number of factors and refine them jointly.
fit <- evblm(X, D, fn = "RBF", method = "greedy+backfit")
fit$n_factors

# Relative squared error for the estimated signal.
sum((fit$S - S)^2) / sum(S^2)
```

`fit$S` contains the estimated low-rank signal in the same shape as `X`. The relative squared error compares this estimate with the known simulated signal; it cannot be calculated for real data without a reference signal.

### Missing data imputation

Mark missing entries as `NA` and use `evblm_impute()`. Both individual missing entries and entire missing subject visits can be accommodated.

```r
# Randomly mask 20% of the entries in the simulated data.
X_miss <- X
missing_index <- sample.int(length(X), size = floor(0.20 * length(X)))
X_miss[missing_index] <- NA

fit_miss <- evblm_impute(X_miss, D, fn = "RBF")

# Fill only the missing entries, retaining the observed values.
X_completed <- X_miss
X_completed[missing_index] <- fit_miss$S[missing_index]

# Relative squared error at the masked entries.
sum((fit_miss$S[missing_index] - S[missing_index])^2) /
  sum(S[missing_index]^2)
```

The returned `S` is a fitted signal at all entries, rather than a completed dataset that preserves observed values. The assignment above creates that completed dataset. Imputations are point estimates.

### Irregular timepoints

When subjects have different measurement schedules, supply `X` as a list of **variables × timepoints** matrices, one per subject, and `D` as a matching list of time vectors. The number and timing of visits may differ across subjects.

```r
# Give each subject a subset of the visits from the preceding example.
visits <- lapply(seq_len(n), function(i) {
  sort(sample.int(length(D), size = sample(3:5, 1)))
})
X_list <- lapply(seq_len(n), function(i) {
  matrix(X[, i, visits[[i]], drop = FALSE], nrow = p)
})
D_list <- lapply(visits, function(j) D[j])

fit_irregular <- evblm(X_list, D_list, fn = "RBF")
fit_irregular$n_factors
fit_irregular$S[[1]]  # Estimated signal for the first subject.
```

Use `evblm_impute(X_list, D_list, fn = "RBF")` if the subject matrices contain `NA` entries. To impute a wholly missing visit, include its time in `D_list` and a corresponding column of `NA` values in `X_list`.

## Model options

### Temporal covariance

The `fn` argument specifies the covariance structure of each factor's scores over time. Its parameters are estimated separately for each factor.

| `fn` | Covariance structure | Supported data |
| --- | --- | --- |
| `"EC"` | Exchangeable correlation between distinct timepoints | Aligned and irregular |
| `"RBF"` | Radial basis function kernel, with correlation decreasing with time separation | Aligned and irregular |
| `"Free"` | Unrestricted covariance across timepoints | Aligned only |

The default is `"EC"`. The covariance family is chosen by the user; its parameters are estimated from the data.

### Number of factors

With `R` omitted, the default `method = "greedy+backfit"` adds factors sequentially and then updates them jointly. Alternatively, supply an initial number of factors for backfitting:

```r
fit_backfit <- evblm(X, D, R = 3, fn = "RBF", method = "backfit")
fit_backfit$n_factors
```

Redundant factors can be removed during fitting, so the returned number may be smaller than the supplied `R`. See `?evblm` for convergence settings and the single-factor and greedy-only options.

### Loading priors

The default `loading_prior = "normal"` uses the Gaussian loading prior described in the manuscript. Additional shrinkage priors are available through the `ebnm` package:

```r
install.packages("ebnm")
fit_sparse <- evblm(X, D, fn = "RBF", loading_prior = "point_normal")
```

The other choices are `"point_laplace"` and `"normal_scale_mixture"`. Each factor has a separately estimated prior. Spike-and-slab priors do not generally yield exact zeros in the posterior mean loadings.

## Returned values

The main components returned by `evblm()` and `evblm_impute()` are:

| Component | Description |
| --- | --- |
| `S` | Estimated signal, with the same array or list structure as `X` |
| `n_factors` | Number of retained factors for multi-factor fits |
| `u`, `v` | Loading and score posterior moments and estimated prior parameters |
| `elbo` | Evidence lower bound values recorded during fitting |
| `noise` | Estimated noise precision (inverse variance), per visit for aligned data and shared for irregular data |

The moment entries in `u$pos` and `v$pos` are posterior means and second moments, not variances. See `?evblm` and `?evblm_impute` for their dimensions and further options. The underlying empirical Bayes normal means routines are documented in `?mvEBNM` and `?irrEBNM`.

## Reference and accompanying code

Li, J. and Lock, E. F. *Empirical Variational Bayes Factorization for Longitudinal Matrix Data*. [arXiv:2611.25065](https://arxiv.org/abs/2611.25065).

The [`paper/`](paper) folder contains the original R implementation, example code, and the IFNβ gene time-course dataset used in the manuscript. It is not part of the installed package; see [`paper/README.md`](paper/README.md) for how to run the scripts.

For questions or bug reports, please [open an issue](https://github.com/andyljk/EVBLM/issues).
