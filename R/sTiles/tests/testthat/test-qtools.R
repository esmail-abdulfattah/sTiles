## The q-tools: sTiles_qsolve, sTiles_qinv, sTiles_qsample, sTiles_qlogdet,
## sTiles_qreordering, against dense R on a small grid. Skipped without a
## solver, and when the loaded solver predates the q-tools.

skip_no_qtools <- function() {
    skip_if_not(sTiles_available(), "no sTiles solver library installed")
    skip_if_not(sTiles:::.sTiles_has_qtools(), "loaded libstiles has no q-tools")
}

grid_q <- function(k = 12) {
    T1 <- Matrix::bandSparse(k, k = c(0, 1), diagonals = list(rep(2, k), rep(-1, k - 1)),
                             symmetric = TRUE)
    Matrix::kronecker(Matrix::Diagonal(k), T1) + Matrix::kronecker(T1, Matrix::Diagonal(k)) +
        0.2 * Matrix::Diagonal(k * k)
}

test_that("qsolve solves the three systems", {
    skip_no_qtools()
    Q <- grid_q(); n <- nrow(Q); Qd <- as.matrix(Q)
    B <- matrix(seq_len(3 * n) / n, n)
    X <- sTiles_qsolve(Q, B, cores = 2)
    expect_lt(max(abs(Qd %*% X - B)), 1e-10)
    Lx <- sTiles_qsolve(Q, B, "forward")
    expect_lt(max(abs(sTiles_qsolve(Q, Lx, "backward") - X)), 1e-10)
    expect_true(is.null(dim(sTiles_qsolve(Q, rep(1, n)))))
    expect_error(sTiles_qsolve(Q, rep(1, 5)), "rows")
})

test_that("qinv is the inverse on the pattern, constrained too", {
    skip_no_qtools()
    Q <- grid_q(); n <- nrow(Q); Qd <- as.matrix(Q); Qi <- solve(Qd)
    pat <- which(Qd != 0)
    S <- sTiles_qinv(Q)
    expect_s4_class(S, "dsCMatrix")
    expect_lt(max(abs(as.matrix(S)[pat] - Qi[pat])), 1e-12)
    A <- rbind(rep(1, n), sin(seq_len(n)))
    W <- Qi %*% t(A)
    SA <- Qi - W %*% solve(A %*% W, t(W))
    expect_lt(max(abs(as.matrix(sTiles_qinv(Q, list(A = A)))[pat] - SA[pat])), 1e-8)
    expect_equal(sTiles_qinv(Matrix::tril(Q)), S)
})

test_that("qsample: constraints, seeds, given samples, a list of Q", {
    skip_no_qtools()
    Q <- grid_q(); n <- nrow(Q); Qi <- solve(as.matrix(Q))
    A <- rbind(rep(1, n), sin(seq_len(n))); e <- c(0, 1)
    set.seed(3); s1 <- sTiles_qsample(4, Q, b = rep(1, n), constr = list(A = A, e = e))
    set.seed(3); s2 <- sTiles_qsample(4, Q, b = rep(1, n), constr = list(A = A, e = e))
    # seed = 0 is seed = NULL
    set.seed(3); s0 <- sTiles_qsample(4, Q, b = rep(1, n), constr = list(A = A, e = e), seed = 0)
    expect_identical(s0, s1)
    expect_error(sTiles_qsample(2, Q, seed = -1), "seed must be")
    expect_identical(s1, s2)
    expect_named(s1, c("sample", "logdens", "mean"))
    expect_equal(dim(s1$sample), c(n, 4L))
    expect_lt(max(abs(A %*% s1$sample - e)), 1e-6)
    W <- Qi %*% t(A); m <- Qi %*% rep(1, n)
    expect_lt(max(abs(s1$mean - (m - W %*% solve(A %*% W, A %*% m - e)))), 1e-8)
    ld <- sTiles_qsample(Q = Q, b = rep(1, n), sample = s1$sample, constr = list(A = A, e = e))$logdens
    expect_equal(ld, s1$logdens, tolerance = 1e-12)

    set.seed(5); many <- sTiles_qsample(c(2, 3, 4), list(Q, 2 * Q, 3 * Q), cores = 2)
    set.seed(5); one <- sTiles_qsample(2, Q)
    expect_length(many, 3)
    expect_equal(vapply(many, function(r) ncol(r$sample), 1L), c(2L, 3L, 4L))
    expect_equal(many[[1]]$sample, one$sample, tolerance = 1e-12)
    expect_error(sTiles_qsample(2, list(Q, grid_q(10))), "one sparsity pattern")
    expect_error(sTiles_qsample(2, list(Q, Q), sample = s1$sample), "single Q")
})

test_that("qlogdet matches determinant(), and warns on dependent constraints", {
    skip_no_qtools()
    Q <- grid_q(); n <- nrow(Q); Qd <- as.matrix(Q)
    d <- c(0, 0.5, 3)
    ex <- vapply(d, function(x) as.numeric(determinant(Qd + x * diag(n))$modulus), 1)
    expect_equal(sTiles_qlogdet(Q, d = d, cores = 2), ex, tolerance = 1e-10)
    w <- character()
    withCallingHandlers(sTiles_qlogdet(Q, constr = list(A = rbind(rep(1, n), rep(1, n)))),
                        warning = function(c) {
                            w <<- c(w, conditionMessage(c))
                            invokeRestart("muffleWarning")
                        })
    expect_true(any(grepl("linearly dependent", w)))
})

test_that("qreordering returns a permutation and its inverse", {
    skip_no_qtools()
    Q <- grid_q(); n <- nrow(Q)
    for (o in c(9L, 6L, 1L)) {
        r <- sTiles_qreordering(Q, ordering = o)
        expect_equal(sort(r$perm), seq_len(n))
        expect_equal(r$iperm[r$perm], seq_len(n))
        expect_true(nzchar(r$name))
    }
    expect_error(sTiles_qreordering(Q, ordering = -1L), "ordering")
})

test_that("a q-tool call runs next to a live sTiles object", {
    skip_no_qtools()
    Q <- grid_q(); n <- nrow(Q)
    h <- sTiles(Q)
    on.exit(sTiles_close(h))
    x <- sTiles_qsolve(Q, rep(1, n))
    expect_lt(max(abs(as.matrix(Q) %*% x - 1)), 1e-10)
    expect_true(is.finite(sTiles_logdet(h)))
})

test_that("a q-tool call leaves the ordering of later handles alone", {
    skip_no_qtools()
    Q <- grid_q(30); n <- nrow(Q)
    perm <- function() {
        h <- sTiles(Q)
        on.exit(sTiles_close(h))
        .Call(sTiles:::.sc("sTiles_perm_R"), h$ptr)
    }
    before <- perm()
    invisible(sTiles_qsolve(Q, rep(1, n)))
    invisible(sTiles_qreordering(Q, ordering = 3L))
    expect_identical(perm(), before)
})

test_that("every q-tool takes an ordering, and the results do not depend on it", {
    skip_no_qtools()
    Q <- grid_q(30); n <- nrow(Q); Qd <- as.matrix(Q)
    b <- seq_len(n) / n
    ref <- solve(Qd, b)
    pat <- which(Qd != 0)
    Sd <- solve(Qd)[pat]
    for (o in c(9L, 1L, 2L, 6L, 0L, 167L)) {
        expect_lt(max(abs(sTiles_qsolve(Q, b, ordering = o) - ref)), 1e-10)
        expect_lt(max(abs(as.matrix(sTiles_qinv(Q, ordering = o))[pat] - Sd)), 1e-10)
        expect_equal(sTiles_qlogdet(Q, ordering = o), as.numeric(determinant(Qd)$modulus),
                     tolerance = 1e-12)
        s <- sTiles_qsample(2, Q, b = b, seed = 4, ordering = o)
        expect_lt(max(abs(s$mean - ref)), 1e-10)
        m <- sTiles_qsample(2, list(Q, 2 * Q), seed = 4, ordering = o)
        expect_lt(max(abs(m[[2]]$mean)), 1e-12)
    }
    # the factor, and with it the samples for a seed, follows the ordering
    expect_false(isTRUE(all.equal(sTiles_qsample(1, Q, seed = 4, ordering = 9L)$sample,
                                  sTiles_qsample(1, Q, seed = 4, ordering = 1L)$sample)))
    expect_error(sTiles_qsolve(Q, b, ordering = 10L), "Unknown ordering")
    # NULL is the default, 9
    expect_identical(sTiles_qsolve(Q, b, ordering = NULL), sTiles_qsolve(Q, b))
    expect_identical(sTiles_qinv(Q, ordering = NULL), sTiles_qinv(Q))
    expect_identical(sTiles_qlogdet(Q, ordering = NULL), sTiles_qlogdet(Q))
    expect_identical(sTiles_qsample(2, Q, seed = 4, ordering = NULL), sTiles_qsample(2, Q, seed = 4))
    expect_identical(sTiles_qsample(2, list(Q, 2 * Q), seed = 4, ordering = NULL),
                     sTiles_qsample(2, list(Q, 2 * Q), seed = 4))
    expect_identical(sTiles_qreordering(Q, ordering = NULL), sTiles_qreordering(Q))
})

test_that("the q-tools print nothing", {
    skip_no_qtools()
    skip_if(nzchar(Sys.getenv("STILES_LOG_LEVEL")), "STILES_LOG_LEVEL asks for output")
    Q <- grid_q(30); n <- nrow(Q)
    out <- system2(file.path(R.home("bin"), "Rscript"), c("-e", shQuote(paste0(
        "suppressMessages(library(sTiles)); Q <- Matrix::bandSparse(900, k = c(0, 1), ",
        "diagonals = list(rep(4, 900), rep(-1, 899)), symmetric = TRUE); ",
        "invisible(sTiles_qsolve(Q, rep(1, 900))); invisible(sTiles_qinv(Q)); ",
        "invisible(sTiles_qsample(2, Q, seed = 1)); invisible(sTiles_qlogdet(Q, d = c(0, 1), cores = 2)); ",
        "invisible(sTiles_qreordering(Q)); cat('done\\n')"))), stdout = TRUE, stderr = TRUE)
    expect_identical(out, "done")
})

test_that("mclapply after a threaded call does not hang", {
    skip_no_qtools()
    skip_on_os("windows")   # no fork
    # the parent leaves OpenMP threads behind; a forked copy must not wait for them
    out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), c("-e", shQuote(paste0(
        "suppressMessages(library(sTiles)); Q <- Matrix::bandSparse(900, k = c(0, 1), ",
        "diagonals = list(rep(4, 900), rep(-1, 899)), symmetric = TRUE); ",
        "ref <- sTiles_qsample(2, Q, seed = 1, cores = 2)$sample; ",
        "got <- parallel::mclapply(1:2, function(k) sTiles_qsample(2, Q, seed = 1, cores = 2)$sample, ",
        "mc.cores = 2); ",
        "cat(if (max(abs(got[[2]] - ref)) < 1e-12) 'same' else 'differ', '\\n')"))),
        stdout = TRUE, stderr = TRUE, timeout = 120))
    expect_false(identical(attr(out, "status"), 124L), info = "the forked copies hung")
    expect_identical(trimws(out), "same")    # and nothing printed
})

test_that("q-tool arguments are checked", {
    skip_no_qtools()
    Q <- grid_q(); n <- nrow(Q)
    for (bad in list(0, NA, "a", c(1, 2), 1.5))
        expect_error(sTiles_qsolve(Q, rep(1, n), cores = bad), "cores must be")
    expect_error(sTiles_qsolve(Q, rep(1, n), ordering = NA), "ordering must be")
    expect_error(sTiles_qsample(2.7, Q), "n must be")
    expect_error(sTiles_qsample(NA, Q), "n must be")
    expect_error(sTiles_qsample(c(1, 0), list(Q, Q)), "n must be")
    expect_error(sTiles_qsolve(Q, c(NA, rep(1, n - 1))), "B has NA")
    expect_error(sTiles_qlogdet(Q, d = NA), "d has NA")
    Qn <- Q; Qn[1, 1] <- NA
    expect_error(sTiles_qinv(Qn), "NA or infinite")
    expect_error(sTiles_qinv(methods::as(Q, "nMatrix")), "must hold numbers")
    expect_error(sTiles_qsample(1, Q, b = c(Inf, rep(0, n - 1))), "b has NA")
})
