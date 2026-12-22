## sTiles -- R interface to the sTiles sparse Cholesky / selected-inverse
## framework.  See ?sTiles for the entry point.

#' @name sTiles-package
#' @title Tile-Based Sparse Cholesky Factorization and Selected Inverse
#' @description
#' An interface to the sTiles framework: sparse Cholesky factorization,
#' log-determinants, selected inverse (marginal variances) and triangular
#' solves, organised so that the symbolic work is paid once per sparsity
#' pattern and reused across every set of values sharing it.
#'
#' Start at [sTiles()] for a one-shot factorization, or at [sTiles_analyze()]
#' plus [sTiles_factorize()] when many matrices share one pattern.
#'
#' @section The solver library:
#' The numerical work happens in libstiles, a separate component under its own
#' license terms that this package loads at run time (see the NOTICE file).
#' [sTiles_available()] reports whether a copy is present,
#' [sTiles_install_library()] fetches one, and `STILES_LIB` points the package
#' at a copy you already have.
#'
#' @keywords internal
NULL

# Package-private state: the located libstiles path, the glue DLLInfo, the
# pool of loaded library copies, and a cache of resolved native symbols.
.sTiles <- new.env(parent = emptyenv())

# Tile factorization regimes (mirror stiles.h tile_type_mode values).
.sTiles_modes <- c(dense = 0L, semisparse = 1L, semi = 1L,
                   sparse = 2L, auto = 3L)

# ---------------------------------------------------------------------------
# Library resolution -- mirrors the Python binding's search order.
# ---------------------------------------------------------------------------
.sTiles_lib_filename <- function() {
    switch(Sys.info()[["sysname"]],
           Darwin  = "libstiles.dylib",
           Windows = "libstiles.dll",
           "libstiles.so")
}

.sTiles_qtools_filename <- function() {
    switch(Sys.info()[["sysname"]],
           Darwin  = "libqtools.dylib",
           Windows = "libqtools.dll",
           "libqtools.so")
}

.sTiles_platform_tag <- function() {
    sysname <- Sys.info()[["sysname"]]
    machine <- Sys.info()[["machine"]]
    arch <- switch(machine,
                   "x86_64" = "x86_64", "amd64" = "x86_64", "x86-64" = "x86_64",
                   "arm64" = "arm64", "aarch64" = "arm64", machine)
    os <- switch(sysname, Darwin = "macos", Windows = "windows", "linux")
    paste0(os, "-", arch)
}

# CPU feature list from the kernel, empty when it cannot be read.
.sTiles_arm_cpu_flags <- function() {
    if (Sys.info()[["sysname"]] != "Linux" || !file.exists("/proc/cpuinfo")) return(character(0))
    ln <- tryCatch(readLines("/proc/cpuinfo", warn = FALSE), error = function(e) character(0))
    f  <- grep("^Features", ln, value = TRUE)
    if (!length(f)) return(character(0))
    strsplit(trimws(sub("^Features\\s*:", "", f[1])), "\\s+")[[1]]
}

# Best-fitting build variant for this CPU, or "" for the portable default.
# Only Linux arm64 is auto-selected, and only where the gain is a real ISA
# difference the default build cannot use:
#   sve2                -> armv9-sve2-armpl  (Grace, Graviton4, N2, Cortex-X925)
#   LSE atomics + RDMA  -> armv82-armpl      (Graviton2+, Ampere Altra)
#   otherwise           -> the baseline armv8 asset
# NOT auto-selected: x86_64 (the v3 asset is -march=x86-64-v3, no faster than
# the default haswell build, and it raises the glibc floor to 2.38) and macOS
# (the default arm64 build is already -mcpu=apple-m1; the -gcc-armpl mirrors
# exist for linking into GCC programs, not for speed).
# The selected variants embed ARM Performance Libraries: ~45 MB against ~5 MB
# for the baseline. Set STILES_VARIANT=none to decline it.
.sTiles_auto_variant <- function() {
    if (Sys.info()[["sysname"]] != "Linux") return("")
    machine <- Sys.info()[["machine"]]
    if (!machine %in% c("aarch64", "arm64")) return("")
    flags <- .sTiles_arm_cpu_flags()
    if ("sve2" %in% flags) return("armv9-sve2-armpl")
    ## -march=armv8.2-a lets the compiler emit LSE atomics (v8.1) and SQRDMLAH
    ## (RDMA, v8.1). Require both rather than trusting a marketing name: a core
    ## without them SIGILLs on the first tiled update.
    if (all(c("atomics", "asimdrdm") %in% flags)) return("armv82-armpl")
    ""
}

# Name of the CI build-artifact directory for this platform, e.g.
# "libstiles-linux-x86_64" or "libstiles-macos-apple-arm64".
.sTiles_ci_folder <- function() {
    sysname <- Sys.info()[["sysname"]]
    machine <- Sys.info()[["machine"]]
    arch <- switch(machine,
                   "x86_64" = "x86_64", "amd64" = "x86_64", "x86-64" = "x86_64",
                   "arm64" = "arm64", "aarch64" = "arm64", machine)
    base <- if (sysname == "Darwin") {
        if (arch == "arm64") "libstiles-macos-apple-arm64"
        else "libstiles-macos-intel-x86_64"
    } else if (sysname == "Windows") {
        paste0("libstiles-windows-", arch)
    } else {
        paste0("libstiles-linux-", arch)
    }
    ## Build variant. An explicit STILES_VARIANT always wins, so any published
    ## asset can be pinned (v3-mkl, armv82-armpl, armv9-sve2-armpl, ...);
    ## STILES_VARIANT=none forces the portable default. With nothing set the
    ## CPU picks (.sTiles_auto_variant), and .sTiles_ci_candidates falls back
    ## to the default asset when the chosen one is not in the release.
    variant <- trimws(Sys.getenv("STILES_VARIANT", ""))
    if (tolower(variant) %in% c("none", "default", "base")) return(base)
    if (!nzchar(variant)) variant <- .sTiles_auto_variant()
    if (nzchar(variant)) paste0(base, "-", variant) else base
}

# Asset names to try, best first, always ending at the portable default.
.sTiles_ci_candidates <- function() {
    sel <- .sTiles_ci_folder()
    old <- Sys.getenv("STILES_VARIANT", NA_character_)
    Sys.setenv(STILES_VARIANT = "none")
    on.exit(if (is.na(old)) Sys.unsetenv("STILES_VARIANT") else Sys.setenv(STILES_VARIANT = old))
    unique(c(sel, .sTiles_ci_folder()))
}

# Walk up from `start`, collecting CI-artifact candidates
#   <ancestor>/binaries/<ci>/lib/<fname>  and  <ancestor>/bindings/binaries/...
.sTiles_binaries_candidates <- function(start, ci, fname) {
    out <- character(0)
    here <- start
    for (i in seq_len(12)) {
        out <- c(out,
                 file.path(here, "binaries", ci, "lib", fname),
                 file.path(here, "bindings", "binaries", ci, "lib", fname))
        parent <- dirname(here)
        if (parent == here) break
        here <- parent
    }
    out
}

## The prebuilt x86_64 libraries are compiled for AVX2 (Intel Haswell
## 2013+ / AMD Excavator+). Refuse loading with a clear message instead of
## letting an old CPU die on "illegal instruction" mid-factorization.
.sTiles_check_cpu <- function() {
    machine <- tolower(Sys.info()[["machine"]])
    if (!machine %in% c("x86_64", "amd64", "x86-64")) return(invisible(TRUE))
    ok <- TRUE
    if (Sys.info()[["sysname"]] == "Linux" && file.exists("/proc/cpuinfo")) {
        ok <- tryCatch(
            any(grepl("\\bavx2\\b", readLines("/proc/cpuinfo", warn = FALSE))),
            error = function(e) TRUE)   # never block on a failed detection
    }
    if (!ok)
        stop("the prebuilt sTiles library requires a CPU with AVX2 ",
             "(Intel Haswell 2013+ or AMD Excavator+); this machine does not ",
             "report it. Build sTiles from source for this CPU instead.",
             call. = FALSE)
    invisible(TRUE)
}

# ---------------------------------------------------------------------------
# The solver library is a separate component and is never fetched behind the
# user's back: sTiles_install_library() puts a copy in the cache below, and
# that call is the only path in this package that reaches the network. The
# Linux/macOS builds are self-contained (BLAS embedded).
# Overrides: STILES_NO_DOWNLOAD, STILES_RELEASE_REPO, STILES_RELEASE_BASE_URL,
# STILES_CACHE_DIR, STILES_RELEASE_TAG, STILES_VARIANT.
# ---------------------------------------------------------------------------
.sTiles_cache_dir <- function() {
    env <- Sys.getenv("STILES_CACHE_DIR", "")
    if (nzchar(env)) return(env)
    tools::R_user_dir("sTiles", which = "cache")
}

# Which release is current? One request to the releases API, so the cache can
# be keyed by TAG. Returns NA offline, and every caller must cope with that.
.sTiles_latest_tag <- function(repo) {
    tryCatch({
        js <- paste(readLines(sprintf("https://api.github.com/repos/%s/releases/latest", repo),
                              warn = FALSE), collapse = "")
        m <- regmatches(js, regexpr('"tag_name"[^"]*"[^"]+"', js))
        if (length(m) == 1L) sub('.*"tag_name"[^"]*"([^"]+)".*', "\\1", m) else NA_character_
    }, error = function(e) NA_character_, warning = function(w) NA_character_)
}

# Release date of a cached solver as yyyymmdd, read from its tag directory, 0
# when the path carries no tag. Tags have been spelled v2026.8.25 and
# Version_2026.10.19, so comparing them as strings depends on the collation.
.sTiles_release_date <- function(paths) {
    m <- regmatches(basename(dirname(dirname(paths))),
                    regexec("^(v|Version_)([0-9]{4})\\.([0-9]{1,2})\\.([0-9]{1,2})$",
                            basename(dirname(dirname(paths)))))
    vapply(m, function(x) if (length(x) == 5L)
        sum(as.numeric(x[3:5]) * c(10000, 100, 1)) else 0, numeric(1))
}

.sTiles_newest_first <- function(paths) paths[order(-.sTiles_release_date(paths))]

# Any solver already cached, newest release first. The offline fallback, and
# what makes a failed API call harmless rather than fatal.
.sTiles_cached_libs <- function(ci, fname) {
    root <- .sTiles_cache_dir()
    hits <- Sys.glob(file.path(root, "*", ci, fname))
    hits <- c(hits, file.path(root, ci, fname))   # pre-versioning layout
    .sTiles_newest_first(hits[file.exists(hits)])
}

# Fetch the best asset for this CPU, falling back to the portable default.
# .sTiles_ci_candidates() is best-first and always ends at the default build,
# so a release that does not carry the CPU-specific asset (an older tag, or a
# lane that failed to publish) still installs instead of erroring.
#
# fallback = TRUE settles for an already cached solver when the download
# fails; sTiles_install_library() passes FALSE, so asking for a release never
# reports success while still on an older one.
.sTiles_download_from_release <- function(force = FALSE, fallback = TRUE) {
    if (nzchar(Sys.getenv("STILES_NO_DOWNLOAD", ""))) return(NA_character_)
    for (cand in .sTiles_ci_candidates()) {
        got <- .sTiles_download_one(cand, force, fallback)
        if (!is.na(got)) return(got)
    }
    NA_character_
}

.sTiles_download_one <- function(ci, force = FALSE, fallback = TRUE) {
    fname <- .sTiles_lib_filename()
    repo  <- Sys.getenv("STILES_RELEASE_REPO", "esmail-abdulfattah/sTiles")
    tag   <- Sys.getenv("STILES_RELEASE_TAG", "")
    if (!nzchar(tag)) tag <- .sTiles_latest_tag(repo)

    # The cache is keyed by RELEASE, not just platform. Keyed by platform
    # alone (the original layout), the first download became permanent: every
    # later release was ignored, reinstalling the package changed nothing, and
    # users silently kept a solver months old -- including one that predated a
    # fix for the bug they were hitting.
    if (!is.na(tag)) {
        dest <- file.path(.sTiles_cache_dir(), tag, ci)
        lib  <- file.path(dest, fname)
        if (file.exists(lib) && !force) return(lib)
    } else {
        # Offline: use whatever is already cached rather than failing.
        if (!fallback) return(NA_character_)
        have <- .sTiles_cached_libs(ci, fname)
        if (length(have)) return(have[1])
        return(NA_character_)
    }

    base <- Sys.getenv("STILES_RELEASE_BASE_URL",
                       sprintf("https://github.com/%s/releases/download/%s", repo, tag))
    url <- sprintf("%s/%s.zip", base, ci)
    # R's default 60 s timeout cuts a 5-50 MB zip short on a slow link; allow
    # 30 min, or more if the user already asked for it.
    op <- options(timeout = max(1800, getOption("timeout", 60)))
    on.exit(options(op), add = TRUE)
    ok <- tryCatch({
        dir.create(dest, recursive = TRUE, showWarnings = FALSE)
        tmp <- tempfile(fileext = ".zip")
        message(sprintf("sTiles: fetching libstiles %s for %s", tag, ci))
        utils::download.file(url, tmp, mode = "wb", quiet = TRUE)
        entries <- utils::unzip(tmp, list = TRUE)$Name
        # Everything shipped under lib/: the library itself, plus, on
        # platforms that aren't fully self-contained (macOS Intel, Windows),
        # the sibling runtime .dylib/.so/.dll it loads via a loader-relative
        # path. Extracting only the exact library filename left those
        # siblings behind and broke the load on non-self-contained builds.
        want <- entries[startsWith(entries, "lib/") & !endsWith(entries, "/")]
        # Stage, then move into place. Unzipping straight into `dest` rewrites
        # the .so where it already sits, and when that same file is mapped into
        # this process (force = TRUE over a loaded solver) the mapping turns to
        # garbage underneath it and R dies with an irrecoverable exception.
        # unlink + rename swaps the directory ENTRY instead: the running
        # process keeps the old inode, intact, until it unloads it.
        stage <- file.path(dest, ".stage")
        unlink(stage, recursive = TRUE)
        utils::unzip(tmp, files = want, exdir = stage, junkpaths = TRUE)
        unlink(tmp)
        for (f in list.files(stage, full.names = TRUE)) {
            target <- file.path(dest, basename(f))
            unlink(target)                  # drops the NAME; a mapped inode lives on
            if (!file.rename(f, target)) file.copy(f, target, overwrite = TRUE)
        }
        unlink(stage, recursive = TRUE)
        TRUE
    }, error = function(e) {
        message(sprintf("sTiles: release download failed (%s)", conditionMessage(e)))
        FALSE
    })
    if (ok && file.exists(lib)) {
        # Superseded solvers are ~20 MB each and serve nobody once a newer one
        # loads; drop them, including any pre-versioning copy.
        old <- setdiff(Sys.glob(file.path(.sTiles_cache_dir(), "*")),
                       file.path(.sTiles_cache_dir(), tag))
        unlink(old[basename(old) == ci | grepl("^(v|Version_)?[0-9]", basename(old))], recursive = TRUE)
        return(lib)
    }
    if (!fallback) return(NA_character_)
    have <- .sTiles_cached_libs(ci, fname)          # download failed: fall back
    if (!length(have)) return(NA_character_)
    message("sTiles: using the cached ", basename(dirname(dirname(have[1]))),
            " instead; run sTiles_install_library() to retry.")
    have[1]
}

# Drop the loaded solver copies so a freshly downloaded one can replace them
# without restarting R. Refused while any handle is still live in a copy: its
# finalizer would call into a library that is no longer mapped. The glue stays
# loaded; it holds no reference into libstiles. Returns TRUE when no copy is
# loaded any more.
.sTiles_unload <- function() {
    if (!is.null(.sTiles$qtools)) {                    # holds no state between calls
        .Call(.sc("sTiles_qtools_close_R"), .sTiles$qtools)
        .sTiles$qtools <- NULL
    }
    if (is.null(.sTiles$libpath)) return(TRUE)         # never loaded: nothing to do
    for (L in .sTiles$pool)
        if (.Call(.sc("sTiles_lib_busy_R"), L)) return(FALSE)
    for (L in .sTiles$pool) .Call(.sc("sTiles_lib_close_R"), L)
    .sTiles$pool <- list()
    .sTiles$libpath <- NULL
    TRUE
}

#' Delete every cached sTiles solver library
#'
#' Removes the solver copies that [sTiles_install_library()] placed in the
#' package cache. The blunt instrument for a cache believed to be broken or
#' stale, and the way to make room before installing a different release: call
#' [sTiles_install_library()] afterwards to fetch a fresh one. Takes effect
#' immediately unless this session has already built a matrix with the old
#' solver, in which case the files go but a replacement can only load after
#' restarting R (a loaded solver with live handles cannot be swapped
#' underneath them).
#'
#' @return The number of cached solvers removed, invisibly.
#' @seealso [sTiles_install_library()], [sTiles_available()]
#' @examples
#' \dontrun{
#' sTiles_clean_cache()
#' }
#' @export
sTiles_clean_cache <- function() {
    if (.Platform$OS.type == "windows" && !is.null(.sTiles$libpath))
        stop("restart R first, then call sTiles_clean_cache(): Windows cannot ",
             "delete a solver that is already loaded", call. = FALSE)
    hits <- .sTiles_cached_libs(.sTiles_ci_folder(), .sTiles_lib_filename())
    for (h in hits) {
        unlink(dirname(h), recursive = TRUE)
        parent <- dirname(dirname(h))           # the per-release directory
        if (!length(list.files(parent, all.files = TRUE, no.. = TRUE)))
            unlink(parent, recursive = TRUE)
    }
    unloaded <- .sTiles_unload()
    message(sprintf("sTiles: removed %d cached solver(s)", length(hits)))
    if (length(hits) && !unloaded)
        message("sTiles: restart R before reinstalling (this session is still ",
                "using the solver just removed).")
    invisible(length(hits))
}

# Every local place a solver could be, best first. Pure path arithmetic plus
# file.exists(): no network, no loading, no side effects.
.sTiles_lib_candidates <- function(libname = NULL, pkgname = NULL) {
    fname <- .sTiles_lib_filename()
    ci <- .sTiles_ci_folder()
    cands <- character(0)

    env_lib <- Sys.getenv("STILES_LIB", "")
    if (nzchar(env_lib)) cands <- c(cands, env_lib)

    env_dir <- Sys.getenv("STILES_LIB_DIR", "")
    if (nzchar(env_dir)) cands <- c(cands, file.path(env_dir, fname))

    # CI binaries tree: <root>/libstiles-<ci>/lib/libstiles.{so,dylib}.
    env_bin <- Sys.getenv("STILES_BINARIES_DIR", "")
    if (nzchar(env_bin)) cands <- c(cands, file.path(env_bin, ci, "lib", fname))

    pkgdir <- if (!is.null(libname) && !is.null(pkgname))
        file.path(libname, pkgname) else system.file(package = "sTiles")

    # Search a `binaries/` tree above the package AND above the working dir
    # (covers an installed package run from inside the repo checkout).
    cands <- c(cands,
               .sTiles_binaries_candidates(pkgdir, ci, fname),
               .sTiles_binaries_candidates(getwd(), ci, fname))

    # Bundled inside the installed package: inst/solver/<plat>/ becomes
    # <pkg>/solver/<plat>/. NOT inst/libs: R reserves <pkg>/libs for the
    # package's own compiled code, and a non-empty inst/libs is a check
    # warning. The libs/ paths stay in the list for installs made before the
    # rename, which cost nothing to try.
    cands <- c(cands,
               file.path(pkgdir, "solver", .sTiles_platform_tag(), fname),
               file.path(pkgdir, "solver", fname),
               file.path(pkgdir, "libs", .sTiles_platform_tag(), fname),
               file.path(pkgdir, "libs", fname))

    # Development checkout: search ancestors for lib/libstiles.{so,dylib}.
    here <- pkgdir
    for (i in seq_len(10)) {
        cands <- c(cands, file.path(here, "lib", fname))
        parent <- dirname(here)
        if (parent == here) break
        here <- parent
    }

    # Last: the cache sTiles_install_library() fills, newest release first.
    # Reached by path alone, so an installed solver is found offline and
    # without asking the releases API which tag is current.
    for (cand in .sTiles_ci_candidates())
        cands <- c(cands, .sTiles_cached_libs(cand, fname))

    cands
}

#' Is the sTiles solver library available?
#'
#' Reports whether a solver library can be found on this machine, checking the
#' `STILES_LIB`, `STILES_LIB_DIR` and `STILES_BINARIES_DIR` environment
#' variables, a copy bundled in the installed package, a development checkout,
#' and the cache filled by [sTiles_install_library()]. It looks at the file
#' system only: it never contacts the network and never loads anything, which
#' makes it the right guard for examples and tests that have to be skipped
#' where no solver is installed.
#'
#' @return `TRUE` when a solver library was found, `FALSE` otherwise.
#' @seealso [sTiles_install_library()]
#' @examples
#' sTiles_available()
#' @export
sTiles_available <- function()
    any(file.exists(.sTiles_lib_candidates(.sTiles$libname, .sTiles$pkgname)))

#' Install the sTiles solver library
#'
#' Downloads the prebuilt solver library that matches this platform from the
#' sTiles project's releases and stores it in the package cache, under
#' `tools::R_user_dir("sTiles", "cache")`. Every later session finds the cached
#' copy without touching the network, so run it again to pick up a newer
#' release. A note says when the cached copy is older than this package.
#'
#' The solver is a separate component under its own license terms (see the
#' NOTICE file in this package) and is deliberately not bundled. Nothing is
#' downloaded unless you call this function or accept the prompt an interactive
#' session shows the first time a solver is needed. To skip the download
#' altogether, point `STILES_LIB` at a shared object you already have, or
#' `STILES_LIB_DIR` at the directory holding it. Setting `STILES_NO_DOWNLOAD`
#' disables the download path entirely.
#'
#' @section Search order:
#' Before anything is downloaded, and on every later call, the package takes
#' the first solver it finds among:
#' \enumerate{
#'   \item `STILES_LIB`, a shared object named outright;
#'   \item `STILES_LIB_DIR`, a directory holding one;
#'   \item `STILES_BINARIES_DIR`, a CI-artifact tree;
#'   \item a `binaries/` tree above the installed package or the working
#'     directory;
#'   \item a copy bundled in the installed package, under `solver/`;
#'   \item `lib/` in a development checkout above the package;
#'   \item the download cache, newest release first.
#' }
#' The q-tools ([sTiles_qsolve()] and the others) use `libqtools` from the same
#' directory as the solver found, or the file `STILES_QTOOLS_LIB` names.
#'
#' @param tag Release tag to install, for example "Version_2026.10.19". Defaults to the
#'   latest release.
#' @param variant Build variant to prefer, for example "armv82-armpl" or
#'   "v3-mkl", or "none" for the portable default. Defaults to the best fit for
#'   this CPU, falling back to the portable build when the release does not
#'   carry the preferred one.
#' @param force Re-download even when a matching solver is already cached.
#' @return The path of the installed shared library, invisibly.
#' @seealso [sTiles_available()], [sTiles_clean_cache()]
#' @examples
#' \dontrun{
#' sTiles_install_library()
#' sTiles_install_library(tag = "Version_2026.10.19", variant = "none")
#' }
#' @export
sTiles_install_library <- function(tag = NULL, variant = NULL, force = FALSE) {
    if (nzchar(Sys.getenv("STILES_NO_DOWNLOAD", "")))
        stop("STILES_NO_DOWNLOAD is set, so the solver download is disabled. ",
             "Unset it, or point STILES_LIB at a copy you already have.",
             call. = FALSE)

    keys <- c("STILES_RELEASE_TAG", "STILES_VARIANT")
    old <- Sys.getenv(keys, names = TRUE, unset = NA)
    on.exit({
        for (k in keys)
            if (is.na(old[[k]])) Sys.unsetenv(k)
            else do.call(Sys.setenv, structure(list(old[[k]]), names = k))
    }, add = TRUE)
    if (!is.null(tag)) Sys.setenv(STILES_RELEASE_TAG = tag)
    if (!is.null(variant)) Sys.setenv(STILES_VARIANT = variant)

    got <- .sTiles_download_from_release(force = isTRUE(force), fallback = FALSE)
    if (is.na(got) || !file.exists(got))
        stop("could not install the sTiles solver library; any solver cached ",
             "before is unchanged. Check the network connection, or download ",
             "the shared library for this platform from ",
             .sTiles_release_page(), " by hand and point STILES_LIB at it.",
             call. = FALSE)
    got <- normalizePath(got)
    message("sTiles: solver installed at ", got)
    invisible(got)
}

# Where a user goes to fetch the library by hand.
.sTiles_release_page <- function()
    sprintf("https://github.com/%s/releases",
            Sys.getenv("STILES_RELEASE_REPO", "esmail-abdulfattah/sTiles"))

.sTiles_find_lib <- function(libname, pkgname) {
    fname <- .sTiles_lib_filename()
    ci <- .sTiles_ci_folder()
    cands <- .sTiles_lib_candidates(libname, pkgname)

    hit <- cands[file.exists(cands)]
    if (length(hit) > 0) return(normalizePath(hit[1]))

    # Nothing local. Ask when there is somebody to ask; never download on our
    # own initiative, and in a script say plainly what to run instead.
    if (interactive() && !nzchar(Sys.getenv("STILES_NO_DOWNLOAD", ""))) {
        ans <- tryCatch(utils::askYesNo(
            sprintf(paste0("sTiles: the solver library (%s) is not installed.\n",
                           "Download it now from the sTiles releases?"), fname),
            default = FALSE), error = function(e) FALSE)
        if (isTRUE(ans)) {
            dl <- .sTiles_download_from_release()
            if (!is.na(dl) && file.exists(dl)) return(normalizePath(dl))
        }
    }

    stop("the sTiles solver library (", fname, ") is not installed. Run ",
         "sTiles_install_library() once to download it, or set STILES_LIB to ",
         "a copy you already have. Searched ", length(cands), " locations; ",
         "see ?sTiles_install_library for the search order.", call. = FALSE)
}

.onLoad <- function(libname, pkgname) {
    # Quiet libstiles' one-time banner unless the user opted in.
    if (Sys.getenv("STILES_NO_BANNER", "") == "")
        Sys.setenv(STILES_NO_BANNER = "1")

    # Defer locating/loading libstiles + the glue to first use, so that
    # install (R CMD INSTALL test-load) and library(sTiles) never fail merely
    # because the binary hasn't been downloaded from the Release yet. The
    # download happens on the first actual sTiles call (see .sTiles_ensure_loaded).
    .sTiles$libname <- libname
    .sTiles$pkgname <- pkgname
    .sTiles$sym <- new.env(parent = emptyenv())
    .sTiles$pool <- list()  # loaded library copies; see .sTiles_lib_for_handle
    .sTiles$pid <- Sys.getpid()  # differs in a forked copy; see .sTiles_q_cores
}

# A cached solver is reused as it is, and loading never reaches the network, so
# a user who updates the package keeps the old solver until told. The package
# version is the release it was made for. Named copies (STILES_LIB) carry no
# tag and are left alone.
.sTiles_note_stale <- function(libpath) {
    have <- .sTiles_release_date(libpath)
    v <- unlist(utils::packageVersion(.sTiles$pkgname))
    if (have > 0 && have < sum(v[1:3] * c(10000, 100, 1)))
        message("sTiles: this solver (", basename(dirname(dirname(libpath))),
                ") is older than the package; run sTiles_install_library() ",
                "and restart R to update it.")
}

.sTiles_load_glue <- function() {
    if (is.null(.sTiles$dll)) {
        gluepath <- file.path(.sTiles$libname, .sTiles$pkgname, "libs",
                              .Platform$r_arch,
                              paste0(.sTiles$pkgname, .Platform$dynlib.ext))
        .sTiles$dll <- dyn.load(gluepath)
    }
}

# Load the glue DLL, then locate/download libstiles and load its first copy.
# Idempotent; called from every native entry point.
.sTiles_ensure_loaded <- function() {
    .sTiles_load_glue()
    if (!is.null(.sTiles$libpath)) return(invisible())
    .sTiles_check_cpu()
    libpath <- .sTiles_find_lib(.sTiles$libname, .sTiles$pkgname)
    .sTiles$libpath <- libpath
    .sTiles_note_stale(libpath)
    .sTiles_lib_any()       # a library that does not load fails here, not later
    invisible()
}

# libstiles keeps its state process-wide (memory keyed by group number, thread
# teams, settings, sTiles_quit), so two handles in one loaded copy would share
# group 0. Every live handle therefore gets a copy of its own: the located file
# for the first, then copies of it under tempdir(), each a separate instance.
# A closed handle frees its copy for the next one, so the pool only grows to
# the number of handles open at the same time.
.sTiles_lib_for_handle <- function() {
    for (L in .sTiles$pool)
        if (!.Call(.sc("sTiles_lib_busy_R"), L)) return(L)
    k <- length(.sTiles$pool) + 1L
    path <- if (k == 1L) .sTiles$libpath else .sTiles_lib_copy(k)
    L <- .Call(.sc("sTiles_lib_open_R"), path)
    .sTiles$pool[[k]] <- L
    L
}

# Any loaded copy, for calls that need no handle (version, ordering).
.sTiles_lib_any <- function() {
    if (length(.sTiles$pool)) .sTiles$pool[[1L]] else .sTiles_lib_for_handle()
}

# A real copy, not a link: the loader recognises a linked file as the library
# it already has and would hand back the same instance.
.sTiles_lib_copy <- function(k) {
    # macOS builds carry their own libomp, which aborts on finding a second one
    if (Sys.info()[["sysname"]] == "Darwin" && !nzchar(Sys.getenv("KMP_DUPLICATE_LIB_OK")))
        Sys.setenv(KMP_DUPLICATE_LIB_OK = "TRUE")
    # forked workers share tempdir(): per pid, and renamed into place whole
    dir <- file.path(tempdir(), sprintf("sTiles-lib-%d-%d", Sys.getpid(), k))
    dir.create(dir, showWarnings = FALSE)
    dest <- file.path(dir, basename(.sTiles$libpath))
    if (!file.exists(dest)) {
        tmp <- paste0(dest, ".part")
        if (!file.copy(.sTiles$libpath, tmp, overwrite = TRUE) || !file.rename(tmp, dest))
            stop("sTiles: could not copy the solver library to ", dir, call. = FALSE)
    }
    dest
}

.onUnload <- function(libpath) {
    if (.sTiles_unload() && !is.null(.sTiles$dll))
        try(dyn.unload(.sTiles$dll[["path"]]), silent = TRUE)
}

# Resolve (and cache) a registered native routine from the glue DLL, or return
# the routine's NAME when nothing is loaded yet.
#
# Loading is NOT done here: every entry point calls .sTiles_ensure_loaded()
# before it reaches a .Call, so a real call always has the address by now, and
# a missing solver is reported there with a message saying what to install.
# The name matters for R CMD check, which evaluates this expression on its own,
# on a machine that has no solver: an error raised here is reported as a
# registration problem, which is what CRAN's incoming check rejects. A
# character is a legal first argument to .Call and the routines are registered
# (R_registerRoutines in sTiles_glue.c), so the fallback still resolves rather
# than merely quietening a check.
.sc <- function(name) {
    if (is.null(.sTiles$dll)) return(name)
    s <- .sTiles$sym[[name]]
    if (is.null(s)) {
        s <- getNativeSymbolInfo(name, PACKAGE = .sTiles$dll)$address
        assign(name, s, envir = .sTiles$sym)
    }
    s
}

#' Path of the loaded sTiles solver library
#'
#' Loads the solver if this session has not loaded it yet, then reports which
#' file answered. Useful when several builds are installed and you need to know
#' which one is in use.
#'
#' @return The absolute path of the loaded shared library, as a string.
#' @seealso [sTiles_available()], [sTiles_install_library()]
#' @examples
#' if (sTiles_available()) {
#'   sTiles_library_path()
#' }
#' @export
sTiles_library_path <- function() { .sTiles_ensure_loaded(); .sTiles$libpath }

#' Version of the sTiles solver library
#'
#' @return The solver's version string.
#' @seealso [sTiles_summary()]
#' @examples
#' if (sTiles_available()) {
#'   sTiles_version()
#' }
#' @export
sTiles_version <- function() {
    .sTiles_ensure_loaded()
    .Call(.sc("sTiles_version_R"), .sTiles_lib_any())
}

# ---------------------------------------------------------------------------
# Matrix -> lower-triangle COO (0-based, canonical (row, col) order).
# ---------------------------------------------------------------------------
.sTiles_lower_coo <- function(Q) {
    if (is.matrix(Q)) Q <- methods::as(Q, "CsparseMatrix")
    if (!methods::is(Q, "sparseMatrix"))
        Q <- methods::as(methods::as(Q, "matrix"), "CsparseMatrix")
    if (nrow(Q) != ncol(Q)) stop("matrix must be square")
    n <- nrow(Q)

    L <- Matrix::tril(methods::as(Q, "CsparseMatrix"))
    L <- methods::as(L, "TsparseMatrix")   # triplet form: @i, @j, @x (0-based)
    i <- L@i; j <- L@j; x <- L@x

    ord <- order(i, j)                     # canonical, stable across refactors
    list(n = n, i = as.integer(i[ord]), j = as.integer(j[ord]),
         x = as.double(x[ord]))
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

#' Preprocess a matrix: ordering bake-off and tile layout only
#'
#' The symbolic phase. It depends only on the sparsity pattern, not on the
#' numeric values, and performs no Cholesky. Follow it with [sTiles_factorize()]
#' for the numeric factorization. Timing the two apart separates the
#' preprocessing cost, paid once per pattern, from the numeric cost, paid once
#' per set of values.
#'
#' @inheritParams sTiles
#' @return An object of class "sTiles", analyzed but not yet factorized.
#' @seealso [sTiles_factorize()], [sTiles_update()], [sTiles()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles_analyze(Q)
#'   sTiles_factorize(s)
#'   sTiles_logdet(s)
#'   sTiles_close(s)
#' }
#' @export
sTiles_analyze <- function(Q, cores = 1L, mode = "auto", tile_size = 40L,
                           inverse = FALSE, log_level = -1L) {
    m <- if (is.character(mode)) {
        code <- .sTiles_modes[tolower(mode)]
        if (is.na(code)) stop("unknown mode '", mode, "'")
        code
    } else as.integer(mode)

    .sTiles_ensure_loaded()
    coo <- .sTiles_lower_coo(Q)
    ## Timed here: libstiles reports chol/selinv time but nothing for the
    ## preprocessing, which is usually the expensive phase -- it runs once per
    ## sparsity pattern, while sTiles_factorize() runs once per set of values.
    lib <- .sTiles_lib_for_handle()
    t0 <- proc.time()[["elapsed"]]
    ptr <- .Call(.sc("sTiles_analyze_R"), lib, coo$i, coo$j, coo$n,
                 as.integer(cores), as.integer(m), as.integer(tile_size),
                 as.logical(inverse), 0L, as.integer(log_level))
    analyze_time <- proc.time()[["elapsed"]] - t0

    obj <- list(ptr = ptr, n = coo$n, nnz = length(coo$i), analyze_time = analyze_time,
                mode = as.integer(m), cores = as.integer(cores),
                inverse = isTRUE(inverse), factored = FALSE,
                values = coo$x, pattern = list(i = coo$i, j = coo$j))
    class(obj) <- "sTiles"
    obj
}

#' Numeric Cholesky factorization, reusing the preprocessing
#'
#' Runs the numeric phase on an object that [sTiles_analyze()] has already
#' prepared, so the ordering and tile layout are not recomputed.
#'
#' @param x An "sTiles" object from [sTiles_analyze()] or [sTiles()].
#' @param Q Optional: a matrix with the SAME sparsity pattern, whose values to
#'   factor. When omitted, the values captured at analyze time are used.
#' @return The "sTiles" object, now factorized, invisibly.
#' @seealso [sTiles_analyze()], [sTiles_update()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles_analyze(Q)
#'   sTiles_factorize(s)
#'   sTiles_logdet(s)
#'   sTiles_close(s)
#' }
#' @export
sTiles_factorize <- function(x, Q = NULL) {
    .sTiles_ensure_loaded()
    vals <- if (is.null(Q)) x$values else {
        coo <- .sTiles_lower_coo(Q)
        if (length(coo$i) != x$nnz ||
            !identical(coo$i, x$pattern$i) || !identical(coo$j, x$pattern$j))
            stop("sTiles_factorize(Q=): Q must share this object's sparsity ",
                 "pattern; build a new sTiles_analyze() otherwise", call. = FALSE)
        coo$x
    }
    .Call(.sc("sTiles_factorize_R"), x$ptr, as.double(vals))
    invisible(x)
}

#' New values, same sparsity pattern: refactorize without reanalyzing
#'
#' The ordering and tile layout depend only on WHERE the non-zeros are, so an
#' object built by [sTiles_analyze()] can absorb any number of value updates
#' and pay only the numeric cost each time. This is the loop an iterative
#' method wants.
#'
#' @param x An "sTiles" object from [sTiles_analyze()].
#' @param Q A matrix with the SAME sparsity pattern, whose values to factor.
#' @return The "sTiles" object, factorized with the new values, invisibly.
#' @seealso [sTiles_analyze()], [sTiles_factorize()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles_analyze(Q)
#'   sTiles_factorize(s)
#'   d1 <- sTiles_logdet(s)
#'   ## same pattern, different values: no new ordering
#'   sTiles_update(s, Q * 2)
#'   d2 <- sTiles_logdet(s)
#'   c(d1, d2)
#'   sTiles_close(s)
#' }
#' @export
sTiles_update <- function(x, Q) {
    if (missing(Q) || is.null(Q))
        stop("sTiles_update(): supply the matrix whose values to use", call. = FALSE)
    sTiles_factorize(x, Q)
}

#' Factorize a symmetric positive-definite matrix
#'
#' One shot: runs the preprocessing ([sTiles_analyze()]) and then the numeric
#' factorization ([sTiles_factorize()]). To time the two phases apart, or to
#' reuse one preprocessing across many sets of values, call those two yourself.
#'
#' @param Q A symmetric positive-definite matrix, either a
#'   `Matrix::sparseMatrix` or a base matrix. Only the lower triangle is read.
#' @param cores Worker threads (default 1).
#' @param mode Tile regime: "auto" (default), "dense", "semisparse" or
#'   "sparse".
#' @param tile_size Tile size, or -1 to let the solver choose (default 40).
#' @param inverse Reserve selected-inverse storage, required by
#'   [sTiles_selinv()] and the `sTiles_selinv_*()` queries (default `FALSE`).
#' @param log_level Solver verbosity: -1 silent (default), 0 timing, 1 info,
#'   2 debug, 3 trace.
#' @return An object of class "sTiles" wrapping a live factorization.
#' @seealso [sTiles_logdet()], [sTiles_solve()], [sTiles_selinv()],
#'   [sTiles_summary()], [sTiles_close()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q)
#'   sTiles_logdet(s)
#'   sTiles_solve(s, rep(1, 50))
#'   sTiles_close(s)
#' }
#' @export
sTiles <- function(Q, cores = 1L, mode = "auto", tile_size = 40L,
                   inverse = FALSE, log_level = -1L) {
    s <- sTiles_analyze(Q, cores = cores, mode = mode, tile_size = tile_size,
                        inverse = inverse, log_level = log_level)
    sTiles_factorize(s)
    s
}

#' Log-determinant of the factorized matrix
#'
#' Returns `log(det(Q))`, computed from the factor as `2 * sum(log(diag(L)))`.
#'
#' @param x A factorized "sTiles" object.
#' @return The log-determinant, a single number.
#' @seealso [sTiles()], [sTiles_summary()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q)
#'   sTiles_logdet(s)
#'   sTiles_close(s)
#' }
#' @export
sTiles_logdet <- function(x) {
    .sTiles_ensure_loaded()
    .Call(.sc("sTiles_logdet_R"), x$ptr)
}

#' Compute the selected inverse, reusing the current factorization
#'
#' Computes Z, the inverse of Q restricted to the pattern of the Cholesky
#' factor, `pattern(L + L^T)`. The object must have been built with
#' `inverse = TRUE`. The call is idempotent, and the computation otherwise
#' happens lazily on the first `sTiles_selinv_*()` query. Call it explicitly to
#' time the selected inverse on its own, and call it again after each
#' [sTiles_factorize()] to refresh Z for the new values.
#'
#' @param x A factorized "sTiles" object built with `inverse = TRUE`.
#' @return The "sTiles" object, invisibly.
#' @seealso [sTiles_selinv_matrix()], [sTiles_selinv_diag()],
#'   [sTiles_selinv_elm()], [sTiles_selinv_row()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q, inverse = TRUE)
#'   sTiles_selinv(s)
#'   head(sTiles_selinv_diag(s))
#'   sTiles_close(s)
#' }
#' @export
sTiles_selinv <- function(x) {
    .sTiles_ensure_loaded()
    .Call(.sc("sTiles_selinv_R"), x$ptr)
    invisible(x)
}

#' Diagonal of the selected inverse: the marginal variances
#'
#' Returns `diag(solve(Q))`, in the original ordering. Triggers the
#' selected-inverse computation on first use.
#'
#' @param x A factorized "sTiles" object built with `inverse = TRUE`.
#' @return A numeric vector of length `n`, the diagonal of the inverse.
#' @seealso [sTiles_selinv()], [sTiles_selinv_elm()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q, inverse = TRUE)
#'   head(sTiles_selinv_diag(s))
#'   sTiles_close(s)
#' }
#' @export
sTiles_selinv_diag <- function(x) {
    .sTiles_ensure_loaded()
    .Call(.sc("sTiles_selinv_diag_R"), x$ptr)
}

#' One entry of the selected inverse
#'
#' Returns the selected inverse at position `(i, j)` when that position lies in
#' the factor pattern, `pattern(L + L^T)`, and exactly 0 outside it. Both
#' triangles are accepted, since Z is symmetric. Triggers the selected-inverse
#' computation on first use.
#'
#' @param x A factorized "sTiles" object built with `inverse = TRUE`.
#' @param i,j Row and column, 1-based, in the original ordering.
#' @return The entry as a single number, 0 outside the factor pattern.
#' @seealso [sTiles_selinv()], [sTiles_selinv_row()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q, inverse = TRUE)
#'   sTiles_selinv_elm(s, 1, 2)
#'   sTiles_close(s)
#' }
#' @export
sTiles_selinv_elm <- function(x, i, j) {
    .sTiles_ensure_loaded()
    .Call(.sc("sTiles_selinv_elm_R"), x$ptr, as.integer(i), as.integer(j))
}

#' Several entries from one row of the selected inverse
#'
#' Returns the selected inverse at `(node, k)` for each `k` in `neighbors`, the
#' access pattern a graph model wants. Entries outside the factor pattern come
#' back as 0.
#'
#' @param x A factorized "sTiles" object built with `inverse = TRUE`.
#' @param node Row index, 1-based, in the original ordering.
#' @param neighbors Integer vector of column indices, 1-based.
#' @return A numeric vector, one value per entry of `neighbors`.
#' @seealso [sTiles_selinv()], [sTiles_selinv_elm()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q, inverse = TRUE)
#'   sTiles_selinv_row(s, 5, c(4, 5, 6))
#'   sTiles_close(s)
#' }
#' @export
sTiles_selinv_row <- function(x, node, neighbors) {
    .sTiles_ensure_loaded()
    .Call(.sc("sTiles_selinv_row_R"), x$ptr, as.integer(node),
          as.integer(neighbors))
}

#' Selected inverse on the pattern of Q, as a sparse matrix
#'
#' Returns the entries of `solve(Q)` at the non-zero positions of `Q`, as a
#' symmetric sparse matrix in the original ordering. Positions outside the
#' pattern of `Q` are not returned: they read as 0 here, which is not the value
#' of the true inverse there. Triggers the selected-inverse computation on
#' first use, and reflects the latest [sTiles_factorize()].
#'
#' @param x A factorized "sTiles" object built with `inverse = TRUE`.
#' @return A symmetric [Matrix::dsCMatrix-class] with the pattern of `Q`.
#' @seealso [sTiles_selinv()], [sTiles_selinv_diag()], [sTiles_selinv_elm()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q, inverse = TRUE)
#'   Q.inv <- sTiles_selinv_matrix(s)
#'   Q.inv[1:3, 1:3]
#'   sTiles_close(s)
#' }
#' @export
sTiles_selinv_matrix <- function(x) {
    .sTiles_ensure_loaded()
    vals <- .Call(.sc("sTiles_selinv_pattern_R"), x$ptr)
    ## The pattern is the lower triangle; symmetric = TRUE wants the upper.
    Matrix::sparseMatrix(i = x$pattern$j, j = x$pattern$i, x = vals,
                         dims = c(x$n, x$n), symmetric = TRUE, index1 = FALSE)
}

#' Solve a linear system with the factorization
#'
#' Solves `Q x = b`, or one half of it, for one or several right-hand sides.
#'
#' @section Ordering:
#' The solver factors a reordered matrix, `Q[p, p] = L t(L)`, with a
#' fill-reducing permutation `p` of its own choosing. The solves undo it
#' internally: `b` and the result are always in the original ordering of `Q`,
#' for every `system`, so nothing has to be permuted by hand.
#'
#' `"L"` and `"Lt"` therefore use `C`, which is `L` with its rows and columns
#' put back in the original ordering. It satisfies `Q = C t(C)` but is not
#' triangular, and it differs from the factor another library would give. So:
#' \itemize{
#'   \item `sTiles_solve(s, sTiles_solve(s, b, "L"), "Lt")` equals
#'     `sTiles_solve(s, b)`;
#'   \item with `y <- sTiles_solve(s, b, "L")`, `sum(y^2)` is
#'     `t(b) %*% solve(Q) %*% b`;
#'   \item `sTiles_solve(s, rnorm(n), "Lt")` is a draw from `N(0, solve(Q))`.
#' }
#'
#' @param x A factorized "sTiles" object.
#' @param b Right-hand side, in the original ordering of `Q`: a length-`n`
#'   vector, or a matrix with `n` rows and one column per right-hand side.
#' @param system Which system to solve: "A" for `Q x = b` (default), "L" for
#'   `C y = b`, "Lt" for `t(C) x = b`, where `Q = C t(C)`. See the Ordering
#'   section.
#' @return The solution in the original ordering: a vector when `b` is a vector,
#'   otherwise a matrix with the dimensions of `b`.
#' @seealso [sTiles()], [sTiles_logdet()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q)
#'   x <- sTiles_solve(s, rep(1, 50))
#'   max(abs(as.vector(Q %*% x) - 1))
#'
#'   ## several right-hand sides, one per column
#'   X <- sTiles_solve(s, cbind(rep(1, 50), seq_len(50)))
#'   dim(X)
#'
#'   ## a draw from N(0, solve(Q))
#'   draw <- sTiles_solve(s, rnorm(50), system = "Lt")
#'   sTiles_close(s)
#' }
#' @export
sTiles_solve <- function(x, b, system = c("A", "L", "Lt")) {
    .sTiles_ensure_loaded()
    which <- switch(match.arg(system), A = 0L, L = 1L, Lt = 2L)
    d <- dim(b)
    if (!is.null(d)) {
        ## A 2 x n matrix has a valid total length, so only this catches it.
        if (length(d) != 2L || d[1L] != x$n)
            stop("b must be a vector of length ", x$n, " or a matrix with ",
                 x$n, " rows", call. = FALSE)
        b <- as.matrix(b)
    }
    out <- .Call(.sc("sTiles_solve_R"), x$ptr, as.double(b), which)
    if (!is.null(d)) dim(out) <- d
    out
}

#' Structured summary of a factorization
#'
#' Collects the dimensions, the fill, the tile mode, the phase the object is
#' in, and the timings the solver measured. The result is an ordinary list, so
#' single numbers are easy to pull out (`sTiles_summary(s)$chol_time`), and it
#' prints as a short report.
#'
#' @param x An "sTiles" object.
#' @return An object of class "sTiles_summary": a list with elements `n`,
#'   `nnz`, `nnz_factor`, `mode`, `cores`, `inverse`, `factored`,
#'   `analyze_time`, `chol_time`, `selinv_time`, `version` and `library`.
#' @seealso [sTiles()], [sTiles_version()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q)
#'   sTiles_summary(s)$nnz_factor
#'   sTiles_close(s)
#' }
#' @export
sTiles_summary <- function(x) {
    .sTiles_ensure_loaded()
    modes <- c("dense", "semisparse", "sparse", "auto")
    fac <- as.logical(.Call(.sc("sTiles_is_factored_R"), x$ptr))
    out <- list(
        n           = x$n,
        nnz         = x$nnz,
        nnz_factor  = .Call(.sc("sTiles_nnz_factor_R"), x$ptr),
        mode        = modes[x$mode + 1L],
        cores       = x$cores,
        inverse     = x$inverse,
        factored    = fac,
        analyze_time = if (!is.null(x$analyze_time)) x$analyze_time else NA_real_,
        chol_time   = if (fac) .Call(.sc("sTiles_chol_time_R"), x$ptr) else NA_real_,
        selinv_time = tryCatch(.Call(.sc("sTiles_selinv_time_R"), x$ptr),
                               error = function(e) NA_real_),
        version     = sTiles_version(),
        library     = .sTiles$libpath)
    class(out) <- "sTiles_summary"
    out
}

#' Free a factorization now
#'
#' Releases the solver's memory immediately. Optional: an object that goes out
#' of scope is freed at the next garbage collection anyway. Worth calling in a
#' loop over large matrices, where waiting for the collector means holding
#' several factorizations at once.
#'
#' @param x An "sTiles" object.
#' @return `NULL`, invisibly.
#' @seealso [sTiles()]
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   s <- sTiles(Q)
#'   sTiles_close(s)
#' }
#' @export
sTiles_close <- function(x) {
    .sTiles_ensure_loaded()
    invisible(.Call(.sc("sTiles_free_R"), x$ptr))
}

#' Print a sTiles factorization object
#'
#' @param x An "sTiles" object.
#' @param ... Ignored, present for consistency with [print()].
#' @return `x`, invisibly.
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   print(sTiles(Q))
#' }
#' @export
print.sTiles <- function(x, ...) {
    .sTiles_ensure_loaded()
    modes <- c("dense", "semisparse", "sparse", "auto")
    fac <- as.logical(.Call(.sc("sTiles_is_factored_R"), x$ptr))
    cat(sprintf("<sTiles: %d x %d, nnz=%d, mode=%s, cores=%d, inverse=%s, %s>\n",
                x$n, x$n, x$nnz, modes[x$mode + 1L], x$cores, x$inverse,
                if (fac) "factorized" else "analyzed"))
    invisible(x)
}

#' Print a sTiles summary
#'
#' @param x An object of class "sTiles_summary" from [sTiles_summary()].
#' @param ... Ignored, present for consistency with [print()].
#' @return `x`, invisibly.
#' @examples
#' if (sTiles_available()) {
#' Q <- Matrix::bandSparse(50, k = c(0, 1),
#'                         diagonals = list(rep(4, 50), rep(-1, 49)),
#'                         symmetric = TRUE)
#'   print(sTiles_summary(sTiles(Q)))
#' }
#' @export
print.sTiles_summary <- function(x, ...) {
    fmt_t <- function(t) if (is.na(t)) "-" else sprintf("%.4g s", t)
    cat(sprintf(paste0(
        "sTiles factorization\n",
        "  dimension  : %d x %d\n",
        "  input nnz  : %d      factor nnz(L) : %d\n",
        "  tile mode  : %s   cores : %d   inverse : %s\n",
        "  state      : %s\n",
        "  analyze    : %s   (once per sparsity pattern)\n",
        "  chol time  : %s      selinv time : %s\n",
        "  library    : %s\n"),
        x$n, x$n, x$nnz, x$nnz_factor, x$mode, x$cores, x$inverse,
        if (x$factored) "factorized" else "analyzed (not factorized)",
        fmt_t(x$analyze_time), fmt_t(x$chol_time), fmt_t(x$selinv_time), x$library))
    invisible(x)
}


# ---------------------------------------------------------------------------
# Standalone ordering: the fill-reducing permutation without a factorization.
# ---------------------------------------------------------------------------

# STILES_ORD_* ids -> names, to report which ordering won.
.sTiles_ordering_names <- c(rcm = 1L, metis = 2L, scotch = 3L, ascotch = 4L,
                            fscotch = 5L, amd = 6L, camd = 7L, colamd = 8L,
                            tmetis = 9L)

# Does the loaded solver export sTiles_compute_ordering? Releases up to
# Version_2026.09.04 do not.
.sTiles_has_ordering <- function() {
    .sTiles_ensure_loaded()
    isTRUE(.Call(.sc("sTiles_has_ordering_R"), .sTiles_lib_any()))
}

#' Fill-reducing ordering of a symmetric sparse matrix, on its own
#'
#' Runs the same candidate bake-off the solver runs before a factorization and
#' returns the winning permutation, without building a solver handle. Which
#' orderings are raced is decided from the size and density of the graph, as
#' the solver decides it; there is no argument to pick one. Only the sparsity
#' pattern of `Q` matters; its values are ignored.
#'
#' @param Q A symmetric matrix, either a `Matrix::sparseMatrix` or a base
#'   matrix. Only the lower triangle is read.
#' @param tile_size `> 0` ranks the candidates by the number of occupied
#'   `tile_size` x `tile_size` blocks in the factor, the tiled solver's cost
#'   model (default 40, as in [sTiles()]). `0` ranks them by exact nnz(L)
#'   (solver releases before 2026.12.10 report an error).
#' @param cores Candidates are evaluated concurrently, one thread each.
#' @details The preprocessing is the solver's own: nodes whose degree exceeds
#'   five times the mean are pulled out of the graph, the rest is ordered, and
#'   they are appended at the end, so one dense row cannot fill the whole
#'   factor. It is applied exactly as [sTiles_analyze()] applies it, with no
#'   switch, so the permutation returned is the one a factorization of `Q`
#'   would use.
#' @return A list of class `"sTiles_ordering"`, all indices 1-based:
#'   \describe{
#'     \item{`perm`}{`perm[old] = new`, the position of each original node.}
#'     \item{`iperm`}{`iperm[new] = old`; `Q[iperm, iperm]` is the reordered
#'       matrix.}
#'     \item{`winner`}{Name of the ordering that won, e.g. `"camd"`.}
#'     \item{`nblocks`, `range`, `parent`}{The separator tree when the winner is
#'       a nested dissection (SCOTCH, FSCOTCH, parallel METIS): block `k` spans permuted positions
#'       `range[k]:(range[k + 1] - 1)` and `parent[k]` is its parent block, `0`
#'       at a root. Minimum-degree orderings and RCM have no such structure and
#'       return `nblocks = 0` with empty `range` and `parent`.}
#'   }
#' @seealso [sTiles_analyze()], which runs the same bake-off as the first step
#'   of a factorization.
#' @examples
#' if (sTiles_available()) {
#'   Q <- Matrix::bandSparse(200, k = c(0, 1),
#'                           diagonals = list(rep(4, 200), rep(-1, 199)),
#'                           symmetric = TRUE)
#'   o <- sTiles_ordering(Q)
#'   o$winner
#'   head(o$perm)
#'   Qp <- Q[o$iperm, o$iperm]     # the matrix as the solver would factor it
#' }
#' @export
sTiles_ordering <- function(Q, tile_size = 40L, cores = 1L) {
    .sTiles_ensure_loaded()
    coo <- .sTiles_lower_coo(Q)
    res <- .Call(.sc("sTiles_ordering_R"), .sTiles_lib_any(), coo$i, coo$j, coo$n,
                 as.integer(tile_size), as.integer(cores))
    res$winner <- names(.sTiles_ordering_names)[match(res$winner, .sTiles_ordering_names)]
    class(res) <- "sTiles_ordering"
    res
}

#' @export
print.sTiles_ordering <- function(x, ...) {
    cat("sTiles ordering: n =", x$n, " winner =", x$winner,
        if (x$nblocks > 0) paste0(" (nested, ", x$nblocks, " blocks)") else "",
        "\n")
    invisible(x)
}

# ---------------------------------------------------------------------------
# q-tools: one call each, no handle
# ---------------------------------------------------------------------------

# The q-tools run in libqtools, which carries its own copy of sTiles, so a call
# never shares settings or memory with a handle. STILES_QTOOLS_LIB names it
# outright; otherwise it sits next to the libstiles in use. Loaded once.
.sTiles_qtools <- function() {
    if (!is.null(.sTiles$qtools)) return(.sTiles$qtools)
    path <- Sys.getenv("STILES_QTOOLS_LIB", "")
    if (nzchar(path)) {
        if (!file.exists(path))
            stop("STILES_QTOOLS_LIB is set to ", path, ", which does not exist", call. = FALSE)
        .sTiles_load_glue()
    } else {
        .sTiles_ensure_loaded()
        path <- file.path(dirname(.sTiles$libpath), .sTiles_qtools_filename())
        if (!file.exists(path))
            stop("the q-tools need ", basename(path), " next to ", .sTiles$libpath,
                 "; solvers released before the q-tools do not have it. Run ",
                 "sTiles_install_library(force = TRUE), or set STILES_QTOOLS_LIB.",
                 call. = FALSE)
    }
    # macOS builds carry their own libomp, which aborts on finding a second one
    if (Sys.info()[["sysname"]] == "Darwin" && !nzchar(Sys.getenv("KMP_DUPLICATE_LIB_OK")))
        Sys.setenv(KMP_DUPLICATE_LIB_OK = "TRUE")
    .sTiles$qtools <- .Call(.sc("sTiles_qtools_open_R"), normalizePath(path))
    .sTiles$qtools
}

.sTiles_has_qtools <- function() {
    !is.null(tryCatch(.sTiles_qtools(), error = function(e) NULL))
}

# Q as 0-based triplets with i <= j, the form the q-tools read: values come
# from the upper triangle and the pattern from both. A matrix that holds one
# triangle only is made symmetric first.
.sTiles_q_triplets <- function(Q, what = "Q") {
    if (!methods::is(Q, "sparseMatrix")) Q <- methods::as(as.matrix(Q), "CsparseMatrix")
    if (nrow(Q) != ncol(Q)) stop(what, " must be square", call. = FALSE)
    if (!methods::is(Q, "dMatrix")) stop(what, " must hold numbers", call. = FALSE)
    Q <- methods::as(methods::as(Q, "CsparseMatrix"), "generalMatrix")
    if (!all(is.finite(Q@x))) stop(what, " has NA or infinite values", call. = FALSE)
    T <- methods::as(Q, "TsparseMatrix")
    if (all(T@i >= T@j) || all(T@i <= T@j)) {
        Q <- Q + Matrix::t(Q)
        Matrix::diag(Q) <- Matrix::diag(Q) / 2
        T <- methods::as(Q, "TsparseMatrix")
    }
    keep <- T@i <= T@j
    i <- T@i[keep]; j <- T@j[keep]; x <- T@x[keep]
    ord <- order(j, i)
    list(n = nrow(Q), i = as.integer(i[ord]), j = as.integer(j[ord]), x = as.double(x[ord]))
}

# constr = list(A = , e = ): A is nc x n (a vector for one constraint), e
# defaults to zeros
.sTiles_q_constr <- function(constr, n) {
    if (is.null(constr)) return(list(A = NULL, e = NULL, nc = 0L))
    if (is.null(constr$A)) stop("constr must be list(A = , e = )", call. = FALSE)
    A <- if (is.null(dim(constr$A))) matrix(as.double(constr$A), nrow = 1L) else as.matrix(constr$A)
    if (ncol(A) != n) stop("constr$A must have ", n, " columns", call. = FALSE)
    storage.mode(A) <- "double"
    e <- if (is.null(constr$e)) rep(0, nrow(A)) else as.double(constr$e)
    if (length(e) != nrow(A)) stop("constr$e must have one value per row of constr$A", call. = FALSE)
    if (!all(is.finite(A)) || !all(is.finite(e))) stop("constr has NA or infinite values", call. = FALSE)
    list(A = A, e = e, nc = nrow(A))
}

# NULL or 0: drawn from R's random numbers, so set.seed() makes the call repeatable
.sTiles_q_seed <- function(seed) {
    if (is.null(seed) || isTRUE(is.numeric(seed) && length(seed) == 1L && seed == 0))
        return(as.double(sample.int(.Machine$integer.max, 1L)))
    if (length(seed) != 1L || !is.finite(seed) || seed < 1 || seed != round(seed))
        stop("seed must be NULL, 0 or a positive whole number", call. = FALSE)
    as.double(seed)
}

.sTiles_q_vector <- function(x, n, what) {
    if (is.null(x)) return(NULL)
    x <- as.double(x)
    if (length(x) != n) stop(what, " must have length ", n, call. = FALSE)
    if (!all(is.finite(x))) stop(what, " has NA or infinite values", call. = FALSE)
    x
}

# one whole number >= low (cores, n, ordering)
.sTiles_q_whole <- function(x, what, low = 1) {
    if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x != round(x) || x < low)
        stop(what, " must be one whole number >= ", low, call. = FALSE)
    as.integer(x)
}

# A forked copy of R (mclapply, makeForkCluster, future's multicore) keeps the
# parent's OpenMP state but not its threads, so a call with cores > 1 waits
# forever for them. Such a copy runs on one core, silently.
.sTiles_q_cores <- function(cores) {
    cores <- .sTiles_q_whole(cores, "cores")
    if (cores > 1L && !identical(Sys.getpid(), .sTiles$pid)) cores <- 1L
    cores
}

# NULL = the default, 9
.sTiles_q_ordering <- function(ordering) {
    if (is.null(ordering)) 9L else .sTiles_q_whole(ordering, "ordering", 0)
}

.sTiles_q_warn <- function(msg) {
    if (nzchar(msg))
        for (w in unique(strsplit(msg, "\n", fixed = TRUE)[[1L]])) warning(w, call. = FALSE)
}

.sTiles_q_call <- function(name, ...) {
    lib <- .sTiles_qtools()   # loads the glue first, which .sc needs
    res <- .Call(.sc(name), lib, ...)
    .sTiles_q_warn(res$warnings)
    res$warnings <- NULL
    res
}

#' Solve a linear system with a sparse symmetric positive definite matrix
#'
#' Factors `Q = L L^T` and solves `Q X = B`, `L X = B` or `L^T X = B` for all
#' columns of `B` at once, then frees the factor. `L` is the Cholesky factor
#' with its rows and columns in the order of `Q`.
#'
#' The q-tools run in `libqtools`, which ships with the solver and holds its own
#' copy of sTiles, so a call never touches a live [sTiles()] handle.
#'
#' @param Q A sparse symmetric positive definite matrix (`Matrix` or base). If
#'   it holds one triangle only, it is made symmetric.
#' @param B A vector or a matrix with `nrow(Q)` rows.
#' @param method `"solve"` for `Q X = B`, `"forward"` for `L X = B`,
#'   `"backward"` for `L^T X = B`.
#' @param cores Threads to use.
#' @param ordering The fill-reducing ordering: `9` parallel nested dissection
#'   (the default), `1` reverse Cuthill-McKee, `2` METIS, `3`, `4`, `5` SCOTCH
#'   and two variants, `6` AMD, `7` CAMD, `8` COLAMD, `0` chosen by sTiles;
#'   several digits, such as `167`, take the best of those orderings; `NULL`
#'   means the default. The default gives the same ordering at any number of
#'   cores; see [sTiles_qreordering()].
#' @return `X`, with the shape of `B`.
#' @seealso [sTiles_solve()], to solve many times with one factorization.
#' @examples
#' if (sTiles_available()) {
#'   Q <- Matrix::bandSparse(100, k = c(0, 1),
#'                           diagonals = list(rep(4, 100), rep(-1, 99)),
#'                           symmetric = TRUE)
#'   x <- sTiles_qsolve(Q, rep(1, 100))
#'   max(abs(Q %*% x - 1))
#' }
#' @export
sTiles_qsolve <- function(Q, B, method = c("solve", "forward", "backward"), cores = 1L,
                          ordering = 9L) {
    method <- match(match.arg(method), c("solve", "forward", "backward")) - 1L
    q <- .sTiles_q_triplets(Q)
    X <- if (is.null(dim(B))) matrix(as.double(B), ncol = 1L) else as.matrix(B)
    if (nrow(X) != q$n) stop("B must have ", q$n, " rows", call. = FALSE)
    storage.mode(X) <- "double"
    if (!all(is.finite(X))) stop("B has NA or infinite values", call. = FALSE)
    res <- .sTiles_q_call("sTiles_qsolve_R", q$n, q$i, q$j, q$x, X, method,
                          .sTiles_q_cores(cores), .sTiles_q_ordering(ordering))
    if (is.null(dim(B))) as.vector(res$x) else res$x
}

#' Selected inverse of a sparse symmetric positive definite matrix
#'
#' The entries of `Q^-1` on the pattern of `Q`: marginal variances and the
#' covariances of neighbours, without forming the dense inverse. With
#' constraints `A x = e` they are the entries of the covariance of `x` given
#' the constraints.
#'
#' @inheritParams sTiles_qsolve
#' @param constr `NULL`, or `list(A = , e = )` with `A` a matrix of one row
#'   per constraint (a vector for one constraint); `e` does not change the
#'   result.
#' @return A symmetric sparse matrix (`dsCMatrix`) with the pattern of `Q`.
#' @seealso [sTiles_selinv_matrix()], the same from a factorization kept for
#'   reuse.
#' @examples
#' if (sTiles_available()) {
#'   Q <- Matrix::bandSparse(100, k = c(0, 1),
#'                           diagonals = list(rep(4, 100), rep(-1, 99)),
#'                           symmetric = TRUE)
#'   S <- sTiles_qinv(Q)
#'   S0 <- sTiles_qinv(Q, constr = list(A = rep(1, 100), e = 0))
#'   head(Matrix::diag(S0))
#' }
#' @export
sTiles_qinv <- function(Q, constr = NULL, cores = 1L, ordering = 9L) {
    q <- .sTiles_q_triplets(Q)
    cs <- .sTiles_q_constr(constr, q$n)
    res <- .sTiles_q_call("sTiles_qinv_R", q$n, q$i, q$j, q$x, cs$A, cs$nc,
                          .sTiles_q_cores(cores), .sTiles_q_ordering(ordering))
    Matrix::sparseMatrix(i = pmin(res$row, res$col) + 1L, j = pmax(res$row, res$col) + 1L,
                         x = res$x, dims = c(q$n, q$n), symmetric = TRUE)
}

#' Samples from a Gaussian with a sparse precision matrix
#'
#' Draws `n` samples of `x ~ N(mu + Q^-1 b, Q^-1)`, under constraints
#' `A x = e` if given, with their log densities. `Q` can also be a list of
#' matrices with one sparsity pattern: then every Gaussian is sampled in one
#' call, side by side on the cores. The normals are drawn in one stream, in
#' the order of the matrices, so the result does not depend on `cores`; it is
#' not the same as separate calls with one seed, which would restart the
#' stream for each matrix (only the first matrix's samples agree).
#'
#' @param n Number of samples; for a list `Q`, one number for all or one per
#'   matrix.
#' @param Q A sparse symmetric positive definite precision matrix, or a list
#'   of them with the same pattern.
#' @param b,mu `NULL`, or vectors of length `nrow(Q)`; for a list `Q`, lists
#'   with one vector (or `NULL`) per matrix.
#' @param sample `NULL`, or a matrix of `n` columns: return the log densities
#'   of these vectors instead of drawing new ones (a single `Q` only).
#' @param constr `NULL`, or `list(A = , e = )`, shared by all matrices.
#' @param seed `NULL` or `0` draws the seed from R's random numbers, so
#'   [set.seed()] makes the call repeatable; a positive whole number sets it
#'   (only its low 32 bits count).
#' @inheritParams sTiles_qsolve
#' @return For one `Q`, a list: `sample` (the samples as columns), `logdens` (their
#'   log densities) and `mean` (the mean, corrected onto the constraints if
#'   any). For a list `Q`, a list of these, one per matrix.
#' @details With linearly dependent constraints the log densities are
#'   determined only up to a constant, and a warning says so.
#' @examples
#' if (sTiles_available()) {
#'   Q <- Matrix::bandSparse(100, k = c(0, 1),
#'                           diagonals = list(rep(4, 100), rep(-1, 99)),
#'                           symmetric = TRUE)
#'   set.seed(1)
#'   s <- sTiles_qsample(5, Q, constr = list(A = rep(1, 100), e = 0))
#'   colSums(s$sample)
#'   many <- sTiles_qsample(5, list(Q, 2 * Q, 3 * Q), cores = 2)
#'   length(many)
#' }
#' @export
sTiles_qsample <- function(n = 1L, Q, b = NULL, mu = NULL, sample = NULL, constr = NULL,
                           seed = NULL, cores = 1L, ordering = 9L) {
    cores <- .sTiles_q_cores(cores)
    ordering <- .sTiles_q_ordering(ordering)
    if (is.list(Q) && !is.data.frame(Q) && !methods::is(Q, "Matrix")) {
        if (!is.null(sample)) stop("sample is for a single Q", call. = FALSE)
        return(.sTiles_qsample_many(n, Q, b, mu, constr, seed, cores, ordering))
    }
    q <- .sTiles_q_triplets(Q)
    cs <- .sTiles_q_constr(constr, q$n)
    given <- NULL
    if (!is.null(sample)) {
        given <- as.matrix(sample)
        if (nrow(given) != q$n) stop("sample must have ", q$n, " rows", call. = FALSE)
        storage.mode(given) <- "double"
        if (!all(is.finite(given))) stop("sample has NA or infinite values", call. = FALSE)
        n <- ncol(given)
    }
    n <- .sTiles_q_whole(n, "n")
    .sTiles_q_call("sTiles_qsample_R", q$n, q$i, q$j, q$x, n,
                   .sTiles_q_vector(b, q$n, "b"), .sTiles_q_vector(mu, q$n, "mu"),
                   cs$A, cs$e, cs$nc, given, .sTiles_q_seed(seed), cores, ordering)
}

.sTiles_qsample_many <- function(n, Qs, b, mu, constr, seed, cores, ordering) {
    ng <- length(Qs)
    if (ng < 1L) stop("Q is an empty list", call. = FALSE)
    qs <- lapply(seq_len(ng), function(k) .sTiles_q_triplets(Qs[[k]], sprintf("Q[[%d]]", k)))
    q <- qs[[1L]]
    for (k in seq_len(ng))
        if (qs[[k]]$n != q$n || !identical(qs[[k]]$i, q$i) || !identical(qs[[k]]$j, q$j))
            stop("the matrices in Q must share one sparsity pattern (Q[[", k, "]] differs)", call. = FALSE)
    if (length(n) != 1L && length(n) != ng) stop("n must have length 1 or ", ng, call. = FALSE)
    ns <- vapply(rep_len(n, ng), .sTiles_q_whole, integer(1), what = "n")
    per <- function(x, what) {
        if (is.null(x)) return(NULL)
        if (!is.list(x) || length(x) != ng) stop(what, " must be NULL or a list of ", ng, call. = FALSE)
        if (all(vapply(x, is.null, logical(1)))) return(NULL)
        vapply(seq_len(ng), function(k) {
            if (is.null(x[[k]])) rep(0, q$n) else .sTiles_q_vector(x[[k]], q$n, sprintf("%s[[%d]]", what, k))
        }, numeric(q$n))
    }
    cs <- .sTiles_q_constr(constr, q$n)
    V <- vapply(qs, function(t) t$x, numeric(length(q$x)))
    res <- .sTiles_q_call("sTiles_qsample_many_R", q$n, q$i, q$j, matrix(V, ncol = ng), ns,
                          per(b, "b"), per(mu, "mu"), cs$A, cs$e, cs$nc, .sTiles_q_seed(seed),
                          cores, ordering)
    # doubles: n x samples can pass 2^31
    ends <- cumsum(as.double(ns)); starts <- ends - ns
    lapply(seq_len(ng), function(k) {
        list(sample = matrix(res$sample[(starts[k] * q$n + 1):(ends[k] * q$n)], nrow = q$n),
             logdens = res$logdens[(starts[k] + 1):ends[k]],
             mean = res$mean[, k])
    })
}

#' Log determinants of a sparse symmetric positive definite matrix
#'
#' `log|Q + d I|` for each value in `d`; the ordering and the symbolic
#' analysis are done once for all of them. With constraints `A x = e` it
#' returns `log|Q_d| + log|A Q_d^-1 A^T| - log|A A^T|`, the log of the product
#' of the nonzero eigenvalues of the precision of `x` given the constraints.
#'
#' @inheritParams sTiles_qinv
#' @param d Values added to the diagonal of `Q`.
#' @return A numeric vector, one value per entry of `d`.
#' @details With linearly dependent constraints `log|A A^T|` is not defined,
#'   the values are determined only up to a constant, and a warning says so.
#' @examples
#' if (sTiles_available()) {
#'   Q <- Matrix::bandSparse(100, k = c(0, 1),
#'                           diagonals = list(rep(4, 100), rep(-1, 99)),
#'                           symmetric = TRUE)
#'   sTiles_qlogdet(Q, d = c(0, 1, 10))
#' }
#' @export
sTiles_qlogdet <- function(Q, d = 0, constr = NULL, cores = 1L, ordering = 9L) {
    q <- .sTiles_q_triplets(Q)
    cs <- .sTiles_q_constr(constr, q$n)
    d <- as.double(d)
    if (!all(is.finite(d))) stop("d has NA or infinite values", call. = FALSE)
    .sTiles_q_call("sTiles_qlogdet_R", q$n, q$i, q$j, q$x, d, cs$A, cs$nc,
                   .sTiles_q_cores(cores), .sTiles_q_ordering(ordering))$x
}

#' The fill-reducing ordering of a sparse symmetric matrix
#'
#' The permutation sTiles uses for the Cholesky factorization of `Q`. Only the
#' sparsity pattern matters.
#'
#' @inheritParams sTiles_qsolve
#' @return A list, indices 1-based: `perm` (`perm[old] = new`), `iperm`
#'   (`iperm[new] = old`, so `Q[iperm, iperm]` is the reordered matrix) and
#'   `name`, the ordering used.
#' @seealso [sTiles_ordering()], the ordering sTiles' own bake-off picks.
#' @examples
#' if (sTiles_available()) {
#'   Q <- Matrix::bandSparse(100, k = c(0, 1),
#'                           diagonals = list(rep(4, 100), rep(-1, 99)),
#'                           symmetric = TRUE)
#'   r <- sTiles_qreordering(Q, ordering = 6)
#'   r$name
#' }
#' @export
sTiles_qreordering <- function(Q, ordering = 9L, cores = 1L) {
    q <- .sTiles_q_triplets(Q)
    .sTiles_q_call("sTiles_qreordering_R", q$n, q$i, q$j, .sTiles_q_cores(cores),
                   .sTiles_q_ordering(ordering))
}
