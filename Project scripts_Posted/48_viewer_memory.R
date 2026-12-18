# Viewer-level measures and each viewer's own recall.
# Input:
#   output/gain_, recall_, mechanisms_*.tsv (03, 07, 28)
#   output/cpm_events_*.tsv (14)
# Output: output/person_memory.tsv
# Run:    Rscript 48_viewer_memory.R


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
DIR  <- Sys.getenv("RESULTS_DIR", path.expand("output"))
FAIR <- c("Pupil_Rest", "EEG_Rest", "Pupil_Story")
MEAS <- c("ISC_cortex", "own_var", "own_ac1", "self_persist", "shared_var", "ISC_hipp")
zs   <- function(x) as.numeric(scale(x))
loo  <- function(x, g) { s <- ave(x, g, FUN = function(v) sum(v, na.rm = TRUE)); n <- ave(!is.na(x), g, FUN = sum)
                         (s - ifelse(is.na(x), 0, x)) / (n - !is.na(x)) }
cw   <- function(x, g) x - ave(x, g, FUN = function(v) mean(v, na.rm = TRUE))
two  <- function(x, g1, g2, it = 20) { y <- x; for (i in 1:it) { y <- cw(y, g1); y <- cw(y, g2) }; y }
options(width = 220, warn = -1)
OUT <- list()

fit <- function(d, y, xs, fam = "gaussian", re = "(1|subj) + (1|event)") {
  vars <- c(y, xs)
  d <- d[complete.cases(d[, c(vars, "subj", "event")]), ]
  if (nrow(d) < 30) return(NULL)
  for (v in xs) d[[v]] <- zs(d[[v]])
  if (fam == "gaussian") d[[y]] <- zs(d[[y]])
  extra <- if ("dataset" %in% names(d) && length(unique(d$dataset)) > 1) " + dataset" else ""
  form <- as.formula(paste(y, "~", paste(xs, collapse = " + "), extra, "+", re))
  m <- tryCatch(suppressMessages(if (fam == "gaussian") lmer(form, data = d) else
                  glmer(form, data = d, family = binomial, control = glmerControl(optimizer = "bobyqa"))),
                error = function(e) NULL)
  if (is.null(m)) return(NULL)
  s <- summary(m)$coefficients
  list(s = s, n = nrow(d), nsub = length(unique(d$subj)), nev = length(unique(d$event)))
}
add <- function(ds, part, y, xs, r, fam) {
  if (is.null(r)) { cat(sprintf("  %-9s %-34s %-48s FAILED\n", ds, y, paste(xs, collapse = "+"))); return() }
  for (x in xs) {
    b <- r$s[x, 1]; se <- r$s[x, 2]; p <- 2 * pnorm(-abs(b / se))
    OUT[[length(OUT) + 1]] <<- data.frame(dataset = ds, part = part, outcome = y, family = fam, term = x,
      model = paste(xs, collapse = "+"), beta = b, se = se, p = p, n = r$n, n_viewers = r$nsub, n_events = r$nev)
    cat(sprintf("  %-9s %-28s %-10s %-44s b=%7.3f se=%.3f p=%.3g n=%d\n", ds, y, fam, x, b, se, p, r$n))
  }
}

load_ds <- function(ds) {
  g  <- read.delim(file.path(DIR, sprintf("gain_%s.tsv", ds)))
  rc <- read.delim(file.path(DIR, sprintf("recall_%s.tsv", ds)))
  mc <- read.delim(file.path(DIR, sprintf("mechanisms_%s.tsv", ds)))
  cp <- read.delim(file.path(DIR, sprintf("cpm_events_%s.tsv", ds)))
  d <- g %>% select(sub, event, any_of(c("own_var", "own_ac1", "self_persist", "shared_var"))) %>%
    inner_join(rc %>% select(sub, event, recalled, recall_fidelity), by = c("sub", "event")) %>%
    left_join(mc %>% select(sub, event, any_of(c("ISC_cortex", "ISC_hipp"))), by = c("sub", "event"))
  for (k in FAIR) cp[[k]] <- ave(cp[[k]], cp$sub, FUN = zs)
  cp$ind <- rowMeans(cp[, FAIR])
  d <- d %>% left_join(cp %>% select(sub, event, ind), by = c("sub", "event"))
  d$ind_dev <- d$ind - loo(d$ind, d$event)
  d$fid_recalled <- ifelse(d$recalled == 1, d$recall_fidelity, NA)
  for (m in intersect(MEAS, names(d))) {
    d[[paste0(m, "_w")]]  <- cw(d[[m]], d$event)
    d[[paste0(m, "_ws")]] <- two(d[[m]], d$event, d$sub)
  }
  d$ind_dev_ws <- two(d$ind_dev, d$event, d$sub)
  d$dataset <- ds
  d$subj <- factor(paste(ds, d$sub)); d$event <- factor(paste(ds, d$event))
  cat(sprintf("\n%s: %d viewers, %d events, %d rows; recalled %.2f; mean fidelity %.3f; ind_dev SD %.3f\n",
              ds, n_distinct(d$sub), n_distinct(d$event), nrow(d), mean(d$recalled, na.rm = TRUE),
              mean(d$recall_fidelity, na.rm = TRUE), sd(d$ind_dev, na.rm = TRUE)))
  d
}

D <- list(sherlock = load_ds("sherlock"), filmfest = load_ds("filmfest"))
common <- Reduce(intersect, lapply(D, names))
D$pooled <- bind_rows(lapply(D[c("sherlock", "filmfest")], function(x) x[, common]))

OUTC <- list(c("recall_fidelity", "gaussian"), c("recalled", "binomial"), c("fid_recalled", "gaussian"))
for (ds in names(D)) {
  d <- D[[ds]]
  cat(sprintf("\n===== %s =====\n-- Analysis 1: own brain measure -> own recall\n", toupper(ds)))
  for (o in OUTC) for (m in intersect(MEAS, names(d))) for (suf in c("_w", "_ws")) {
    x <- paste0(m, suf); add(ds, "1 own measure -> own recall", o[1], x, fit(d, o[1], x, o[2]), o[2])
  }
  cat("-- Analysis 2: individual arousal -> own recall\n")
  for (o in OUTC) for (x in c("ind_dev", "ind_dev_ws")) add(ds, "2 individual arousal -> own recall", o[1], x,
                                                            fit(d, o[1], x, o[2]), o[2])
  cat("-- Analysis 2: individual arousal -> own brain measure (SECONDARY; same fMRI signal)\n")
  for (m in c("own_var_w", "ISC_cortex_w", "own_ac1_w", "self_persist_w"))
    add(ds, "2 individual arousal -> own measure", m, "ind_dev", fit(d, m, "ind_dev"), "gaussian")
  cat("-- Analysis 2: does the brain measure carry the individual-arousal link to recall?\n")
  add(ds, "2 recall ~ ind_dev + brain", "recall_fidelity", c("ind_dev", "own_var_w", "ISC_cortex_w"),
      fit(d, "recall_fidelity", c("ind_dev", "own_var_w", "ISC_cortex_w")), "gaussian")
}
R <- do.call(rbind, OUT)
write.table(R, file.path(DIR, "person_memory.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat(sprintf("\nSaved %s (%d rows)\n", file.path(DIR, "person_memory.tsv"), nrow(R)))
