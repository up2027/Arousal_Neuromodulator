# Mediation models: arousal -> event measure -> recall.
# Input:
#   output/mechanisms_*.tsv (07)
#   output/events_, recall_*.tsv (03)
# Output: output/mech_models_quick*.tsv
# Run:    Rscript 08_mediation_models.R quick [dur] [behav]


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
args  <- commandArgs(trailingOnly = TRUE)
DUR   <- "dur" %in% args
BEHAV <- "behav" %in% args
COV   <- if (DUR) " + duration" else ""
DIR   <- "output"
AROUSAL <- if (BEHAV) "arousal_behav" else "arousal_llm"
zs <- function(x) as.numeric(scale(x))
set.seed(1)

load_ds <- function(ds) {
  f <- file.path(DIR, sprintf("mechanisms_%s.tsv", ds))
  if (!file.exists(f)) return(NULL)
  m  <- read.delim(f)
  ev <- read.delim(file.path(DIR, sprintf("events_%s.tsv", ds)))
  rc <- read.delim(file.path(DIR, sprintf("recall_%s.tsv", ds)))
  d <- m %>% inner_join(rc, by = c("sub", "event")) %>%
       inner_join(ev %>% select(event, arousal_llm, arousal_behav, duration_tr), by = "event")
  d$arousal  <- if (all(is.na(d[[AROUSAL]]))) NA_real_ else zs(d[[AROUSAL]])
  d$recall   <- zs(d$recall_fidelity)
  d$duration <- zs(d$duration_tr)
  d$subj     <- factor(d$sub)
  cat(sprintf("%s: %d subjects, %d events, %d rows; arousal %s\n", ds, n_distinct(d$sub),
              n_distinct(d$event), nrow(d), ifelse(all(is.na(d$arousal)), "MISSING", AROUSAL)))
  d
}

mechs_of <- function(d) setdiff(names(d)[sapply(d, is.numeric)],
  c("event", "n_tr", "recalled", "recall_fidelity", "arousal_llm", "arousal_behav",
    "duration_tr", "arousal", "recall", "duration"))

fit <- function(form, d) {
  f <- if (n_distinct(d$subj) > 1) lmer(as.formula(paste(form, "+ (1|subj)")), data = d)
       else lm(as.formula(form), data = d)
  summary(f)$coefficients
}
est <- function(cf, t) c(b = cf[t, 1], se = cf[t, 2])
ci  <- function(e) sprintf("%.3f [%.3f, %.3f]", e[1], e[1] - 1.96 * e[2], e[1] + 1.96 * e[2])

out <- list()
for (ds in c("sherlock", "filmfest")) {
  d0 <- load_ds(ds)
  if (is.null(d0)) next
  has_ar <- !all(is.na(d0$arousal))
  if (has_ar) {
    cc <- est(fit(paste0("recall ~ arousal", COV), d0), "arousal")
    cat(sprintf("  total arousal -> recall (c): %s\n", ci(cc)))
  }
  for (m in mechs_of(d0)) {
    d <- d0[!is.na(d0[[m]]), ]
    if (nrow(d) < 30 || sd(d[[m]]) == 0) next
    d$M <- zs(d[[m]])
    r <- data.frame(set = ds, mechanism = m, n = nrow(d))
    bo <- est(fit(paste0("recall ~ M", COV), d), "M")
    r$b_only <- ci(bo)
    if (has_ar) {
      a <- est(fit(paste0("M ~ arousal", COV), d), "arousal")
      b <- est(fit(paste0("recall ~ arousal + M", COV), d), "M")
      ab <- rnorm(5000, a[1], a[2]) * rnorm(5000, b[1], b[2])
      r$a_arousal_to_M <- ci(a)
      r$b_M_to_recall  <- ci(b)
      r$indirect <- sprintf("%.4f [%.4f, %.4f]", a[1] * b[1], quantile(ab, .025), quantile(ab, .975))
    }
    out[[length(out) + 1]] <- r
  }
}
res <- bind_rows(out)
f <- file.path(DIR, paste0("mech_models_quick", ifelse(BEHAV, "_behav", ""), ifelse(DUR, "_dur", ""), ".tsv"))
write.table(res, f, sep = "\t", row.names = FALSE, quote = FALSE)
options(width = 200)
print(res, row.names = FALSE)
cat("Saved", f, "\n")
