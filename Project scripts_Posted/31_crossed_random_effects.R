# Models with crossed random effects for viewers and events.
# Input:
#   output/gain_, mechanisms_, events_, recall_, reinstatement_*.tsv (03, 07, 28, 30)
#   output/cpm_events_filmfest.tsv (14)
# Output: output/crossed_re.tsv
# Run:    Rscript 31_crossed_random_effects.R



suppressPackageStartupMessages({ library(dplyr); library(lme4) })
DIR  <- Sys.getenv("RESULTS_DIR", "output")
FAIR <- c("Pupil_Rest", "EEG_Rest", "Pupil_Story")
zs   <- function(x) as.numeric(scale(x))
rdf  <- function(f) { p <- file.path(DIR, f); if (file.exists(p)) read.delim(p) else { cat("  (missing", f, ")\n"); NULL } }
loo  <- function(x, g) { s <- ave(x, g, FUN = function(v) sum(v, na.rm = TRUE)); n <- ave(!is.na(x), g, FUN = sum)
                         (s - ifelse(is.na(x), 0, x)) / (n - !is.na(x)) }
set.seed(34)
options(width = 220)
OUT <- list()

fit1 <- function(d, form, term, re) {
  vars <- all.vars(as.formula(form))
  d <- d[complete.cases(d[, c(vars, "subj", "event")]), ]
  for (v in vars) d[[v]] <- zs(d[[v]])
  f <- as.formula(paste(form, if (re == "subj") "+ (1|subj)" else "+ (1|subj) + (1|event)"))
  m <- tryCatch(suppressMessages(suppressWarnings(lmer(f, data = d))), error = function(e) NULL)
  if (is.null(m)) return(c(NA, NA, NA, nrow(d)))
  s <- summary(m)$coefficients
  c(s[term, 1], s[term, 2], 2 * pnorm(-abs(s[term, 1] / s[term, 2])), nrow(d))
}

run <- function(ds, d, path, form, term) {
  for (re in c("subj", "subj+event")) {
    r <- fit1(d, form, term, re)
    OUT[[length(OUT) + 1]] <<- data.frame(dataset = ds, path = path, model = form, term = term, re = re,
                                          beta = r[1], se = r[2], p = r[3], n = r[4])
  }
}

ind <- function(ds, d, med, re, extra = "") {
  a <- fit1(d, paste0(med, " ~ A + duration", extra), "A", re)
  b <- fit1(d, paste0("recall ~ A + ", med, " + duration", extra), med, re)
  ab <- rnorm(20000, a[1], a[2]) * rnorm(20000, b[1], b[2])
  OUT[[length(OUT) + 1]] <<- data.frame(dataset = ds, path = paste("indirect via", med), model = "a*b (MC 20000)",
                                        term = med, re = re, beta = a[1] * b[1], se = sd(ab),
                                        p = 2 * min(mean(ab > 0), mean(ab < 0)), n = a[4])
}

arousal <- function(ds, ev) {
  if (ds == "sherlock") return(ev %>% transmute(event, A_event = arousal_behav))
  NULL
}

for (ds in c("sherlock", "filmfest")) {
  cat("\n=====", ds, "=====\n")
  ev <- rdf(sprintf("events_%s.tsv", ds)); rc <- rdf(sprintf("recall_%s.tsv", ds))
  if (is.null(ev) || is.null(rc)) next
  base <- rc %>% select(sub, event, recall_fidelity) %>% inner_join(ev %>% select(event, duration_tr, arousal_behav), by = "event")
  if (ds == "sherlock") {
    base$A <- base$arousal_behav
  } else {
    cp <- rdf("cpm_events_filmfest.tsv")
    for (m in FAIR) cp[[m]] <- ave(cp[[m]], cp$sub, FUN = zs)
    cp$ind <- rowMeans(cp[, FAIR]); cp$A <- loo(cp$ind, cp$event)
    base <- base %>% inner_join(cp %>% select(sub, event, A), by = c("sub", "event"))
  }
  base$recall <- base$recall_fidelity; base$duration <- base$duration_tr
  base$subj <- factor(base$sub); base$event <- factor(base$event)
  cat(sprintf("  %d viewers, %d events\n", n_distinct(base$sub), n_distinct(base$event)))

  run(ds, base, "total: arousal -> recall", "recall ~ A + duration", "A")

  for (suf in c("", "_win")) {
    m <- rdf(sprintf("mechanisms_%s%s.tsv", ds, suf)); if (is.null(m)) next
    d <- base %>% inner_join(m %>% select(sub, event, any_of(c("ISC_cortex", "ISC_SalVentAttn"))) %>%
                             mutate(event = factor(event)), by = c("sub", "event"))
    tag <- if (suf == "") "" else " (windows)"
    for (M in intersect(c("ISC_cortex", "ISC_SalVentAttn"), names(d))) {
      run(ds, d, paste0("a: arousal -> ", M, tag), paste(M, "~ A + duration"), "A")
      run(ds, d, paste0("b: ", M, tag, " -> recall"), paste("recall ~ A +", M, "+ duration"), M)
      for (re in c("subj", "subj+event")) ind(paste0(ds, tag), d, M, re)
    }
  }

  g <- rdf(sprintf("gain_%s.tsv", ds))
  if (!is.null(g)) {
    d <- base %>% inner_join(g %>% select(sub, event, any_of(c("shared_var", "own_var", "beta", "own_ac1",
                                                               "self_persist", "input_drive"))) %>%
                             mutate(event = factor(event)), by = c("sub", "event"))
    for (M in intersect(c("shared_var", "own_var", "beta", "own_ac1", "self_persist", "input_drive"), names(d)))
      run(ds, d, paste0("gain: arousal -> ", M), paste(M, "~ A + duration"), "A")
    for (M in intersect(c("input_drive", "beta"), names(d)))
      for (re in c("subj", "subj+event")) ind(ds, d, M, re)
  }

  r <- rdf(sprintf("reinstatement_%s.tsv", ds))
  m <- rdf(sprintf("mechanisms_%s.tsv", ds))
  if (!is.null(r) && !is.null(m) && "ers_cortex" %in% names(r)) {
    d <- base %>% inner_join(r %>% select(sub, event, ers_cortex, recall_len) %>% mutate(event = factor(event)),
                             by = c("sub", "event")) %>%
         inner_join(m %>% select(sub, event, ISC_cortex) %>% mutate(event = factor(event)), by = c("sub", "event"))
    run(ds, d, "replay: ISC -> reinstatement", "ers_cortex ~ ISC_cortex + A + duration + recall_len", "ISC_cortex")
    run(ds, d, "replay: reinstatement -> recall", "recall ~ ers_cortex + A + duration + recall_len", "ers_cortex")
  }
}

R <- do.call(rbind, OUT)
write.table(R, file.path(DIR, "crossed_re.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
W <- R %>% mutate(est = sprintf("%+.4f (se %.4f, p %.2g)", beta, se, p)) %>%
  select(dataset, path, re, est) %>% tidyr::pivot_wider(names_from = re, values_from = est)
print(as.data.frame(W), right = FALSE, row.names = FALSE)
cat("\nSaved", file.path(DIR, "crossed_re.tsv"), "\n")
