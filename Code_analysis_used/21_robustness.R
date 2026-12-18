# Robustness of the mediation results across smoothing, windows and arousal measures.
# Input:
#   output/mechanisms_*, integration_*, events_*, recall_*, cpm_events_filmfest.tsv (03, 04, 07, 14, 23)
# Output: output/robustness_lme4.tsv, robustness_brms.tsv
# Run:    Rscript 21_robustness.R [quick]


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
args  <- commandArgs(trailingOnly = TRUE)
QUICK <- "quick" %in% args
DIR   <- Sys.getenv("RESULTS_DIR", "output")
FAIR  <- c("Pupil_Rest", "EEG_Rest", "Pupil_Story")
zs  <- function(x) as.numeric(scale(x))
loo <- function(x, g) { s <- ave(x, g, FUN = function(v) sum(v, na.rm = TRUE)); n <- ave(!is.na(x), g, FUN = sum)
                        (s - ifelse(is.na(x), 0, x)) / (n - !is.na(x)) }
rd  <- function(f) { p <- file.path(DIR, f); if (file.exists(p)) read.delim(p) else NULL }
set.seed(1)
options(width = 220)

VARIANTS <- list(
  main    = c(mech = "",        integ = "_win",    recall = ""),
  isc_win = c(mech = "_win",    integ = "_win",    recall = ""),
  use     = c(mech = "",        integ = "_win",    recall = "_use"),
  s5      = c(mech = "_s5",     integ = "_s5_win", recall = ""),
  s5_win  = c(mech = "_s5_win", integ = "_s5_win", recall = ""))
MEDS <- c("BT", "ISC_cortex", "ISC_SalVentAttn", "stab_cortex")

cpm_ff <- function() {
  cp <- rd("cpm_events_filmfest.tsv")
  if (is.null(cp)) return(NULL)
  for (m in FAIR) cp[[m]] <- ave(cp[[m]], cp$sub, FUN = zs)
  cp$fair3_ind <- rowMeans(cp[, FAIR])
  cp$fair3_grp <- loo(cp$fair3_ind, cp$event)
  cp %>% select(sub, event, fair3_grp)
}
CPM <- cpm_ff()

build <- function(v, ds, A, M) {
  f  <- VARIANTS[[v]]
  ev <- rd(sprintf("events_%s.tsv", ds))
  rc <- rd(sprintf("recall_%s%s.tsv", ds, f["recall"]))
  src <- if (M == "BT") rd(sprintf("integration_%s_thr015%s.tsv", ds, f["integ"])) else
                        rd(sprintf("mechanisms_%s%s.tsv", ds, f["mech"]))
  if (is.null(ev) || is.null(rc) || is.null(src)) return(NULL)
  if (M == "BT") src$BT <- src$PC_avg
  d <- src %>% select(sub, event, M = all_of(M)) %>%
       inner_join(rc %>% select(sub, event, recall_fidelity), by = c("sub", "event")) %>%
       inner_join(ev %>% select(event, duration_tr, arousal_behav, arousal_llm), by = "event")
  if (A == "fair3_grp") {
    if (is.null(CPM)) return(NULL)
    d <- d %>% inner_join(CPM, by = c("sub", "event")) %>% mutate(A = fair3_grp)
  } else d$A <- d[[A]]
  d <- d[complete.cases(d[, c("M", "A", "recall_fidelity", "duration_tr")]), ]
  if (nrow(d) < 50) return(NULL)
  data.frame(A = zs(d$A), M = zs(d$M), recall = zs(d$recall_fidelity), duration = zs(d$duration_tr),
             subj = factor(d$sub), event = d$event)
}

SETS <- list()
for (v in names(VARIANTS)) {
  for (sa in list(c("sherlock", "arousal_behav"), c("sherlock", "arousal_llm"), c("filmfest", "fair3_grp")))
    for (M in MEDS) {
      if (M == "BT" && v %in% c("isc_win", "s5_win")) next
      d <- build(v, sa[1], sa[2], M)
      if (is.null(d)) next
      SETS[[length(SETS) + 1]] <- list(variant = v, dataset = sa[1], arousal = sa[2], mediator = M, d = d)
    }
}
have <- unique(sapply(SETS, `[[`, "variant"))
cat("Variants found:", paste(have, collapse = ", "), "\n")
miss <- setdiff(names(VARIANTS), have)
if (length(miss)) cat("Variants skipped (input files missing):", paste(miss, collapse = ", "), "\n")

cf <- function(form, d, t) {
  s <- summary(suppressMessages(lmer(as.formula(paste(form, "+ (1|subj)")), data = d)))$coefficients
  c(s[t, 1], s[t, 2])
}
fmt <- function(e) sprintf("%.3f [%.3f, %.3f]", e[1], e[1] - 1.96 * e[2], e[1] + 1.96 * e[2])
pz  <- function(e) signif(2 * pnorm(-abs(e[1] / e[2])), 2)
rows <- list()
for (S in SETS) {
  d <- S$d
  cc <- cf("recall ~ A + duration", d, "A")
  a  <- cf("M ~ A + duration", d, "A")
  b  <- cf("recall ~ A + M + duration", d, "M")
  ab <- rnorm(20000, a[1], a[2]) * rnorm(20000, b[1], b[2])
  rows[[length(rows) + 1]] <- data.frame(variant = S$variant, dataset = S$dataset, arousal = S$arousal,
    mediator = S$mediator, n_sub = n_distinct(d$subj), n_ev = n_distinct(d$event), n = nrow(d),
    total_c = fmt(cc), p_c = pz(cc), a = fmt(a), p_a = pz(a), b = fmt(b), p_b = pz(b),
    indirect = sprintf("%.4f [%.4f, %.4f]", a[1] * b[1], quantile(ab, .025), quantile(ab, .975)),
    p_ind = signif(2 * min(mean(ab > 0), mean(ab < 0)), 2))
}
r1 <- bind_rows(rows)
cat("\nArousal -> M -> recall (lme4, event length controlled; indirect CI from 20000 Monte Carlo draws):\n")
for (ds in unique(r1$dataset)) for (A in unique(r1$arousal[r1$dataset == ds])) {
  cat(sprintf("\n--- %s, %s ---\n", ds, A))
  print(r1 %>% filter(dataset == ds, arousal == A) %>%
          select(mediator, variant, n_sub, n_ev, n, total_c, a, p_a, b, p_b, indirect, p_ind) %>%
          arrange(mediator, match(variant, names(VARIANTS))), row.names = FALSE)
}
write.table(r1, file.path(DIR, "robustness_lme4.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("\nSaved robustness_lme4.tsv\n")
if (QUICK) quit(save = "no")

suppressPackageStartupMessages({ library(brms); library(bayestestR) })
prior <- c(prior(normal(0, 1), class = Intercept), prior(normal(0, 1), class = b),
           prior(exponential(1), class = sd), prior(exponential(1), class = sigma))
d0 <- SETS[[1]]$d
mk <- function(form) brm(as.formula(form), data = d0, prior = prior, control = list(adapt_delta = 0.95),
                         chains = 4, cores = 4, iter = 4000, warmup = 1000, seed = 123, refresh = 0)
cat("\nCompiling the 3 brms models once ...\n")
TPL <- list(c = mk("recall ~ A + duration + (1|subj)"),
            a = mk("M ~ A + duration + (1|subj)"),
            b = mk("recall ~ A + M + duration + (1|subj)"))
fitb <- function(k, d) suppressMessages(update(TPL[[k]], newdata = d, recompile = FALSE, refresh = 0, seed = 123))
post <- function(fit, t) as.data.frame(fit)[[paste0("b_", t)]]
add <- function(S, path, x) {
  h <- hdi(x, ci = 0.95)
  data.frame(variant = S$variant, dataset = S$dataset, arousal = S$arousal, mediator = S$mediator, path = path,
             estimate = mean(x), lower95 = h$CI_low, upper95 = h$CI_high, p_gt0 = mean(x > 0))
}
keep <- Filter(function(S) S$mediator != "stab_cortex" &&
                 (S$arousal != "arousal_llm" || S$variant == "main"), SETS)
rows <- list(); done_c <- list()
for (i in seq_along(keep)) {
  S <- keep[[i]]; d <- S$d
  cat(sprintf("brms %d/%d: %s %s %s %s\n", i, length(keep), S$variant, S$dataset, S$arousal, S$mediator))
  pa <- post(fitb("a", d), "A")
  fb <- fitb("b", d)
  pb <- post(fb, "M")
  pc <- post(fitb("c", d), "A")
  rows[[length(rows) + 1]] <- add(S, "total c", pc)
  rows[[length(rows) + 1]] <- add(S, "a", pa)
  rows[[length(rows) + 1]] <- add(S, "b", pb)
  rows[[length(rows) + 1]] <- add(S, "direct c'", post(fb, "A"))
  rows[[length(rows) + 1]] <- add(S, "indirect", pa * pb)
}
r2 <- bind_rows(rows)
print(r2 %>% mutate(across(where(is.numeric), ~ round(.x, 4))), row.names = FALSE)
write.table(r2, file.path(DIR, "robustness_brms.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved robustness_brms.tsv\n")
