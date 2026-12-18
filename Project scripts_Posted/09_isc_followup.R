# ISC mediation with FDR correction, sensory ISC control and brms.
# Input:
#   output/mechanisms_*.tsv (07)
#   output/events_, recall_*.tsv (03)
# Output: output/isc_followup_fdr.tsv, isc_followup_sensory.tsv, isc_followup_brms.tsv
# Run:    Rscript 09_isc_followup.R [quick]


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
args  <- commandArgs(trailingOnly = TRUE)
QUICK <- "quick" %in% args
DIR   <- "output"
zs <- function(x) as.numeric(scale(x))
set.seed(1)
options(width = 200)

load_ds <- function(ds) {
  m  <- read.delim(file.path(DIR, sprintf("mechanisms_%s.tsv", ds)))
  ev <- read.delim(file.path(DIR, sprintf("events_%s.tsv", ds)))
  rc <- read.delim(file.path(DIR, sprintf("recall_%s.tsv", ds)))
  d <- m %>% inner_join(rc, by = c("sub", "event")) %>%
       inner_join(ev %>% select(event, arousal_behav, duration_tr), by = "event")
  d$arousal  <- if (all(is.na(d$arousal_behav))) NA_real_ else zs(d$arousal_behav)
  d$recall   <- zs(d$recall_fidelity)
  d$duration <- zs(d$duration_tr)
  d$subj     <- factor(d$sub)
  d
}
sh <- load_ds("sherlock")
ff <- load_ds("filmfest")
MECHS <- setdiff(names(sh)[sapply(sh, is.numeric)],
  c("event", "n_tr", "recalled", "recall_fidelity", "arousal_behav", "duration_tr",
    "arousal", "recall", "duration"))
for (m in MECHS) { sh[[m]] <- zs(sh[[m]]); ff[[m]] <- zs(ff[[m]]) }

cf <- function(form, d, t) {
  s <- summary(lmer(as.formula(paste(form, "+ (1|subj)")), data = d))$coefficients
  c(b = s[t, 1], se = s[t, 2], p = 2 * pnorm(-abs(s[t, 1] / s[t, 2])))
}
fmt <- function(e) sprintf("%.3f [%.3f, %.3f]", e[1], e[1] - 1.96 * e[2], e[1] + 1.96 * e[2])
mc_ind <- function(a, b) {
  ab <- rnorm(20000, a[1], a[2]) * rnorm(20000, b[1], b[2])
  c(est = unname(a[1] * b[1]), lo = unname(quantile(ab, .025)), hi = unname(quantile(ab, .975)),
    p = 2 * min(mean(ab > 0), mean(ab < 0)))
}

cat("\n===== Part 1: all 17 measures, BH-FDR corrected (human arousal, length controlled) =====\n")
rows <- list()
for (m in MECHS) {
  d <- sh[!is.na(sh[[m]]), ]
  a <- cf(paste(m, "~ arousal + duration"), d, "arousal")
  b <- cf(paste("recall ~ arousal +", m, "+ duration"), d, m)
  ind <- mc_ind(a, b)
  df <- ff[!is.na(ff[[m]]), ]
  f <- cf(paste("recall ~", m, "+ duration"), df, m)
  rows[[m]] <- data.frame(mechanism = m, a = fmt(a), p_a = a["p"], b = fmt(b), p_b = b["p"],
                          indirect = sprintf("%.4f [%.4f, %.4f]", ind["est"], ind["lo"], ind["hi"]),
                          p_ind = ind["p"], ff_b = fmt(f), p_ff = f["p"])
}
r1 <- bind_rows(rows)
for (p in c("p_a", "p_b", "p_ind", "p_ff")) r1[[paste0("q", substring(p, 2))]] <- p.adjust(r1[[p]], "BH")
r1 <- r1 %>% mutate(across(starts_with("p_") | starts_with("q_"), ~ signif(.x, 2)))
print(r1 %>% select(mechanism, a, q_a, b, q_b, indirect, p_ind, q_ind, ff_b, q_ff), row.names = FALSE)
write.table(r1, file.path(DIR, "isc_followup_fdr.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("q = FDR-corrected p. Indirect p from 20000 Monte Carlo draws.\n")

cat("\n===== Part 2: controlling visual + somatomotor/auditory ISC =====\n")
SENS <- " + ISC_Vis + ISC_SomMot"
rows <- list()
for (m in c("ISC_cortex", "ISC_SalVentAttn", "ISC_DorsAttn", "ISC_Cont", "ISC_Default", "ISC_hipp")) {
  a <- cf(paste(m, "~ arousal + duration", SENS), sh, "arousal")
  b <- cf(paste("recall ~ arousal +", m, "+ duration", SENS), sh, m)
  ind <- mc_ind(a, b)
  f <- cf(paste("recall ~", m, "+ duration", SENS), ff, m)
  rows[[m]] <- data.frame(mechanism = m, a = fmt(a), b = fmt(b),
                          indirect = sprintf("%.4f [%.4f, %.4f]", ind["est"], ind["lo"], ind["hi"]),
                          ff_b = fmt(f))
}
r2 <- bind_rows(rows)
print(r2, row.names = FALSE)
write.table(r2, file.path(DIR, "isc_followup_sensory.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Correlation of ISC_cortex with ISC_Vis / ISC_SomMot (Sherlock):",
    round(cor(sh$ISC_cortex, sh$ISC_Vis), 2), "/", round(cor(sh$ISC_cortex, sh$ISC_SomMot), 2), "\n")

if (QUICK) quit(save = "no")

cat("\n===== Part 3: brms mediation (Park's priors) =====\n")
suppressPackageStartupMessages({ library(brms); library(bayestestR) })
prior <- c(prior(normal(0, 1), class = Intercept), prior(normal(0, 1), class = b),
           prior(exponential(1), class = sd), prior(exponential(1), class = sigma))
fitb <- function(form, d) brm(as.formula(paste(form, "+ (1|subj)")), data = d, prior = prior,
                              control = list(adapt_delta = 0.95), chains = 4, cores = 4,
                              iter = 4000, warmup = 1000, seed = 123, refresh = 0)
post <- function(fit, t) as.data.frame(fit)[[paste0("b_", t)]]
res <- list()
add <- function(model, term, x) {
  h <- hdi(x, ci = 0.95)
  res[[length(res) + 1]] <<- data.frame(model, term, estimate = mean(x), lower95 = h$CI_low,
                                         upper95 = h$CI_high, p_gt0 = mean(x > 0))
}
add("sherlock: recall ~ arousal + duration (total c)", "arousal",
    post(fitb("recall ~ arousal + duration", sh), "arousal"))
for (m in c("ISC_cortex", "ISC_SalVentAttn")) {
  for (cov in c("", SENS)) {
    lab <- paste0(m, ifelse(cov == "", "", " + sensory ISC"))
    cat("Fitting", lab, "...\n")
    pa <- post(fitb(paste(m, "~ arousal + duration", cov), sh), "arousal")
    pb <- post(fitb(paste("recall ~ arousal +", m, "+ duration", cov), sh), m)
    add(paste("sherlock a:", lab), "arousal", pa)
    add(paste("sherlock b:", lab), m, pb)
    add(paste("sherlock indirect:", lab), "a*b", pa * pb)
  }
  add(paste("filmfest: recall ~", m, "+ duration"), m, post(fitb(paste("recall ~", m, "+ duration"), ff), m))
}
r3 <- bind_rows(res)
print(r3, digits = 3, row.names = FALSE)
write.table(r3, file.path(DIR, "isc_followup_brms.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved isc_followup_fdr.tsv, isc_followup_sensory.tsv, isc_followup_brms.tsv in", DIR, "\n")
