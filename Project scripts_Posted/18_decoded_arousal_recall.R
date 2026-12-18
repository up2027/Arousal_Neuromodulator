# Decoded arousal, ISC and recall (lme4, brms).
# Input:
#   output/cpm_events_*.tsv (14)
#   output/mechanisms_*.tsv (07)
#   output/recall_*.tsv (03)
# Output: output/cpm_recall.tsv, cpm_recall_brms.tsv
# Run:    Rscript 18_decoded_arousal_recall.R [quick]


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
args  <- commandArgs(trailingOnly = TRUE)
QUICK <- "quick" %in% args
DIR   <- Sys.getenv("RESULTS_DIR", "output")
FAIR  <- c("Pupil_Rest", "EEG_Rest", "Pupil_Story")
zs <- function(x) as.numeric(scale(x))
loo <- function(x, g) { s <- ave(x, g, FUN = function(v) sum(v, na.rm = TRUE)); n <- ave(!is.na(x), g, FUN = sum)
                        (s - ifelse(is.na(x), 0, x)) / (n - !is.na(x)) }
set.seed(1)
options(width = 200)

load_ds <- function(ds) {
  cp <- read.delim(file.path(DIR, sprintf("cpm_events_%s.tsv", ds)))
  for (m in FAIR) cp[[m]] <- ave(cp[[m]], cp$sub, FUN = zs)
  cp$fair3_ind <- rowMeans(cp[, FAIR])
  cp$fair3_grp <- loo(cp$fair3_ind, cp$event)
  cp$Pupil_Story_grp <- loo(cp$Pupil_Story, cp$event)
  m  <- read.delim(file.path(DIR, sprintf("mechanisms_%s.tsv", ds)))
  rc <- read.delim(file.path(DIR, sprintf("recall_%s.tsv", ds)))
  ev <- read.delim(file.path(DIR, sprintf("events_%s.tsv", ds)))
  d <- m %>% select(sub, event, ISC_cortex, ISC_SalVentAttn, ISC_Vis, ISC_SomMot) %>%
    inner_join(cp %>% select(sub, event, fair3_grp, fair3_ind, Pupil_Story_grp), by = c("sub", "event")) %>%
    inner_join(rc %>% select(sub, event, recall_fidelity), by = c("sub", "event")) %>%
    inner_join(ev %>% select(event, duration_tr, arousal_behav), by = "event")
  d <- d[complete.cases(d[, c("ISC_cortex", "fair3_grp", "fair3_ind", "recall_fidelity")]), ]
  for (v in c("ISC_cortex", "ISC_SalVentAttn", "ISC_Vis", "ISC_SomMot", "fair3_grp", "fair3_ind",
              "Pupil_Story_grp")) d[[v]] <- zs(d[[v]])
  d$recall <- zs(d$recall_fidelity); d$duration <- zs(d$duration_tr); d$subj <- factor(d$sub); d$ds <- ds
  cat(sprintf("%s: %d subjects, %d events, %d rows\n", ds, n_distinct(d$sub), n_distinct(d$event), nrow(d)))
  if (!all(is.na(d$arousal_behav))) {
    g <- d %>% group_by(event) %>% summarise(cpm = mean(fair3_ind), hum = mean(arousal_behav), len = mean(duration_tr))
    cat(sprintf("  check: event-level r(CPM fair3, human arousal) = %.2f; r with length = %.2f\n",
                cor(g$cpm, g$hum), cor(g$cpm, g$len)))
  } else {
    g <- d %>% group_by(event) %>% summarise(cpm = mean(fair3_ind), len = mean(duration_tr))
    cat(sprintf("  event-level r(CPM fair3, length) = %.2f\n", cor(g$cpm, g$len)))
  }
  d
}

cf <- function(form, d, t) {
  s <- summary(suppressMessages(lmer(as.formula(paste(form, "+ (1|subj)")), data = d)))$coefficients
  c(b = s[t, 1], se = s[t, 2])
}
fmt <- function(e) sprintf("%.3f [%.3f, %.3f]", e[1], e[1] - 1.96 * e[2], e[1] + 1.96 * e[2])
pz  <- function(e) signif(2 * pnorm(-abs(e[1] / e[2])), 2)

D <- list(sherlock = load_ds("sherlock"), filmfest = load_ds("filmfest"))
rows <- list()
for (ds in names(D)) for (A in c("fair3_grp", "fair3_ind", "Pupil_Story_grp")) {
  d <- D[[ds]]
  cc <- cf(paste0("recall ~ ", A, " + duration"), d, A)
  for (M in c("ISC_cortex", "ISC_SalVentAttn")) for (sens in c("", " + ISC_Vis + ISC_SomMot")) {
    if (sens != "" && M == "ISC_cortex") next
    a <- cf(paste0(M, " ~ ", A, sens, " + duration"), d, A)
    b <- cf(paste0("recall ~ ", A, " + ", M, sens, " + duration"), d, M)
    ab <- rnorm(20000, a[1], a[2]) * rnorm(20000, b[1], b[2])
    rows[[length(rows) + 1]] <- data.frame(dataset = ds, arousal = A, ISC = paste0(M, ifelse(sens == "", "", " + sensory")),
      total_c = fmt(cc), p_c = pz(cc), a = fmt(a), p_a = pz(a), b = fmt(b), p_b = pz(b),
      indirect = sprintf("%.4f [%.4f, %.4f]", a[1] * b[1], quantile(ab, .025), quantile(ab, .975)),
      p_ind = signif(2 * min(mean(ab > 0), mean(ab < 0)), 2))
  }
}
r <- bind_rows(rows)
cat("\nCPM arousal -> ISC -> recall (lme4, event length controlled):\n")
print(r, row.names = FALSE)
write.table(r, file.path(DIR, "cpm_recall.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved cpm_recall.tsv\n")
if (QUICK) quit(save = "no")

suppressPackageStartupMessages({ library(brms); library(bayestestR) })
prior <- c(prior(normal(0, 1), class = Intercept), prior(normal(0, 1), class = b),
           prior(exponential(1), class = sd), prior(exponential(1), class = sigma))
fitb <- function(form, d) brm(as.formula(paste(form, "+ (1|subj)")), data = d, prior = prior,
                              control = list(adapt_delta = 0.95), chains = 4, cores = 4,
                              iter = 4000, warmup = 1000, seed = 123, refresh = 0)
post <- function(fit, t) as.data.frame(fit)[[paste0("b_", t)]]
res <- list()
add <- function(ds, M, path, x) {
  h <- hdi(x, ci = 0.95)
  res[[length(res) + 1]] <<- data.frame(dataset = ds, arousal = "fair3_grp", ISC = M, path, estimate = mean(x),
                                         lower95 = h$CI_low, upper95 = h$CI_high, p_gt0 = mean(x > 0))
}
for (ds in names(D)) {
  d <- D[[ds]]
  cat("Fitting", ds, "total effect ...\n")
  add(ds, "-", "total c", post(fitb("recall ~ fair3_grp + duration", d), "fair3_grp"))
  for (M in c("ISC_cortex", "ISC_SalVentAttn")) {
    cat("Fitting", ds, M, "...\n")
    pa <- post(fitb(paste0(M, " ~ fair3_grp + duration"), d), "fair3_grp")
    pb <- post(fitb(paste0("recall ~ fair3_grp + ", M, " + duration"), d), M)
    add(ds, M, "a", pa); add(ds, M, "b", pb); add(ds, M, "indirect", pa * pb)
  }
}
rb <- bind_rows(res)
print(rb, digits = 3, row.names = FALSE)
write.table(rb, file.path(DIR, "cpm_recall_brms.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved cpm_recall_brms.tsv\n")
