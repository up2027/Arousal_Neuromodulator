# ISC mediation with film features as covariates.
# Input:
#   output/features_sherlock_events.tsv, mechanisms_stimres_sherlock.tsv (11)
#   output/events_, recall_sherlock.tsv (03)
# Output: output/isc_stimcontrol.tsv, isc_stimcontrol_brms.tsv
# Run:    Rscript 12_isc_stimulus_control.R [quick]


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
args  <- commandArgs(trailingOnly = TRUE)
QUICK <- "quick" %in% args
DIR   <- "output"
zs <- function(x) as.numeric(scale(x))
set.seed(1)
options(width = 200)

m  <- read.delim(file.path(DIR, "mechanisms_stimres_sherlock.tsv"))
fe <- read.delim(file.path(DIR, "features_sherlock_events.tsv"), check.names = FALSE)
names(fe) <- make.names(names(fe))
ev <- read.delim(file.path(DIR, "events_sherlock.tsv"))
rc <- read.delim(file.path(DIR, "recall_sherlock.tsv"))
d <- m %>% inner_join(rc, by = c("sub", "event")) %>% inner_join(fe, by = "event") %>%
     inner_join(ev %>% select(event, arousal_behav, duration_tr), by = "event")
d$arousal <- zs(d$arousal_behav); d$recall <- zs(d$recall_fidelity); d$duration <- zs(d$duration_tr)
d$subj <- factor(d$sub)
FEAT <- intersect(c("rms", "mfcc_0", "brightness", "shot_change", "any_faces", "speech"), names(d))
cat("Event-level feature covariates:", paste(FEAT, collapse = ", "), "\n")
for (v in c(FEAT, grep("^ISC_", names(d), value = TRUE))) d[[v]] <- zs(d[[v]])
cat(sprintf("Sherlock Part 1: %d subjects, %d events, %d rows\n", n_distinct(d$sub), n_distinct(d$event), nrow(d)))

cf <- function(form, t) {
  s <- summary(lmer(as.formula(paste(form, "+ (1|subj)")), data = d))$coefficients
  c(b = s[t, 1], se = s[t, 2])
}
fmt <- function(e) sprintf("%.3f [%.3f, %.3f]", e[1], e[1] - 1.96 * e[2], e[1] + 1.96 * e[2])
FC <- paste(" +", paste(FEAT, collapse = " + "))

cc <- cf("recall ~ arousal + duration", "arousal")
cat("Total arousal -> recall (Part 1):", fmt(cc), "\n")
cc2 <- cf(paste0("recall ~ arousal + duration", FC), "arousal")
cat("Total arousal -> recall (Part 1, + features):", fmt(cc2), "\n")
cat("Arousal vs features (event level, r):\n")
evl <- d %>% distinct(event, .keep_all = TRUE)
print(round(cor(evl$arousal_behav, evl[, FEAT]), 2))

rows <- list()
for (g in c("cortex", "SalVentAttn", "Default")) {
  for (ver in c("raw", "+feat", "resid")) {
    M <- paste0("ISC_", g, ifelse(ver == "resid", "_res", "_raw"))
    cov <- ifelse(ver == "+feat", FC, "")
    a <- cf(paste0(M, " ~ arousal + duration", cov), "arousal")
    b <- cf(paste0("recall ~ arousal + ", M, " + duration", cov), M)
    ab <- rnorm(20000, a[1], a[2]) * rnorm(20000, b[1], b[2])
    rows[[length(rows) + 1]] <- data.frame(ISC = g, version = ver, a = fmt(a), b = fmt(b),
      indirect = sprintf("%.4f [%.4f, %.4f]", a[1] * b[1], quantile(ab, .025), quantile(ab, .975)),
      p_ind = signif(2 * min(mean(ab > 0), mean(ab < 0)), 2))
  }
}
r <- bind_rows(rows)
print(r, row.names = FALSE)
write.table(r, file.path(DIR, "isc_stimcontrol.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved isc_stimcontrol.tsv\n")
if (QUICK) quit(save = "no")

suppressPackageStartupMessages({ library(brms); library(bayestestR) })
prior <- c(prior(normal(0, 1), class = Intercept), prior(normal(0, 1), class = b),
           prior(exponential(1), class = sd), prior(exponential(1), class = sigma))
fitb <- function(form) brm(as.formula(paste(form, "+ (1|subj)")), data = d, prior = prior,
                           control = list(adapt_delta = 0.95), chains = 4, cores = 4,
                           iter = 4000, warmup = 1000, seed = 123, refresh = 0)
post <- function(fit, t) as.data.frame(fit)[[paste0("b_", t)]]
res <- list()
for (g in c("cortex", "SalVentAttn")) {
  for (ver in c("raw", "resid")) {
    M <- paste0("ISC_", g, ifelse(ver == "resid", "_res", "_raw"))
    cat("Fitting", M, "...\n")
    pa <- post(fitb(paste0(M, " ~ arousal + duration")), "arousal")
    pb <- post(fitb(paste0("recall ~ arousal + ", M, " + duration")), M)
    for (x in list(list("a", pa), list("b", pb), list("indirect", pa * pb))) {
      h <- hdi(x[[2]], ci = 0.95)
      res[[length(res) + 1]] <- data.frame(ISC = g, version = ver, path = x[[1]], estimate = mean(x[[2]]),
                                            lower95 = h$CI_low, upper95 = h$CI_high, p_gt0 = mean(x[[2]] > 0))
    }
  }
}
rb <- bind_rows(res)
print(rb, digits = 3, row.names = FALSE)
write.table(rb, file.path(DIR, "isc_stimcontrol_brms.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved isc_stimcontrol_brms.tsv\n")
