# Salience-network ISC mediation with auditory activity controlled.
# Input:
#   output/auditory_sherlock.tsv (19)
#   output/mechanisms_sherlock.tsv (07)
#   output/events_, recall_sherlock.tsv (03)
# Output: output/auditory_control.tsv, auditory_control_brms.tsv
# Run:    Rscript 20_auditory_control_models.R [quick]


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
args  <- commandArgs(trailingOnly = TRUE)
QUICK <- "quick" %in% args
DIR   <- Sys.getenv("RESULTS_DIR", "output")
zs <- function(x) as.numeric(scale(x))
set.seed(1)
options(width = 200)

m  <- read.delim(file.path(DIR, "mechanisms_sherlock.tsv"))
au <- read.delim(file.path(DIR, "auditory_sherlock.tsv"))
rc <- read.delim(file.path(DIR, "recall_sherlock.tsv"))
ev <- read.delim(file.path(DIR, "events_sherlock.tsv"))
d <- m %>% select(sub, event, ISC_cortex, ISC_SalVentAttn, ISC_Vis, ISC_SomMot) %>%
  inner_join(au, by = c("sub", "event")) %>%
  inner_join(rc %>% select(sub, event, recall_fidelity), by = c("sub", "event")) %>%
  inner_join(ev %>% select(event, arousal_behav, duration_tr), by = "event")
d <- d[complete.cases(d), ]
for (v in c("ISC_cortex", "ISC_SalVentAttn", "ISC_Vis", "ISC_SomMot", "ISC_Aud", "ISC_SomMotA",
            "ISC_SalVentAttn17", "Aud_act", "Aud_act_grp")) d[[v]] <- zs(d[[v]])
d$arousal <- zs(d$arousal_behav); d$recall <- zs(d$recall_fidelity); d$duration <- zs(d$duration_tr)
d$subj <- factor(d$sub)
cat(sprintf("Sherlock: %d subjects, %d events, %d rows\n", n_distinct(d$sub), n_distinct(d$event), nrow(d)))
cat(sprintf("r(ISC_SalVentAttn, ISC_Aud) = %.2f; r(ISC_SalVentAttn 7-net, 17-net) = %.2f\n",
            cor(d$ISC_SalVentAttn, d$ISC_Aud), cor(d$ISC_SalVentAttn, d$ISC_SalVentAttn17)))

cf <- function(form, t) {
  s <- summary(suppressMessages(lmer(as.formula(paste(form, "+ (1|subj)")), data = d)))$coefficients
  c(b = s[t, 1], se = s[t, 2])
}
fmt <- function(e) sprintf("%.3f [%.3f, %.3f]", e[1], e[1] - 1.96 * e[2], e[1] + 1.96 * e[2])
CTRL <- c(none = "", auditory = " + ISC_Aud + Aud_act_grp",
          `aud+sensory` = " + ISC_Aud + Aud_act_grp + ISC_Vis + ISC_SomMot")
cat("\nSound -> arousal? arousal ~ Aud_act_grp + duration:", fmt(cf("arousal ~ Aud_act_grp + duration", "Aud_act_grp")), "\n")
cat("Sound -> recall? recall ~ Aud_act_grp + duration:", fmt(cf("recall ~ Aud_act_grp + duration", "Aud_act_grp")), "\n")
cat("Auditory ISC -> recall given arousal:", fmt(cf("recall ~ arousal + ISC_Aud + duration", "ISC_Aud")), "\n")

rows <- list()
for (M in c("ISC_SalVentAttn", "ISC_SalVentAttn17", "ISC_cortex")) for (k in names(CTRL)) {
  if (M == "ISC_cortex" && k == "aud+sensory") next
  a <- cf(paste0(M, " ~ arousal", CTRL[k], " + duration"), "arousal")
  b <- cf(paste0("recall ~ arousal + ", M, CTRL[k], " + duration"), M)
  cc <- cf(paste0("recall ~ arousal", CTRL[k], " + duration"), "arousal")
  ab <- rnorm(20000, a[1], a[2]) * rnorm(20000, b[1], b[2])
  rows[[length(rows) + 1]] <- data.frame(ISC = M, control = k, total_c = fmt(cc), a = fmt(a), b = fmt(b),
    indirect = sprintf("%.4f [%.4f, %.4f]", a[1] * b[1], quantile(ab, .025), quantile(ab, .975)),
    p_ind = signif(2 * min(mean(ab > 0), mean(ab < 0)), 2))
}
r <- bind_rows(rows)
cat("\nArousal -> ISC -> recall with sound controlled (lme4):\n")
print(r, row.names = FALSE)
write.table(r, file.path(DIR, "auditory_control.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved auditory_control.tsv\n")
if (QUICK) quit(save = "no")

suppressPackageStartupMessages({ library(brms); library(bayestestR) })
prior <- c(prior(normal(0, 1), class = Intercept), prior(normal(0, 1), class = b),
           prior(exponential(1), class = sd), prior(exponential(1), class = sigma))
fitb <- function(form) brm(as.formula(paste(form, "+ (1|subj)")), data = d, prior = prior,
                           control = list(adapt_delta = 0.95), chains = 4, cores = 4,
                           iter = 4000, warmup = 1000, seed = 123, refresh = 0)
post <- function(fit, t) as.data.frame(fit)[[paste0("b_", t)]]
res <- list()
add <- function(k, path, x) {
  h <- hdi(x, ci = 0.95)
  res[[length(res) + 1]] <<- data.frame(ISC = "ISC_SalVentAttn", control = k, path, estimate = mean(x),
                                         lower95 = h$CI_low, upper95 = h$CI_high, p_gt0 = mean(x > 0))
}
for (k in c("auditory", "aud+sensory")) {
  cat("Fitting ISC_SalVentAttn,", k, "...\n")
  pa <- post(fitb(paste0("ISC_SalVentAttn ~ arousal", CTRL[k], " + duration")), "arousal")
  pb <- post(fitb(paste0("recall ~ arousal + ISC_SalVentAttn", CTRL[k], " + duration")), "ISC_SalVentAttn")
  add(k, "a", pa); add(k, "b", pb); add(k, "indirect", pa * pb)
}
rb <- bind_rows(res)
print(rb, digits = 3, row.names = FALSE)
write.table(rb, file.path(DIR, "auditory_control_brms.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Saved auditory_control_brms.tsv\n")
