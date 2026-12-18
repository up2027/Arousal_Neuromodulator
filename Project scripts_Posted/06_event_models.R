# Event-level models of arousal, integration and recall (lme4 or brms).
# Input:
#   output/events_, recall_, integration_*.tsv (03, 04)
# Output: output/event_models_*.tsv
# Run:    Rscript 06_event_models.R [quick] [dur] [win] [behav]

suppressPackageStartupMessages({ library(dplyr) })
args  <- commandArgs(trailingOnly = TRUE)
QUICK <- "quick" %in% args
DUR   <- "dur" %in% args
COV   <- if (DUR) " + duration" else ""
DIR   <- "output"
BT    <- "PC_avg"
WIN   <- "win" %in% args
BEHAV <- "behav" %in% args
AROUSAL <- if (BEHAV) "arousal_behav" else "arousal_llm"

zs <- function(x) as.numeric(scale(x))

load_ds <- function(ds) {
  f <- file.path(DIR, sprintf("integration_%s_thr015%s.tsv", ds, ifelse(WIN, "_win", "")))
  if (!file.exists(f)) return(NULL)
  integ <- read.delim(f)
  ev    <- read.delim(file.path(DIR, sprintf("events_%s.tsv", ds)))
  rc    <- read.delim(file.path(DIR, sprintf("recall_%s.tsv", ds)))
  d <- integ %>% inner_join(rc, by = c("sub", "event")) %>%
       inner_join(ev %>% select(event, arousal_llm, arousal_behav, duration_tr), by = "event")
  d$arousal <- d[[AROUSAL]]
  d$BT <- d[[BT]]
  d <- d %>% mutate(dataset = ds,
                    recall = zs(recall_fidelity), BT = zs(BT), duration = zs(duration_tr),
                    arousal = if (all(is.na(arousal))) NA_real_ else zs(arousal),
                    subj = factor(paste(ds, sub)))
  cat(sprintf("%s: %d subjects, %d events, %d rows; arousal %s\n", ds,
              n_distinct(d$sub), n_distinct(d$event), nrow(d),
              ifelse(all(is.na(d$arousal)), "MISSING (only recall ~ BT is run)", "ok")))
  d
}

dl <- Filter(Negate(is.null), lapply(c("sherlock", "filmfest"), load_ds))
sets <- setNames(dl, sapply(dl, function(d) d$dataset[1]))
if (length(dl) > 1) {
  pooled <- bind_rows(dl) %>% filter(!is.na(arousal))
  if (n_distinct(pooled$dataset) > 1) sets$pooled <- pooled
}

re_of <- function(nm, d) {
  if (nm == "pooled") return("+ (1|subj) + (1|dataset)")
  if (n_distinct(d$subj) > 1) return("+ (1|subj)")
  cat("  note:", nm, "has 1 subject -> no random effects (test only)\n")
  ""
}

results <- list()
add <- function(set, model, term, est, lo, hi, p_gt0) {
  results[[length(results) + 1]] <<- data.frame(set, model, term, estimate = est,
                                                 lower95 = lo, upper95 = hi, p_gt0)
}

if (QUICK) {
  suppressPackageStartupMessages(library(lme4))
  for (nm in names(sets)) {
    d <- sets[[nm]]
    re <- re_of(nm, d)
    fit_q <- function(form) if (re == "") lm(as.formula(form), data = d) else lmer(as.formula(form), data = d)
    coefs <- function(f) if (inherits(f, "lm")) coef(f) else fixef(f)
    fits <- list(recall_BT = paste0("recall ~ BT", COV, re))
    if (!all(is.na(d$arousal)))
      fits <- c(fits, list(BT_arousal = paste0("BT ~ arousal", COV, re),
                           recall_arousal = paste0("recall ~ arousal", COV, re),
                           recall_arousal_BT = paste0("recall ~ arousal + BT", COV, re)))
    for (m in names(fits)) {
      f <- fit_q(fits[[m]])
      cf <- summary(f)$coefficients
      for (t in rownames(cf)[-1])
        add(nm, m, t, cf[t, 1], cf[t, 1] - 1.96 * cf[t, 2], cf[t, 1] + 1.96 * cf[t, 2], NA)
    }
    if ("BT_arousal" %in% names(fits)) {
      a <- coefs(fit_q(fits$BT_arousal))["arousal"]
      b <- coefs(fit_q(fits$recall_arousal_BT))["BT"]
      add(nm, "mediation", "indirect a*b", a * b, NA, NA, NA)
    }
  }
} else {
  suppressPackageStartupMessages({ library(brms); library(bayestestR) })
  options(mc.cores = parallel::detectCores())
  prior <- c(prior(normal(0, 1), class = Intercept), prior(normal(0, 1), class = b),
             prior(exponential(1), class = sd), prior(exponential(1), class = sigma))
  fitb <- function(form, d) brm(as.formula(form), data = d,
                                prior = if (grepl("\\|", form)) prior else prior[prior$class != "sd", ],
                                control = list(adapt_delta = 0.95), chains = 4, cores = 4,
                                iter = 4000, warmup = 1000, seed = 123, refresh = 0)
  summ <- function(nm, m, fit, term) {
    post <- as.data.frame(fit)[[paste0("b_", term)]]
    h <- hdi(post, ci = 0.95)
    add(nm, m, term, mean(post), h$CI_low, h$CI_high, mean(post > 0))
    post
  }
  for (nm in names(sets)) {
    d <- sets[[nm]]
    re <- paste0(COV, " ", re_of(nm, d))
    cat("Fitting", nm, "...\n")
    summ(nm, "recall_BT", fitb(paste("recall ~ BT", re), d), "BT")
    if (!all(is.na(d$arousal))) {
      pa <- summ(nm, "BT_arousal", fitb(paste("BT ~ arousal", re), d), "arousal")
      summ(nm, "recall_arousal", fitb(paste("recall ~ arousal", re), d), "arousal")
      fo <- fitb(paste("recall ~ arousal + BT", re), d)
      pb <- summ(nm, "recall_arousal_BT", fo, "BT")
      summ(nm, "recall_arousal_BT", fo, "arousal")
      ind <- pa * pb
      h <- hdi(ind, ci = 0.95)
      add(nm, "mediation", "indirect a*b", mean(ind), h$CI_low, h$CI_high, mean(ind > 0))
    }
  }
}

res <- do.call(rbind, results)
out <- file.path(DIR, paste0(ifelse(QUICK, "event_models_quick", "event_models_brms"),
                             ifelse(WIN, "_win", ""), ifelse(BEHAV, "_behav", ""),
                             ifelse(DUR, "_dur", ""), ".tsv"))
write.table(res, out, sep = "\t", row.names = FALSE, quote = FALSE)
print(res, digits = 3)
cat("Saved", out, "\n")
