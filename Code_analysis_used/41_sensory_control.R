# Window measures with sensory activity and film features as covariates.
# Input:
#   output/gain_*.tsv (28)
#   output/auditory_sherlock.tsv (19)
#   output/features_sherlock_events.tsv (11)
#   output/cpm_events_filmfest.tsv (14)
# Output: output/lowlevel_control.tsv
# Run:    Rscript 41_sensory_control.R


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
DIR  <- Sys.getenv("RESULTS_DIR", "output")
FAIR <- c("Pupil_Rest", "EEG_Rest", "Pupil_Story")
NETS <- c("cortex", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default")
MEAS <- c("own_var", "own_ac1", "self_persist")
zs   <- function(x) as.numeric(scale(x))
loo  <- function(x, g) { s <- ave(x, g, FUN = function(v) sum(v, na.rm = TRUE)); n <- ave(!is.na(x), g, FUN = sum)
                         (s - ifelse(is.na(x), 0, x)) / (n - !is.na(x)) }
options(width = 200)
OUT <- list()

fit <- function(d, form) {
  vars <- all.vars(as.formula(form))
  d <- d[complete.cases(d[, c(vars, "subj", "event")]), ]
  for (v in vars) d[[v]] <- zs(d[[v]])
  m <- tryCatch(suppressMessages(suppressWarnings(lmer(as.formula(paste(form, "+ (1|subj) + (1|event)")), data = d))),
                error = function(e) NULL)
  if (is.null(m)) return(c(NA, NA, NA, nrow(d), length(unique(d$event))))
  s <- summary(m)$coefficients
  c(s["A", 1], s["A", 2], 2 * pnorm(-abs(s["A", 1] / s["A", 2])), nrow(d), length(unique(d$event)))
}
add <- function(ds, part, model, M, net, r) {
  OUT[[length(OUT) + 1]] <<- data.frame(dataset = ds, part = part, model = model, measure = M, network = net,
                                        beta = r[1], se = r[2], p = r[3], n = r[4], n_events = r[5])
}
col <- function(M, net) if (net == "cortex") M else paste0(M, "_", net)

for (ds in c("sherlock", "filmfest")) {
  g  <- read.delim(file.path(DIR, sprintf("gain_%s.tsv", ds)))
  ev <- read.delim(file.path(DIR, sprintf("events_%s.tsv", ds)))
  d  <- g %>% select(-any_of(c("arousal_behav", "arousal_llm", "A", "fair3_grp"))) %>%
    inner_join(ev %>% select(event, duration_tr, any_of("arousal_behav")), by = "event")
  if (ds == "filmfest") {
    cp <- read.delim(file.path(DIR, "cpm_events_filmfest.tsv"))
    for (k in FAIR) cp[[k]] <- ave(cp[[k]], cp$sub, FUN = zs)
    cp$ind <- rowMeans(cp[, FAIR]); cp$A <- loo(cp$ind, cp$event)
    d <- d %>% inner_join(cp %>% select(sub, event, A), by = c("sub", "event"))
  } else d$A <- d$arousal_behav
  d$duration <- d$duration_tr; d$subj <- factor(d$sub); d$event <- factor(d$event)
  cat(sprintf("\n===== %s: %d viewers, %d events =====\n", ds, n_distinct(d$sub), n_distinct(d$event)))
  e <- d %>% group_by(event) %>% summarise(A = mean(A), Vis = mean(group_var_Vis), SomMot = mean(group_var_SomMot))
  cat(sprintf("event-level r(arousal, visual drive) = %.3f; r(arousal, somatomotor/auditory drive) = %.3f\n",
              cor(e$A, e$Vis), cor(e$A, e$SomMot)))
  for (M in MEAS) for (n in NETS) {
    y <- col(M, n); if (!y %in% names(d)) next
    add(ds, "A brain sensory drive", "baseline", M, n, fit(d, paste(y, "~ A + duration")))
    add(ds, "A brain sensory drive", "+ visual and somatomotor drive", M, n,
        fit(d, paste(y, "~ A + duration + group_var_Vis + group_var_SomMot")))
  }
  if (ds == "sherlock") {
    ff <- file.path(DIR, "features_sherlock_events.tsv")
    if (file.exists(ff)) {
      fe <- read.delim(ff)
      num <- names(fe)[sapply(fe, is.numeric) & names(fe) != "event"]
      num <- num[sapply(fe[num], function(v) sd(v, na.rm = TRUE) > 0)]
      pc <- prcomp(scale(fe[num]))
      fe$PC1 <- pc$x[, 1]; fe$PC2 <- pc$x[, 2]; fe$PC3 <- pc$x[, 3]
      cat(sprintf("Part B: %d Part-1 events, features: %s\n  PC1-3 explain %.0f%% of feature variance\n",
                  nrow(fe), paste(num, collapse = ", "), 100 * sum(pc$sdev[1:3]^2) / sum(pc$sdev^2)))
      d1 <- d %>% inner_join(fe %>% select(event, PC1, PC2, PC3, all_of(num)) %>% mutate(event = factor(event)), by = "event")
      cov <- "PC1 + PC2 + PC3"
      af <- file.path(DIR, "auditory_sherlock.tsv")
      if (file.exists(af)) {
        au <- read.delim(af) %>% select(sub, event, Aud_act_grp)
        d1 <- d1 %>% left_join(au %>% mutate(event = factor(event)), by = c("sub", "event")); cov <- paste(cov, "+ Aud_act_grp")
      }
      e1 <- d1 %>% group_by(event) %>% summarise(across(c(A, all_of(num)), mean))
      cat("  event-level r(arousal, feature): ",
          paste(sprintf("%s %.2f", num, sapply(num, function(v) cor(e1$A, e1[[v]]))), collapse = "; "), "\n")
      for (M in MEAS) for (n in NETS) {
        y <- col(M, n); if (!y %in% names(d1)) next
        add(ds, "B film features (Part 1)", "baseline (Part 1 events)", M, n, fit(d1, paste(y, "~ A + duration")))
        add(ds, "B film features (Part 1)", paste("+", cov), M, n, fit(d1, paste(y, "~ A + duration +", cov)))
      }
    } else cat("features_sherlock_events.tsv not found: Part B skipped\n")
  }
}
R <- bind_rows(OUT)
write.table(R, file.path(DIR, "lowlevel_control.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
S <- R %>% transmute(dataset, part, model, measure, network,
                     est = sprintf("%+.3f (se %.3f, p %.2g) n %d, %d events", beta, se, p, n, n_events))
print(as.data.frame(S), right = FALSE, row.names = FALSE)
cat("\nSaved", file.path(DIR, "lowlevel_control.tsv"), "\n")
