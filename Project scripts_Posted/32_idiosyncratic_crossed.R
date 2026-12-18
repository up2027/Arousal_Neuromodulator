# Arousal and idiosyncratic activity: crossed random effects, networks, recall.
# Input:
#   output/gain_*.tsv (28)
#   output/events_, recall_*.tsv (03)
#   output/cpm_events_filmfest.tsv (14)
# Output: output/idiosyncratic_crossed.tsv
# Run:    Rscript 32_idiosyncratic_crossed.R


suppressPackageStartupMessages({ library(dplyr); library(lme4) })
DIR  <- Sys.getenv("RESULTS_DIR", "output")
FAIR <- c("Pupil_Rest", "EEG_Rest", "Pupil_Story")
NETS <- c("Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default")
GAIN <- c("shared_var", "own_var", "beta", "own_ac1", "self_persist", "input_drive")
zs   <- function(x) as.numeric(scale(x))
loo  <- function(x, g) { s <- ave(x, g, FUN = function(v) sum(v, na.rm = TRUE)); n <- ave(!is.na(x), g, FUN = sum)
                         (s - ifelse(is.na(x), 0, x)) / (n - !is.na(x)) }
set.seed(35)
options(width = 200)
OUT <- list()

fit <- function(d, form, term) {
  vars <- all.vars(as.formula(form))
  d <- d[complete.cases(d[, c(vars, "subj", "event")]), ]
  for (v in vars) d[[v]] <- zs(d[[v]])
  m <- tryCatch(suppressMessages(suppressWarnings(lmer(as.formula(paste(form, "+ (1|subj) + (1|event)")), data = d))),
                error = function(e) NULL)
  if (is.null(m)) return(c(NA, NA, NA, nrow(d)))
  s <- summary(m)$coefficients
  c(s[term, 1], s[term, 2], 2 * pnorm(-abs(s[term, 1] / s[term, 2])), nrow(d))
}
add <- function(ds, arousal, part, measure, network, r, extra = list()) {
  row <- data.frame(dataset = ds, arousal = arousal, part = part, measure = measure,
                    network = network, beta = r[1], se = r[2], p = r[3], n = r[4])
  if (length(extra)) row <- cbind(row, as.data.frame(extra))
  OUT[[length(OUT) + 1]] <<- row
}

for (ds in c("sherlock", "filmfest")) {
  g  <- read.delim(file.path(DIR, sprintf("gain_%s.tsv", ds)))
  ev <- read.delim(file.path(DIR, sprintf("events_%s.tsv", ds)))
  rc <- read.delim(file.path(DIR, sprintf("recall_%s.tsv", ds)))
  m  <- read.delim(file.path(DIR, sprintf("mechanisms_%s.tsv", ds)))
  d  <- g %>% select(-any_of(c("recall_fidelity", "arousal_behav", "arousal_llm", "A", "fair3_grp"))) %>%
    inner_join(rc %>% select(sub, event, recall_fidelity), by = c("sub", "event")) %>%
    inner_join(ev %>% select(event, duration_tr, any_of(c("arousal_behav", "arousal_llm"))), by = "event") %>%
    left_join(m %>% select(sub, event, ISC_cortex), by = c("sub", "event"))
  if (ds == "filmfest") {
    cp <- read.delim(file.path(DIR, "cpm_events_filmfest.tsv"))
    for (k in FAIR) cp[[k]] <- ave(cp[[k]], cp$sub, FUN = zs)
    cp$ind <- rowMeans(cp[, FAIR]); cp$decoded <- loo(cp$ind, cp$event)
    d <- d %>% inner_join(cp %>% select(sub, event, decoded), by = c("sub", "event"))
    AR <- c(decoded = "decoded")
  } else {
    AR <- c(rated = "arousal_behav", llm = "arousal_llm")
  }
  d$recall <- d$recall_fidelity; d$duration <- d$duration_tr
  d$subj <- factor(d$sub); d$event <- factor(d$event)
  cat(sprintf("\n===== %s: %d viewers, %d events =====\n", ds, n_distinct(d$sub), n_distinct(d$event)))
  for (an in names(AR)) {
    d$A <- d[[AR[[an]]]]
    if (all(is.na(d$A))) next
    for (M in GAIN) {
      r <- fit(d, paste(M, "~ A + duration"), "A"); add(ds, an, "1 arousal -> M", M, "cortex", r)
      for (n in NETS) {
        col <- paste0(M, "_", n)
        if (col %in% names(d)) add(ds, an, "1 arousal -> M", M, n, fit(d, paste(col, "~ A + duration"), "A"))
      }
    }
    if (an == "llm") next
    for (M in c("own_var", "own_ac1", "self_persist")) {
      a <- fit(d, paste(M, "~ A + duration"), "A")
      b <- fit(d, paste("recall ~ A +", M, "+ duration"), M)
      ab <- rnorm(20000, a[1], a[2]) * rnorm(20000, b[1], b[2])
      add(ds, an, "2 M -> recall (b)", M, "cortex", b)
      add(ds, an, "2 indirect a*b", M, "cortex", c(a[1] * b[1], sd(ab), 2 * min(mean(ab > 0), mean(ab < 0)), a[4]),
          list(lo = unname(quantile(ab, .025)), hi = unname(quantile(ab, .975))))
      add(ds, an, "3 M -> ISC_cortex", M, "cortex", fit(d, paste("ISC_cortex ~", M, "+ A + duration"), M))
    }
  }
}

R <- bind_rows(OUT)
R$q_net <- NA
i1 <- R$part == "1 arousal -> M" & R$network != "cortex"
for (k in unique(paste(R$dataset, R$arousal, R$measure)[i1])) {
  j <- which(i1 & paste(R$dataset, R$arousal, R$measure) == k)
  R$q_net[j] <- p.adjust(R$p[j], "BH")
}
write.table(R, file.path(DIR, "idiosyncratic_crossed.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
S <- R %>% filter(network == "cortex") %>%
  transmute(dataset, arousal, part, measure, est = sprintf("%+.4f (se %.4f, p %.2g)", beta, se, p))
print(as.data.frame(S), right = FALSE, row.names = FALSE)
cat("\nNetworks with FDR q < .05 (Part 1):\n")
N <- R %>% filter(i1, q_net < .05) %>% group_by(dataset, arousal, measure) %>%
  summarise(nets = paste(sprintf("%s %+.2f", network, beta), collapse = ", "), .groups = "drop")
print(as.data.frame(N), right = FALSE, row.names = FALSE)
cat("\nSaved", file.path(DIR, "idiosyncratic_crossed.tsv"), "\n")
