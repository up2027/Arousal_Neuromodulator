# Spoken-story sample: shared and individual pupil size and recall fidelity (Note S1).
# Input:
#   data/paranoia/paranoia_pupil.csv  (subjects, events, pupil_size; event means, z-scored within participant)
#   data/paranoia/paranoia_recall.csv (subjects, events, recall_fidelity; 0 = event not recalled)
#   Event-level data of the behavioral sample of Park et al. (2026), available from those authors on request.
# Output: output/paranoia_pupil_recall_models.tsv, output/paranoia_pupil_recall_data.tsv
# Run:    Rscript 70_paranoia_pupil_recall.R



suppressMessages({library(lme4); library(lmerTest); library(sandwich); library(lmtest)})
INP <- "data/paranoia"; OUT <- "output"
p <- read.csv(file.path(INP, "paranoia_pupil.csv")); r <- read.csv(file.path(INP, "paranoia_recall.csv"))
d <- merge(p, r, by = c("subjects", "events")); stopifnot(nrow(d) == nrow(p), !anyNA(d))
cat("participants", length(unique(d$subjects)), "events", length(unique(d$events)),
    "not recalled", round(mean(d$recall_fidelity == 0), 3), "\n")
# shared = mean of the other listeners; individual = own minus shared
tot <- ave(d$pupil_size, d$events, FUN = sum); n <- ave(d$pupil_size, d$events, FUN = length)
d$shared <- (tot - d$pupil_size) / (n - 1); d$indiv <- d$pupil_size - d$shared
z <- function(x) as.numeric(scale(x))
twc <- function(x, s, e) x - ave(x, s) - ave(x, e) + mean(x)
centre <- function(x) {
  x$subjects <- droplevels(factor(x$subjects)); x$events <- droplevels(factor(x$events)); x$fid_z <- z(x$recall_fidelity)
  x$fid_dev <- z(twc(x$recall_fidelity, x$subjects, x$events)); x$indiv_dev <- z(twc(x$indiv, x$subjects, x$events))
  x
}
d$shared_z <- z(d$shared); d$indiv_z <- z(d$indiv); d$pupil_z <- z(d$pupil_size)
d <- centre(d); rc <- centre(d[d$recall_fidelity > 0, ])
res <- list()
add <- function(model, m, terms) {
  co <- coef(summary(m))[terms, , drop = FALSE]
  res[[length(res) + 1]] <<- data.frame(model = model, term = terms, estimate = co[, 1], se = co[, 2],
                                        p = co[, ncol(co)], row.names = NULL)
}
cr <- "+ (1|subjects) + (1|events)"
add("pupil, participant intercepts", lmer(fid_z ~ pupil_z + (1|subjects), d), "pupil_z")
add("pupil, crossed", lmer(as.formula(paste("fid_z ~ pupil_z", cr)), d), "pupil_z")
add("shared + individual, crossed", lmer(as.formula(paste("fid_z ~ shared_z + indiv_z", cr)), d), c("shared_z", "indiv_z"))
add("shared + individual, crossed, recalled events", lmer(as.formula(paste("fid_z ~ shared_z + indiv_z", cr)), rc),
    c("shared_z", "indiv_z"))
add("recalled or not, logistic, crossed",
    glmer(as.formula(paste("I(recall_fidelity > 0) ~ shared_z + indiv_z", cr)), d, family = binomial), c("shared_z", "indiv_z"))
add("relative fidelity ~ individual, crossed", lmer(as.formula(paste("fid_dev ~ indiv_dev", cr)), d), "indiv_dev")
add("relative fidelity ~ individual, crossed, recalled events", lmer(as.formula(paste("fid_dev ~ indiv_dev", cr)), rc), "indiv_dev")
o <- lm(fid_dev ~ indiv_dev, d); ct <- coeftest(o, vcov = vcovCL(o, cluster = ~ subjects + events))
res[[length(res) + 1]] <- data.frame(model = "relative fidelity ~ individual, OLS, two-way clustered SE", term = "indiv_dev",
                                     estimate = ct["indiv_dev", 1], se = ct["indiv_dev", 2], p = ct["indiv_dev", 4])
ev <- aggregate(cbind(pupil_size, recall_fidelity) ~ events, d, mean)
r0 <- cor(ev$pupil_size, ev$recall_fidelity); set.seed(76)
perm <- replicate(10000, cor(sample(ev$pupil_size), ev$recall_fidelity))
res[[length(res) + 1]] <- data.frame(model = "event means, correlation (permutation p)", term = "pupil_size",
                                     estimate = r0, se = NA, p = mean(abs(perm) >= abs(r0)))
res[[length(res) + 1]] <- data.frame(model = "correlation of shared and individual pupil size", term = "shared, indiv",
                                     estimate = cor(d$shared, d$indiv), se = NA, p = NA)
R <- do.call(rbind, res); print(R, digits = 3, row.names = FALSE)
dir.create(OUT, showWarnings = FALSE)
write.table(R, file.path(OUT, "paranoia_pupil_recall_models.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(d, file.path(OUT, "paranoia_pupil_recall_data.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
