# 1.1_table1.R
# Unified Table 1 comparisons: primary groups HC (n = 91) vs CHR-P (n = 96) (N = 187).
# FEP (n = 13) is summarized descriptively across all variables.
#
# Outputs (under final/tables/demographics/):
#   - ISCED_chi2.csv, ISCED_counts.csv
#   - Table1_pairwise.csv, Table1_tests.csv, Table1_descriptives.csv

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
if (length(script_arg) == 1) {
  setwd(dirname(normalizePath(sub("^--file=", "", script_arg))))
}
if (!exists("load_cohort_dataset")) source("00_data_loader.R")
if (!exists("MODULE_KEYS")) source("inputs.R")

cohort_df <- load_cohort_dataset()

final_dir  <- normalizePath("..")
tables_dir <- file.path(final_dir, "tables/demographics")
dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)

bh_adjust <- function(p_vals) p.adjust(p_vals, method = "BH")
save_csv  <- function(df, name) write.csv(df, file.path(tables_dir, paste0(name, ".csv")), row.names = FALSE)

primary_df <- droplevels(subset(cohort_df, group_label %in% c("HC", "CHR-P")))

# 1. Education (ISCED) chi-square + 100,000 Monte Carlo check (CocoPsy subset)
isced_df    <- subset(primary_df, site == "CocoPsy" & !is.na(education_isced))
isced_table <- with(isced_df, table(group_label, education_isced))
stopifnot(identical(dim(isced_table), c(2L, 4L)), all(rowSums(isced_table) == c(42, 57)))

chi_isced <- chisq.test(isced_table, correct = FALSE)
set.seed(187)
mc_isced  <- chisq.test(isced_table, simulate.p.value = TRUE, B = 100000)

save_csv(
  data.frame(
    chi2 = unname(chi_isced$statistic),
    df   = 3,
    n    = sum(isced_table),
    p    = chi_isced$p.value,
    MC_p = mc_isced$p.value,
    B    = 100000,
    seed = 187
  ),
  "ISCED_chi2"
)
save_csv(
  transform(as.data.frame(isced_table), expected = as.vector(chi_isced$expected)),
  "ISCED_counts"
)

# 2. Two-sided Mann-Whitney U tests (HC vs CHR-P) for age, mean FD, and SIPS P1-P5
mw_pvalue <- function(var_name) {
  vals <- primary_df[[var_name]]
  wilcox.test(
    vals[primary_df$group_label == "HC"],
    vals[primary_df$group_label == "CHR-P"],
    exact = FALSE
  )$p.value
}

sips_p_raw <- sapply(paste0("P", 1:5), mw_pvalue)
mw_results <- rbind(
  data.frame(
    variable = c("age", "mean_FD"),
    contrast = "CHR-P-HC",
    p        = c(mw_pvalue("age"), mw_pvalue("mean_FD")),
    pFDR     = NA_real_
  ),
  data.frame(
    variable = names(sips_p_raw),
    contrast = "CHR-P-HC",
    p        = unname(sips_p_raw),
    pFDR     = bh_adjust(unname(sips_p_raw))
  )
)
save_csv(mw_results, "Table1_pairwise")
stopifnot(all(bh_adjust(sips_p_raw) < 0.001))

# 3. Omnibus / categorical tests (HC vs CHR-P)
cocopsy_df <- subset(primary_df, site == "CocoPsy")
test_list  <- list(
  age     = wilcox.test(age ~ group_factor, data = primary_df, exact = FALSE),
  mean_FD = wilcox.test(mean_FD ~ group_factor, data = primary_df, exact = FALSE),
  sex     = chisq.test(table(primary_df$sex_factor, primary_df$group_factor), correct = FALSE),
  site    = chisq.test(table(primary_df$site_factor, primary_df$group_factor), correct = FALSE),
  ISCED   = chi_isced,
  COPER   = chisq.test(table(cocopsy_df$group_factor, cocopsy_df$coper_met), correct = FALSE),
  COGDIS  = chisq.test(table(cocopsy_df$group_factor, cocopsy_df$cogdis_met), correct = FALSE)
)

tests_df <- do.call(rbind, lapply(names(test_list), function(var_name) {
  res    <- test_list[[var_name]]
  df_val <- if (is.null(res$parameter)) NA_real_ else unname(res$parameter)
  data.frame(variable = var_name, stat = unname(res$statistic), df = df_val, p = res$p.value)
}))
save_csv(tests_df, "Table1_tests")

# 4. Group-wise descriptive statistics (HC, CHR-P, and exploratory FEP)
desc_vars <- c("age", "mean_FD", paste0("P", 1:5), paste0("N", 1:6))
desc_df <- do.call(rbind, lapply(desc_vars, function(var_name) {
  do.call(rbind, lapply(GROUP_ORDER, function(grp) {
    vals <- na.omit(cohort_df[[var_name]][cohort_df$group_label == grp])
    data.frame(variable = var_name, group = grp, n = length(vals), mean = mean(vals), sd = sd(vals))
  }))
}))
save_csv(desc_df, "Table1_descriptives")
cat("Saved Table 1 outputs to:", tables_dir, "\n")
