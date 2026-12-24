# 02_table1.R
# Table 1 demographic, head-motion, and clinical comparisons.
# Primary inferential comparisons: HC (n = 91) vs CHR-P (n = 96) (N = 187).
# FEP (n = 13) is summarized descriptively across continuous variables.

compute_mann_whitney_p <- function(primary_df, variable_name) {
  values <- primary_df[[variable_name]]
  hc_values   <- values[primary_df$group_label == "HC"]
  chrp_values <- values[primary_df$group_label == "CHR-P"]
  wilcox.test(hc_values, chrp_values, exact = FALSE)$p.value
}

run_table1_analyses <- function(cohort_df, mc_replicates = 100000L, seed = RANDOM_SEED_MAIN) {
  primary_df <- subset_primary_cohort(cohort_df)

  # 1. ISCED education chi-square (CocoPsy only, where ISCED was recorded)
  edu_df <- subset(primary_df, site == "CocoPsy" & !is.na(education_isced))
  isced_table <- with(edu_df, table(group_label, education_isced))
  stopifnot(identical(dim(isced_table), c(2L, 4L)), all(rowSums(isced_table) == c(42L, 57L)))

  isced_chi <- chisq.test(isced_table, correct = FALSE)
  set.seed(seed)
  isced_mc  <- chisq.test(isced_table, simulate.p.value = TRUE, B = mc_replicates)

  isced_chi2_df <- data.frame(
    chi2 = unname(isced_chi$statistic),
    df   = 3,
    n    = sum(isced_table),
    p    = isced_chi$p.value,
    MC_p = isced_mc$p.value,
    B    = mc_replicates,
    seed = seed,
    stringsAsFactors = FALSE
  )
  isced_counts_df <- transform(as.data.frame(isced_table), expected = as.vector(isced_chi$expected))

  # 2. Two-sided Mann-Whitney U tests (HC vs CHR-P) for age, mean_FD, and SIPS P1-P5
  sips_p_items <- paste0("P", 1:5)
  sips_p_raw   <- vapply(sips_p_items, function(var) compute_mann_whitney_p(primary_df, var), numeric(1))
  sips_p_fdr   <- adjust_bh(unname(sips_p_raw))
  stopifnot(all(sips_p_fdr < 0.001))

  pairwise_df <- rbind(
    data.frame(
      variable = c("age", "mean_FD"),
      contrast = "CHR-P-HC",
      p        = c(
        compute_mann_whitney_p(primary_df, "age"),
        compute_mann_whitney_p(primary_df, "mean_FD")
      ),
      pFDR     = NA_real_,
      stringsAsFactors = FALSE
    ),
    data.frame(
      variable = sips_p_items,
      contrast = "CHR-P-HC",
      p        = unname(sips_p_raw),
      pFDR     = sips_p_fdr,
      stringsAsFactors = FALSE
    )
  )

  # 3. Omnibus / demographic group tests (HC vs CHR-P, no continuity correction)
  cocopsy_primary_df <- subset(primary_df, site == "CocoPsy")
  test_objects <- list(
    age     = wilcox.test(age ~ group_factor, data = primary_df, exact = FALSE),
    mean_FD = wilcox.test(mean_FD ~ group_factor, data = primary_df, exact = FALSE),
    sex     = chisq.test(table(primary_df$sex_factor, primary_df$group_factor), correct = FALSE),
    site    = chisq.test(table(primary_df$site_factor, primary_df$group_factor), correct = FALSE),
    ISCED   = isced_chi,
    COPER   = chisq.test(table(cocopsy_primary_df$group_factor, cocopsy_primary_df$coper_met), correct = FALSE),
    COGDIS  = chisq.test(table(cocopsy_primary_df$group_factor, cocopsy_primary_df$cogdis_met), correct = FALSE)
  )

  tests_df <- do.call(rbind, lapply(names(test_objects), function(var_name) {
    res    <- test_objects[[var_name]]
    df_val <- if (is.null(res$parameter)) NA_real_ else unname(res$parameter)
    data.frame(
      variable = var_name,
      stat     = unname(res$statistic),
      df       = df_val,
      p        = res$p.value,
      stringsAsFactors = FALSE
    )
  }))

  # 4. Group-wise descriptives (mean, SD, n) across all 3 cohorts (HC, CHR-P, FEP)
  descriptive_vars <- c("age", "mean_FD", paste0("P", 1:5), paste0("N", 1:6))
  descriptives_df <- do.call(rbind, lapply(descriptive_vars, function(var_name) {
    do.call(rbind, lapply(GROUP_ORDER_ALL, function(group_name) {
      clean_vals <- na.omit(cohort_df[[var_name]][cohort_df$group_label == group_name])
      data.frame(
        variable = var_name,
        group    = group_name,
        n        = length(clean_vals),
        mean     = mean(clean_vals),
        sd       = sd(clean_vals),
        stringsAsFactors = FALSE
      )
    }))
  }))

  list(
    isced_chi2   = isced_chi2_df,
    isced_counts = isced_counts_df,
    pairwise     = pairwise_df,
    tests        = tests_df,
    descriptives = descriptives_df
  )
}
