# 03_language_asymmetry.R
# Hierarchical language-network asymmetry (Lv3, Lv2, Lv1) and Lv3 hemisphere follow-up.
#
# Notes:
#   - Covariates: age + sex (site effects were harmonized beforehand with ComBat).
#   - Lv3: OLS lm() with HC3 robust SEs.
#   - Lv2 / Lv1: linear mixed models (lmer) with a random intercept per subject.
#   - Standardized effect size d_std = contrast / residual SD.
#   - Lv3 hemisphere follow-up: separate lm() + HC3 per hemisphere (Bonferroni across 2 hemispheres).

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(sandwich)
})

# ---------------------------------------------------------------------------
# 1. Long-Format Builder & Single-Model Fitter (Lv3 / Lv2 / Lv1)
# ---------------------------------------------------------------------------

build_level_long_table <- function(cohort_df, metric_name, level_name, side) {
  module_list <- MODULES_BY_LEVEL[[level_name]]
  stopifnot(!is.null(module_list))

  pieces <- vector("list", length(module_list))
  for (idx in seq_along(module_list)) {
    mod_name <- module_list[idx]
    values   <- extract_graph_feature(cohort_df, metric_name, mod_name, side)
    assert_all_finite(values, paste(metric_name, mod_name, side, sep = ":"))

    pieces[[idx]] <- data.frame(
      subject      = cohort_df$subject,
      group_factor = cohort_df$group_factor,
      age          = cohort_df$age,
      sex_factor   = cohort_df$sex_factor,
      module       = mod_name,
      value        = values,
      stringsAsFactors = FALSE
    )
  }

  long_df <- do.call(rbind, pieces)
  long_df$module  <- factor(long_df$module, levels = module_list)
  long_df$subject <- factor(long_df$subject)
  long_df
}

extract_ci_column <- function(contrast_df, pattern) {
  matched <- grep(pattern, names(contrast_df), value = TRUE)
  stopifnot(length(matched) >= 1L)
  contrast_df[[matched[1L]]]
}

fit_hierarchical_group_model <- function(cohort_df, metric_name, level_name, side) {
  model_df <- build_level_long_table(cohort_df, metric_name, level_name, side)

  if (level_name %in% c("Lv1", "Lv2")) {
    model_fit <- lme4::lmer(
      value ~ group_factor * module + age + sex_factor + (1 | subject),
      data = model_df,
      REML = TRUE
    )
    marginal_means <- emmeans(
      model_fit,
      ~ group_factor | module,
      lmer.df = "satterthwaite",
      disable.pbkrtest = TRUE,
      lmerTest.limit = Inf
    )
    var_table   <- as.data.frame(VarCorr(model_fit))
    var_subject <- var_table$vcov[var_table$grp == "subject"]
  } else {
    model_fit <- lm(value ~ group_factor + age + sex_factor, data = model_df)
    marginal_means <- emmeans(
      model_fit,
      ~ group_factor,
      vcov. = sandwich::vcovHC(model_fit, type = "HC3")
    )
    var_subject <- 0
  }

  contrasts_df <- as.data.frame(
    summary(contrast(marginal_means, "revpairwise", adjust = "none"), infer = TRUE)
  )
  if (is.null(contrasts_df$module)) {
    contrasts_df$module <- MODULES_BY_LEVEL[[level_name]]
  }

  sd_total <- sqrt(var_subject + sigma(model_fit)^2)
  ci_low   <- extract_ci_column(contrasts_df, "lower.CL|asymp.LCL")
  ci_high  <- extract_ci_column(contrasts_df, "upper.CL|asymp.UCL")

  data.frame(
    d_std_CI_low  = ci_low / sd_total,
    d_std_CI_high = ci_high / sd_total,
    statistic     = contrasts_df$estimate / contrasts_df$SE,
    singular      = if (inherits(model_fit, "merMod")) isSingular(model_fit) else NA,
    metric        = metric_name,
    level         = level_name,
    analysis      = side,
    module        = as.character(contrasts_df$module),
    comparison    = gsub("[()]", "", contrasts_df$contrast),
    estimate      = contrasts_df$estimate,
    SE            = contrasts_df$SE,
    d_std         = contrasts_df$estimate / sd_total,
    p             = contrasts_df$p.value,
    stringsAsFactors = FALSE
  )
}

run_hierarchical_asymmetry_analyses <- function(primary_df) {
  stopifnot(nrow(primary_df) == EXPECTED_N_PRIMARY)

  result_chunks <- list()
  for (metric_name in PRIMARY_FOUR_METRICS) {
    for (level_name in names(MODULES_BY_LEVEL)) {
      for (side in c("LR", "Left")) {
        # Lv3 Left/Right are analyzed separately in run_lv3_hemisphere_analyses()
        if (level_name == "Lv3" && side == "Left") next
        result_chunks[[length(result_chunks) + 1L]] <- fit_hierarchical_group_model(
          primary_df, metric_name, level_name, side
        )
      }
    }
  }

  results_df <- do.call(rbind, result_chunks)
  results_df$family <- with(
    results_df,
    ifelse(level == "Lv3", "Lv3", paste(level, metric, analysis))
  )
  results_df$pFDR <- ave(results_df$p, results_df$family, FUN = adjust_bh)
  results_df
}

# ---------------------------------------------------------------------------
# 2. Lv3 Hemisphere-Specific Follow-Up (Figure 2B; LM + HC3, N = 187)
# ---------------------------------------------------------------------------

run_lv3_hemisphere_analyses <- function(primary_df) {
  stopifnot(
    nrow(primary_df) == EXPECTED_N_PRIMARY,
    all(as.integer(table(primary_df$group_factor)) == EXPECTED_PRIMARY_COUNTS),
    !anyDuplicated(primary_df$subject)
  )

  rows <- list()
  for (metric_name in PRIMARY_FOUR_METRICS) {
    for (side in c("Left", "Right")) {
      model_df <- data.frame(
        value      = extract_graph_feature(primary_df, metric_name, "Lv3_Language", side),
        group      = factor(primary_df$group_label, levels = GROUP_ORDER_PRIMARY),
        age        = primary_df$age,
        sex_factor = primary_df$sex_factor
      )
      assert_all_finite(model_df$value, paste(metric_name, "Lv3_Language", side, sep = ":"))

      ols_fit  <- lm(value ~ group + age + sex_factor, data = model_df, na.action = na.fail)
      hc3_vcov <- sandwich::vcovHC(ols_fit, type = "HC3")
      emm_grid <- emmeans(ols_fit, ~ group, weights = "proportional", vcov. = hc3_vcov)
      emm_ci   <- as.data.frame(confint(emm_grid))
      ctr_df   <- as.data.frame(summary(contrast(emm_grid, "revpairwise", adjust = "none"), infer = TRUE))

      # Check that emmeans contrast matches the direct HC3 OLS coefficient
      stopifnot(
        df.residual(ols_fit) == 183L,
        abs(ctr_df$estimate - coef(ols_fit)[2L]) < 1e-10,
        abs(ctr_df$SE - sqrt(hc3_vcov[2L, 2L])) < 1e-10,
        abs(diff(emm_ci$emmean) - ctr_df$estimate) < 1e-10
      )

      rows[[length(rows) + 1L]] <- data.frame(
        metric     = metric_name,
        hemisphere = side,
        effect     = paste("CHR-P - HC,", side),
        model      = "LM + HC3",
        N          = nobs(ols_fit),
        df         = ctr_df$df,
        estimate   = ctr_df$estimate,
        SE         = ctr_df$SE,
        lo95       = ctr_df$lower.CL,
        hi95       = ctr_df$upper.CL,
        d_std      = ctr_df$estimate / sigma(ols_fit),
        p          = ctr_df$p.value,
        HC         = emm_ci$emmean[1L],
        HC_lo      = emm_ci$lower.CL[1L],
        HC_hi      = emm_ci$upper.CL[1L],
        CHRP       = emm_ci$emmean[2L],
        CHRP_lo    = emm_ci$lower.CL[2L],
        CHRP_hi    = emm_ci$upper.CL[2L],
        stringsAsFactors = FALSE
      )
    }
  }

  hemi_df <- do.call(rbind, rows)
  stopifnot(nrow(hemi_df) == 8L, all(table(hemi_df$metric) == 2L))
  hemi_df$pBonferroni <- ave(hemi_df$p, hemi_df$metric, FUN = function(p) p.adjust(p, method = "bonferroni"))
  stopifnot(all(hemi_df$pBonferroni == pmin(1, 2 * hemi_df$p)))
  hemi_df
}
