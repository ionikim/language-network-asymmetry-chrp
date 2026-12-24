# 04_symptoms_and_ancova.R
# Within-CHR-P clinical symptom associations (Spearman + age/sex-adjusted OLS)
# and exploratory four-group ANCOVA (HC, CHR-P Low, CHR-P High, FEP; N = 200).

suppressPackageStartupMessages(library(emmeans))

# ---------------------------------------------------------------------------
# 1. Within-CHR-P Clinical Associations (Lv3_Language L - R)
# ---------------------------------------------------------------------------

run_within_chrp_symptom_analyses <- function(cohort_df) {
  score_specs <- list(
    list(column = "SIPS_P_total", label = "P_total"),
    list(column = "SIPS_N_total", label = "N_total")
  )

  rows <- list()
  for (metric_name in PRIMARY_FOUR_METRICS) {
    raw_lr_all <- extract_graph_feature(cohort_df, metric_name, "Lv3_Language", "LR")
    assert_all_finite(raw_lr_all, paste(metric_name, "Lv3_Language:LR"))

    for (spec in score_specs) {
      valid_mask <- cohort_df$group_label == "CHR-P" & is.finite(cohort_df[[spec$column]])
      sub_df <- data.frame(
        raw_lr     = raw_lr_all[valid_mask],
        sips_score = cohort_df[[spec$column]][valid_mask],
        age        = cohort_df$age[valid_mask],
        sex_factor = cohort_df$sex_factor[valid_mask]
      )

      spearman_fit <- suppressWarnings(
        cor.test(sub_df$raw_lr, sub_df$sips_score, method = "spearman", exact = FALSE)
      )

      ols_fit  <- lm(raw_lr ~ sips_score + age + sex_factor, data = sub_df)
      ols_coef <- summary(ols_fit)$coefficients["sips_score", ]
      ols_ci   <- confint(ols_fit)["sips_score", ]

      rows[[length(rows) + 1L]] <- data.frame(
        metric         = metric_name,
        score          = spec$label,
        n              = nrow(sub_df),
        spearman_rho   = unname(spearman_fit$estimate),
        spearman_p     = spearman_fit$p.value,
        agesex_slope   = unname(ols_coef[["Estimate"]]),
        agesex_ci_low  = unname(ols_ci[[1L]]),
        agesex_ci_high = unname(ols_ci[[2L]]),
        agesex_p       = unname(ols_coef[["Pr(>|t|)"]]),
        stringsAsFactors = FALSE
      )
    }
  }

  results_df <- do.call(rbind, rows)
  results_df$spearman_pFDR <- ave(results_df$spearman_p, results_df$score, FUN = adjust_bh)
  results_df$agesex_pFDR   <- ave(results_df$agesex_p,   results_df$score, FUN = adjust_bh)
  results_df
}

# ---------------------------------------------------------------------------
# 2. Exploratory Four-Group ANCOVA (Shared by Main & Threshold Sensitivity)
# ---------------------------------------------------------------------------

build_four_stage_factor <- function(cohort_df, labels = STAGE_SHORT_ORDER) {
  chrp_p_scores <- cohort_df$SIPS_P_total[cohort_df$group_label == "CHR-P"]
  chrp_median   <- median(chrp_p_scores)
  stopifnot(chrp_median == EXPECTED_CHRP_P_MEDIAN)

  low_label  <- labels[2L]
  high_label <- labels[3L]
  raw_stage  <- ifelse(
    cohort_df$group_label == "CHR-P",
    ifelse(cohort_df$SIPS_P_total <= chrp_median, low_label, high_label),
    cohort_df$group_label
  )
  stage_factor <- factor(raw_stage, levels = labels)

  stopifnot(
    length(stage_factor) == EXPECTED_N_ALL,
    !anyNA(stage_factor),
    all(as.integer(table(stage_factor)) == EXPECTED_STAGE_COUNTS)
  )
  stage_factor
}

compute_linear_contrast <- function(ols_fit, group_level, reference_level = "HC") {
  betas    <- coef(ols_fit)
  vcov_mat <- vcov(ols_fit)
  resid_df <- df.residual(ols_fit)

  contrast_vec <- as.numeric(names(betas) == paste0("stage_group", group_level)) -
    as.numeric(names(betas) == paste0("stage_group", reference_level))

  estimate <- sum(contrast_vec * betas)
  se       <- sqrt(drop(contrast_vec %*% vcov_mat %*% contrast_vec))
  t_stat   <- estimate / se
  p_raw    <- 2 * pt(-abs(t_stat), df = resid_df)
  ci_half  <- qt(0.975, df = resid_df) * se

  list(
    estimate = estimate,
    se       = se,
    lo95_raw = estimate - ci_half,
    hi95_raw = estimate + ci_half,
    t_stat   = t_stat,
    p_raw    = p_raw
  )
}

run_four_group_ancova <- function(cohort_df, check_emmeans = TRUE) {
  stage_group <- build_four_stage_factor(cohort_df, labels = STAGE_SHORT_ORDER)

  omnibus_rows  <- list()
  pairwise_rows <- list()

  for (metric_name in PRIMARY_FOUR_METRICS) {
    raw_lr <- extract_graph_feature(cohort_df, metric_name, "Lv3_Language", "LR")
    assert_all_finite(raw_lr, paste(metric_name, "Lv3_Language:LR"))

    model_df <- data.frame(
      y_lr        = raw_lr,
      stage_group = stage_group,
      age         = cohort_df$age,
      sex_factor  = cohort_df$sex_factor
    )

    ols_fit  <- lm(y_lr ~ stage_group + age + sex_factor, data = model_df)
    drop_res <- drop1(ols_fit, scope = ~ stage_group, test = "F")
    f_stat   <- drop_res[2L, "F value"]
    p_omni   <- drop_res[2L, "Pr(>F)"]
    df_resid <- df.residual(ols_fit)
    stopifnot(nobs(ols_fit) == EXPECTED_N_ALL)

    if (check_emmeans) {
      nested_cmp <- anova(lm(y_lr ~ age + sex_factor, data = model_df), ols_fit)
      stopifnot(abs(nested_cmp[2L, "Pr(>F)"] - p_omni) < 1e-10)
      emm_pairs <- as.data.frame(
        summary(pairs(emmeans::emmeans(ols_fit, ~ stage_group), reverse = TRUE), adjust = "none")
      )
    }

    omnibus_rows[[length(omnibus_rows) + 1L]] <- data.frame(
      metric = metric_name,
      method = "ANCOVA",
      stat   = f_stat,
      df1    = 3,
      df2    = df_resid,
      p      = p_omni,
      stringsAsFactors = FALSE
    )

    for (target_group in c("Low", "High", "FEP")) {
      ctr <- compute_linear_contrast(ols_fit, group_level = target_group, reference_level = "HC")

      if (check_emmeans) {
        emm_idx <- match(paste(target_group, "- HC"), emm_pairs$contrast)
        stopifnot(
          !is.na(emm_idx),
          abs(emm_pairs$p.value[emm_idx] - ctr$p_raw) < 1e-9,
          abs(emm_pairs$estimate[emm_idx] - ctr$estimate) < 1e-9
        )
      }

      pairwise_rows[[length(pairwise_rows) + 1L]] <- data.frame(
        metric      = metric_name,
        method      = "ANCOVA",
        contrast    = paste(target_group, "HC", sep = "-"),
        unit        = "raw L-R",
        estimate    = ctr$estimate,
        se          = ctr$se,
        lo95_raw    = ctr$lo95_raw,
        hi95_raw    = ctr$hi95_raw,
        t_or_Dunn_z = ctr$t_stat,
        p           = ctr$p_raw,
        stringsAsFactors = FALSE
      )
    }
  }

  omnibus_df  <- do.call(rbind, omnibus_rows)
  pairwise_df <- do.call(rbind, pairwise_rows)

  omnibus_df$pFDR         <- adjust_bh(omnibus_df$p)
  pairwise_df$pBonferroni <- pmin(1, 3 * pairwise_df$p)

  stopifnot(nrow(omnibus_df) == 4L, nrow(pairwise_df) == 12L)
  list(omnibus = omnibus_df, pairwise = pairwise_df)
}
