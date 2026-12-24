# 05_sensitivity_models.R
# Diagnostic sensitivity models:
#   1. Subject-clustered HC1 sandwich SEs for singular LMMs.
#   2. Joint Lv3 group-by-hemisphere LMM sensitivity check.

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(sandwich)
})

# ---------------------------------------------------------------------------
# 1. Subject-Clustered HC1 Sandwich SE Follow-Up for Singular LMMs
# ---------------------------------------------------------------------------

fit_clustered_se_model <- function(primary_df, metric_name, level_name, side) {
  long_df  <- build_level_long_table(primary_df, metric_name, level_name, side)
  ols_fit  <- lm(value ~ group_factor * module + age + sex_factor, data = long_df)
  cl_vcov  <- sandwich::vcovCL(ols_fit, cluster = long_df$subject, type = "HC1")
  n_subj   <- length(unique(long_df$subject))
  emm_grid <- emmeans(ols_fit, ~ group_factor | module, vcov. = cl_vcov, df = n_subj - 1L)
  ctr_df   <- as.data.frame(contrast(emm_grid, "revpairwise", adjust = "none"))

  data.frame(
    metric   = metric_name,
    level    = level_name,
    side     = side,
    module   = ctr_df$module,
    estimate = ctr_df$estimate,
    p        = ctr_df$p.value,
    pFDR     = adjust_bh(ctr_df$p.value),
    stringsAsFactors = FALSE
  )
}

run_clustered_se_sensitivity <- function(primary_df) {
  singular_targets <- list(
    list(metric = "L_clustering_coef_b",  level = "Lv2", side = "LR"),
    list(metric = "G_eigen_centrality_b", level = "Lv1", side = "Left"),
    list(metric = "G_eigen_centrality_b", level = "Lv2", side = "Left")
  )

  pieces <- lapply(singular_targets, function(spec) {
    fit_clustered_se_model(primary_df, spec$metric, spec$level, spec$side)
  })
  do.call(rbind, pieces)
}

# ---------------------------------------------------------------------------
# 2. Previous Joint Lv3 Group x Hemisphere LMM (Sensitivity Only)
# ---------------------------------------------------------------------------

fit_lv3_hemisphere_joint_lmm <- function(primary_df, metric_name) {
  sub_df <- primary_df[primary_df$group_label %in% GROUP_ORDER_PRIMARY, ]
  sub_df$age_centered <- sub_df$age - mean(sub_df$age)

  left_vals  <- extract_graph_feature(sub_df, metric_name, "Lv3_Language", "Left")
  right_vals <- extract_graph_feature(sub_df, metric_name, "Lv3_Language", "Right")
  assert_all_finite(left_vals,  paste(metric_name, "Lv3_Language:Left"))
  assert_all_finite(right_vals, paste(metric_name, "Lv3_Language:Right"))

  hemi_long <- rbind(
    data.frame(
      subject      = sub_df$subject,
      group        = sub_df$group_label,
      age_centered = sub_df$age_centered,
      sex_factor   = sub_df$sex_factor,
      hemisphere   = "Left",
      value        = left_vals,
      stringsAsFactors = FALSE
    ),
    data.frame(
      subject      = sub_df$subject,
      group        = sub_df$group_label,
      age_centered = sub_df$age_centered,
      sex_factor   = sub_df$sex_factor,
      hemisphere   = "Right",
      value        = right_vals,
      stringsAsFactors = FALSE
    )
  )
  hemi_long$group      <- factor(hemi_long$group, levels = GROUP_ORDER_PRIMARY)
  hemi_long$hemisphere <- factor(hemi_long$hemisphere, levels = c("Left", "Right"))
  hemi_long$subject    <- factor(hemi_long$subject)

  hemi_fit <- lme4::lmer(
    value ~ group * hemisphere + age_centered + sex_factor + (1 | subject),
    data = hemi_long,
    REML = TRUE
  )
  sd_total <- sqrt(as.numeric(VarCorr(hemi_fit)$subject) + sigma(hemi_fit)^2)

  em_hemi <- emmeans(hemi_fit, ~ group | hemisphere, lmer.df = "satterthwaite", lmerTest.limit = Inf)
  simple_effects <- as.data.frame(summary(contrast(em_hemi, "revpairwise"), infer = TRUE))
  interaction_df <- as.data.frame(summary(
    contrast(em_hemi, interaction = c("revpairwise", "revpairwise"), by = NULL),
    infer = TRUE
  ))

  data.frame(
    singular = isSingular(hemi_fit),
    metric   = metric_name,
    effect   = c(paste0("CHR-P - HC, ", simple_effects$hemisphere), "Interaction: (CHR-P - HC) Right - Left"),
    estimate = c(simple_effects$estimate, interaction_df$estimate),
    d_std    = c(simple_effects$estimate, interaction_df$estimate) / sd_total,
    p        = c(simple_effects$p.value, interaction_df$p.value),
    stringsAsFactors = FALSE
  )
}

run_lv3_joint_lmm_sensitivity <- function(primary_df) {
  all_rows <- do.call(
    rbind,
    lapply(PRIMARY_FOUR_METRICS, function(metric_name) {
      fit_lv3_hemisphere_joint_lmm(primary_df, metric_name)
    })
  )
  simple_rows <- subset(all_rows, !startsWith(effect, "Interaction"))
  simple_rows$pBonferroni <- ave(
    simple_rows$p,
    simple_rows$metric,
    FUN = function(p) p.adjust(p, method = "bonferroni")
  )
  simple_rows
}
