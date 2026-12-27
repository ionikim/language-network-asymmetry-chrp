# 1.2_asymmetry_4cov.R
# Unified 4-covariate hierarchical asymmetry models (age + sex + mean_FD + site; N = 187).
#
# Outputs (under final/tables/asymmetry_4cov/):
#   - Asymmetry.csv, Hemisphere.csv
#   - Sensitivity_Lv3_LMM.csv, Sensitivity_clustered_SE.csv

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(sandwich)
})

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
if (length(script_arg) == 1) {
  setwd(dirname(normalizePath(sub("^--file=", "", script_arg))))
}

source("00_data_loader.R")
source("inputs.R")

final_dir <- normalizePath("..")
tables <- file.path(final_dir, "tables/asymmetry_4cov")
figs   <- file.path(final_dir, "figures")
dir.create(tables, recursive = TRUE, showWarnings = FALSE)
dir.create(figs,   recursive = TRUE, showWarnings = FALSE)

bh      <- function(p) p.adjust(p, "BH")
savecsv <- function(x, name) write.csv(x, file.path(tables, paste0(name, ".csv")), row.names = FALSE)

MODULES_BY_LEVEL <- list(
  Lv3 = "Lv3_Language",
  Lv2 = c("Lv2_Wordprocessing", "Lv2_LanguageSensory", "Lv2_LanguageMotor"),
  Lv1 = c(
    "Lv1_WordRecognition",
    "Lv1_SemanticProcessing",
    "Lv1_SyntaticProcessing",
    "Lv1_AcousticLanguage",
    "Lv1_MotoricLanguage"
  )
)

# ---------------------------------------------------------------------------
# 1. Load Cohort (N = 200; Primary N = 187 HC vs CHR-P)
# ---------------------------------------------------------------------------
a <- load_cohort_dataset()
primary <- droplevels(subset(a, group_label != "FEP"))
stopifnot(nrow(primary) == 187, all(table(primary$group_factor) == c(91, 96)))

# ---------------------------------------------------------------------------
# 2. RQ1 — Hierarchical Group Comparison (Lv3 lm+HC3; Lv2/Lv1 lmer REML)
#    Unified covariates: age + sex_factor + mean_FD + site_factor
# ---------------------------------------------------------------------------
build_level_long_table <- function(cohort_df, metric_name, level_name, side) {
  module_list <- MODULES_BY_LEVEL[[level_name]]
  pieces <- vector("list", length(module_list))
  for (idx in seq_along(module_list)) {
    mod_name <- module_list[idx]
    pieces[[idx]] <- data.frame(
      subject      = cohort_df$subject,
      group_factor = cohort_df$group_factor,
      age          = cohort_df$age,
      sex_factor   = cohort_df$sex_factor,
      mean_FD      = cohort_df$mean_FD,
      site_factor  = cohort_df$site_factor,
      module       = mod_name,
      value        = extract_graph_feature(cohort_df, metric_name, mod_name, side),
      stringsAsFactors = FALSE
    )
  }
  long_df <- do.call(rbind, pieces)
  long_df$module  <- factor(long_df$module, levels = module_list)
  long_df$subject <- factor(long_df$subject)
  long_df
}

fit_hierarchical_group_model_4cov <- function(cohort_df, metric_name, level_name, side) {
  model_df <- build_level_long_table(cohort_df, metric_name, level_name, side)

  if (level_name %in% c("Lv1", "Lv2")) {
    model_fit <- lme4::lmer(
      value ~ group_factor * module + age + sex_factor + mean_FD + site_factor + (1 | subject),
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
    model_fit <- lm(
      value ~ group_factor + age + sex_factor + mean_FD + site_factor,
      data = model_df
    )
    marginal_means <- emmeans(
      model_fit,
      ~ group_factor,
      vcov. = vcovHC(model_fit, type = "HC3")
    )
    var_subject <- 0
  }

  contrasts_df <- as.data.frame(summary(contrast(marginal_means, "revpairwise", adjust = "none"), infer = TRUE))
  if (is.null(contrasts_df$module)) {
    contrasts_df$module <- MODULES_BY_LEVEL[[level_name]]
  }
  sd_total <- sqrt(var_subject + sigma(model_fit)^2)

  data.frame(
    d_std_CI_low  = contrasts_df[[grep("lower.CL|asymp.LCL", names(contrasts_df), value = TRUE)[1]]] / sd_total,
    d_std_CI_high = contrasts_df[[grep("upper.CL|asymp.UCL", names(contrasts_df), value = TRUE)[1]]] / sd_total,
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

result_chunks <- list()
for (metric_name in PRIMARY_FOUR_METRICS) {
  for (level_name in names(MODULES_BY_LEVEL)) {
    for (side in c("LR", "Left")) {
      if (level_name == "Lv3" && side == "Left") next
      result_chunks[[length(result_chunks) + 1]] <- fit_hierarchical_group_model_4cov(
        primary, metric_name, level_name, side
      )
    }
  }
}
net <- do.call(rbind, result_chunks)
net$family <- with(net, ifelse(level == "Lv3", "Lv3", paste(level, metric, analysis)))
net$pFDR   <- ave(net$p, net$family, FUN = bh)
savecsv(net, "Asymmetry")

# ---------------------------------------------------------------------------
# 3. RQ1 — Fig 2B Lv3 Left & Right Separately (lm + HC3, 4 covariates, Bonf x2)
# ---------------------------------------------------------------------------
hemi_rows <- list()
primary_h <- primary
primary_h$group <- factor(primary_h$group_label, levels = c("HC", "CHR-P"))
for (metric in PRIMARY_FOUR_METRICS) {
  for (side in c("Left", "Right")) {
    primary_h$value <- extract_graph_feature(primary_h, metric, "Lv3_Language", side)
    fit  <- lm(value ~ group + age + sex_factor + mean_FD + site_factor, data = primary_h, na.action = na.fail)
    V    <- sandwich::vcovHC(fit, type = "HC3")
    grid <- emmeans(fit, ~ group, weights = "proportional", vcov. = V)
    mu   <- as.data.frame(confint(grid))
    ct   <- as.data.frame(summary(contrast(grid, "revpairwise", adjust = "none"), infer = TRUE))
    stopifnot(df.residual(fit) == 181, abs(ct$estimate - coef(fit)[2]) < 1e-10)
    hemi_rows[[length(hemi_rows) + 1]] <- data.frame(
      metric, hemisphere = side, effect = paste("CHR-P - HC,", side),
      model = "LM + HC3 (4-cov)", N = nobs(fit), df = ct$df,
      estimate = ct$estimate, SE = ct$SE, lo95 = ct$lower.CL, hi95 = ct$upper.CL,
      d_std = ct$estimate / sigma(fit), p = ct$p.value,
      HC = mu$emmean[1], HC_lo = mu$lower.CL[1], HC_hi = mu$upper.CL[1],
      CHRP = mu$emmean[2], CHRP_lo = mu$lower.CL[2], CHRP_hi = mu$upper.CL[2]
    )
  }
}
hemi <- do.call(rbind, hemi_rows)
hemi$pBonferroni <- ave(hemi$p, hemi$metric, FUN = function(x) p.adjust(x, "bonferroni"))
stopifnot(all(hemi$pBonferroni == pmin(1, 2 * hemi$p)))
savecsv(hemi, "Hemisphere")

# ---------------------------------------------------------------------------
# 4. RQ2 — Within-CHR-P Continuous Clinical Associations (Spearman + 4-cov OLS)
# ---------------------------------------------------------------------------
score_specs <- list(
  list(column = "SIPS_P_total", label = "P_total"),
  list(column = "SIPS_N_total", label = "N_total")
)
sym_rows <- list()
for (metric_name in PRIMARY_FOUR_METRICS) {
  raw_lr_all <- extract_graph_feature(a, metric_name, "Lv3_Language", "LR")
  for (spec in score_specs) {
    valid_mask <- a$group_label == "CHR-P" & is.finite(a[[spec$column]])
    sub_df <- data.frame(
      raw_lr      = raw_lr_all[valid_mask],
      sips_score  = a[[spec$column]][valid_mask],
      age         = a$age[valid_mask],
      sex_factor  = a$sex_factor[valid_mask],
      mean_FD     = a$mean_FD[valid_mask],
      site_factor = a$site_factor[valid_mask]
    )
    sp_fit   <- suppressWarnings(cor.test(sub_df$raw_lr, sub_df$sips_score, method = "spearman", exact = FALSE))
    ols_fit  <- lm(raw_lr ~ sips_score + age + sex_factor + mean_FD + site_factor, data = sub_df)
    ols_coef <- summary(ols_fit)$coefficients["sips_score", ]
    ols_ci   <- confint(ols_fit)["sips_score", ]

    sym_rows[[length(sym_rows) + 1]] <- data.frame(
      metric         = metric_name,
      score          = spec$label,
      n              = nrow(sub_df),
      spearman_rho   = unname(sp_fit$estimate),
      spearman_p     = sp_fit$p.value,
      cov4_slope     = unname(ols_coef[["Estimate"]]),
      cov4_ci_low    = unname(ols_ci[[1]]),
      cov4_ci_high   = unname(ols_ci[[2]]),
      cov4_p         = unname(ols_coef[["Pr(>|t|)"]]),
      stringsAsFactors = FALSE
    )
  }
}
sym <- do.call(rbind, sym_rows)
sym$spearman_pFDR <- ave(sym$spearman_p, sym$score, FUN = bh)
sym$cov4_pFDR     <- ave(sym$cov4_p,     sym$score, FUN = bh)
savecsv(sym, "Symptoms")

# ---------------------------------------------------------------------------
# 5. Supplementary S2 — Exploratory 4-Group ANCOVA (4 covariates)
# ---------------------------------------------------------------------------
m_med <- median(a$SIPS_P_total[a$group_label == "CHR-P"])
a$g <- factor(
  ifelse(a$group_label == "CHR-P", ifelse(a$SIPS_P_total <= m_med, "Low", "High"), a$group_label),
  levels = c("HC", "Low", "High", "FEP")
)
stopifnot(m_med == 10.5, all(table(a$g) == c(91, 48, 48, 13)))

om <- ph <- NULL
for (metric in PRIMARY_FOUR_METRICS) {
  a$y   <- extract_graph_feature(a, metric, "Lv3_Language", "LR")
  model <- lm(y ~ g + age + sex_factor + mean_FD + site_factor, a)
  test  <- drop1(model, scope = ~g, test = "F")
  stat  <- test[2, "F value"]
  pval  <- test[2, "Pr(>F)"]
  df_r  <- df.residual(model)
  em    <- as.data.frame(summary(pairs(emmeans::emmeans(model, ~g), reverse = TRUE), adjust = "none"))
  om    <- rbind(om, data.frame(metric, method = "ANCOVA (4-cov)", stat, df1 = 3, df2 = df_r, p = pval))

  for (j in c("Low", "High", "FEP")) {
    L   <- as.numeric(names(coef(model)) == paste0("g", j))
    est <- sum(L * coef(model))
    se  <- sqrt(drop(L %*% vcov(model) %*% L))
    z   <- est / se
    raw <- 2 * pt(-abs(z), df_r)
    lo  <- est - qt(0.975, df_r) * se
    hi  <- est + qt(0.975, df_r) * se
    idx <- match(paste(j, "-", "HC"), em$contrast)
    stopifnot(abs(em$p.value[idx] - raw) < 1e-9, abs(em$estimate[idx] - est) < 1e-9)
    ph <- rbind(ph, data.frame(
      metric, method = "ANCOVA (4-cov)", contrast = paste(j, "HC", sep = "-"),
      unit = "raw L-R", estimate = est, se, lo95_raw = lo, hi95_raw = hi,
      t_or_Dunn_z = z, p = raw
    ))
  }
}
om$pFDR        <- bh(om$p)
ph$pBonferroni <- pmin(1, 3 * ph$p)
savecsv(om, "ANCOVA_omnibus")
savecsv(ph, "ANCOVA_pairwise")

# ---------------------------------------------------------------------------
# 6. Sensitivity — Subject-Clustered HC1 SE (for singular Lv2/Lv1) & Joint LMM
# ---------------------------------------------------------------------------
diagnose_hc1 <- function(metric, level, side) {
  d   <- build_level_long_table(primary, metric, level, side)
  fit <- lm(value ~ group_factor * module + age + sex_factor + mean_FD + site_factor, d)
  v   <- sandwich::vcovCL(fit, cluster = d$subject, type = "HC1")
  gr  <- emmeans(fit, ~ group_factor | module, vcov. = v, df = length(unique(d$subject)) - 1)
  z   <- as.data.frame(contrast(gr, "revpairwise", adjust = "none"))
  data.frame(metric, level, side, module = z$module, estimate = z$estimate, p = z$p.value, pFDR = bh(z$p.value))
}

singular_families <- unique(subset(net, isTRUE(singular) | (!is.na(singular) & singular))[, c("metric", "level", "analysis")])
if (nrow(singular_families) > 0) {
  hc1_list <- lapply(seq_len(nrow(singular_families)), function(i) {
    diagnose_hc1(singular_families$metric[i], singular_families$level[i], singular_families$analysis[i])
  })
  savecsv(do.call(rbind, hc1_list), "Sensitivity_clustered_SE")
}

# Joint LMM sensitivity for Fig 2B (4 covariates)
joint_list <- lapply(PRIMARY_FOUR_METRICS, function(metric_name) {
  sub_df <- primary
  sub_df$age_c <- sub_df$age - mean(sub_df$age)
  sub_df$fd_c  <- sub_df$mean_FD - mean(sub_df$mean_FD)
  hemi_long <- rbind(
    data.frame(
      subject = sub_df$subject, group = sub_df$group_label,
      age_c = sub_df$age_c, sex_factor = sub_df$sex_factor,
      fd_c = sub_df$fd_c, site_factor = sub_df$site_factor,
      hemisphere = "Left",
      value = extract_graph_feature(sub_df, metric_name, "Lv3_Language", "Left"),
      stringsAsFactors = FALSE
    ),
    data.frame(
      subject = sub_df$subject, group = sub_df$group_label,
      age_c = sub_df$age_c, sex_factor = sub_df$sex_factor,
      fd_c = sub_df$fd_c, site_factor = sub_df$site_factor,
      hemisphere = "Right",
      value = extract_graph_feature(sub_df, metric_name, "Lv3_Language", "Right"),
      stringsAsFactors = FALSE
    )
  )
  hemi_long$group      <- factor(hemi_long$group, levels = c("HC", "CHR-P"))
  hemi_long$hemisphere <- factor(hemi_long$hemisphere, levels = c("Left", "Right"))
  hemi_long$subject    <- factor(hemi_long$subject)
  fit <- lme4::lmer(value ~ group * hemisphere + age_c + sex_factor + fd_c + site_factor + (1 | subject), data = hemi_long, REML = TRUE)
  sd_tot <- sqrt(as.numeric(VarCorr(fit)$subject) + sigma(fit)^2)
  em_h <- emmeans(fit, ~ group | hemisphere, lmer.df = "satterthwaite", lmerTest.limit = Inf)
  se_df <- as.data.frame(summary(contrast(em_h, "revpairwise"), infer = TRUE))
  data.frame(
    singular = isSingular(fit), metric = metric_name,
    effect = paste("CHR-P - HC,", se_df$hemisphere),
    estimate = se_df$estimate, d_std = se_df$estimate / sd_tot, p = se_df$p.value,
    stringsAsFactors = FALSE
  )
})
joint_df <- do.call(rbind, joint_list)
joint_df$pBonferroni <- ave(joint_df$p, joint_df$metric, FUN = function(x) p.adjust(x, "bonferroni"))
savecsv(joint_df, "Sensitivity_Lv3_LMM")

# ---------------------------------------------------------------------------
# 7. Render Figures 2, 3 (Main) and S2 (Supplementary 4-Group)
# ---------------------------------------------------------------------------
source("1.3_figures_2_3.R")
cat("Completed Thesis 4-covariate tables and Figures 2, 3, S2.\n")
