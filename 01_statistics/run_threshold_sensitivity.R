# run_threshold_sensitivity.R
# Proportional threshold sensitivity analysis across Th02 (20%), Th03 (30%, primary), and Th04 (40%).
# Reuses the exact same modeling functions from 03_language_asymmetry.R and 04_symptoms_and_ancova.R.
#
# Usage:
#   Rscript 01_statistics/run_threshold_sensitivity.R

locate_script_dir <- function() {
  if (file.exists("00_config_and_utils.R")) return(getwd())
  file_arg <- grep("^--file=", commandArgs(), value = TRUE)
  if (length(file_arg) == 1L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg))))
  }
  stop("Run this script from 01_statistics/ or via Rscript 01_statistics/run_threshold_sensitivity.R.")
}

format_threshold_ancova_omnibus <- function(omnibus_df, threshold_label) {
  data.frame(
    threshold = threshold_label,
    metric    = omnibus_df$metric,
    stat      = omnibus_df$stat,
    df1       = omnibus_df$df1,
    df2       = omnibus_df$df2,
    p         = omnibus_df$p,
    pFDR      = omnibus_df$pFDR,
    stringsAsFactors = FALSE
  )
}

format_threshold_ancova_pairwise <- function(pairwise_df, threshold_label) {
  data.frame(
    threshold   = threshold_label,
    metric      = pairwise_df$metric,
    contrast    = pairwise_df$contrast,
    unit        = pairwise_df$unit,
    estimate    = pairwise_df$estimate,
    se          = pairwise_df$se,
    lo95_raw    = pairwise_df$lo95_raw,
    hi95_raw    = pairwise_df$hi95_raw,
    t_value     = pairwise_df$t_or_Dunn_z,
    p           = pairwise_df$p,
    pBonferroni = pairwise_df$pBonferroni,
    stringsAsFactors = FALSE
  )
}

main <- function() {
  script_dir <- locate_script_dir()
  setwd(script_dir)

  source("00_config_and_utils.R")
  source("01_data_loader.R")
  source("03_language_asymmetry.R")
  source("04_symptoms_and_ancova.R")

  paths <- resolve_output_paths()

  all_asymmetry  <- list()
  all_hemisphere <- list()
  all_symptoms   <- list()
  all_anc_omni   <- list()
  all_anc_pair   <- list()

  for (threshold in PROPORTIONAL_THRESHOLDS) {
    message("=== Running threshold sensitivity: ", threshold, " ===")
    cohort_df  <- load_cohort_dataset(threshold = threshold)
    primary_df <- subset_primary_cohort(cohort_df)

    asym_df <- run_hierarchical_asymmetry_analyses(primary_df)
    asym_df$threshold <- threshold
    all_asymmetry[[threshold]] <- asym_df

    hemi_df <- run_lv3_hemisphere_analyses(primary_df)
    hemi_df$threshold <- threshold
    all_hemisphere[[threshold]] <- hemi_df

    sym_df <- run_within_chrp_symptom_analyses(cohort_df)
    sym_df$threshold <- threshold
    all_symptoms[[threshold]] <- sym_df

    ancova <- run_four_group_ancova(cohort_df, check_emmeans = FALSE)
    all_anc_omni[[threshold]] <- format_threshold_ancova_omnibus(ancova$omnibus, threshold)
    all_anc_pair[[threshold]] <- format_threshold_ancova_pairwise(ancova$pairwise, threshold)
  }

  tables_to_save <- list(
    Sensitivity_thresholds_Asymmetry       = do.call(rbind, all_asymmetry),
    Sensitivity_thresholds_Hemisphere      = do.call(rbind, all_hemisphere),
    Sensitivity_thresholds_Symptoms        = do.call(rbind, all_symptoms),
    Sensitivity_thresholds_ANCOVA_omnibus  = do.call(rbind, all_anc_omni),
    Sensitivity_thresholds_ANCOVA_pairwise = do.call(rbind, all_anc_pair)
  )

  for (stem in names(tables_to_save)) {
    df <- tables_to_save[[stem]]
    rownames(df) <- NULL
    save_table_csv(df, stem, paths$tables)
  }

  message("=== DONE: Saved 5 threshold sensitivity tables to ", paths$tables, " ===")
}

if (sys.nframe() == 0L) {
  main()
}
