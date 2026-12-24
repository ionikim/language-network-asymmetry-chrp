# run_all.R
# Main entry point reproducing all primary manuscript tables (12 CSVs) and Figures 2-4.
#
# Usage:
#   Rscript 01_statistics/run_all.R
#   PAPER_OUTPUT="path/to/custom_out" Rscript 01_statistics/run_all.R
#
# Default output directory:
#   <repo_root>/analysis_results/{table,figure}

locate_script_dir <- function() {
  if (file.exists("00_config_and_utils.R")) return(getwd())
  file_arg <- grep("^--file=", commandArgs(), value = TRUE)
  if (length(file_arg) == 1L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg))))
  }
  stop("Run this script from 01_statistics/ or via Rscript 01_statistics/run_all.R.")
}

main <- function() {
  script_dir <- locate_script_dir()
  setwd(script_dir)

  source("00_config_and_utils.R")
  source("01_data_loader.R")
  source("02_table1.R")
  source("03_language_asymmetry.R")
  source("04_symptoms_and_ancova.R")
  source("05_sensitivity_models.R")
  source("06_figures.R")

  paths <- resolve_output_paths()
  message("=== Output root: ", paths$root, " ===")

  # 1. Load Cohort (N = 200) and Primary Subset (HC + CHR-P, N = 187)
  cohort_df  <- load_cohort_dataset(threshold = "Th03")
  primary_df <- subset_primary_cohort(cohort_df)

  # 2. Table 1 Demographics & Clinical Summaries
  table1 <- run_table1_analyses(cohort_df)
  save_table_csv(table1$isced_chi2,   "ISCED_chi2",          paths$tables)
  save_table_csv(table1$isced_counts, "ISCED_counts",        paths$tables)
  save_table_csv(table1$pairwise,     "Table1_pairwise",     paths$tables)
  save_table_csv(table1$tests,        "Table1_tests",        paths$tables)
  save_table_csv(table1$descriptives, "Table1_descriptives", paths$tables)

  # 3. Language Network Asymmetry (Lv3/Lv2/Lv1) & Lv3 Hemisphere Follow-Up
  hemisphere_df <- run_lv3_hemisphere_analyses(primary_df)
  save_table_csv(hemisphere_df, "Hemisphere", paths$tables)

  asymmetry_df <- run_hierarchical_asymmetry_analyses(primary_df)
  save_table_csv(asymmetry_df, "Asymmetry", paths$tables)

  # 4. Within-CHR-P Symptom Associations & Exploratory Four-Group ANCOVA
  ancova <- run_four_group_ancova(cohort_df, check_emmeans = TRUE)
  stopifnot(
    sum(ancova$pairwise$pBonferroni < 0.05) == 4L,
    all(ancova$omnibus$pFDR > 0.05),
    !any(ancova$pairwise$pBonferroni < 0.05 & grepl("FEP", ancova$pairwise$contrast))
  )
  save_table_csv(ancova$omnibus,  "ANCOVA_omnibus",  paths$tables)
  save_table_csv(ancova$pairwise, "ANCOVA_pairwise", paths$tables)

  symptoms_df <- run_within_chrp_symptom_analyses(cohort_df)
  save_table_csv(symptoms_df, "Symptoms", paths$tables)

  # 5. Diagnostic Sensitivity Models (Clustered SE & Joint Lv3 LMM)
  clustered_se_df <- run_clustered_se_sensitivity(primary_df)
  save_table_csv(clustered_se_df, "Sensitivity_clustered_SE", paths$tables)

  joint_lmm_df <- run_lv3_joint_lmm_sensitivity(primary_df)
  save_table_csv(joint_lmm_df, "Sensitivity_Lv3_LMM", paths$tables)

  # 6. Publication Figures 2, 3, and 4
  generate_all_figures(
    cohort_df          = cohort_df,
    asymmetry_df       = asymmetry_df,
    hemisphere_df      = hemisphere_df,
    ancova_pairwise_df = ancova$pairwise,
    figure_dir         = paths$figures
  )

  # 7. Capture Session Info for Reproducibility
  capture.output(sessionInfo(), file = file.path(paths$tables, "sessionInfo.txt"))
  message("=== DONE: Saved 12 tables and Figures 2-4 to ", paths$root, " ===")
}

if (sys.nframe() == 0L) {
  main()
}
