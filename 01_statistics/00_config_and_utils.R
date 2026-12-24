# 00_config_and_utils.R
# Shared paths, constants, and helper functions for the R analyses (N = 200; primary N = 187).

# Resolve repository root whether run from repo root or 01_statistics/
PROJECT_ROOT <- normalizePath(
  if (dir.exists("01_statistics")) "." else "..",
  winslash = "/",
  mustWork = FALSE
)
DATA_ROOT <- Sys.getenv("THESIS_DATA", unset = file.path(PROJECT_ROOT, "data"))
if (!nzchar(DATA_ROOT)) DATA_ROOT <- file.path(PROJECT_ROOT, "data")

CLINICAL_DIR <- file.path(DATA_ROOT, "clinical")
GRAPH_DIR    <- file.path(DATA_ROOT, "graph_GSfix")

# Default output root (analysis_results/, excluded from version control via .gitignore)
DEFAULT_OUTPUT_ROOT <- file.path(PROJECT_ROOT, "analysis_results")
REFERENCE_TABLE_DIR <- file.path(PROJECT_ROOT, "analysis_results", "table")

# Group factor orders
GROUP_ORDER_ALL     <- c("HC", "CHR-P", "FEP")
GROUP_ORDER_PRIMARY <- c("HC", "CHR-P")
STAGE_ORDER_FOUR    <- c("HC", "CHR-P Low", "CHR-P High", "FEP")
STAGE_SHORT_ORDER   <- c("HC", "Low", "High", "FEP")

# Expected sample sizes for basic data checks
EXPECTED_N_ALL           <- 200L
EXPECTED_N_PRIMARY       <- 187L
EXPECTED_GROUP_COUNTS    <- c(91L, 96L, 13L)
EXPECTED_PRIMARY_COUNTS  <- c(91L, 96L)
EXPECTED_STAGE_COUNTS    <- c(91L, 48L, 48L, 13L)
EXPECTED_CHRP_P_MEDIAN   <- 10.5
RANDOM_SEED_MAIN         <- 187L

PRIMARY_FOUR_METRICS <- c(
  "L_density",
  "L_clustering_coef_b",
  "G_nodal_efficiency_b",
  "G_eigen_centrality_b"
)

METRIC_DISPLAY_TITLES <- c(
  "Local\ndensity",
  "Local\nclustering coefficient",
  "Global\nnodal efficiency",
  "Global\neigenvector centrality"
)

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

MODULE_KEYS_ORDERED <- unlist(MODULES_BY_LEVEL, use.names = FALSE)
MODULE_DISPLAY_LABELS <- c(
  "Whole network",
  "Word processing",
  "Language sensory",
  "Language motor",
  "Word recognition",
  "Semantic processing",
  "Syntactic processing",
  "Acoustic language",
  "Motor language"
)

PROPORTIONAL_THRESHOLDS <- c("Th02", "Th03", "Th04")

# ---------------------------------------------------------------------------
# Path Resolution & Shared Statistical / I/O Utilities
# ---------------------------------------------------------------------------

resolve_output_paths <- function(output_root = Sys.getenv("PAPER_OUTPUT", unset = "")) {
  root_dir <- if (nzchar(trimws(output_root))) output_root else DEFAULT_OUTPUT_ROOT
  table_dir  <- file.path(root_dir, "table")
  figure_dir <- file.path(root_dir, "figure")

  dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

  list(root = root_dir, tables = table_dir, figures = figure_dir)
}

adjust_bh <- function(p_values) {
  p.adjust(p_values, method = "BH")
}

save_table_csv <- function(data_frame, file_stem, table_dir) {
  stopifnot(is.data.frame(data_frame), nzchar(file_stem), dir.exists(table_dir))
  out_path <- file.path(table_dir, paste0(file_stem, ".csv"))
  write.csv(data_frame, out_path, row.names = FALSE)
  invisible(out_path)
}

assert_all_finite <- function(values, label = "values") {
  if (!is.numeric(values) || !all(is.finite(values))) {
    stop(sprintf("Contract violation: '%s' contains non-finite (NA/NaN/Inf) entries.", label))
  }
  invisible(TRUE)
}
