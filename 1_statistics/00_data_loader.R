# 00_data_loader.R
# Shared, single-source-of-truth data loader for Results 1-4 (N = 200).
#
# Why a shared loader?
#   Previously, every script duplicated 60-150 lines of CocoPsy/FETZ Excel
#   merging and ID cleaning. Isolating data wrangling here separates
#   "data plumbing" from "statistical modeling" (Programmer's Brain principle).

suppressPackageStartupMessages(library(readxl))

# Resolve thesis root relative to working directory or script location (portable across machines)
.resolve_thesis_root <- function() {
  cur_dir <- normalizePath(getwd(), mustWork = TRUE)
  for (rel_path in c(".", "..", "../..")) {
    cand <- normalizePath(file.path(cur_dir, rel_path), mustWork = FALSE)
    if (dir.exists(file.path(cand, "data/clinical"))) {
      return(cand)
    }
  }
  stop("Could not locate thesis root containing data/clinical/ from: ", cur_dir)
}

PROJECT_ROOT <- .resolve_thesis_root()
CLINICAL_DIR <- file.path(PROJECT_ROOT, "data/clinical")
GRAPH_DIR    <- file.path(PROJECT_ROOT, "data/graph_GSfix")

GROUP_ORDER  <- c("HC", "CHR-P", "FEP")
PRIMARY_FOUR_METRICS <- c(
  "L_density",
  "L_clustering_coef_b",
  "G_nodal_efficiency_b",
  "G_eigen_centrality_b"
)

# ---------------------------------------------------------------------------
# Small, Explicit Parsing Helpers
# ---------------------------------------------------------------------------
clean_subject_id <- function(raw_ids) {
  sub("[.]0$", "", trimws(as.character(raw_ids)))
}

to_numeric_safe <- function(raw_values) {
  parsed <- suppressWarnings(as.numeric(as.character(raw_values)))
  parsed[is.nan(parsed)] <- NA_real_
  parsed
}

extract_numeric_columns <- function(df, column_names) {
  out <- lapply(column_names, function(col) to_numeric_safe(df[[col]]))
  as.data.frame(setNames(out, column_names), check.names = FALSE)
}

# ---------------------------------------------------------------------------
# Core Loader: N = 200 Graph + Demographics + Clinical + Head Motion
# ---------------------------------------------------------------------------
load_cohort_dataset <- function(threshold = "Th03") {
  # 1. Load ComBat-harmonized graph dataset (already N = 200, site-harmonized)
  graph_path <- file.path(GRAPH_DIR, paste0("combat_graph_dataset_3group_", threshold, ".csv"))
  stopifnot(file.exists(graph_path))
  graph_df <- read.csv(graph_path, check.names = FALSE, stringsAsFactors = FALSE)
  graph_df$id_clean <- clean_subject_id(graph_df$id)
  graph_df$site     <- trimws(graph_df$site)
  graph_df$subject  <- paste0(graph_df$id_clean, "_", graph_df$site)

  # 2. Load CocoPsy clinical & demographic sheet (+ FEP clinical patch where missing)
  coco_raw <- as.data.frame(read_excel(file.path(CLINICAL_DIR, "demographics_first_cohort.xlsx")))
  coco_raw$id_clean <- clean_subject_id(coco_raw$id)
  patch_path <- file.path(CLINICAL_DIR, "cocopsy_fep_clinical_patch.csv")
  if (file.exists(patch_path)) {
    patch_df <- read.csv(patch_path, check.names = FALSE, stringsAsFactors = FALSE)
    patch_df$id_clean <- clean_subject_id(patch_df$id)
    shared_cols <- intersect(setdiff(names(patch_df), c("id", "id_clean")), names(coco_raw))
    for (r_idx in seq_len(nrow(patch_df))) {
      m_idx <- match(patch_df$id_clean[r_idx], coco_raw$id_clean)
      if (!is.na(m_idx)) {
        for (col in shared_cols) {
          cur_val <- coco_raw[[col]][m_idx]
          new_val <- patch_df[[col]][r_idx]
          if ((is.na(cur_val) || trimws(as.character(cur_val)) == "") &&
              !is.na(new_val) && trimws(as.character(new_val)) != "") {
            coco_raw[[col]][m_idx] <- new_val
          }
        }
      }
    }
  }
  coco_p   <- extract_numeric_columns(coco_raw, paste0("sisop", 1:5, "_t"))
  coco_n   <- extract_numeric_columns(coco_raw, paste0("sison", 1:6, "_t"))
  coco_coper  <- to_numeric_safe(coco_raw$spi_coper_gesamt_t)
  coco_coper[coco_coper == 88] <- NA_real_
  coco_cogdis <- to_numeric_safe(coco_raw$spi_cogdis_gesamt_t)
  coco_cogdis[coco_cogdis == 88] <- NA_real_
  coco_df  <- data.frame(
    id_clean        = coco_raw$id_clean,
    site            = "CocoPsy",
    education_isced = to_numeric_safe(coco_raw$ISCEDTotal),
    coper_met       = coco_coper,
    cogdis_met      = coco_cogdis,
    SIPS_P_total    = rowSums(coco_p),
    SIPS_N_total    = rowSums(coco_n),
    rwt_swords_raw  = to_numeric_safe(coco_raw$rwt_swoerter_t),
    rwt_animals_raw = to_numeric_safe(coco_raw$rwt_tierwoerter_t),
    ppvt_raw        = to_numeric_safe(coco_raw$ppvt_rohw_t),
    stringsAsFactors = FALSE
  )

  # 3. Load FETZ behavioral sheet
  fetz_raw <- as.data.frame(read_excel(file.path(CLINICAL_DIR, "Demographic_FETZ_open.xlsx"), sheet = "behavior"))
  fetz_p   <- extract_numeric_columns(fetz_raw, paste0("sisop", 1:5))
  fetz_n   <- extract_numeric_columns(fetz_raw, paste0("sison", 1:6, "_t"))
  fetz_df  <- data.frame(
    id_clean        = clean_subject_id(fetz_raw$id),
    site            = "FETZ",
    education_isced = NA_real_, # Not recorded in FETZ cohort
    coper_met       = NA_real_, # Not recorded in FETZ cohort
    cogdis_met      = NA_real_, # Not recorded in FETZ cohort
    SIPS_P_total    = rowSums(fetz_p),
    SIPS_N_total    = rowSums(fetz_n),
    rwt_swords_raw  = to_numeric_safe(fetz_raw$rwt_swords_t),
    rwt_animals_raw = to_numeric_safe(fetz_raw$rwt_animals_t),
    ppvt_raw        = to_numeric_safe(fetz_raw$ppvt_rohw_t),
    stringsAsFactors = FALSE
  )

  keys=c(paste0("P",1:5),paste0("N",1:6))
  coco_df[keys]=cbind(coco_p,coco_n)
  fetz_df[keys]=cbind(fetz_p,fetz_n)
  clinical_df <- rbind(coco_df, fetz_df)
  stopifnot(!anyDuplicated(clinical_df[, c("id_clean", "site")]))

  # 4. Merge clinical columns onto the 200-subject graph table (preserving row order)
  merged_df <- merge(graph_df, clinical_df, by = c("id_clean", "site"), all.x = TRUE, sort = FALSE)
  merged_df <- merged_df[match(graph_df$subject, merged_df$subject), ]

  # Standardize factor levels (HC = reference group throughout all models)
  merged_df$group_factor <- factor(merged_df$group_label, levels = GROUP_ORDER)
  merged_df$sex_factor   <- factor(merged_df$sex, levels = c(0, 1), labels = c("Male", "Female"))
  merged_df$site_factor  <- factor(merged_df$site, levels = c("CocoPsy", "FETZ"))

  # Integrity checks (fail fast if anything is misaligned)
  stopifnot(
    nrow(merged_df) == 200,
    !anyDuplicated(merged_df$subject),
    all(table(merged_df$group_factor) == c(91, 96, 13)),
    !anyNA(merged_df[, c("age", "sex_factor", "site_factor", "mean_FD")])
  )

  merged_df
}

# Compute Left, Right, L-R asymmetry, or Bilateral value for one metric x module
extract_graph_feature <- function(cohort_df, metric_name, module_name, side) {
  prefix <- paste0(metric_name, "__", module_name)
  if (side == "Bilateral") {
    return(to_numeric_safe(cohort_df[[prefix]]))
  }
  if (side == "LR") {
    left_vals  <- to_numeric_safe(cohort_df[[paste0(prefix, "_Left")]])
    right_vals <- to_numeric_safe(cohort_df[[paste0(prefix, "_Right")]])
    return(left_vals - right_vals)
  }
  to_numeric_safe(cohort_df[[paste0(prefix, "_", side)]])
}
