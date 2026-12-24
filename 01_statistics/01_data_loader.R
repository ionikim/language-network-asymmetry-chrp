# 01_data_loader.R
# Cohort data loader for N = 200 (ComBat graph metrics + clinical tables).

suppressPackageStartupMessages(library(readxl))

# ---------------------------------------------------------------------------
# Helper functions for reading and cleaning columns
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
  missing_cols <- setdiff(column_names, names(df))
  if (length(missing_cols) > 0L) {
    stop("Missing required columns: ", paste(missing_cols, collapse = ", "))
  }
  parsed_list <- lapply(column_names, function(col_name) to_numeric_safe(df[[col_name]]))
  as.data.frame(setNames(parsed_list, column_names), check.names = FALSE)
}

apply_cocopsy_fep_patch <- function(coco_raw, patch_path) {
  if (!file.exists(patch_path)) {
    return(coco_raw)
  }

  patch_df <- read.csv(patch_path, check.names = FALSE, stringsAsFactors = FALSE)
  patch_df$id_clean <- clean_subject_id(patch_df$id)
  shared_cols <- intersect(setdiff(names(patch_df), c("id", "id_clean")), names(coco_raw))

  for (row_idx in seq_len(nrow(patch_df))) {
    match_idx <- match(patch_df$id_clean[row_idx], coco_raw$id_clean)
    if (is.na(match_idx)) next

    for (col_name in shared_cols) {
      current_val <- coco_raw[[col_name]][match_idx]
      patch_val   <- patch_df[[col_name]][row_idx]
      is_missing_current <- is.na(current_val) || trimws(as.character(current_val)) == ""
      has_valid_patch    <- !is.na(patch_val) && trimws(as.character(patch_val)) != ""
      if (is_missing_current && has_valid_patch) {
        coco_raw[[col_name]][match_idx] <- patch_val
      }
    }
  }

  coco_raw
}

load_cocopsy_clinical <- function(clinical_dir) {
  coco_path  <- file.path(clinical_dir, "demographics_first_cohort.xlsx")
  patch_path <- file.path(clinical_dir, "cocopsy_fep_clinical_patch.csv")
  stopifnot(file.exists(coco_path))

  coco_raw <- as.data.frame(read_excel(coco_path))
  coco_raw$id_clean <- clean_subject_id(coco_raw$id)
  coco_raw <- apply_cocopsy_fep_patch(coco_raw, patch_path)

  sips_p <- extract_numeric_columns(coco_raw, paste0("sisop", 1:5, "_t"))
  sips_n <- extract_numeric_columns(coco_raw, paste0("sison", 1:6, "_t"))

  # In the CocoPsy codebook, 88 indicates missing / not assessed
  coper_met <- to_numeric_safe(coco_raw$spi_coper_gesamt_t)
  coper_met[coper_met == 88] <- NA_real_
  cogdis_met <- to_numeric_safe(coco_raw$spi_cogdis_gesamt_t)
  cogdis_met[cogdis_met == 88] <- NA_real_

  coco_df <- data.frame(
    id_clean        = coco_raw$id_clean,
    site            = "CocoPsy",
    education_isced = to_numeric_safe(coco_raw$ISCEDTotal),
    coper_met       = coper_met,
    cogdis_met      = cogdis_met,
    SIPS_P_total    = rowSums(sips_p),
    SIPS_N_total    = rowSums(sips_n),
    rwt_swords_raw  = to_numeric_safe(coco_raw$rwt_swoerter_t),
    rwt_animals_raw = to_numeric_safe(coco_raw$rwt_tierwoerter_t),
    ppvt_raw        = to_numeric_safe(coco_raw$ppvt_rohw_t),
    stringsAsFactors = FALSE
  )

  item_keys <- c(paste0("P", 1:5), paste0("N", 1:6))
  coco_df[item_keys] <- cbind(sips_p, sips_n)
  coco_df
}

load_fetz_clinical <- function(clinical_dir) {
  fetz_path <- file.path(clinical_dir, "Demographic_FETZ_open.xlsx")
  stopifnot(file.exists(fetz_path))

  fetz_raw <- as.data.frame(read_excel(fetz_path, sheet = "behavior"))
  sips_p   <- extract_numeric_columns(fetz_raw, paste0("sisop", 1:5))
  sips_n   <- extract_numeric_columns(fetz_raw, paste0("sison", 1:6, "_t"))

  fetz_df <- data.frame(
    id_clean        = clean_subject_id(fetz_raw$id),
    site            = "FETZ",
    education_isced = NA_real_, # Not recorded in FETZ cohort
    coper_met       = NA_real_, # Not recorded in FETZ cohort
    cogdis_met      = NA_real_, # Not recorded in FETZ cohort
    SIPS_P_total    = rowSums(sips_p),
    SIPS_N_total    = rowSums(sips_n),
    rwt_swords_raw  = to_numeric_safe(fetz_raw$rwt_swords_t),
    rwt_animals_raw = to_numeric_safe(fetz_raw$rwt_animals_t),
    ppvt_raw        = to_numeric_safe(fetz_raw$ppvt_rohw_t),
    stringsAsFactors = FALSE
  )

  item_keys <- c(paste0("P", 1:5), paste0("N", 1:6))
  fetz_df[item_keys] <- cbind(sips_p, sips_n)
  fetz_df
}

# ---------------------------------------------------------------------------
# Main data loader: merge ComBat graph metrics, demographics, clinical scores, and head motion
# ---------------------------------------------------------------------------

load_cohort_dataset <- function(
  threshold = "Th03",
  graph_dir = GRAPH_DIR,
  clinical_dir = CLINICAL_DIR
) {
  graph_path <- file.path(graph_dir, paste0("combat_graph_dataset_3group_", threshold, ".csv"))
  if (!file.exists(graph_path)) {
    stop("Graph dataset not found: ", graph_path)
  }

  graph_df <- read.csv(graph_path, check.names = FALSE, stringsAsFactors = FALSE)
  graph_df$id_clean <- clean_subject_id(graph_df$id)
  graph_df$site     <- trimws(graph_df$site)
  graph_df$subject  <- paste0(graph_df$id_clean, "_", graph_df$site)

  clinical_df <- rbind(
    load_cocopsy_clinical(clinical_dir),
    load_fetz_clinical(clinical_dir)
  )
  stopifnot(!anyDuplicated(clinical_df[, c("id_clean", "site")]))

  # Merge while strictly preserving original subject order
  merged_df <- merge(
    graph_df,
    clinical_df,
    by = c("id_clean", "site"),
    all.x = TRUE,
    sort = FALSE
  )
  merged_df <- merged_df[match(graph_df$subject, merged_df$subject), ]

  # Standardize factor levels (HC = reference group throughout all models)
  merged_df$group_factor <- factor(merged_df$group_label, levels = GROUP_ORDER_ALL)
  merged_df$sex_factor   <- factor(merged_df$sex, levels = c(0, 1), labels = c("Male", "Female"))
  merged_df$site_factor  <- factor(merged_df$site, levels = c("CocoPsy", "FETZ"))

  # Check expected sample sizes and group counts
  stopifnot(
    nrow(merged_df) == EXPECTED_N_ALL,
    !anyDuplicated(merged_df$subject),
    all(as.integer(table(merged_df$group_factor)) == EXPECTED_GROUP_COUNTS),
    !anyNA(merged_df[, c("age", "sex_factor", "site_factor", "mean_FD")])
  )

  merged_df
}

subset_primary_cohort <- function(cohort_df) {
  primary_df <- droplevels(subset(cohort_df, group_label %in% GROUP_ORDER_PRIMARY))
  primary_df$group_factor <- factor(primary_df$group_label, levels = GROUP_ORDER_PRIMARY)
  stopifnot(
    nrow(primary_df) == EXPECTED_N_PRIMARY,
    all(as.integer(table(primary_df$group_factor)) == EXPECTED_PRIMARY_COUNTS),
    !anyDuplicated(primary_df$subject)
  )
  primary_df
}

# Extract Left, Right, L - R asymmetry, or Bilateral feature for one metric x module
extract_graph_feature <- function(cohort_df, metric_name, module_name, side) {
  valid_sides <- c("Left", "Right", "LR", "Bilateral")
  if (!(side %in% valid_sides)) {
    stop("Invalid side '", side, "'. Expected one of: ", paste(valid_sides, collapse = ", "))
  }

  col_prefix <- paste0(metric_name, "__", module_name)
  if (side == "Bilateral") {
    stopifnot(col_prefix %in% names(cohort_df))
    return(to_numeric_safe(cohort_df[[col_prefix]]))
  }

  if (side == "LR") {
    left_col  <- paste0(col_prefix, "_Left")
    right_col <- paste0(col_prefix, "_Right")
    stopifnot(left_col %in% names(cohort_df), right_col %in% names(cohort_df))
    return(to_numeric_safe(cohort_df[[left_col]]) - to_numeric_safe(cohort_df[[right_col]]))
  }

  target_col <- paste0(col_prefix, "_", side)
  stopifnot(target_col %in% names(cohort_df))
  to_numeric_safe(cohort_df[[target_col]])
}
