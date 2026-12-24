# 06_figures.R
# Publication-ready Figures 2, 3, and 4 (ggplot2 + patchwork).

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

# ---------------------------------------------------------------------------
# 1. Visual Theme, Palette, and Zero-Aligned Axis Helpers
# ---------------------------------------------------------------------------

FIG_GROUP_COLORS <- c("HC" = "#1F77B4", "CHR-P" = "#E87513")
FIG_GROUP_FILLS  <- c("HC" = "#D4EAF8", "CHR-P" = "#FDE4CC")
FIG_STAGE_COLORS <- c(
  "HC"         = "#1F77B4",
  "CHR-P Low"  = "#F4A261",
  "CHR-P High" = "#D95F02",
  "FEP"        = "#7F7F7F"
)
FIG_STAGE_SHAPES <- c("HC" = 21, "CHR-P Low" = 22, "CHR-P High" = 23, "FEP" = 24)

FIG_INK_COLOR  <- "#142638"
FIG_SUB_COLOR  <- "#435567"
FIG_GRID_COLOR <- "#DDE4EA"

format_minus <- function(x) {
  gsub("-", "\u2212", x)
}

nice_ceil_step <- function(x) {
  if (!is.finite(x) || x <= 0) return(1)
  magnitude  <- 10^floor(log10(x))
  normalized <- x / magnitude
  multiplier <- if (normalized <= 1) {
    1
  } else if (normalized <= 2) {
    2
  } else if (normalized <= 2.5) {
    2.5
  } else if (normalized <= 5) {
    5
  } else {
    10
  }
  multiplier * magnitude
}

format_tick <- function(x) {
  label <- format(x, scientific = FALSE, trim = TRUE)
  ifelse(abs(x) < 1e-12, "0", format_minus(label))
}

# Why zero-aligned axes? Keeping y = 0 at the exact same relative vertical level
# across all four metric panels makes L = R symmetry visually comparable at a glance.
make_zero_aligned_axis <- function(min_val, max_val, n_neg = 2, n_pos = 3, top_pad = 0.65, bot_pad = 0.20) {
  raw_step <- max(abs(min(min_val, 0)) / n_neg, max(max_val, 0) / n_pos)
  step     <- nice_ceil_step(raw_step)
  breaks   <- seq(-n_neg, n_pos, by = 1) * step
  list(
    step   = step,
    breaks = breaks,
    labels = format_tick(breaks),
    ylim   = c(-(n_neg + bot_pad) * step, (n_pos + top_pad) * step)
  )
}

theme_paper <- function(base_size = 9) {
  theme_minimal(base_size = base_size, base_family = "Arial") +
    theme(
      text               = element_text(color = FIG_INK_COLOR),
      strip.text         = element_text(face = "bold", size = base_size, color = FIG_INK_COLOR),
      axis.text          = element_text(color = FIG_SUB_COLOR),
      panel.grid.major.x = element_blank(),
      panel.grid.minor   = element_blank(),
      panel.grid.major.y = element_line(color = FIG_GRID_COLOR, linewidth = 0.4),
      legend.position    = "top",
      legend.title       = element_blank()
    )
}

# ---------------------------------------------------------------------------
# 2. Data Preparation Functions (Tidy Data Frames for ggplot2)
# ---------------------------------------------------------------------------

prepare_figure2_data <- function(cohort_df, asymmetry_df, hemisphere_df) {
  primary_df <- subset_primary_cohort(cohort_df)
  lr_stats   <- subset(asymmetry_df, analysis == "LR")
  stopifnot(nrow(lr_stats) == 36L, sum(lr_stats$pFDR < 0.05) == 6L)

  asym_list <- vector("list", length(PRIMARY_FOUR_METRICS))
  hemi_list <- vector("list", length(PRIMARY_FOUR_METRICS))
  sig_y_map <- setNames(numeric(length(PRIMARY_FOUR_METRICS)), METRIC_DISPLAY_TITLES)

  for (idx in seq_along(PRIMARY_FOUR_METRICS)) {
    metric_key <- PRIMARY_FOUR_METRICS[idx]
    title      <- METRIC_DISPLAY_TITLES[idx]
    raw_lr     <- extract_graph_feature(primary_df, metric_key, "Lv3_Language", "LR")

    asym_list[[idx]] <- data.frame(
      metric        = factor(title, levels = METRIC_DISPLAY_TITLES),
      group         = factor(primary_df$group_label, levels = GROUP_ORDER_PRIMARY),
      asymmetry_raw = raw_lr
    )

    whisker_bounds <- unlist(lapply(GROUP_ORDER_PRIMARY, function(grp) {
      boxplot.stats(raw_lr[primary_df$group_label == grp])$stats[c(1L, 5L)]
    }))
    sig_y_map[title] <- max(whisker_bounds) + 0.10 * diff(range(whisker_bounds))

    hemi_sub <- hemisphere_df[hemisphere_df$metric == metric_key, ]
    stopifnot(identical(hemi_sub$hemisphere, c("Left", "Right")), all(hemi_sub$pBonferroni >= 0.05))

    hemi_list[[idx]] <- data.frame(
      metric     = factor(title, levels = METRIC_DISPLAY_TITLES),
      hemisphere = factor(rep(hemi_sub$hemisphere, 2L), levels = c("Left", "Right")),
      group      = factor(rep(c("CHR-P", "HC"), each = 2L), levels = GROUP_ORDER_PRIMARY),
      mean       = c(hemi_sub$CHRP, hemi_sub$HC),
      ci_low     = c(hemi_sub$CHRP_lo, hemi_sub$HC_lo),
      ci_high    = c(hemi_sub$CHRP_hi, hemi_sub$HC_hi)
    )
  }

  sig_whole <- subset(lr_stats, module == "Lv3_Language")
  sig_whole$metric <- factor(
    METRIC_DISPLAY_TITLES[match(sig_whole$metric, PRIMARY_FOUR_METRICS)],
    levels = METRIC_DISPLAY_TITLES
  )
  sig_whole$y_pos <- sig_y_map[as.character(sig_whole$metric)]

  list(
    asymmetry_df  = do.call(rbind, asym_list),
    hemisphere_df = do.call(rbind, hemi_list),
    sig_df        = subset(sig_whole, pFDR < 0.05)
  )
}

prepare_figure3_data <- function(asymmetry_df) {
  lr_stats <- subset(asymmetry_df, analysis == "LR")
  stopifnot(nrow(lr_stats) == 36L, sum(lr_stats$pFDR < 0.05) == 6L)

  plot_df <- lr_stats
  plot_df$level_label  <- factor(sub("_.*", "", plot_df$module), levels = c("Lv3", "Lv2", "Lv1"))
  plot_df$metric_label <- factor(
    METRIC_DISPLAY_TITLES[match(plot_df$metric, PRIMARY_FOUR_METRICS)],
    levels = METRIC_DISPLAY_TITLES
  )
  plot_df$module_label <- factor(
    MODULE_DISPLAY_LABELS[match(plot_df$module, MODULE_KEYS_ORDERED)],
    levels = rev(MODULE_DISPLAY_LABELS)
  )
  plot_df$is_sig    <- plot_df$pFDR < 0.05
  plot_df$cell_text <- paste0(format_minus(sprintf("%+.2f", plot_df$d_std)), ifelse(plot_df$is_sig, "*", ""))
  plot_df
}

compute_raw_group_emms <- function(cohort_df, raw_lr, stage_factor) {
  model_df <- data.frame(
    y_lr         = raw_lr,
    stage_factor = stage_factor,
    age          = cohort_df$age,
    sex_factor   = cohort_df$sex_factor
  )

  ols_fit  <- lm(y_lr ~ stage_factor + age + sex_factor, data = model_df)
  betas    <- coef(ols_fit)
  vcov_mat <- vcov(ols_fit)
  t_crit   <- qt(0.975, df = df.residual(ols_fit))

  # Covariate-adjusted individual dots aligned to sample-mean age & sex (raw L - R units)
  design_mat <- model.matrix(ols_fit)
  stage_coef_names <- c("stage_factorCHR-P Low", "stage_factorCHR-P High", "stage_factorFEP")
  cov_cols <- setdiff(names(betas), c("(Intercept)", stage_coef_names))
  ref_covs <- c(mean(model_df$age), mean(model_df$sex_factor == "Female"))
  cov_diff <- sweep(design_mat[, cov_cols, drop = FALSE], 2L, ref_covs, FUN = "-")
  adj_dots <- model_df$y_lr - as.numeric(cov_diff %*% betas[cov_cols])

  # Model-based EMMs (+/- 95% CI) in raw L - R units
  emm_mean <- numeric(4L)
  emm_low  <- numeric(4L)
  emm_high <- numeric(4L)
  coef_by_stage <- c(NA_character_, stage_coef_names)

  for (stage_idx in 1:4) {
    contrast_vec <- setNames(rep(0, length(betas)), names(betas))
    contrast_vec["(Intercept)"] <- 1
    if (!is.na(coef_by_stage[stage_idx])) {
      contrast_vec[coef_by_stage[stage_idx]] <- 1
    }
    contrast_vec[cov_cols] <- ref_covs

    est_val <- sum(contrast_vec * betas)
    se_val  <- sqrt(as.numeric(t(contrast_vec) %*% vcov_mat %*% contrast_vec))
    emm_mean[stage_idx] <- est_val
    emm_low[stage_idx]  <- est_val - t_crit * se_val
    emm_high[stage_idx] <- est_val + t_crit * se_val
  }

  list(
    subject_dots = adj_dots,
    emm_mean     = emm_mean,
    emm_low      = emm_low,
    emm_high     = emm_high
  )
}

prepare_figure4_data <- function(cohort_df, ancova_pairwise_df) {
  stage_group <- build_four_stage_factor(cohort_df, labels = STAGE_ORDER_FOUR)

  dots_list    <- vector("list", length(PRIMARY_FOUR_METRICS))
  clipped_list <- list()
  emm_list     <- vector("list", length(PRIMARY_FOUR_METRICS))
  range_list   <- list()

  for (idx in seq_along(PRIMARY_FOUR_METRICS)) {
    metric_key <- PRIMARY_FOUR_METRICS[idx]
    title      <- METRIC_DISPLAY_TITLES[idx]
    raw_lr     <- extract_graph_feature(cohort_df, metric_key, "Lv3_Language", "LR")
    hc_sd      <- sd(raw_lr[stage_group == "HC"])

    emm_res <- compute_raw_group_emms(cohort_df, raw_lr, stage_group)
    ph_sub  <- subset(ancova_pairwise_df, metric == metric_key)
    expected_est <- c(0, ph_sub$estimate[match(c("Low-HC", "High-HC", "FEP-HC"), ph_sub$contrast)])
    stopifnot(max(abs((emm_res$emm_mean - emm_res$emm_mean[1L]) - expected_est)) < 1e-8)

    # Cap extreme positive outlier (>3.6 HC-SD above HC EMM) with an upward arrow marker
    upper_cap  <- emm_res$emm_mean[1L] + 3.6 * hc_sd
    is_visible <- emm_res$subject_dots <= upper_cap

    dots_list[[idx]] <- data.frame(
      metric = factor(title, levels = METRIC_DISPLAY_TITLES),
      stage  = stage_group[is_visible],
      value  = emm_res$subject_dots[is_visible]
    )

    if (any(!is_visible)) {
      clipped_list[[length(clipped_list) + 1L]] <- data.frame(
        metric = factor(title, levels = METRIC_DISPLAY_TITLES),
        stage  = unique(stage_group[!is_visible]),
        y_pos  = upper_cap
      )
    }

    emm_list[[idx]] <- data.frame(
      metric   = factor(title, levels = METRIC_DISPLAY_TITLES),
      stage    = factor(STAGE_ORDER_FOUR, levels = STAGE_ORDER_FOUR),
      emm_mean = emm_res$emm_mean,
      emm_low  = emm_res$emm_low,
      emm_high = emm_res$emm_high
    )

    y_vals <- c(emm_res$subject_dots[is_visible], emm_res$emm_low, emm_res$emm_high)
    range_list[[title]] <- c(min(y_vals), max(y_vals))
  }

  sig_ph <- subset(ancova_pairwise_df, pBonferroni < 0.05 & contrast %in% c("Low-HC", "High-HC", "FEP-HC"))
  sig_ph$metric <- factor(
    METRIC_DISPLAY_TITLES[match(sig_ph$metric, PRIMARY_FOUR_METRICS)],
    levels = METRIC_DISPLAY_TITLES
  )
  sig_ph$label <- ifelse(sig_ph$pBonferroni < 0.01, "**", "*")
  target_x     <- c("Low-HC" = 2, "High-HC" = 3, "FEP-HC" = 4)
  sig_ph$x_end <- target_x[sig_ph$contrast]

  clipped_df <- if (length(clipped_list) > 0L) {
    do.call(rbind, clipped_list)
  } else {
    data.frame(
      metric = factor(character(), levels = METRIC_DISPLAY_TITLES),
      stage  = factor(character(), levels = STAGE_ORDER_FOUR),
      y_pos  = numeric()
    )
  }

  list(
    dots_df    = do.call(rbind, dots_list),
    clipped_df = clipped_df,
    emm_df     = do.call(rbind, emm_list),
    sig_df     = sig_ph
  )
}

# ---------------------------------------------------------------------------
# 3. Plotting & Export Functions
# ---------------------------------------------------------------------------

build_figure2 <- function(fig2_data) {
  panels_a <- lapply(seq_along(METRIC_DISPLAY_TITLES), function(idx) {
    title   <- METRIC_DISPLAY_TITLES[idx]
    sub_df  <- subset(fig2_data$asymmetry_df, metric == title)
    sub_sig <- subset(fig2_data$sig_df, metric == title)

    whisker_bounds <- unlist(lapply(GROUP_ORDER_PRIMARY, function(grp) {
      boxplot.stats(sub_df$asymmetry_raw[sub_df$group == grp])$stats[c(1L, 5L)]
    }))
    ax <- make_zero_aligned_axis(min(whisker_bounds), max(whisker_bounds), n_neg = 2, n_pos = 3, top_pad = 0.65)

    p <- ggplot(sub_df, aes(x = group, y = asymmetry_raw, color = group, fill = group)) +
      geom_hline(yintercept = 0, linetype = "dashed", color = "#718193", linewidth = 0.5) +
      geom_boxplot(width = 0.55, outlier.shape = NA, linewidth = 0.7) +
      scale_color_manual(values = FIG_GROUP_COLORS, drop = FALSE) +
      scale_fill_manual(values = FIG_GROUP_FILLS, drop = FALSE) +
      scale_y_continuous(breaks = ax$breaks, labels = ax$labels, expand = c(0, 0)) +
      coord_cartesian(ylim = ax$ylim) +
      labs(
        title = title,
        x     = NULL,
        y     = if (idx == 1L) "L \u2212 R asymmetry" else NULL
      ) +
      theme_paper() +
      theme(
        plot.title  = element_text(face = "bold", size = 8.8, hjust = 0.5, color = FIG_INK_COLOR),
        axis.text.x = element_blank(),
        plot.margin = margin(2, 6, 2, 4)
      )

    if (nrow(sub_sig) > 0L) {
      bar_y  <- 2.50 * ax$step
      star_y <- bar_y + 0.18 * ax$step
      p <- p +
        annotate("segment", x = 1, xend = 2, y = bar_y, yend = bar_y,
                 color = FIG_INK_COLOR, linewidth = 0.55) +
        annotate("text", x = 1.5, y = star_y, label = "*",
                 size = 4.2, fontface = "bold", color = FIG_INK_COLOR, vjust = 0.35)
    }
    p
  })

  dodge <- position_dodge(width = 0.2)
  panels_b <- lapply(seq_along(METRIC_DISPLAY_TITLES), function(idx) {
    title  <- METRIC_DISPLAY_TITLES[idx]
    sub_df <- subset(fig2_data$hemisphere_df, metric == title)

    ggplot(
      sub_df,
      aes(x = hemisphere, y = mean, group = group, color = group, linetype = group, shape = group)
    ) +
      geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.12, position = dodge, linewidth = 0.6) +
      geom_line(position = dodge, linewidth = 0.8) +
      geom_point(aes(fill = group), color = "white", size = 2.6, stroke = 0.6, position = dodge) +
      scale_color_manual(values = FIG_GROUP_COLORS, drop = FALSE) +
      scale_fill_manual(values = FIG_GROUP_COLORS, drop = FALSE) +
      scale_shape_manual(values = c("HC" = 21, "CHR-P" = 22), drop = FALSE) +
      scale_linetype_manual(values = c("HC" = "dashed", "CHR-P" = "solid"), drop = FALSE) +
      scale_y_continuous(n.breaks = 4, labels = format_tick) +
      guides(color = "none", fill = "none", shape = "none", linetype = "none") +
      labs(x = NULL, y = NULL) +
      theme_paper() +
      theme(plot.margin = margin(6, 6, 2, 4))
  })

  row_a <- wrap_plots(panels_a, nrow = 1)
  row_b <- wrap_plots(panels_b, nrow = 1)

  (row_a / row_b) +
    plot_layout(heights = c(1.1, 1), guides = "collect") +
    plot_annotation(tag_levels = NULL) &
    theme(legend.position = "top")
}

build_figure3 <- function(fig3_data) {
  fig3_data$d_clamped <- pmin(0.5, pmax(-0.5, fig3_data$d_std))
  fig3_data$text_face <- ifelse(fig3_data$is_sig, "bold", "plain")

  ggplot(fig3_data, aes(x = metric_label, y = module_label, fill = d_clamped)) +
    geom_tile(color = "white", linewidth = 0.8) +
    geom_text(aes(label = cell_text, fontface = text_face), color = "#111111", size = 3.3) +
    facet_grid(level_label ~ ., scales = "free_y", space = "free_y", switch = "y") +
    scale_fill_gradientn(
      colors = c("#5B94C4", "#9DC4E4", "#F8FAFB", "#F3B09D", "#D67063"),
      limits = c(-0.5, 0.5),
      breaks = c(-0.5, -0.25, 0, 0.25, 0.5),
      labels = c("\u22120.50", "\u22120.25", "0", "+0.25", "+0.50"),
      name   = "Standardized effect size (d)",
      guide  = guide_colorbar(
        title.position = "left",
        title.vjust    = 0.82,
        barwidth       = unit(4.8, "cm"),
        barheight      = unit(0.32, "cm")
      )
    ) +
    scale_x_discrete(position = "top") +
    labs(x = NULL, y = NULL) +
    theme_paper() +
    theme(
      panel.grid        = element_blank(),
      panel.spacing.y   = unit(0.4, "lines"),
      strip.placement   = "outside",
      strip.background  = element_blank(),
      strip.text.y.left = element_text(angle = 0, face = "bold", size = 9.5, color = FIG_INK_COLOR, hjust = 0),
      axis.text.x.top   = element_text(face = "bold", color = FIG_INK_COLOR),
      axis.text.y       = element_text(color = FIG_INK_COLOR, hjust = 0),
      legend.position   = "bottom",
      legend.title      = element_text(size = 8.8, face = "bold", color = FIG_INK_COLOR, margin = margin(r = 8))
    )
}

build_figure4 <- function(fig4_data, seed = RANDOM_SEED_MAIN) {
  panels <- lapply(seq_along(METRIC_DISPLAY_TITLES), function(idx) {
    title       <- METRIC_DISPLAY_TITLES[idx]
    sub_dots    <- subset(fig4_data$dots_df, metric == title)
    sub_clipped <- subset(fig4_data$clipped_df, metric == title)
    sub_emm     <- subset(fig4_data$emm_df, metric == title)
    sub_sig     <- subset(fig4_data$sig_df, metric == title)

    y_all <- c(sub_dots$value, sub_emm$emm_low, sub_emm$emm_high)
    ax    <- make_zero_aligned_axis(min(y_all), max(y_all), n_neg = 3, n_pos = 3, top_pad = 1.05, bot_pad = 0.25)

    p <- ggplot() +
      geom_hline(yintercept = 0, linetype = "dashed", color = "#8596A7", linewidth = 0.5) +
      geom_vline(xintercept = 3.5, linetype = "dotted", color = "#ADBCC9", linewidth = 0.6) +
      geom_point(
        data = sub_dots, aes(x = stage, y = value, color = stage),
        position = position_jitter(width = 0.16, height = 0, seed = seed),
        alpha = 0.30, size = 1.1, show.legend = FALSE
      ) +
      geom_errorbar(
        data = sub_emm, aes(x = stage, ymin = emm_low, ymax = emm_high, color = stage),
        width = 0.15, linewidth = 0.85, show.legend = FALSE
      ) +
      geom_point(
        data = sub_emm, aes(x = stage, y = emm_mean, fill = stage, shape = stage),
        color = "white", size = 3.0, stroke = 0.6
      ) +
      scale_color_manual(values = FIG_STAGE_COLORS, drop = FALSE) +
      scale_fill_manual(values = FIG_STAGE_COLORS, drop = FALSE) +
      scale_shape_manual(values = FIG_STAGE_SHAPES, drop = FALSE) +
      scale_x_discrete(labels = c("HC", "Low\nCHR-P", "High\nCHR-P", "FEP"), drop = FALSE) +
      scale_y_continuous(breaks = ax$breaks, labels = ax$labels, expand = c(0, 0)) +
      coord_cartesian(ylim = ax$ylim) +
      labs(
        title = title,
        x     = NULL,
        y     = if (idx == 1L) "L \u2212 R asymmetry" else NULL
      ) +
      theme_paper() +
      theme(
        plot.title  = element_text(face = "bold", size = 8.8, hjust = 0.5, color = FIG_INK_COLOR),
        axis.text.x = element_text(size = 6.6, face = "bold", color = FIG_INK_COLOR, lineheight = 0.92),
        legend.text = element_text(face = "bold", color = FIG_INK_COLOR),
        plot.margin = margin(2, 5, 2, 3)
      )

    if (nrow(sub_clipped) > 0L) {
      sub_clipped$y_mark <- 3.0 * ax$step
      p <- p + geom_text(
        data = sub_clipped, aes(x = stage, y = y_mark, label = "\u2191"),
        color = "#BB5300", fontface = "bold", size = 3.5
      )
    }

    if (nrow(sub_sig) > 0L) {
      sub_sig$y_bar  <- ifelse(sub_sig$contrast == "FEP-HC", 3.60, 3.20) * ax$step
      sub_sig$y_star <- sub_sig$y_bar + 0.18 * ax$step
      p <- p +
        geom_segment(
          data = sub_sig, aes(x = 1, xend = x_end, y = y_bar, yend = y_bar),
          color = FIG_INK_COLOR, linewidth = 0.55
        ) +
        geom_text(
          data = sub_sig, aes(x = (1 + x_end) / 2, y = y_star, label = label),
          color = FIG_INK_COLOR, fontface = "bold", size = 4.2, vjust = 0.35
        )
    }
    p
  })

  wrap_plots(panels, nrow = 1) +
    plot_layout(guides = "collect") &
    theme(legend.position = "top")
}

export_figure_formats <- function(plot_obj, file_stem, figure_dir, height_pt, width_pt = 510) {
  stopifnot(dir.exists(figure_dir))
  width_in  <- width_pt / 72
  height_in <- height_pt / 72

  ggsave(file.path(figure_dir, paste0(file_stem, ".preview.png")), plot_obj, width = width_in, height = height_in, dpi = 132, bg = "white")
  ggsave(file.path(figure_dir, paste0(file_stem, ".png")),         plot_obj, width = width_in, height = height_in, dpi = 400, bg = "white")
  ggsave(file.path(figure_dir, paste0(file_stem, ".pdf")),         plot_obj, width = width_in, height = height_in, device = cairo_pdf, bg = "white")
  ggsave(file.path(figure_dir, paste0(file_stem, ".tif")),         plot_obj, width = width_in, height = height_in, dpi = 600, compression = "lzw", bg = "white")
}

generate_all_figures <- function(cohort_df, asymmetry_df, hemisphere_df, ancova_pairwise_df, figure_dir) {
  fig2 <- build_figure2(prepare_figure2_data(cohort_df, asymmetry_df, hemisphere_df))
  fig3 <- build_figure3(prepare_figure3_data(asymmetry_df))
  fig4 <- build_figure4(prepare_figure4_data(cohort_df, ancova_pairwise_df))

  export_figure_formats(fig2, "Figure2_Asymmetry",      figure_dir, height_pt = 360, width_pt = 510)
  export_figure_formats(fig3, "Figure3_Heatmap",        figure_dir, height_pt = 313, width_pt = 510)
  export_figure_formats(fig4, "Figure4_Symptom_groups", figure_dir, height_pt = 215, width_pt = 550)

  invisible(list(fig2 = fig2, fig3 = fig3, fig4 = fig4))
}
