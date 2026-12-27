# ==============================================================================
# 1.3_figures_2_3.R — Publication Figures 2 & 3 (ggplot2 + patchwork)
# Outputs (under final/figures/): Figure2_Asymmetry.{png,pdf}, Figure3_Heatmap.{png,pdf}
# ==============================================================================

# ==============================================================================
# 0. Packages & Shared Config
# ==============================================================================
library(ggplot2)
library(patchwork)

# Standalone 실행 지원: 1.2_asymmetry_4cov.R을 먼저 안 돌렸어도 필요한 객체와 CSV를 자동 로드
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
if (length(script_arg) == 1) {
  setwd(dirname(normalizePath(sub("^--file=", "", script_arg))))
}
if (!exists("PRIMARY_FOUR_METRICS")) source("00_data_loader.R")
source("inputs.R")

final_dir <- normalizePath("..")
if (!exists("tables")) tables <- file.path(final_dir, "tables/asymmetry_4cov")
if (!exists("figs"))   figs   <- file.path(final_dir, "figures")
dir.create(figs, recursive = TRUE, showWarnings = FALSE)

if (!exists("a"))    a    <- load_cohort_dataset()
if (!exists("net"))  net  <- read.csv(file.path(tables, "Asymmetry.csv"))
if (!exists("hemi")) hemi <- read.csv(file.path(tables, "Hemisphere.csv"))

METRIC_KEYS <- PRIMARY_FOUR_METRICS
METRIC_TITLES <- c(
  "Local\ndensity",
  "Local\nclustering coefficient",
  "Global\nnodal efficiency",
  "Global\neigenvector centrality"
)

# 모든 Figure 통일 규칙: HC = 왼쪽·파란색, CHR-P = 오른쪽·주황색
GROUP_ORDER  <- c("HC", "CHR-P")
GROUP_COLORS <- c("HC" = "#1F77B4", "CHR-P" = "#E87513")
GROUP_FILLS  <- c("HC" = "#D4EAF8", "CHR-P" = "#FDE4CC")

INK_COLOR  <- "#142638"
SUB_COLOR  <- "#435567"
GRID_COLOR <- "#DDE4EA"

format_minus <- function(x) gsub("-", "\u2212", x)

# 눈금 단위(1, 2, 2.5, 5 × 10^k)를 깔끔하게 올림하고 0 기준선 높이를 모든 패널에서 통일
nice_ceil_step <- function(x) {
  if (!is.finite(x) || x <= 0) return(1)
  mag  <- 10^floor(log10(x))
  norm <- x / mag
  mult <- if (norm <= 1) 1 else if (norm <= 2) 2 else if (norm <= 2.5) 2.5 else if (norm <= 5) 5 else 10
  mult * mag
}

format_tick <- function(x) {
  lbl <- format(x, scientific = FALSE, trim = TRUE)
  ifelse(abs(x) < 1e-12, "0", format_minus(lbl))
}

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

# ==============================================================================
# 1. Data Preparation (Tidy Data Frames for ggplot2)
# ==============================================================================

# --- Figure 2: Whole-network asymmetry (Panel A) & Hemisphere profile (Panel B)
prepare_figure2_data <- function() {
  cohort_main <- subset(a, group_label != "FEP")
  lr_stats    <- subset(net, analysis == "LR")
  stopifnot(nrow(cohort_main) == 187, nrow(lr_stats) == 36, sum(lr_stats$pFDR < 0.05) == 9)

  asym_list <- list()
  hemi_list <- list()
  sig_y_map <- numeric(length(METRIC_KEYS))
  names(sig_y_map) <- METRIC_TITLES

  for (i in seq_along(METRIC_KEYS)) {
    key   <- METRIC_KEYS[i]
    title <- METRIC_TITLES[i]

    # Why: raw L - R 값을 그대로 사용하여 y = 0이 물리적 좌우 대칭(L = R)을 직관적으로 뜻하도록 표시
    raw_lr <- extract_graph_feature(cohort_main, key, "Lv3_Language", "LR")

    asym_list[[i]] <- data.frame(
      metric        = factor(title, levels = METRIC_TITLES),
      group         = factor(cohort_main$group_label, levels = GROUP_ORDER),
      asymmetry_raw = raw_lr
    )

    # 각 패널의 박스플롯 수염(whisker) 최댓값 위에 유의성 표시(*) 위치 자동 계산
    w_bounds <- unlist(lapply(GROUP_ORDER, function(g) {
      boxplot.stats(raw_lr[cohort_main$group_label == g])$stats[c(1, 5)]
    }))
    sig_y_map[title] <- max(w_bounds) + 0.10 * diff(range(w_bounds))

    h_row <- hemi[hemi$metric == key, ]
    stopifnot(identical(h_row$hemisphere, c("Left", "Right")), all(h_row$pBonferroni >= 0.05))

    hemi_list[[i]] <- data.frame(
      metric     = factor(title, levels = METRIC_TITLES),
      hemisphere = factor(rep(h_row$hemisphere, 2), levels = c("Left", "Right")),
      group      = factor(rep(c("CHR-P", "HC"), each = 2), levels = GROUP_ORDER),
      mean       = c(h_row$CHRP, h_row$HC),
      ci_low     = c(h_row$CHRP_lo, h_row$HC_lo),
      ci_high    = c(h_row$CHRP_hi, h_row$HC_hi)
    )
  }

  sig_whole <- subset(lr_stats, module == "Lv3_Language")
  sig_whole$metric <- factor(METRIC_TITLES[match(sig_whole$metric, METRIC_KEYS)], levels = METRIC_TITLES)
  sig_whole$y_pos  <- sig_y_map[as.character(sig_whole$metric)]

  list(
    asymmetry_df  = do.call(rbind, asym_list),
    hemisphere_df = do.call(rbind, hemi_list),
    sig_df        = subset(sig_whole, pFDR < 0.05)
  )
}

# --- Figure 3: Module-by-metric effect size heatmap
prepare_figure3_data <- function() {
  lr_stats <- subset(net, analysis == "LR")
  stopifnot(nrow(lr_stats) == 36, sum(lr_stats$pFDR < 0.05) == 9)

  display_labels <- MODULE_LABELS
  display_labels[c(1, 6:9)] <- c(
    "Whole network", "Semantic processing", "Syntactic processing",
    "Acoustic language", "Motor language"
  )

  df <- lr_stats
  df$level_label  <- factor(sub("_.*", "", df$module), levels = c("Lv3", "Lv2", "Lv1"))
  df$metric_label <- factor(METRIC_TITLES[match(df$metric, METRIC_KEYS)], levels = METRIC_TITLES)
  df$module_label <- factor(display_labels[match(df$module, MODULE_KEYS)], levels = rev(display_labels))
  df$is_sig       <- df$pFDR < 0.05
  df$cell_text    <- paste0(format_minus(sprintf("%+.2f", df$d_std)), ifelse(df$is_sig, "*", ""))
  df
}

# --- Helper: Covariate-adjusted raw L - R EMMs (+/- 95% CI) & individual dots
# ==============================================================================
# 2. Shared Theme & Export Helper
# ==============================================================================
theme_paper <- function(base_size = 9) {
  theme_minimal(base_size = base_size, base_family = "Arial") +
    theme(
      text               = element_text(color = INK_COLOR),
      strip.text         = element_text(face = "bold", size = base_size, color = INK_COLOR),
      axis.text          = element_text(color = SUB_COLOR),
      panel.grid.major.x = element_blank(),
      panel.grid.minor   = element_blank(),
      panel.grid.major.y = element_line(color = GRID_COLOR, linewidth = 0.4),
      legend.position    = "top",
      legend.title       = element_blank()
    )
}

export_figure <- function(plot_obj, name, height_pt, width_pt = 510) {
  w_in <- width_pt / 72
  h_in <- height_pt / 72

  ggsave(file.path(figs, paste0(name, ".preview.png")), plot_obj, width = w_in, height = h_in, dpi = 132, bg = "white")
  ggsave(file.path(figs, paste0(name, ".png")),         plot_obj, width = w_in, height = h_in, dpi = 400, bg = "white")
  ggsave(file.path(figs, paste0(name, ".pdf")),         plot_obj, width = w_in, height = h_in, device = cairo_pdf, bg = "white")
  ggsave(file.path(figs, paste0(name, ".tif")),         plot_obj, width = w_in, height = h_in, dpi = 600, compression = "lzw", bg = "white")
}

# ==============================================================================
# 3. Figure Plotting Functions
# ==============================================================================

# --- Figure 2: Whole-network asymmetry (A) + Hemisphere profiles (B)
plot_figure2 <- function(d2) {
  panels_a <- lapply(seq_along(METRIC_TITLES), function(i) {
    title   <- METRIC_TITLES[i]
    sub_df  <- subset(d2$asymmetry_df, metric == title)
    sub_sig <- subset(d2$sig_df, metric == title)

    # 수염(whisker) 범위로 축을 맞춰 0 점선과 가로 격자선 칸을 4개 패널에서 동일하게 정렬
    w_bounds <- unlist(lapply(GROUP_ORDER, function(g) {
      boxplot.stats(sub_df$asymmetry_raw[sub_df$group == g])$stats[c(1, 5)]
    }))
    ax <- make_zero_aligned_axis(min(w_bounds), max(w_bounds), n_neg = 2, n_pos = 3, top_pad = 0.65)

    p <- ggplot(sub_df, aes(x = group, y = asymmetry_raw, color = group, fill = group)) +
      geom_hline(yintercept = 0, linetype = "dashed", color = "#718193", linewidth = 0.5) +
      geom_boxplot(width = 0.55, outlier.shape = NA, linewidth = 0.7) +
      scale_color_manual(values = GROUP_COLORS, drop = FALSE) +
      scale_fill_manual(values = GROUP_FILLS, drop = FALSE) +
      scale_y_continuous(breaks = ax$breaks, labels = ax$labels, expand = c(0, 0)) +
      coord_cartesian(ylim = ax$ylim) +
      labs(
        title = title,
        x     = NULL,
        y     = if (i == 1) "L \u2212 R asymmetry" else NULL
      ) +
      theme_paper() +
      theme(
        plot.title   = element_text(face = "bold", size = 8.8, hjust = 0.5, color = INK_COLOR),
        axis.text.x  = element_blank(),
        plot.margin  = margin(2, 6, 2, 4)
      )

    if (nrow(sub_sig) > 0) {
      # 모든 패널이 동일한 step 격자(−2 ~ +3 step)를 쓰므로 고정 높이에 실선 + * 정렬
      bar_y  <- 2.50 * ax$step
      star_y <- bar_y + 0.18 * ax$step
      p <- p +
        annotate("segment", x = 1, xend = 2, y = bar_y, yend = bar_y,
                 color = INK_COLOR, linewidth = 0.55) +
        annotate("text", x = 1.5, y = star_y, label = "*",
                 size = 4.2, fontface = "bold", color = INK_COLOR, vjust = 0.35)
    }
    p
  })

  dodge <- position_dodge(width = 0.2)
  panels_b <- lapply(seq_along(METRIC_TITLES), function(i) {
    title  <- METRIC_TITLES[i]
    sub_df <- subset(d2$hemisphere_df, metric == title)

    ggplot(
      sub_df,
      aes(x = hemisphere, y = mean, group = group, color = group, linetype = group, shape = group)
    ) +
      geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.12, position = dodge, linewidth = 0.6) +
      geom_line(position = dodge, linewidth = 0.8) +
      geom_point(aes(fill = group), color = "white", size = 2.6, stroke = 0.6, position = dodge) +
      scale_color_manual(values = GROUP_COLORS, drop = FALSE) +
      scale_fill_manual(values = GROUP_COLORS, drop = FALSE) +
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

# --- Figure 3: Effect-size heatmap across hierarchy levels
plot_figure3 <- function(d3) {
  d3$d_clamped <- pmin(0.5, pmax(-0.5, d3$d_std))
  d3$text_face <- ifelse(d3$is_sig, "bold", "plain")

  ggplot(d3, aes(x = metric_label, y = module_label, fill = d_clamped)) +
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
      strip.text.y.left = element_text(angle = 0, face = "bold", size = 9.5, color = INK_COLOR, hjust = 0),
      axis.text.x.top   = element_text(face = "bold", color = INK_COLOR),
      axis.text.y       = element_text(color = INK_COLOR, hjust = 0),
      legend.position   = "bottom",
      legend.title      = element_text(size = 8.8, face = "bold", color = INK_COLOR, margin = margin(r = 8))
    )
}

# ==============================================================================
# 4. Run Figures 2 & 3
# ==============================================================================
p2 <- plot_figure2(prepare_figure2_data())
p3 <- plot_figure3(prepare_figure3_data())

export_figure(p2, "Figure2_Asymmetry", height_pt = 360)
export_figure(p3, "Figure3_Heatmap",   height_pt = 313)

if (interactive()) {
  print(p2)
  print(p3)
}
