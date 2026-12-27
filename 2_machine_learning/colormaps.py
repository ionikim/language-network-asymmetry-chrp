"""Unified thesis color palette, colormaps, and publication rcParams (Olivia Lecomte style)."""
from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

# --- Semantic Group & Direction Colors (Unified Across Figures 2-5) ---
HC_BLUE = "#1F77B4"
CHRP_ORANGE = "#E87513"

# --- Model Comparison Colors (Figure 4 & Figure 5 Harmonized) ---
LR_INDIGO = "#3B3B6D"
LR_FILL = "#E4E4F2"
SVM_TEAL = "#0F766E"
XGB_SLATE = "#64748B"
WARM_OCHRE = "#C6723B"  # Muted ochre matched in chroma to LR_INDIGO

# --- Neutral Typography & Grid Colors ---
INK = "#142638"
SLATE = "#64748B"
LIGHT_GRAY = "#DDE4EA"


def get_asymmetry_cmap() -> LinearSegmentedColormap:
    """Continuous diverging colormap harmonized with Figure 4 (Deep Indigo -> Mist -> Muted Ochre)."""
    return LinearSegmentedColormap.from_list(
        "thesis_indigo_ochre", [LR_INDIGO, "#E2E7EE", WARM_OCHRE]
    )


def get_confusion_cmap() -> LinearSegmentedColormap:
    """Sequential indigo colormap for confusion matrix cells."""
    return LinearSegmentedColormap.from_list(
        "thesis_cm_indigo", ["#F2F2F8", "#9C9CC2", LR_INDIGO]
    )


PLOT_RC: dict[str, object] = {
    "font.family": "Arial",
    "font.size": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#7F8C8D",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titlesize": 11.2,
    "legend.frameon": False,
    "legend.fontsize": 9.0,
    "pdf.fonttype": 42,
    "axes.axisbelow": True,
}
