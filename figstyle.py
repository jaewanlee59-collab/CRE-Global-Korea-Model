"""Shared matplotlib style for all figures: font sizes, axis frames, panel letters."""
import matplotlib as mpl


def apply_figure_style(sizes=(9, 8, 7)):
    """sizes = points for (titles and axis labels, legends, tick labels)."""
    base, second, tick = sizes
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base, "axes.titlelocation": "left",
        "legend.fontsize": second, "legend.frameon": False,
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.linewidth": 0.6, "patch.linewidth": 0.6, "lines.linewidth": 1.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def set_frame(ax, style):
    """style = "boxed" (all four sides) or "none"."""
    for spine in ax.spines.values():
        spine.set_visible(style == "boxed")
        spine.set_linewidth(0.6)
    ax.tick_params(width=0.6, length=0 if style == "none" else 3)


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams["font.size"] + 1, va="bottom", ha="left")


def lower_is_better(ax):
    ax.text(0.02, 0.02, "↓ lower = better", transform=ax.transAxes,
            fontsize=mpl.rcParams["legend.fontsize"], color="#6B6B6B", va="bottom", ha="left")
