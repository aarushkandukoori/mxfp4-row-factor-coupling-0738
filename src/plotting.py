"""Figure writer for the toy demo. Toy illustration on synthetic data.

Uses matplotlib with the Agg backend when it is installed. If matplotlib
(or numpy, which matplotlib needs) is missing, it falls back to the tiny
built-in PNG writer in png_fallback.py, so results/figure.png is always
produced. Both versions are black and white friendly.
"""

STYLES = [
    {"color": "black", "linestyle": "-", "marker": "s",
     "markerfacecolor": "black"},
    {"color": "0.4", "linestyle": "--", "marker": "o",
     "markerfacecolor": "white"},
]


def _save_mpl(path, xs, panels, suptitle):
    """Draw the panels with matplotlib (900 x 540 px at dpi 120)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(7.5, 4.5), dpi=120)
    if len(panels) == 1:
        axes = [axes]
    for ax, panel in zip(axes, panels):
        for i, (label, ys) in enumerate(panel["series"]):
            ax.plot(xs, ys, label=label, linewidth=1.5, markersize=5,
                    **STYLES[i % len(STYLES)])
        ax.set_title(panel["title"], fontsize=9)
        ax.set_xlabel(panel["xlabel"], fontsize=8)
        ax.set_ylabel(panel["ylabel"], fontsize=8)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_figure(path, xs, panels, suptitle):
    """Save the figure and return the name of the backend that drew it."""
    try:
        _save_mpl(path, xs, panels, suptitle)
        return "matplotlib"
    except Exception:
        from png_fallback import draw_figure
        draw_figure(path, xs, panels, suptitle)
        return "built-in PNG writer (matplotlib not available)"
