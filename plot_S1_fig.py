"""Reproduce the three Herlev confusion matrices supplied as S1 Fig.

Install dependencies with: python -m pip install matplotlib numpy
Generate the vector PDF with: python plot_S1_fig.py
Optional output path: python plot_S1_fig.py --output figures/S1_fig.pdf

The counts below come from the original 184-image Herlev test set (seed 42).
Each model uses the same five-fold probability ensemble protocol. The two
six-channel classifiers use expert masks. No image or model files are needed.
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

CLASSES = ("Normal", "LSIL", "HSIL+")
# Rows are true classes, columns are predicted classes, both in CLASSES order.
PANELS = [
    ("A", "RGB-only",        [[46, 0, 3], [0, 26, 10], [2, 10, 87]], 159),
    ("B", "RGB+one-hot",     [[47, 0, 2], [0, 28,  8], [3,  9, 87]], 162),
    ("C", "RGB+region-gray", [[48, 0, 1], [0, 29,  7], [2,  6, 91]], 168),
]


def draw_figure(output):
    """Check class totals and correct counts, then draw a shared count scale."""
    width, height = 8.35, 3.21
    cmap = plt.get_cmap("Blues")
    norm = Normalize(vmin=0, vmax=max(np.max(counts) for _, _, counts, _ in PANELS))
    style = {
        "font.family": "DejaVu Sans", "font.size": 8.2, "pdf.fonttype": 42,
        "axes.linewidth": 0.55, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    }
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, height), facecolor="white")
        for i, (letter, name, counts, correct) in enumerate(PANELS):
            matrix = np.asarray(counts, dtype=int)
            if (matrix.shape != (3, 3) or (matrix < 0).any()
                    or not np.array_equal(matrix.sum(axis=1), [49, 36, 99])
                    or matrix.trace() != correct):
                raise ValueError(f"Please check class totals and diagonal for {name}.")
            accuracy = 100 * matrix.trace() / matrix.sum()
            print(f"{letter}. {name}  {correct}/{matrix.sum()}  {accuracy:.2f}%")
            ax = fig.add_axes([(0.70 + 2.31 * i) / width, 0.52 / height,
                               2.02 / width, 2.02 / height])
            ax.set_xlim(-0.5, 2.5)
            ax.set_ylim(2.5, -0.5)
            ax.set_xticks(range(3), CLASSES, fontsize=8.1)
            ax.set_yticks(range(3), CLASSES if i == 0 else [""] * 3, fontsize=8.1)
            ax.tick_params(pad=3, length=2.2)
            if i == 0:
                ax.set_ylabel("True", labelpad=4, fontsize=8.6)
            ax.set_xlabel("Predicted", labelpad=4, fontsize=8.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.text(-0.006, 1.178, letter, fontsize=10.5, ha="left", va="center",
                    fontweight="bold", transform=ax.transAxes)
            ax.text(0.5, 1.178, name, fontsize=9.6, ha="center", va="center",
                    transform=ax.transAxes)
            ax.text(0.5, 1.062, f"acc = {accuracy:.2f}%", fontsize=9.1,
                    ha="center", va="center", transform=ax.transAxes)
            for (row, col), count in np.ndenumerate(matrix):
                color = cmap(norm(count))
                ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1,
                                       facecolor=color, edgecolor=color, linewidth=0.15))
                ax.text(col, row, str(count), ha="center", va="center", fontsize=10.6,
                        color="white" if norm(count) > 0.67 else "black")

        bar_ax = fig.add_axes([7.52 / width, 0.52 / height, 0.104 / width, 2.02 / height])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax,
                           ticks=np.arange(0, norm.vmax + 1, 10))
        bar.solids.set_rasterized(False)
        bar.set_label("Count", fontsize=8.6, labelpad=4)
        bar.ax.tick_params(labelsize=7.8, length=2.1, pad=3)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="pdf", dpi=600, metadata={
            "Title": "S1 Fig. Confusion matrices for three input representations on the Herlev test set",
            "Subject": "Rows are true classes and columns are predicted classes. Training seed 42.",
            "CreationDate": None,
        })
        plt.close(fig)
        print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Render the supplementary Herlev confusion matrices.")
    parser.add_argument("--output", type=Path, default=Path("S1_fig.pdf"),
                        help="Output PDF, default S1_fig.pdf in the current directory")
    draw_figure(parser.parse_args().output)
