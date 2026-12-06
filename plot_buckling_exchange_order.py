"""Render the fixed-endpoint sequence experiment from its verified numerical records."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_relabel import REF, STEM, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/pdf/exchange_order_figure.pdf"))
    target = parser.parse_args().output
    data = pd.read_csv(path(STEM + "exchange_order_audit_layouts"))
    rows = data.query("case == 'DS03' and division == 8").set_index("role")
    model = Model("DS03", REF, rows.target.iloc[0])
    nx = model.length
    domain = np.zeros_like(model.base, dtype=bool)
    domain[model.models[0][0].parent] = True
    colors = ("#ffffff", "#d6e1eb", "#253a54")
    accent = "#007965"
    fail = "#b14930"
    fig = plt.figure(figsize=(7.15, 3.95), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.36))
    roles = (("parent", "Start"), ("endpoint", "Shared endpoint"),
             ("historical_pass", "A first"), ("historical_fail", "B first"))
    for i, (role, title) in enumerate(roles):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        row = rows.loc[role]
        layout = model.layout((int(row.removed), int(row.added)))
        ax.imshow(np.where(domain, 1 + layout.astype(int), 0).reshape(-1, nx),
                  origin="lower", cmap=ListedColormap(colors), vmin=0, vmax=2, interpolation="nearest")
        for pos in np.flatnonzero(layout != model.base):
            y, x = divmod(int(pos), nx)
            ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fill=False,
                                   linewidth=1.1, edgecolor=fail if role == "historical_fail" else accent))
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
        if i == 0:
            ax.legend(handles=[Patch(color=colors[2], label="Stiff"),
                               Patch(color=colors[1], label="Compliant")],
                      loc="lower center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=7,
                      frameon=False, handlelength=1)
    ax = fig.add_subplot(grid[:, 2])
    for role, color, marker in (("historical_pass", accent, "o"), ("historical_fail", fail, "s")):
        ax.plot([0, 1, 2], rows.loc[["parent", role, "endpoint"], "buckling"],
                color=color, marker=marker, markersize=5, linewidth=1.7)
    ax.axhline(.95, linestyle="--", color="#242c36", linewidth=1)
    ax.set(xlim=(-.15, 2.15), ylim=(.931, 1.025), xticks=[0, 1, 2],
           xlabel="Completed exchanges", ylabel="Worst-case buckling ratio")
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], color=accent, marker="o", label="A then B"),
                       Line2D([0], [0], color=fail, marker="s", label="B then A"),
                       Line2D([0], [0], color="#242c36", linestyle="--", label="Acceptance floor")],
              fontsize=7.5, frameon=False, loc="upper right")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target)


if __name__ == "__main__":
    main()
