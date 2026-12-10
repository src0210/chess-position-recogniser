"""Plot several runs' corner-jitter curves (from corner_jitter_experiment.py) on one chart.

Usage (from the repo root):
    python scripts/compare_jitter_curves.py --split val \
        --runs models/runs/<baseline> models/runs/<jitter> --out models/runs/jitter_compare_val.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for run in args.runs:
        data = json.loads((run / f"corner_jitter_{args.split}.json").read_text())
        levels = data["levels_percent_of_board"]
        xs = [float(k) for k in levels]
        name = run.name.split("_", 2)[-1]  # drop the timestamp
        ax.plot(
            xs,
            [v["board_exact"] for v in levels.values()],
            marker="o",
            label=f"{name}: boards fully correct",
        )
        ax.plot(
            xs,
            [v["board_at_most_1_wrong"] for v in levels.values()],
            marker=".",
            linestyle="--",
            label=f"{name}: boards <=1 wrong",
        )
    ax.set(
        xlabel="corner error (% of board size; 1 square = 12.5%)",
        ylim=(0, 1.02),
        title=f"{args.split}: accuracy vs corner error",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(args.out, dpi=90, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
