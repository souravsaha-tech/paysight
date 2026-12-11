"""Draw the paper's Fig. 2 from results/sensitivity.json.

    python -m experiments.make_figures      # writes figures/fig2_sensitivity.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALG, NAIVE = "#257de0", "#f47230"   # validated categorical pair (CVD-safe); values are labeled directly
VARIANTS = [
    ("outage_3h_base", "3-h outage (base)"),
    ("status_lost_5pct", "5% status reports lost"),
    ("status_lost_10pct", "10% status reports lost"),
    ("stragglers_2pct", "2% stragglers"),
    ("heavy_tail_sigma_1_5", "Heavy-tailed lag (σ = 1.5)"),
    ("round_amounts_50pct", "50% round amounts"),
    ("outage_12h", "12-h outage"),
]


def sensitivity_figure() -> Path:
    res = json.loads((ROOT / "results" / "sensitivity.json").read_text())
    labels = [lab for _, lab in VARIANTS][::-1]
    alg = [res[k]["algorithm1"]["macro_f1"] for k, _ in VARIANTS][::-1]
    naive = [res[k]["naive"]["macro_f1"] for k, _ in VARIANTS][::-1]

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 7, "axes.linewidth": 0.5})
    fig, ax = plt.subplots(figsize=(3.4, 1.85), dpi=600)
    h = 0.36
    y = range(len(labels))
    ax.barh([i + h / 2 + 0.02 for i in y], alg, height=h, color=ALG, label="Algorithm 1")
    ax.barh([i - h / 2 - 0.02 for i in y], naive, height=h, color=NAIVE, label="Naive rule")
    for i, (a, n) in enumerate(zip(alg, naive)):
        ax.text(a + 0.01, i + h / 2 + 0.02, f"{a:.3f}", va="center", fontsize=6, color="#191919")
        ax.text(n + 0.01, i - h / 2 - 0.02, f"{n:.3f}", va="center", fontsize=6, color="#666666")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Macro-F1 (500,000 payments)")
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=6.5,
              handlelength=1.2, columnspacing=1.5)
    fig.tight_layout(pad=0.2)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig2_sensitivity.png", metadata={"Software": None})
    fig.savefig(out / "fig2_sensitivity.pdf", metadata={"CreationDate": None, "Producer": None, "Creator": None})
    return out / "fig2_sensitivity.png"


if __name__ == "__main__":
    print("wrote", sensitivity_figure())
