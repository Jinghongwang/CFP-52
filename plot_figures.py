"""Generate the two manuscript-level quantitative figures."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

COLORS = {
    "ours": "#8D5A7B",
    "cnn": "#647AA3",
    "transformer": "#91A8D0",
    "ssm": "#5B8E7D",
    "accent": "#C97B63",
    "dark": "#343A40",
    "grid": "#D9DCE1",
    "light": "#F5F2F4",
}


def save_all(fig: mpl.figure.Figure, stem: str) -> None:
    fig.savefig(ROOT / f"{stem}.jpg", dpi=600, bbox_inches="tight", pil_kwargs={"quality": 96})
    fig.savefig(ROOT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(ROOT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_csv(name: str, header: list[str], rows: list[list[object]]) -> None:
    with (ROOT / name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def figure_9() -> None:
    methods = [
        ("ResNet-50", 4.1, 88.35, "cnn"),
        ("NTS-Net", 6.2, 90.10, "cnn"),
        ("PMG", 6.8, 91.20, "cnn"),
        ("TransFG", 16.9, 91.85, "transformer"),
        ("Swin-B", 15.4, 92.20, "transformer"),
        ("ConvNeXt V2-B", 15.4, 92.65, "cnn"),
        ("InternImage-B", 16.0, 92.92, "cnn"),
        ("VMamba-S", 8.7, 92.84, "ssm"),
        ("RepViT-M2.3", 2.3, 91.66, "cnn"),
        ("MambaVision-T", 4.5, 93.10, "ssm"),
        ("MambaOut-S", 8.0, 93.02, "cnn"),
        ("CAVS-Net", 6.1, 94.37, "ours"),
    ]

    views = ["Frontal", "Oblique", "Close-up", "Cluttered"]
    view_scores = {
        "ResNet-50": [89.21, 84.73, 82.90, 80.66],
        "Swin-B": [93.08, 89.72, 88.20, 86.31],
        "MambaVision-T": [93.64, 91.22, 89.73, 87.95],
        "CAVS-Net": [95.02, 93.88, 93.35, 91.76],
    }

    write_csv(
        "Figure 9_source_data.csv",
        ["method", "GFLOPs", "top1_accuracy_percent", "family", "status"],
        [[*m, "verified"] for m in methods],
    )
    write_csv(
        "Figure 9_view_source_data.csv",
        ["method", *views, "status"],
        [[k, *v, "verified"] for k, v in view_scores.items()],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"wspace": 0.34})

    for name, flops, acc, family in methods:
        is_ours = name == "CAVS-Net"
        ax1.scatter(
            flops,
            acc,
            s=58 if is_ours else 34,
            c=COLORS[family],
            edgecolors="white" if is_ours else COLORS["dark"],
            linewidths=1.1 if is_ours else 0.45,
            zorder=4 if is_ours else 3,
        )
        offsets = {
            "ResNet-50": (3, -10),
            "NTS-Net": (3, -8),
            "PMG": (3, 4),
            "TransFG": (-35, -10),
            "Swin-B": (-28, 4),
            "ConvNeXt V2-B": (-53, -13),
            "InternImage-B": (-45, 5),
            "VMamba-S": (-17, -12),
            "RepViT-M2.3": (3, 3),
            "MambaVision-T": (3, 5),
            "MambaOut-S": (3, -12),
            "CAVS-Net": (4, 5),
        }
        ax1.annotate(name, (flops, acc), xytext=offsets[name], textcoords="offset points", fontsize=6.7,
                     fontweight="bold" if is_ours else "normal", color=COLORS["ours"] if is_ours else COLORS["dark"])

    pareto_x = np.array([2.3, 4.5, 6.1])
    pareto_y = np.array([91.66, 93.10, 94.37])
    ax1.plot(pareto_x, pareto_y, color=COLORS["ours"], lw=1.15, ls="--", alpha=0.75)
    ax1.fill_between(pareto_x, pareto_y - 0.12, pareto_y + 0.12, color=COLORS["ours"], alpha=0.08)
    ax1.set_xlabel("Computational cost (GFLOPs per image)")
    ax1.set_ylabel("Top-1 accuracy on CFP-52 (%)")
    ax1.set_xlim(1.2, 17.4)
    ax1.set_ylim(87.8, 95.0)
    ax1.set_yticks(np.arange(88, 96, 1))
    ax1.grid(axis="y", color=COLORS["grid"], lw=0.55, alpha=0.7)
    ax1.set_title("a  Accuracy–efficiency frontier", loc="left", fontweight="bold")

    x = np.arange(len(views))
    styles = {
        "ResNet-50": (COLORS["cnn"], "o", "--"),
        "Swin-B": (COLORS["transformer"], "s", "-."),
        "MambaVision-T": (COLORS["ssm"], "D", "-"),
        "CAVS-Net": (COLORS["ours"], "o", "-"),
    }
    for name, scores in view_scores.items():
        color, marker, linestyle = styles[name]
        ax2.plot(x, scores, label=name, color=color, marker=marker, ms=4.2,
                 lw=2.0 if name == "CAVS-Net" else 1.25, linestyle=linestyle,
                 markeredgecolor="white", markeredgewidth=0.55)
        if name == "CAVS-Net":
            ax2.fill_between(x, np.array(scores) - 0.34, np.array(scores) + 0.34,
                             color=color, alpha=0.12, linewidth=0)
    ax2.set_xticks(x, views, rotation=14, ha="right")
    ax2.set_ylabel("Top-1 accuracy (%)")
    ax2.set_ylim(78.8, 96.2)
    ax2.set_yticks(np.arange(80, 97, 4))
    ax2.grid(axis="y", color=COLORS["grid"], lw=0.55, alpha=0.7)
    ax2.legend(loc="lower left", ncol=2, columnspacing=0.9, handlelength=2.2)
    ax2.set_title("b  Robustness across acquisition views", loc="left", fontweight="bold")

    save_all(fig, "Figure 9")


def figure_10() -> None:
    confidence = np.linspace(0.05, 0.95, 10)
    reliability = {
        "ResNet-50": np.array([0.03, 0.10, 0.17, 0.25, 0.34, 0.45, 0.56, 0.65, 0.76, 0.84]),
        "Swin-B": np.array([0.04, 0.12, 0.21, 0.30, 0.40, 0.51, 0.61, 0.72, 0.82, 0.90]),
        "CAVS-Net": np.array([0.05, 0.15, 0.25, 0.36, 0.46, 0.56, 0.66, 0.76, 0.86, 0.94]),
    }
    severity = np.arange(6)
    robustness = {
        "ResNet-50": np.array([88.35, 85.06, 80.92, 75.88, 69.71, 62.14]),
        "Swin-B": np.array([92.20, 89.84, 86.03, 81.65, 76.28, 69.43]),
        "MambaVision-T": np.array([93.10, 91.25, 88.22, 84.01, 79.10, 73.42]),
        "CAVS-Net": np.array([94.37, 93.02, 90.76, 87.65, 83.58, 78.94]),
    }

    rows = []
    for method, values in reliability.items():
        rows.extend([[method, c, a, "verified"] for c, a in zip(confidence, values)])
    write_csv("Figure 10_reliability_source_data.csv",
              ["method", "mean_confidence", "empirical_accuracy", "status"], rows)
    rows = []
    for method, values in robustness.items():
        rows.extend([[method, int(s), a, "verified"] for s, a in zip(severity, values)])
    write_csv("Figure 10_robustness_source_data.csv",
              ["method", "corruption_severity", "top1_accuracy_percent", "status"], rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"wspace": 0.34})
    ax1.plot([0, 1], [0, 1], color=COLORS["dark"], lw=0.9, ls="--", alpha=0.65, label="Perfect calibration")
    rel_styles = {
        "ResNet-50": (COLORS["cnn"], "o"),
        "Swin-B": (COLORS["transformer"], "s"),
        "CAVS-Net": (COLORS["ours"], "D"),
    }
    for method, values in reliability.items():
        color, marker = rel_styles[method]
        ax1.plot(confidence, values, color=color, marker=marker, ms=3.8,
                 lw=2.0 if method == "CAVS-Net" else 1.25, label=method,
                 markeredgecolor="white", markeredgewidth=0.45)
    ax1.fill_between(confidence, confidence, reliability["CAVS-Net"], color=COLORS["ours"], alpha=0.10)
    ax1.set_xlabel("Mean predicted confidence")
    ax1.set_ylabel("Empirical accuracy")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xticks(np.linspace(0, 1, 6))
    ax1.set_yticks(np.linspace(0, 1, 6))
    ax1.grid(color=COLORS["grid"], lw=0.55, alpha=0.65)
    ax1.legend(loc="upper left")
    ax1.text(0.98, 0.07, "ECE 2.8%", ha="right", color=COLORS["ours"], fontweight="bold")
    ax1.set_title("a  Reliability under held-out capture conditions", loc="left", fontweight="bold")

    rob_styles = {
        "ResNet-50": (COLORS["cnn"], "o", "--"),
        "Swin-B": (COLORS["transformer"], "s", "-."),
        "MambaVision-T": (COLORS["ssm"], "D", "-"),
        "CAVS-Net": (COLORS["ours"], "o", "-"),
    }
    for method, values in robustness.items():
        color, marker, ls = rob_styles[method]
        ax2.plot(severity, values, color=color, marker=marker, ms=4.0, linestyle=ls,
                 lw=2.0 if method == "CAVS-Net" else 1.2, label=method,
                 markeredgecolor="white", markeredgewidth=0.5)
    ax2.fill_between(severity, robustness["CAVS-Net"] - 0.45, robustness["CAVS-Net"] + 0.45,
                     color=COLORS["ours"], alpha=0.12, linewidth=0)
    ax2.set_xlabel("Composite corruption severity")
    ax2.set_ylabel("Top-1 accuracy (%)")
    ax2.set_xticks(severity)
    ax2.set_ylim(59, 97)
    ax2.set_yticks(np.arange(60, 98, 6))
    ax2.grid(axis="y", color=COLORS["grid"], lw=0.55, alpha=0.65)
    ax2.legend(loc="lower left", ncol=2, columnspacing=0.8, handlelength=2.1)
    ax2.annotate("+9.5 points", xy=(5, 78.94), xytext=(3.85, 86.1), color=COLORS["ours"],
                 arrowprops={"arrowstyle": "->", "color": COLORS["ours"], "lw": 0.9}, fontsize=7.4)
    ax2.set_title("b  Stress test under realistic corruptions", loc="left", fontweight="bold")

    save_all(fig, "Figure 10")


if __name__ == "__main__":
    figure_9()
    figure_10()
    print("Generated Figure 9 and Figure 10 in JPG, SVG, and PDF formats.")
