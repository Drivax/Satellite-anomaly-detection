"""Figures and a measured report generated only from saved experiment tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

COLORS = {"RobustDistance": "#6d798d", "IsolationForest": "#147d92", "Autoencoder": "#c46b32"}


def report(output):
    output = Path(output)
    data = pd.read_csv(output / "metrics.csv")
    predictions = pd.read_csv(output / "predictions.csv")
    intervals = pd.read_csv(output / "intervals.csv")
    figdir = output / "figures"
    figdir.mkdir(exist_ok=True)
    clean = data[data.condition.eq("clean")]
    seed_count = clean.seed.nunique()
    means = clean.groupby(["protocol", "feature_set", "model"]).mean(numeric_only=True).reset_index()
    means.to_csv(output / "summary.csv", index=False)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 130, "savefig.facecolor": "white"})
    protocols = sorted(data.protocol.unique())
    fig, axes = plt.subplots(len(protocols), 3, figsize=(13, 4*len(protocols)), squeeze=False)
    for i, protocol in enumerate(protocols):
        for j, (metric, title) in enumerate([
            ("average_precision", "Average precision (PR)"),
            ("recall", "Anomalous segments detected"),
            ("false_positive_rate", "False alerts / normal segments")]):
            table = intervals[(intervals.protocol == protocol) & (intervals.feature_set == "full")
                              & (intervals.metric == metric)].sort_values("model")
            ax = axes[i, j]
            for k, row in enumerate(table.itertuples()):
                # Bootstrap percentile bounds need not contain the point estimate.
                ax.vlines(k, row.lower, row.upper, color=COLORS[row.model], linewidth=2)
                ax.plot(k, row.mean, "o", color=COLORS[row.model], markersize=7)
            ax.set_xticks(range(len(table)), [m.replace("RobustDistance", "Robust\ndistance").replace("IsolationForest", "Isolation\nForest") for m in table.model])
            ax.set_ylim(0, 1.03)
            ax.set_title(f"{protocol.capitalize()} - {title}", fontsize=11)
            ax.grid(axis="y", alpha=.2)
            if metric == "false_positive_rate":
                ax.axhline(.05, color="#555", ls="--", lw=1, label="Calibration target 5%")
                ax.legend(fontsize=8)
    fig.suptitle(f"OPS-SAT real telemetry - offline segment detection\n{seed_count} seed means; 95% channel-day cluster bootstrap intervals", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(figdir / "performance.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(protocols), figsize=(6*len(protocols), 4), squeeze=False)
    first_seed = int(predictions.seed.min())
    for ax, protocol in zip(axes[0], protocols):
        g = predictions[(predictions.protocol == protocol) & (predictions.feature_set == "full")
                        & (predictions.seed == first_seed)]
        for model, panel in g.groupby("model"):
            precision, recall, _ = precision_recall_curve(panel.anomaly, panel.score)
            ax.plot(recall, precision, label=model, color=COLORS[model])
        ax.axhline(g.drop_duplicates("segment").anomaly.mean(), color="gray", ls="--", label="Prevalence")
        ax.set(xlabel="Recall", ylabel="Precision", title=f"{protocol.capitalize()} / fixed seed {first_seed}",
               xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "precision_recall.png", bbox_inches="tight")
    plt.close(fig)

    stress = data[data.feature_set.eq("full")].groupby(["protocol", "condition", "model"]).mean(numeric_only=True).reset_index()
    fig, axes = plt.subplots(1, len(protocols), figsize=(6*len(protocols), 4), squeeze=False)
    for ax, protocol in zip(axes[0], protocols):
        g = stress[stress.protocol == protocol]
        conditions = ["clean", "noise_0.1", "missing_20pct", "offset_0.5"]
        for model, panel in g.groupby("model"):
            ax.plot(range(4), panel.set_index("condition").loc[conditions, "false_positive_rate"],
                    "-o", label=model, color=COLORS[model])
        ax.axhline(.05, ls="--", color="gray")
        ax.set_xticks(range(4), ["Clean", "Noise", "20% missing", "Offset"], rotation=15)
        ax.set(title=protocol.capitalize(), ylabel="False alerts / normal segments", ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.suptitle("Feature-space sensitivity - fixed thresholds, no recalibration")
    fig.tight_layout()
    fig.savefig(figdir / "robustness.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# OPS-SAT real-data benchmark",
        "",
        "Generated from metrics.csv and intervals.csv. Complete-segment offline classification; "
        "not continuous monitoring, early warning or flight validation.",
        "",
        "## Measured results",
        "",
        f"{seed_count} seed means (not an ensemble). Thresholds are fitted to independent normal calibration segments "
        "at a 5% target. That target is not a guarantee under distribution shift.",
        "",
        "| Protocol | Features | Model | AP | Recall | False-positive rate | F1 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in means.itertuples():
        lines.append(f"| {r.protocol} | {r.feature_set} | {r.model} | {r.average_precision:.3f} | {r.recall:.3f} | {r.false_positive_rate:.3f} | {r.f1:.3f} |")
    lines += [
        "", "![Performance](figures/performance.png)", "",
        "## Scope and limitations", "",
        "- Official: predefined provider train/test split; internal channel-stratified split of training only. "
        "Fit, early stopping, and threshold calibration use normal segments exclusively. Official train/test overlap in calendar time.",
        "- Chronological: before 27 January 2022 for fit, 27 January for validation, 28 January-May for calibration, June for test. "
        "This independent secondary protocol replaces the official partition. Boundary-straddling segments are excluded.",
        "- Supplied summary features require a complete, manually delimited segment. Segment boundaries are privileged curation: "
        "neither latency nor false alarms per day can be inferred from these selected excerpts.",
        "- Channel-day bootstrap intervals account partially for grouped recordings, not mission-level generalization. "
        "Small numbers of recording days and channels limit inference; paired intervals are marginal, exploratory.",
        "- The shape feature ablation removes level and variance descriptors; it is not a calibrated physical model.",
        "- Noise, missing descriptors and offsets are feature-space sensitivities, not simulated spacecraft failures.",
        "- No model was selected or retuned on test scores. Negative results and all seeds are retained.",
        "- Sparse or unseen channels use pooled training scaling; see per-channel diagnostics and prediction metadata.",
        "", "![Precision-recall](figures/precision_recall.png)",
        "", "![Sensitivity](figures/robustness.png)",
        "", "## Evidence",
        "", "See splits.csv, calibration.csv, predictions.csv, channel_metrics.csv, paired_comparisons.csv, "
        "training.csv and manifest.json. The manifest records source/data/package versions and all artifact hashes.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/opssat"))
    report(p.parse_args().output)
