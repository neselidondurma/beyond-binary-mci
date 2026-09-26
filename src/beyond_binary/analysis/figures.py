import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from beyond_binary.analysis.results import DOMAIN_ORDER, FEATURE_ORDER, TASK_ORDER

FEATURE_COLORS = ["#638ABF", "#A2CBE2", "#FDE3A2", "#F9A878", "#D6524A"]
TASK_COLORS = ["#D6524A", "#F9A878", "#FDE3A2", "#A2CBE2", "#638ABF", "#8A2BE2"]


def level1_heatmap(best, metric="outer_test_pearson_r", mean_fontsize=16, std_fontsize=11,
                   tick_fontsize=12, label_fontsize=14, dpi=220):
    means = best.pivot_table(index="task", columns="feature", values=f"{metric}_mean", observed=True).reindex(index=TASK_ORDER, columns=FEATURE_ORDER)
    stds = best.pivot_table(index="task", columns="feature", values=f"{metric}_std", observed=True).reindex(index=TASK_ORDER, columns=FEATURE_ORDER)
    m, s = means.values.astype(float), stds.values.astype(float)
    n_rows, n_cols = m.shape
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * n_cols), max(3.5, 0.9 * n_rows)), dpi=dpi)
    im = ax.imshow(m, cmap="coolwarm", vmin=np.nanmin(m), vmax=np.nanmax(m), aspect="auto")
    ax.set_xticks(np.arange(n_cols), labels=FEATURE_ORDER, fontsize=tick_fontsize)
    ax.set_yticks(np.arange(n_rows), labels=TASK_ORDER, fontsize=tick_fontsize)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Features", fontsize=label_fontsize)
    ax.set_ylabel("CERAD+ Tests", fontsize=label_fontsize)
    ax.set_title("Pearson R (mean ± std)", fontsize=label_fontsize)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson R (mean)", fontsize=label_fontsize)
    cbar.ax.tick_params(labelsize=tick_fontsize)
    for i in range(n_rows):
        for j in range(n_cols):
            if np.isfinite(m[i, j]):
                ax.text(j, i - 0.12, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=mean_fontsize, fontweight="bold")
                if np.isfinite(s[i, j]):
                    ax.text(j, i + 0.22, f"± {s[i, j]:.2f}", ha="center", va="center", fontsize=std_fontsize)
    fig.tight_layout()
    return fig


def _cell(df, target, task, feature, metric):
    row = df[(df["target"] == target) & (df["task"] == task) & (df["feature"] == feature)]
    if row.empty:
        return None
    return row[f"{metric}_mean"].values[0], row[f"{metric}_std"].values[0]


def _draw_panel(ax, df, outer, inner, tasks_outer, color_map, metric, slot_width, cluster_width, label_y, legend_title):
    offsets = np.linspace(-cluster_width / 2, cluster_width / 2, len(inner))
    points, centers, labels, group_centers, thin, thick = [], [], [], [], [], [0]
    x = 0.0
    for target in DOMAIN_ORDER:
        start = x
        for j, slot in enumerate(outer):
            center = x + slot_width / 2
            centers.append(center)
            labels.append(slot)
            for off, member in zip(offsets, inner):
                task, feature = (slot, member) if tasks_outer else (member, slot)
                value = _cell(df, target, task, feature, metric)
                if value is not None:
                    points.append((center + off, value[0], value[1], member))
            x += slot_width
            (thick if j == len(outer) - 1 else thin).append(x)
        group_centers.append((start + x) / 2)
    for sep in thin:
        ax.axvline(sep, color="gray", linestyle=":", alpha=0.3, linewidth=0.8)
    for sep in thick:
        ax.axvline(sep, color="gray", linestyle="--", alpha=0.6, linewidth=1.5)
    for member in inner:
        pts = [p for p in points if p[3] == member]
        if pts:
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], fmt="o",
                        color=color_map[member], ecolor="gray", markersize=15, label=member, linestyle="None",
                        alpha=0.9, markeredgecolor="white")
    ax.set_xticks(centers)
    ax.set_xticklabels(labels, rotation=90, fontsize=12)
    for c, t in zip(group_centers, DOMAIN_ORDER):
        ax.text(c, label_y, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=14, fontweight="bold")
    ax.set_xlim(0, x)
    ax.set_ylabel("Pearson r (mean ± std)", fontsize=16)
    ax.tick_params(axis="y", labelsize=16)
    ax.tick_params(axis="x", labelsize=18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title=legend_title, title_fontsize=16, loc="upper center", bbox_to_anchor=(0.5, -0.38),
              ncol=len(inner), frameon=False, fontsize=16)


def level2_merged(best, metric="outer_test_pearson_r"):
    df = best[best["target"].isin(DOMAIN_ORDER)]
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(22, 16))
    _draw_panel(ax_top, df, TASK_ORDER, FEATURE_ORDER, True, dict(zip(FEATURE_ORDER, FEATURE_COLORS)), metric,
                1.5, 0.8, -0.25, "Feature Set")
    _draw_panel(ax_bot, df, FEATURE_ORDER, TASK_ORDER, False, dict(zip(TASK_ORDER, TASK_COLORS)), metric,
                2.0, 1.2, -0.32, "MMSE and CERAD+ Tasks")
    plt.subplots_adjust(hspace=0.8)
    return fig


def _best_over_features(df, metric):
    sub = df.set_index("feature").reindex(FEATURE_ORDER)
    feat = sub[f"{metric}_mean"].idxmax()
    return sub.loc[feat, f"{metric}_mean"], sub.loc[feat, f"{metric}_std"]


def dilution_table(best1, best2, best3, metric="outer_test_pearson_r"):
    records = []
    for task in TASK_ORDER:
        mean, std = _best_over_features(best1[best1["task"] == task], metric)
        records.append({"level": "Level 1", "task": task, "mean": mean, "std": std, "best_target": None})
    for task in TASK_ORDER:
        best_mean, best_std, best_target = -np.inf, np.nan, None
        for target in sorted(best2["target"].unique()):
            sub = best2[(best2["task"] == task) & (best2["target"] == target)]
            if sub.empty:
                continue
            mean, std = _best_over_features(sub, metric)
            if mean > best_mean:
                best_mean, best_std, best_target = mean, std, target
        records.append({"level": "Level 2", "task": task, "mean": best_mean, "std": best_std, "best_target": best_target})
    for task in TASK_ORDER:
        mean, std = _best_over_features(best3[(best3["task"] == task) & (best3["target"] == "CERAD")], metric)
        records.append({"level": "Level 3", "task": task, "mean": mean, "std": std, "best_target": "CERAD"})
    return pd.DataFrame(records)


def dilution_plot(table, y_label="Pearson $r$ (mean $\\pm$ std)", ylim=1.0):
    colors = dict(zip(TASK_ORDER, TASK_COLORS))
    fig = plt.figure(figsize=(12, 4.5))
    ax = plt.gca()
    for i, task in enumerate(TASK_ORDER):
        data = table[table["task"] == task]
        x = np.arange(len(data)) + i * 3
        plt.fill_between(x, data["mean"] - data["std"], data["mean"] + data["std"], color=colors[task], alpha=0.15)
        plt.plot(x, data["mean"], color=colors[task], marker="o", markersize=12, lw=2.5, markeredgewidth=2)
        if i < len(TASK_ORDER) - 1:
            plt.axvline(x[-1] + 0.5, color="black", alpha=0.1, lw=1)
        plt.text(i * 3 + 1, -0.22, task, ha="center", va="top", fontweight="bold", fontsize=22,
                 color=colors[task], transform=ax.get_xaxis_transform(), clip_on=False)
    plt.xticks(np.arange(len(TASK_ORDER) * 3), ["L1", "L2", "L3"] * len(TASK_ORDER), fontsize=18, color="black")
    ax.tick_params(axis="x", length=0, pad=10)
    plt.ylim(0, ylim)
    plt.yticks(np.arange(0, 1.1, 0.2))
    plt.yticks(fontsize=20, color="black")
    plt.ylabel(y_label, fontsize=20)
    plt.title("Model Performance across Hierarchical Scoring Levels", pad=25, fontsize=20)
    ax.grid(False)
    sns.despine(bottom=True, left=False)
    plt.subplots_adjust(bottom=0.28)
    return fig


def clean_feature_name(name):
    name = name.replace("sma3nz_", "").replace("sma3_", "").replace("vq_", "").replace("prosody_", "")
    mapping = {
        "F0semitoneFrom27.5Hz": "Pitch (F0)",
        "HNRdBACF": "HNR",
        "alphaRatio": "Alpha Ratio",
        "hammarbergIndex": "Hammarberg Index",
        "slopeV": "Slope [V]",
        "slopeUV": "Slope [UV]",
        "mfcc1": "MFCC 1", "mfcc2": "MFCC 2", "mfcc3": "MFCC 3", "mfcc4": "MFCC 4",
        "_amean": " (mean)",
        "_stddevNorm": " (std)",
        "_percentile50.0": " (med)",
    }
    for key, val in mapping.items():
        name = name.replace(key, val)
    return name


def feature_importance(coefficients, top_n=10):
    df = coefficients.assign(abs_coefficient=coefficients["coefficient"].abs())
    df = df.sort_values("abs_coefficient", ascending=False).head(top_n)
    df["feature_clean"] = df["feature"].map(clean_feature_name)
    df = df.sort_values("coefficient", ascending=True)
    style = {
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 8, "axes.labelpad": 0,
        "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 300,
        "font.family": "serif", "font.serif": ["Times New Roman"],
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.3, 1.7))
        ax.barh(df["feature_clean"], df["coefficient"], color="darkgray", height=0.6, edgecolor="none")
        ax.axvline(x=0, color="black", linewidth=0.6)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="both", which="major", labelsize=7, pad=1, length=2)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", linestyle=":", alpha=0.4)
        ax.set_xlabel("← HC (SVM Weight) MCI →", fontweight="bold", fontsize=7)
        limit = df["coefficient"].abs().max() * 1.05
        ax.set_xlim(-limit, limit)
        plt.subplots_adjust(left=0.3, right=0.98, top=0.98, bottom=0.18)
    return fig
