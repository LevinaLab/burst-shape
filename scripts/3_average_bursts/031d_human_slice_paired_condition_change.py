"""Paired, within-slice change of burst shape along the experimental procedure.

Transitions: Spont -> HighK, HighK -> HighK_Gabazine.
Recordings 1 and 2 of each condition are merged (bursts pooled).

1) Where in the burst does the shape change?
   Per slice: difference of average burst shapes (after - before).
   Sign-flip permutation test per time bin, max-|t| corrected across bins.
2) Do slices change in the same direction? (Wasserstein geometry)
   The Wasserstein distance is the L1 norm of the difference of the cumulative
   shapes (CDFs). Per slice, the change is the CDF difference Delta_i.
   Consistency index = ||mean_i Delta_i||_1 / mean_i ||Delta_i||_1
     numerator:   Wasserstein distance between the mean shapes before and after
     denominator: mean Wasserstein distance of the individual slice changes
   1 = all slices shift identically, ~0 = changes cancel out.
   Tested against sign-flip permutations.
3) Descriptors: classical descriptors (van Hugte et al.) and burst shape features
   (relative peak time, activity at 80% of burst duration; as in 031b/037).
4) Distribution measures of the average burst shape (center of mass, time of 50% of
   spikes, spread, skewness, kurtosis, entropy) for all three conditions.

Slices of the same subject are not independent, so subjects are the independent unit:
sign flips (parts 1, 2) are done per subject, and the paired tests (parts 3, 4) are
Wilcoxon signed-rank tests on the subject means of the paired slice differences.
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from burst_shape.human_slice import (
    CONDITIONS,
    TISSUE_NAMES,
    get_burst_groups,
    get_relative_time,
    get_tissue,
)
from burst_shape.persistence import load_burst_matrix, load_df_bursts, load_df_cultures
from burst_shape.plot import (
    format_p_value,
    get_group_colors,
    get_human_slice_tissue_colors,
    prepare_plotting,
    savefig,
)
from burst_shape.settings import get_dataset_from_burst_extraction_params
from burst_shape.utils.classical_features import get_classical_features

cm = prepare_plotting()

burst_extraction_params = "burst_dataset_human_slice_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
dataset = get_dataset_from_burst_extraction_params(burst_extraction_params)
assert dataset == "human_slice"

min_n_bursts = 10  # per slice and condition, after merging recordings 1 and 2
transitions = list(zip(CONDITIONS[:-1], CONDITIONS[1:], strict=True))
n_permutations = 10000
alpha = 0.05
rng = np.random.default_rng(0)
colors = get_group_colors(dataset)
tissue_colors = get_human_slice_tissue_colors()
key_levels = ["subject_id", "cut", "condition"]


# %% load data and merge recordings 1 and 2
df_cultures = load_df_cultures(burst_extraction_params)
df_bursts = load_df_bursts(burst_extraction_params, cv_params=None)
burst_matrix = load_burst_matrix(burst_extraction_params)
n_bins = burst_matrix.shape[1]
x_rel = get_relative_time(n_bins)
burst_groups = get_burst_groups(df_bursts, levels=key_levels)
df_slices = pd.DataFrame(
    {"n_bursts": df_cultures.groupby(level=key_levels)["n_bursts"].sum()}
)
df_slices["avg_shape"] = pd.Series(dtype=object)
for key in df_slices.index:
    if key in burst_groups:
        df_slices.at[key, "avg_shape"] = burst_matrix[burst_groups[key]].mean(axis=0)
df_slices = df_slices[df_slices["n_bursts"] >= min_n_bursts]


def _paired_slices(before, after):
    """Return (index of (subject_id, cut), shapes_before, shapes_after)."""
    s_before = df_slices.xs(before, level="condition")
    s_after = df_slices.xs(after, level="condition")
    index = s_before.index.intersection(s_after.index)
    return (
        index,
        np.vstack(s_before.loc[index, "avg_shape"]),
        np.vstack(s_after.loc[index, "avg_shape"]),
    )


def _subject_sign_flips(subjects):
    """Sign-flip matrix (n_permutations x n_slices), flipping per subject.

    Exact enumeration if feasible, otherwise random.
    """
    unique_subjects, subject_idx = np.unique(subjects, return_inverse=True)
    n_subjects = len(unique_subjects)
    if 2**n_subjects <= n_permutations:
        flips_subject = np.array(list(itertools.product([1, -1], repeat=n_subjects)))
    else:
        flips_subject = rng.choice([1, -1], size=(n_permutations, n_subjects))
        flips_subject[0] = 1  # include observed
    return flips_subject[:, subject_idx]


def _t_stat(diffs):
    n = diffs.shape[-2]
    sd = diffs.std(axis=-2, ddof=1)
    return diffs.mean(axis=-2) / (sd / np.sqrt(n) + 1e-12)


def _wasserstein_consistency(cdf_diffs):
    """||mean_i Delta_i||_1 / mean_i ||Delta_i||_1 (works on stacked permutations)."""
    numerator = np.abs(cdf_diffs.mean(axis=-2)).sum(axis=-1)
    denominator = np.abs(cdf_diffs).sum(axis=-1).mean(axis=-1)
    return numerator / denominator


# %% parts 1 and 2
results = {}
for before, after in transitions:
    index, shapes_before, shapes_after = _paired_slices(before, after)
    subjects = index.get_level_values("subject_id").values
    diffs = shapes_after - shapes_before
    flips = _subject_sign_flips(subjects)
    diffs_flipped = flips[:, :, None] * diffs[None]  # (n_perm, n_slices, n_bins)

    # 1) per-bin test, max-|t| correction across bins
    t_obs = _t_stat(diffs)
    t_max_null = np.abs(_t_stat(diffs_flipped)).max(axis=1)
    p_bins = np.array([(t_max_null >= np.abs(t)).mean() for t in t_obs])

    # 2) consistency of direction in Wasserstein geometry
    cdf_diffs = np.cumsum(shapes_after, axis=1) - np.cumsum(shapes_before, axis=1)
    consistency_obs = _wasserstein_consistency(cdf_diffs)
    consistency_null = _wasserstein_consistency(flips[:, :, None] * cdf_diffs[None])
    p_consistency = (consistency_null >= consistency_obs).mean()

    results[(before, after)] = dict(
        index=index,
        subjects=subjects,
        shapes_before=shapes_before,
        shapes_after=shapes_after,
        diffs=diffs,
        p_bins=p_bins,
        consistency_obs=consistency_obs,
        consistency_null=consistency_null,
        p_consistency=p_consistency,
    )
    print(
        f"\n{before} -> {after}: n_slices={len(index)}, "
        f"n_subjects={len(np.unique(subjects))}, n_permutations={len(flips)}"
    )
    print(
        f"  significant bins (p<{alpha}, max-|t| corrected): "
        f"{np.round(x_rel[p_bins < alpha], 2).tolist()}"
    )
    print(
        f"  Wasserstein: mean shapes before vs after="
        f"{np.abs(cdf_diffs.mean(axis=0)).sum():.3f}, "
        f"mean individual slice change={np.abs(cdf_diffs).sum(axis=1).mean():.3f}"
    )
    print(
        f"  consistency index: {consistency_obs:.3f} "
        f"(null median {np.median(consistency_null):.3f}, "
        f"95%: {np.quantile(consistency_null, 0.95):.3f}), p={p_consistency:.3g}"
    )


# %% plot part 1: average shapes and paired differences
def _mean_ci(values):
    mean = values.mean(axis=0)
    sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
    t = scipy.stats.t.ppf(0.975, len(values) - 1)
    return mean, mean - t * sem, mean + t * sem


def _set_colored_difference_ylabel(ax, before, after):
    """Two-line y-label: 'Difference' and '(after − before)' in condition colors.

    The colored pieces are anchored to the y-label artist, so they follow the layout.
    """
    fontsize = ax.yaxis.label.get_fontsize()
    ax.set_ylabel("Difference", labelpad=1.4 * fontsize)
    kwargs = dict(rotation=90, fontsize=fontsize, annotation_clip=False)
    # middle piece, right of the "Difference" line (rotated text reads bottom to top)
    minus = ax.annotate(
        " − ",
        xy=(1, 0.5),
        xycoords=ax.yaxis.label,
        xytext=(2, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        color="k",
        **kwargs,
    )
    ax.annotate(
        f"({after}",
        xy=(0.5, 0),
        xycoords=minus,
        ha="center",
        va="top",
        color=colors[after],
        **kwargs,
    )
    ax.annotate(
        f"{before})",
        xy=(0.5, 1),
        xycoords=minus,
        ha="center",
        va="bottom",
        color=colors[before],
        **kwargs,
    )


fig, axs = plt.subplots(
    2,
    len(transitions),
    figsize=(8 * cm * len(transitions), 10 * cm),
    constrained_layout=True,
    sharex=True,
)
for i_col, (before, after) in enumerate(transitions):
    res = results[(before, after)]
    ax = axs[0, i_col]
    handles = []
    for condition, shapes in [
        (before, res["shapes_before"]),
        (after, res["shapes_after"]),
    ]:
        mean, low, high = _mean_ci(shapes)
        ax.plot(x_rel, mean, color=colors[condition])
        ax.fill_between(x_rel, low, high, color=colors[condition], alpha=0.3, lw=0)
        handles.append(
            (
                Line2D([], [], color=colors[condition]),
                Patch(color=colors[condition], alpha=0.3, lw=0),
            )
        )
    ax.legend(
        handles,
        [f"{before} (mean, 95% CI)", f"{after} (mean, 95% CI)"],
        frameon=False,
        fontsize="small",
    )
    ax.set_title(
        f"{before} $\\rightarrow$ {after}\n"
        f"n={len(res['index'])} slices, {len(np.unique(res['subjects']))} subjects"
    )
    ax.set_ylabel("Avg. burst shape\n(normalized)")

    ax = axs[1, i_col]
    for diff in res["diffs"]:
        ax.plot(x_rel, diff, color="grey", lw=0.5, alpha=0.5)
    mean, low, high = _mean_ci(res["diffs"])
    ax.plot(x_rel, mean, color="k")
    ax.fill_between(x_rel, low, high, color="k", alpha=0.3, lw=0)
    ax.axhline(0, color="k", ls="--", lw=0.5)
    significant = res["p_bins"] < alpha
    y_sig = ax.get_ylim()[1]
    ax.plot(
        x_rel[significant],
        np.full(significant.sum(), y_sig),
        "s",
        color="k",
        markersize=2,
    )
    if i_col == 0:  # same entries for all columns
        ax.legend(
            [
                Line2D([], [], color="grey", lw=0.5),
                (Line2D([], [], color="k"), Patch(color="k", alpha=0.3, lw=0)),
                Line2D([], [], color="k", marker="s", markersize=2, ls=""),
            ],
            ["Individual slices", "Mean, 95% CI", f"p<{alpha} (corrected)"],
            frameon=False,
            fontsize="small",
            loc="lower right",
        )
    ax.set_xlabel("Relative time in burst")
    _set_colored_difference_ylabel(ax, before, after)
for ax in axs.flat:
    sns.despine(ax=ax)
fig.show()
savefig(
    fig,
    f"{dataset}_paired_condition_change_shape_min_n_bursts_{min_n_bursts}",
    file_format=["pdf", "svg", "png"],
)

# %% plot part 2: consistency of direction
fig, axs = plt.subplots(
    1,
    len(transitions),
    figsize=(6 * cm * len(transitions), 6 * cm),
    constrained_layout=True,
    sharey=True,
)
for ax, (before, after) in zip(axs, transitions, strict=True):
    res = results[(before, after)]
    ax.hist(
        res["consistency_null"],
        bins=30,
        color="lightgrey",
        density=True,
        label="Null (sign flips)",
    )
    ax.axvline(res["consistency_obs"], color="k", label="Observed")
    ax.set_title(
        f"{before} $\\rightarrow$ {after}\n{format_p_value(res['p_consistency'])}"
    )
    ax.set_xlabel("Consistency of shape change\n(Wasserstein)")
    sns.despine(ax=ax)
axs[0].set_ylabel("Density")
axs[0].legend(frameon=False, fontsize="small")
fig.show()
savefig(
    fig,
    f"{dataset}_paired_condition_change_consistency_min_n_bursts_{min_n_bursts}",
    file_format=["pdf", "svg", "png"],
)


# %% parts 3 and 4: values per slice and condition (recordings 1 and 2 merged)
def _shape_measures(shape):
    """Measures of the average burst shape, treated as a distribution over relative
    time in the burst. Except for rel_peak and activity_80%, they do not depend on the
    position of the maximum, which is unreliable for flat shapes."""
    weights = shape / shape.sum()
    mean = (weights * x_rel).sum()
    sd = np.sqrt((weights * (x_rel - mean) ** 2).sum())
    nonzero = weights[weights > 0]
    return {
        "center_of_mass": mean,
        "t50": np.interp(0.5, np.cumsum(weights), x_rel),
        "sd": sd,
        "skewness": (weights * (x_rel - mean) ** 3).sum() / sd**3,
        "kurtosis": (weights * (x_rel - mean) ** 4).sum() / sd**4 - 3,
        "entropy": -(nonzero * np.log(nonzero)).sum() / np.log(n_bins),
        "rel_peak": (np.argmax(shape) + 0.5) / n_bins,  # as in 031b / 037
        "activity_80%": shape[39],  # as in 031b / 037
    }


df_measures = pd.DataFrame(
    [_shape_measures(shape) for shape in df_slices["avg_shape"]], index=df_slices.index
)
# classical descriptors per recording, averaged over recordings 1 and 2
df_rec = df_cultures[df_cultures["n_bursts"] > 0].copy()
df_rec, features_classical = get_classical_features(df_rec, df_bursts, dataset)
df_classical = (
    df_rec.groupby(level=key_levels)[features_classical].mean().reindex(df_slices.index)
)
labels = {
    "MFR": "Mean firing\nrate (Hz)",
    "BSR": "Burst spike\nrate (a.u.)",
    "NBR": "Burst rate\n(1/s)",
    "NBD": "Burst\nduration (ms)",
    "PRS": "Fraction of\nrandom spikes",
    "center_of_mass": "Center of mass\n(rel. time)",
    "t50": "Time of 50% of spikes\n(rel. time)",
    "sd": "Spread (SD)\n(rel. time)",
    "skewness": "Skewness\n(>0: early peak)",
    "kurtosis": "Excess kurtosis\n(<0: flat)",
    "entropy": "Entropy\n(1: completely flat)",
    "rel_peak": "Relative\npeak time",
    "activity_80%": "Activity at 80%\nof burst duration",
}


def _paired_values(values, before, after):
    """Values of all slices with both conditions, aligned by slice.

    values: Series indexed by (subject_id, cut, condition).
    """
    values = values.unstack("condition")[[before, after]].dropna()
    return values[before], values[after]


def _paired_test(values_before, values_after, name=""):
    """Paired Wilcoxon on subject level.

    The paired differences (after - before) per slice are averaged per subject, and
    the Wilcoxon signed-rank test is run on the subject means (each subject counts
    once). The slice-level test is only printed (exploratory).
    """
    differences = values_after - values_before
    subject_means = differences.groupby(level="subject_id").mean()
    p_subjects = scipy.stats.wilcoxon(subject_means).pvalue
    print(
        f"{name:15s} median {values_before.median():.3g} -> "
        f"{values_after.median():.3g} | subjects: increase in "
        f"{(subject_means > 0).sum()}/{len(subject_means)}, p={p_subjects:.3g} | "
        f"slices: increase in {(differences > 0).sum()}/{len(differences)}, "
        f"p={scipy.stats.wilcoxon(differences).pvalue:.3g}"
    )
    return p_subjects


def _color_ticklabels(ax, conditions):
    for tick_label, condition in zip(ax.get_xticklabels(), conditions, strict=True):
        tick_label.set_color(colors[condition])


# %% part 3: slope plots per transition (rows) and descriptor (columns)
def _plot_paired_features(df_values, name):
    features = df_values.columns
    fig, axs = plt.subplots(
        len(transitions),
        len(features),
        figsize=(3.5 * cm * (len(features) + 1), 5 * cm * len(transitions)),
        layout="constrained",
        squeeze=False,
    )
    for i_row, (before, after) in enumerate(transitions):
        print(f"{before} -> {after}")
        for ax, feature in zip(axs[i_row], features, strict=True):
            values_before, values_after = _paired_values(
                df_values[feature], before, after
            )
            p = _paired_test(values_before, values_after, feature)
            for v_b, v_a in zip(values_before, values_after, strict=True):
                ax.plot([0, 1], [v_b, v_a], color="grey", lw=0.5, alpha=0.7)
            ax.plot(
                [0, 1], [values_before.median(), values_after.median()], color="k", lw=2
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels([before, after], rotation=30, ha="right")
            _color_ticklabels(ax, [before, after])
            ax.set_xlim(-0.3, 1.3)
            ax.set_title(format_p_value(p), fontsize="small")
            ax.set_ylabel(labels[feature])
            sns.despine(ax=ax)
    fig.legend(
        [
            Line2D([], [], color="grey", lw=0.5),
            Line2D([], [], color="k", lw=2),
            Patch(fc="none", ec="none"),
        ],
        ["Individual slices", "Median", "p: paired Wilcoxon, subject level"],
        frameon=False,
        loc="outside right center",
    )
    fig.show()
    savefig(
        fig,
        f"{dataset}_paired_condition_change_{name}_min_n_bursts_{min_n_bursts}",
        file_format=["pdf", "svg", "png"],
    )


print("\nClassical descriptors:")
_plot_paired_features(df_classical, "features")
print("\nBurst shape features:")
_plot_paired_features(df_measures[["rel_peak", "activity_80%"]], "shape_features")

# %% part 4: distribution measures, all three conditions
print("\nShape distribution measures:")
measures = list(df_measures.columns)
fig, axs = plt.subplots(
    2, int(np.ceil(len(measures) / 2)), figsize=(18 * cm, 12 * cm), layout="constrained"
)
for ax, measure in zip(axs.flat, measures, strict=True):
    pairs = {
        transition: _paired_values(df_measures[measure], *transition)
        for transition in transitions
    }
    # boxes: distribution per condition of the slices in at least one transition
    paired_slices = set().union(*(values.index for values, _ in pairs.values()))
    box_data = []
    for condition in CONDITIONS:
        values = df_measures[measure].xs(condition, level="condition")
        box_data.append(values[values.index.isin(paired_slices)].values)
    boxes = ax.boxplot(
        box_data,
        positions=range(len(CONDITIONS)),
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "k", "lw": 1.5},
        zorder=1,
    )
    for patch, condition in zip(boxes["boxes"], CONDITIONS, strict=True):
        patch.set_facecolor(colors[condition])
        patch.set_alpha(0.5)
    # lines: individual slices, colored by tissue
    for (before, after), (values_before, values_after) in pairs.items():
        x_pair = [CONDITIONS.index(before), CONDITIONS.index(after)]
        for (subject_id, cut), v_b in values_before.items():
            ax.plot(
                x_pair,
                [v_b, values_after[(subject_id, cut)]],
                color=tissue_colors[get_tissue(subject_id)],
                lw=0.6,
                alpha=0.7,
                marker="o",
                markersize=1.5,
                zorder=2,
            )
    # paired test per transition, shown in a bracket above the boxes
    y_low, y_high = ax.get_ylim()
    y_range = y_high - y_low
    y_bracket = y_high + 0.05 * y_range
    for (before, after), (values_before, values_after) in pairs.items():
        p = _paired_test(values_before, values_after, f"{measure} {before}->{after}")
        x_before, x_after = CONDITIONS.index(before), CONDITIONS.index(after)
        tick = 0.02 * y_range
        ax.plot(
            [x_before, x_before, x_after, x_after],
            [y_bracket - tick, y_bracket, y_bracket, y_bracket - tick],
            color="k",
            lw=0.8,
        )
        ax.text(
            (x_before + x_after) / 2,
            y_bracket,
            format_p_value(p),
            ha="center",
            va="bottom",
            fontsize=6,
        )
    ax.set_ylim(y_low, y_high + 0.2 * y_range)
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels(["Spont", "HighK", "HighK_\nGabazine"], fontsize=6)
    _color_ticklabels(ax, CONDITIONS)
    ax.set_ylabel(labels[measure], fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    sns.despine(ax=ax)

no_handle = Patch(fc="none", ec="none")
fig.legend(
    [Line2D([], [], color=tissue_colors[t], lw=0.8) for t in tissue_colors]
    + [Patch(fc="lightgrey", ec="k"), no_handle, no_handle, no_handle],
    [f"Slice, {TISSUE_NAMES[t]} ({t})" for t in tissue_colors]
    + [
        "Distribution (box: quartiles)",
        "p: paired Wilcoxon, subject level",
        "*: p < 0.05",
        "n.s.: p ≥ 0.1",
    ],
    loc="outside lower center",
    ncols=3,  # columns: slices | distribution and test | significance
    frameon=False,
    fontsize=7,
    handlelength=1.5,
)
n_paired = {
    transition: _paired_values(df_measures["entropy"], *transition)[0].index
    for transition in transitions
}
fig.suptitle(
    ", ".join(
        f"{before} $\\rightarrow$ {after}: {len(index)} slices from "
        f"{index.get_level_values('subject_id').nunique()} subjects"
        for (before, after), index in n_paired.items()
    ),
    fontsize=7,
)
fig.show()
savefig(
    fig,
    f"{dataset}_paired_condition_change_shape_measures_min_n_bursts_{min_n_bursts}",
    file_format=["pdf", "svg", "png"],
)
