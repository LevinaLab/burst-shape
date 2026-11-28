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
3) Descriptors, paired Wilcoxon per transition:
   classical descriptors (van Hugte et al.) and burst shape features
   (relative peak time, activity at 80% of burst duration; as in 031b/037).

Sign flips are done per subject (all slices of a subject flip together),
because slices of the same subject are not independent.
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from burst_shape.persistence import load_burst_matrix, load_df_bursts, load_df_cultures
from burst_shape.plot import get_group_colors, prepare_plotting, savefig
from burst_shape.settings import get_dataset_from_burst_extraction_params
from burst_shape.utils.classical_features import get_classical_features

cm = prepare_plotting()

burst_extraction_params = "burst_dataset_human_slice_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
dataset = get_dataset_from_burst_extraction_params(burst_extraction_params)
assert dataset == "human_slice"

min_n_bursts = 10  # per slice and condition, after merging recordings 1 and 2
transitions = [("Spont", "HighK"), ("HighK", "HighK_Gabazine")]
n_permutations = 10000
alpha = 0.05
rng = np.random.default_rng(0)
colors = get_group_colors(dataset)
key_levels = ["subject_id", "cut", "condition"]


def _format_p(p):
    if p < 0.001:
        stars = "***"
    elif p < 0.01:
        stars = "**"
    elif p < 0.05:
        stars = "*"
    else:
        stars = ""
    return f"p={p:.2g}{stars}"


# %% load data and merge recordings 1 and 2
df_cultures = load_df_cultures(burst_extraction_params)
df_bursts = load_df_bursts(burst_extraction_params, cv_params=None)
burst_matrix = load_burst_matrix(burst_extraction_params)
n_bins = burst_matrix.shape[1]
x_rel = (np.arange(n_bins) + 0.5) / n_bins  # relative time within burst

df_bursts_keys = df_bursts.index.to_frame(index=False)[key_levels]
burst_groups = df_bursts_keys.groupby(key_levels).indices  # key -> burst row positions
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
    file_format=["pdf", "svg"],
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
    ax.set_title(f"{before} $\\rightarrow$ {after}\n{_format_p(res['p_consistency'])}")
    ax.set_xlabel("Consistency of shape change\n(Wasserstein)")
    sns.despine(ax=ax)
axs[0].set_ylabel("Density")
axs[0].legend(frameon=False, fontsize="small")
fig.show()
savefig(
    fig,
    f"{dataset}_paired_condition_change_consistency_min_n_bursts_{min_n_bursts}",
    file_format=["pdf", "svg"],
)

# %% part 3: descriptors, recordings 1 and 2 merged
df_rec = df_cultures[df_cultures["n_bursts"] > 0].copy()
df_rec, features_classical = get_classical_features(df_rec, df_bursts, dataset)
# per-recording values, averaged over recordings 1 and 2 (only recordings with bursts)
df_features = df_rec.groupby(level=key_levels)[features_classical].mean()
# burst shape features as in 031b / 037, computed on the merged average shape
df_features["rel_peak"] = df_slices["avg_shape"].apply(
    lambda shape: (np.argmax(shape) + 0.5) / n_bins
)
df_features["activity_80%"] = df_slices["avg_shape"].apply(lambda shape: shape[39])
features_shape = ["rel_peak", "activity_80%"]
df_features = df_features.loc[df_features.index.intersection(df_slices.index)]
feature_labels = {
    "MFR": "Mean firing\nrate (Hz)",
    "BSR": "Burst spike\nrate (a.u.)",
    "NBR": "Burst rate\n(1/s)",
    "NBD": "Burst\nduration (ms)",
    "PRS": "Fraction of\nrandom spikes",
    "rel_peak": "Relative\npeak time",
    "activity_80%": "Activity at 80%\nof burst duration",
}


def _plot_paired_features(features, name):
    """Slope plots: rows = transitions, columns = features."""
    fig, axs = plt.subplots(
        len(transitions),
        len(features),
        figsize=(3.5 * cm * (len(features) + 1), 5 * cm * len(transitions)),
        constrained_layout=True,
        squeeze=False,
    )
    for i_row, (before, after) in enumerate(transitions):
        index = results[(before, after)]["index"]
        for i_col, feature in enumerate(features):
            ax = axs[i_row, i_col]
            values_before = df_features.xs(before, level="condition").loc[
                index, feature
            ]
            values_after = df_features.xs(after, level="condition").loc[index, feature]
            test = scipy.stats.wilcoxon(values_before, values_after)
            print(
                f"{before} -> {after} {feature}: "
                f"median before={values_before.median():.3g}, "
                f"after={values_after.median():.3g}, "
                f"median change={(values_after - values_before).median():+.3g}, "
                f"n={len(index)}, p={test.pvalue:.2g}"
            )
            for v_b, v_a in zip(values_before, values_after, strict=True):
                ax.plot([0, 1], [v_b, v_a], color="grey", lw=0.5, alpha=0.7)
            ax.plot(
                [0, 1],
                [values_before.median(), values_after.median()],
                color="k",
                lw=2,
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels([before, after], rotation=30, ha="right")
            for label, condition in zip(
                ax.get_xticklabels(), [before, after], strict=True
            ):
                label.set_color(colors[condition])
            ax.set_xlim(-0.3, 1.3)
            ax.set_title(_format_p(test.pvalue), fontsize="small")
            ax.set_ylabel(feature_labels.get(feature, feature))
            sns.despine(ax=ax)
    fig.legend(
        [Line2D([], [], color="grey", lw=0.5), Line2D([], [], color="k", lw=2)],
        ["Individual slices", "Median"],
        frameon=False,
        loc="outside right center",
    )
    fig.show()
    savefig(
        fig,
        f"{dataset}_paired_condition_change_{name}_min_n_bursts_{min_n_bursts}",
        file_format=["pdf", "svg"],
    )


print("\nClassical descriptors, paired Wilcoxon:")
_plot_paired_features(features_classical, "features")
print("\nBurst shape features, paired Wilcoxon:")
_plot_paired_features(features_shape, "shape_features")
