"""Shared definitions and helpers for the human slice dataset.

Index levels of df_cultures: (subject_id, cut, condition, recording).
Slice names encode subject, tissue and slice number, e.g. "ID2519CT082":
subject "ID2519", tissue "CT" (tumor) or "CE" (epilepsy), slice "082".
"""

import re

import numpy as np
from matplotlib.lines import Line2D

# pharmacological conditions in the order of the experimental procedure
CONDITIONS = ["Spont", "HighK", "HighK_Gabazine"]
CONDITION_ABBREVIATIONS = {"Spont": "S", "HighK": "K", "HighK_Gabazine": "G"}
RECORDINGS = [1, 2]
TISSUES = ["CT", "CE"]
TISSUE_NAMES = {"CT": "Tumor", "CE": "Epilepsy"}


def split_cut(cut):
    """'ID2519CT082' -> ('ID2519', 'CT', '082'); a suffix stays with the slice."""
    subject, tissue, slice_number, suffix = re.fullmatch(
        r"(ID\d+)(C[ET])(\d+)(.*)", cut
    ).groups()
    return subject, tissue, slice_number + suffix


def slice_label(cut):
    """'ID2519CT082' -> 'ID2519 – CT – 082'."""
    return " – ".join(split_cut(cut))


def get_tissue(subject_id):
    """'ID2519CT' -> 'CT'."""
    return subject_id[-2:]


def get_burst_counts(df_cultures):
    """Number of bursts per slice (rows) and (condition, recording) (columns).

    NaN: recording does not exist.
    """
    columns = [(c, r) for c in CONDITIONS for r in RECORDINGS]
    return (
        df_cultures["n_bursts"]
        .unstack(["condition", "recording"])
        .reindex(columns=columns)
    )


def get_burst_groups(df_bursts, levels=("subject_id", "cut", "condition", "recording")):
    """Row positions in the burst matrix for every combination of the index levels."""
    return df_bursts.index.to_frame(index=False).groupby(list(levels)).indices


def get_relative_time(n_bins):
    """Bin centers of the normalized burst shape (relative time in the burst)."""
    return (np.arange(n_bins) + 0.5) / n_bins


def plot_slice_burst_shapes(
    ax,
    burst_matrix,
    burst_groups,
    slice_index,
    recordings,
    colors,
    small=False,
    alpha_total=3,
):
    """Individual bursts (thin) and the average burst shape of each recording.

    Averages: solid line for recording 1, dashed for recording 2.
    Individual bursts are drawn in random order, so that no condition covers the
    others, and their transparency is scaled by the number of bursts, so that every
    condition has a similar visual weight.

    :param slice_index: (subject_id, cut)
    :param recordings: list of (condition, recording) to show
    :param colors: condition -> color
    :param small: thinner lines for small panels
    :param alpha_total: summed transparency of all individual bursts of a condition
    :return: maximum of the plotted averages
    """
    x_rel = get_relative_time(burst_matrix.shape[1])
    groups = {
        key: burst_groups[(*slice_index, *key)]
        for key in recordings
        if (*slice_index, *key) in burst_groups
    }
    n_per_condition = {}
    for (condition, _), group in groups.items():
        n_per_condition[condition] = n_per_condition.get(condition, 0) + len(group)
    bursts = [
        (condition, i_burst)
        for (condition, _), group in groups.items()
        for i_burst in group
    ]
    for i in np.random.default_rng(0).permutation(len(bursts)):
        condition, i_burst = bursts[i]
        ax.plot(
            x_rel,
            burst_matrix[i_burst],
            color=colors[condition],
            lw=0.2 if small else 0.3,
            alpha=min(0.3, alpha_total / n_per_condition[condition]),
            zorder=1,
        )
    avg_max = 0
    for (condition, recording), group in groups.items():
        average = burst_matrix[group].mean(axis=0)
        avg_max = max(avg_max, average.max())
        ax.plot(
            x_rel,
            average,
            color=colors[condition],
            lw=1 if small else 1.5,
            ls="-" if recording == 1 else "--",
            zorder=2,
        )
    return avg_max


def get_burst_shape_legend(colors):
    """Legend handles and labels for plot_slice_burst_shapes()."""
    handles = [Line2D([], [], color=colors[c], lw=1.5) for c in CONDITIONS] + [
        Line2D([], [], color="k", lw=1.5, ls="-"),
        Line2D([], [], color="k", lw=1.5, ls="--"),
        Line2D([], [], color="grey", lw=0.3),
    ]
    labels = CONDITIONS + ["Avg. recording 1", "Avg. recording 2", "Individual bursts"]
    return handles, labels
