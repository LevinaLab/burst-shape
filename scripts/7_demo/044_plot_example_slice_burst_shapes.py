"""Example of burst shape stability across recordings within one human slice.

All individual burst shapes of one slice (thin lines, colored by condition) and the
average burst shape of recording 1 (solid) and recording 2 (dashed) per condition, in a
single panel for direct comparison.

Slices: all slices in which each recording of each condition has at least
`min_n_bursts` bursts. Figures: all slices in a single row, and one figure per slice.
"""

import matplotlib.pyplot as plt
import seaborn as sns

from burst_shape.human_slice import (
    CONDITIONS,
    RECORDINGS,
    get_burst_counts,
    get_burst_groups,
    get_burst_shape_legend,
    get_tissue,
    plot_slice_burst_shapes,
    slice_label,
)
from burst_shape.persistence import load_burst_matrix, load_df_bursts, load_df_cultures
from burst_shape.plot import (
    BOLD_FONT,
    get_group_colors,
    get_human_slice_tissue_colors,
    prepare_plotting,
    savefig,
)

cm = prepare_plotting()

burst_extraction_params = "burst_dataset_human_slice_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
dataset = "human_slice"
min_n_bursts = 5  # per recording and condition
colors = get_group_colors(dataset)
tissue_colors = get_human_slice_tissue_colors()
recordings = [(c, r) for c in CONDITIONS for r in RECORDINGS]

# %% load data and select slices
df_cultures = load_df_cultures(burst_extraction_params)
burst_matrix = load_burst_matrix(burst_extraction_params)
burst_groups = get_burst_groups(load_df_bursts(burst_extraction_params, cv_params=None))
n_bursts = get_burst_counts(df_cultures).fillna(0)
slices = n_bursts.index[(n_bursts >= min_n_bursts).all(axis=1)].tolist()
print(f"{len(slices)} slices with >= {min_n_bursts} bursts in every recording:")
print(n_bursts.loc[slices].astype(int).to_string())
legend_handles, legend_labels = get_burst_shape_legend(colors)


def _plot_slice(ax, slice_index):
    avg_max = plot_slice_burst_shapes(
        ax, burst_matrix, burst_groups, slice_index, recordings, colors
    )
    _, cut = slice_index
    ax.set_title(
        slice_label(cut), color=tissue_colors[get_tissue(slice_index[0])], **BOLD_FONT
    )
    ax.set_xlabel("Relative time in burst")
    sns.despine(ax=ax)
    return avg_max


# %% all slices in a single row with a shared legend
fig, axs = plt.subplots(
    1,
    len(slices),
    figsize=(4.5 * cm * len(slices) + 4 * cm, 5 * cm),
    layout="constrained",
    sharey=True,
    squeeze=False,
)
avg_max = max(
    _plot_slice(ax, slice_index) for ax, slice_index in zip(axs[0], slices, strict=True)
)
axs[0, 0].set_ylim(0, 1.3 * avg_max)  # focus on the averages
axs[0, 0].set_ylabel("Burst shape\n(normalized)")
fig.legend(
    legend_handles,
    legend_labels,
    frameon=False,
    fontsize="small",
    loc="outside right center",
)
fig.show()
savefig(
    fig,
    f"{dataset}_example_slices_burst_shapes_min_n_bursts_{min_n_bursts}",
    file_format=["pdf", "svg"],
)

# %% one figure per slice
for slice_index in slices:
    fig, ax = plt.subplots(figsize=(8 * cm, 6 * cm), layout="constrained")
    _plot_slice(ax, slice_index)
    ax.set_ylabel("Burst shape\n(normalized)")
    ax.legend(legend_handles, legend_labels, frameon=False, fontsize="small")
    fig.show()
    savefig(
        fig,
        f"{dataset}_example_slice_{slice_index[1]}_burst_shapes",
        file_format=["pdf", "svg"],
    )
