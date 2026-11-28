"""Example of burst shape stability across recordings within one human slice.

All individual burst shapes of one slice (thin lines, colored by condition) and the
average burst shape of recording 1 (solid) and recording 2 (dashed) per condition, in a
single panel for direct comparison.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D

from burst_shape.persistence import load_burst_matrix, load_df_bursts
from burst_shape.plot import get_group_colors, prepare_plotting, savefig

cm = prepare_plotting()

burst_extraction_params = "burst_dataset_human_slice_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
dataset = "human_slice"
subject_id = "ID2519CT"
cut = "ID2519CT082"
conditions = ["Spont", "HighK", "HighK_Gabazine"]
colors = get_group_colors(dataset)

# %% load bursts of the selected slice
df_bursts = load_df_bursts(burst_extraction_params, cv_params=None)
burst_matrix = load_burst_matrix(burst_extraction_params)
n_bins = burst_matrix.shape[1]
x_rel = (np.arange(n_bins) + 0.5) / n_bins

df_index = df_bursts.index.to_frame(index=False)
mask_slice = (df_index["subject_id"] == subject_id) & (df_index["cut"] == cut)
df_slice = df_index[mask_slice]
bursts_slice = burst_matrix[mask_slice.values]
burst_conditions = df_slice["condition"].values

# %% plot: single panel, averages of recording 1 (solid) and 2 (dashed) per condition
burst_recordings = df_slice["recording"].values
linestyles = {1: "-", 2: "--"}
alpha_total = 3  # summed alpha of all individual bursts of one condition
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(8 * cm, 6 * cm), constrained_layout=True)
sns.despine()
# individual bursts in random order, so that no condition covers the others;
# alpha scaled by the number of bursts, so that each condition has similar weight
n_per_condition = {c: (burst_conditions == c).sum() for c in conditions}
for i_burst in rng.permutation(len(bursts_slice)):
    condition = burst_conditions[i_burst]
    ax.plot(
        x_rel,
        bursts_slice[i_burst],
        color=colors[condition],
        lw=0.3,
        alpha=min(0.3, alpha_total / n_per_condition[condition]),
        zorder=1,
    )
handles, labels = [], []
for condition in conditions:
    for recording, linestyle in linestyles.items():
        mask = (burst_conditions == condition) & (burst_recordings == recording)
        if not mask.any():
            continue
        ax.plot(
            x_rel,
            bursts_slice[mask].mean(axis=0),
            color=colors[condition],
            lw=1.5,
            ls=linestyle,
            zorder=2,
        )
    handles.append(Line2D([], [], color=colors[condition], lw=1.5))
    labels.append(f"{condition} (n={n_per_condition[condition]})")
handles += [
    Line2D([], [], color="k", lw=1.5, ls="-"),
    Line2D([], [], color="k", lw=1.5, ls="--"),
    Line2D([], [], color="grey", lw=0.3),
]
labels += ["Avg. recording 1", "Avg. recording 2", "Individual bursts"]
ax.legend(handles, labels, frameon=False, fontsize="small")
ax.set_xlabel("Relative time in burst")
ax.set_ylabel("Burst shape\n(normalized)")
ax.set_title(f"Slice {cut}", fontsize="small")
fig.show()
savefig(fig, f"{dataset}_example_slice_{cut}_burst_shapes", file_format=["pdf", "svg"])
