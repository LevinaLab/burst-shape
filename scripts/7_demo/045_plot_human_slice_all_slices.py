"""Overview of all human slices: data availability and burst shapes per slice.

Slices are grouped into data quality levels by how useful they are for comparing
conditions (a recording is "usable" if it has at least `min_n_bursts` bursts):
    1: all 3 conditions, all 6 recordings usable
    2: all 3 conditions, 5 of 6 recordings usable
    3: all 3 conditions, 3-4 of 6 recordings usable
    4: two conditions usable
    5: one condition usable
    6: no usable recording

Figure A (overview): burst counts of every recording of every slice, one column per
    tissue (tumor, epilepsy), sorted by subject, with the quality level per slice.
Figure B (burst shapes): one panel per slice of levels 1-5 with the average burst
    shape of every usable recording, grouped by level, then by available conditions,
    tissue, and subject.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch, Rectangle

from burst_shape.human_slice import (
    CONDITION_ABBREVIATIONS,
    CONDITIONS,
    RECORDINGS,
    TISSUE_NAMES,
    TISSUES,
    get_burst_counts,
    get_burst_groups,
    get_burst_shape_legend,
    get_tissue,
    plot_slice_burst_shapes,
    slice_label,
    split_cut,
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
min_n_bursts = 5  # per recording, for a recording to be "usable"
colors = get_group_colors(dataset)
tissue_colors = get_human_slice_tissue_colors()
level_titles = {
    1: "All conditions available, both recordings",
    2: "Only one recording missing",
    3: "Several recordings missing",
    4: "Two conditions available",
    5: "Only one condition available",
    6: f"No recording with ≥{min_n_bursts} bursts",
}
level_colors = dict(
    zip(
        level_titles,
        ["#1a9850", "#91cf60", "#d9ef8b", "#fee08b", "#fc8d59", "#d73027"],
        strict=True,
    )
)
# within a level: grouped by the available conditions, in the order of the
# experimental procedure (consecutive steps first)
condition_group_order = [
    ("Spont",),
    ("HighK",),
    ("HighK_Gabazine",),
    ("Spont", "HighK"),
    ("HighK", "HighK_Gabazine"),
    ("Spont", "HighK_Gabazine"),
]

# %% load data and assign quality levels
df_cultures = load_df_cultures(burst_extraction_params)
burst_matrix = load_burst_matrix(burst_extraction_params)
burst_groups = get_burst_groups(load_df_bursts(burst_extraction_params, cv_params=None))
n_bursts = get_burst_counts(df_cultures)  # NaN: not recorded
columns = n_bursts.columns.tolist()
usable = n_bursts.fillna(0) >= min_n_bursts
condition_usable = pd.DataFrame(
    {c: usable[[(c, r) for r in RECORDINGS]].any(axis=1) for c in CONDITIONS}
)


def _level(n_usable_conditions, n_usable_recordings):
    if n_usable_conditions == 3:
        return {6: 1, 5: 2}.get(n_usable_recordings, 3)
    return {2: 4, 1: 5, 0: 6}[n_usable_conditions]


df_slices = pd.DataFrame(index=n_bursts.index)
df_slices["level"] = [
    _level(n_c, n_r)
    for n_c, n_r in zip(condition_usable.sum(axis=1), usable.sum(axis=1), strict=True)
]
df_slices["conditions"] = condition_usable.apply(
    lambda row: tuple(c for c in CONDITIONS if row[c]), axis=1
)
df_slices["group"] = [
    condition_group_order.index(conds) if conds in condition_group_order else 0
    for conds in df_slices["conditions"]
]
df_slices["tissue"] = [get_tissue(s) for s in df_slices.index.get_level_values(0)]
df_slices["tissue_rank"] = df_slices["tissue"].map(TISSUES.index)
df_slices = df_slices.sort_values(
    ["level", "group", "tissue_rank", "subject_id", "cut"]
)
n_per_level = df_slices["level"].value_counts()
print(n_per_level.sort_index().to_string())


# %% figure A: data overview
# one colormap per condition: white -> condition color -> darker condition color;
# the same number of bursts gives the same position on every colormap
def _condition_cmap(condition):
    base = np.array(to_rgb(colors[condition]))
    return LinearSegmentedColormap.from_list(condition, ["white", base, 0.45 * base])


cmaps = {c: _condition_cmap(c) for c in CONDITIONS}
n_max = np.nanmax(n_bursts.values)


def _color_fraction(n):
    """Position on the colormap: 0 for 0 bursts, 1 for the maximum (log scale)."""
    return 0.0 if n <= 0 else 0.15 + 0.85 * np.log(n) / np.log(n_max)


x_level = len(columns) + 0.3  # quality level column
x_subject, x_slice = -5.0, -0.2  # label positions (data coordinates)
not_recorded = {"fc": "white", "ec": "lightgrey", "hatch": "////", "lw": 0}


def _draw_overview(ax, df_part):
    """Grid of burst counts (one row per slice) with subject and slice labels."""
    values = n_bursts.loc[df_part.index].values
    n_rows = len(df_part)
    subjects = df_part.index.get_level_values("subject_id")
    cuts = df_part.index.get_level_values("cut")
    for i_row in range(n_rows):
        for i_col, (condition, _) in enumerate(columns):
            value = values[i_row, i_col]
            if np.isnan(value):
                ax.add_patch(Rectangle((i_col, i_row), 1, 1, **not_recorded))
                continue
            fraction = _color_fraction(value)
            ax.add_patch(
                Rectangle((i_col, i_row), 1, 1, fc=cmaps[condition](fraction), lw=0)
            )
            ax.text(
                i_col + 0.5,
                i_row + 0.5,
                f"{int(value)}",
                ha="center",
                va="center",
                fontsize=5,
                color="white" if fraction > 0.65 else "k",
                fontweight="bold" if value >= min_n_bursts else "normal",
            )
        level = df_part["level"].iloc[i_row]
        ax.add_patch(Rectangle((x_level, i_row), 1, 1, fc=level_colors[level], lw=0))
        ax.text(
            x_slice, i_row + 0.5, split_cut(cuts[i_row])[2], ha="right", va="center"
        )
    # vertical grid lines, thick between conditions
    for i_col in range(len(columns) + 1):
        thick = i_col % len(RECORDINGS) == 0
        ax.plot(
            [i_col, i_col],
            [0, n_rows],
            color="k" if thick else "lightgrey",
            lw=1 if thick else 0.3,
        )
    # horizontal grid lines, thick between subjects (extended over the labels)
    for i_row in range(n_rows + 1):
        new_subject = i_row in (0, n_rows) or subjects[i_row] != subjects[i_row - 1]
        ax.plot(
            [x_subject - 0.3 if new_subject else 0, len(columns)],
            [i_row, i_row],
            color="k" if new_subject else "lightgrey",
            lw=1 if new_subject else 0.3,
        )
    for subject in subjects.unique():
        rows = np.where(subjects == subject)[0]
        name, tissue, _ = split_cut(cuts[rows[0]])
        ax.text(
            x_subject,
            rows.mean() + 0.5,
            f"{name} – {tissue}",
            ha="left",
            va="center",
            color=tissue_colors[tissue],
            **BOLD_FONT,
        )
    # column headers
    header = {"va": "bottom", **BOLD_FONT}
    for i_col, (condition, recording) in enumerate(columns):
        ax.text(
            i_col + 0.5,
            -0.3,
            f"{CONDITION_ABBREVIATIONS[condition]}{recording}",
            ha="center",
            color=cmaps[condition](0.85),
            **header,
        )
    ax.text(x_subject, -0.3, "Subject", ha="left", **header)
    ax.text(x_slice, -0.3, "Slice", ha="right", **header)
    ax.text(x_level + 0.5, -0.3, "Q", ha="center", **header)
    ax.set_xlim(x_subject - 0.3, x_level + 1)
    ax.set_ylim(n_rows, -1.5)
    ax.axis("off")


# sorted by subject (descending: most complete subjects on top), then slice
df_overview = df_slices.sort_index(level="cut").sort_index(
    level="subject_id", ascending=False, sort_remaining=False
)
parts = [df_overview[df_overview["tissue"] == tissue] for tissue in TISSUES]

fig, axs = plt.subplots(
    1,
    3,
    figsize=(20 * cm, 1.5 * cm + 0.32 * cm * max(len(part) for part in parts)),
    layout="constrained",
    width_ratios=[1, 1, 0.85],
)
for ax, part, tissue in zip(axs[:2], parts, TISSUES, strict=True):
    _draw_overview(ax, part)
    ax.set_title(
        f"{TISSUE_NAMES[tissue]} ({tissue}): {len(part)} slices, "
        f"{part.index.get_level_values('subject_id').nunique()} subjects",
        color=tissue_colors[tissue],
        fontsize=9,
        loc="left",
        **BOLD_FONT,
    )

# legends on the right, in the upper half: quality levels, then burst counts
ax_legend = axs[2]
ax_legend.axis("off")
legend_title_font = {"weight": "bold", "family": "Arial", "size": 7}
ax_legend.add_artist(
    ax_legend.legend(
        [Patch(fc=level_colors[level]) for level in level_titles],
        [
            f"{n_per_level.get(level, 0)} slices: {title}"
            for level, title in level_titles.items()
        ],
        loc="upper left",
        bbox_to_anchor=(0, 0.95),
        frameon=False,
        fontsize=6,
        title="Data quality level (Q)",
        title_fontproperties=legend_title_font,
        alignment="left",
    )
)
example_counts = [1, 5, 20, 100, 500]
ax_legend.legend(
    [
        tuple(Patch(fc=cmaps[c](_color_fraction(n)), ec="none") for c in CONDITIONS)
        for n in example_counts
    ]
    + [Patch(**not_recorded), Patch(fc="white", ec="none")],
    [f"{n} burst{'' if n == 1 else 's'}" for n in example_counts]
    + ["Not recorded", f"Bold number: ≥{min_n_bursts} bursts"],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    loc="upper left",
    bbox_to_anchor=(0, 0.68),
    frameon=False,
    fontsize=6,
    title=(
        "Bursts per recording\nS: Spont, K: HighK, G: HighK_Gabazine\n"
        "1/2: recording 1/2"
    ),
    title_fontproperties=legend_title_font,
    alignment="left",
)
fig.show()
savefig(
    fig,
    f"{dataset}_all_slices_overview_min_n_bursts_{min_n_bursts}",
    file_format=["pdf", "svg"],
)


# %% figure B: burst shapes of all slices with usable recordings
def _counts_label(slice_index):
    """E.g. 'S 12/15 · K 43/x · G 3/0' ('x': not recorded)."""
    parts = []
    for condition in CONDITIONS:
        values = [n_bursts.at[slice_index, (condition, r)] for r in RECORDINGS]
        values = ["x" if pd.isna(v) else f"{int(v)}" for v in values]
        parts.append(f"{CONDITION_ABBREVIATIONS[condition]} {'/'.join(values)}")
    return " · ".join(parts)


def _usable_recordings(slice_index):
    return [key for key in columns if usable.at[slice_index, key]]


def _draw_slice(ax, slice_index, small=False):
    plot_slice_burst_shapes(
        ax,
        burst_matrix,
        burst_groups,
        slice_index,
        _usable_recordings(slice_index),
        colors,
        small=small,
    )
    _, cut = slice_index
    tissue_color = tissue_colors[get_tissue(slice_index[0])]
    if small:
        ax.set_title(slice_label(cut), fontsize=5, pad=2, color=tissue_color)
    else:
        ax.set_title(_counts_label(slice_index), fontsize=6, pad=3)
        ax.annotate(
            slice_label(cut),
            xy=(0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6,
            color=tissue_color,
            **BOLD_FONT,
        )
    sns.despine(ax=ax)


def _grid_positions(slice_indices, n_cols, new_row_per_group):
    """Panel position (row, col) of every slice; optionally a new row per group."""
    positions = []
    row, col, previous = 0, 0, None
    for slice_index in slice_indices:
        group = df_slices.at[slice_index, "group"]
        if col == n_cols or (new_row_per_group and previous not in (None, group)):
            row, col = row + 1, 0
        positions.append((row, col))
        col += 1
        previous = group
    return positions


# common y-axis: every plotted average fits (individual bursts may be cut off)
y_max = 1.05 * max(
    burst_matrix[burst_groups[(*slice_index, *key)]].mean(axis=0).max()
    for slice_index in df_slices.index[df_slices["level"] <= 5]
    for key in _usable_recordings(slice_index)
)
legend_handles, legend_labels = get_burst_shape_legend(colors)
legend_handles += [Patch(fc=tissue_colors[t], ec="none") for t in TISSUES]
legend_labels += [f"{TISSUE_NAMES[t]} ({t}), slice name" for t in TISSUES]
note = (
    "Panel titles: subject – CT/CE – slice;\n"
    "bursts per recording (1/2) for S: Spont,\n"
    "K: HighK, G: HighK_Gabazine; x: not recorded.\n"
    f"Only recordings with ≥{min_n_bursts} bursts are shown."
)

# layout per level (level 6 is not shown); level 5 with smaller panels and one row
# per available condition
layout = []
for level in sorted(set(df_slices["level"]) - {6}):
    slice_indices = df_slices.index[df_slices["level"] == level]
    small = level == 5
    n_cols, panel_height = (10, 1.6 * cm) if small else (5, 3.2 * cm)
    positions = _grid_positions(slice_indices, n_cols, new_row_per_group=small)
    n_rows = max(row for row, _ in positions) + 1
    height = n_rows * panel_height + 1.0 * cm  # including the title
    layout.append((level, small, n_cols, n_rows, slice_indices, positions, height))
heights = [entry[-1] for entry in layout] + [1.0 * cm]  # last: note on level 6

fig = plt.figure(figsize=(17 * cm, sum(heights)), layout="constrained")
subfigs = fig.subfigures(len(heights), 1, height_ratios=heights)
legend_placed = False
for subfig, (level, small, n_cols, n_rows, slice_indices, positions, _) in zip(
    subfigs, layout, strict=False
):
    axs = subfig.subplots(n_rows, n_cols, sharex=True, sharey=True, squeeze=False)
    subfig.suptitle(
        f"{level_titles[level]} ({len(slice_indices)} slices)",
        x=0.01,
        ha="left",
        fontsize=10,
        **BOLD_FONT,
    )
    for slice_index, (row, col) in zip(slice_indices, positions, strict=True):
        ax = axs[row, col]
        _draw_slice(ax, slice_index, small=small)
        ax.set_ylim(0, y_max)
        ax.set_yticks(np.arange(0, y_max, 0.04))
        ax.set_xticks([0, 0.5, 1])
        if small:
            ax.tick_params(labelleft=False, labelbottom=False, length=2)
        else:
            ax.tick_params(labelsize=6)
    used = set(positions)
    empty_axes = [ax for pos, ax in np.ndenumerate(axs) if pos not in used]
    for ax in empty_axes:
        ax.axis("off")
    if not small:
        axs[0, 0].set_ylabel("Burst shape\n(normalized)", fontsize=6)
        for ax in axs[-1]:
            if ax.axison:
                ax.set_xlabel("Relative time in burst", fontsize=6)
    # legend and note into the first free space (needs >= 2 empty panels); excluded
    # from the layout, since they may extend into the neighboring free panel
    if not legend_placed and not small and len(empty_axes) >= 2:
        empty_axes[0].legend(
            legend_handles, legend_labels, frameon=False, fontsize=6, loc="center left"
        ).set_in_layout(False)
        empty_axes[1].text(
            0.1,
            0.5,
            note,
            ha="left",
            va="center",
            fontsize=7,
            transform=empty_axes[1].transAxes,
        ).set_in_layout(False)
        legend_placed = True
if not legend_placed:
    fig.legend(legend_handles, legend_labels, frameon=False, loc="outside right")
subfigs[-1].text(
    0.01,
    0.5,
    f"Not shown: {n_per_level.get(6, 0)} slices without any recording "
    f"with ≥{min_n_bursts} bursts",
    ha="left",
    va="center",
    fontsize=10,
    **BOLD_FONT,
)
fig.show()
savefig(
    fig,
    f"{dataset}_all_slices_burst_shapes_min_n_bursts_{min_n_bursts}",
    file_format=["pdf", "svg"],
)
