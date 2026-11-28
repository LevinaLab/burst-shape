import os
import warnings
from collections.abc import Iterable
from typing import List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns
from scipy.spatial.distance import cdist, pdist, squareform

from burst_shape.folders import get_fig_folder
from burst_shape.persistence import (
    load_burst_matrix,
    load_clustering_labels,
    load_df_bursts,
    load_df_cultures,
    load_spectral_embedding,
)
from burst_shape.plot import get_group_colors, label_sig_diff, prepare_plotting, savefig
from burst_shape.prediction.knn_clustering import get_recording_mask
from burst_shape.settings import (
    get_chosen_spectral_clustering_params,
    get_chosen_spectral_embedding_params,
    get_dataset_from_burst_extraction_params,
)

cm = prepare_plotting()

metric = (
    # "cosine-distance"
    "Wasserstein"
    # "Wasserstein-individual-bursts"
    # "Embedding"
)

# parameters which clustering to plot
burst_extraction_params = (
    # "burst_dataset_wagenaar_n_bins_50_normalization_integral_min_length_30_min_firing_rate_3162_smoothing_kernel_4"  # noqa: E501
    "burst_dataset_human_slice_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
    # "burst_dataset_kapucu_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_500_minSburst_100_n_bins_50_normalization_integral_min_length_30_min_firing_rate_316_smoothing_kernel_4"  # noqa: E501
    # "burst_dataset_hommersom_test_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
    # "burst_dataset_inhibblock_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
    # "burst_dataset_mossink_maxISIstart_100_maxISIb_50_minBdur_100_minIBI_500_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
    # "burst_dataset_hommersom_binary_maxISIstart_20_maxISIb_20_minBdur_50_minIBI_100_minSburst_100_n_bins_50_normalization_integral_min_length_30"  # noqa: E501
    # "burst_dataset_mossink_KS"
)
dataset = get_dataset_from_burst_extraction_params(burst_extraction_params)
print(f"Detected dataset: {dataset}")

# recordings with fewer bursts are excluded
# (only for metrics "Wasserstein", "Wasserstein-individual-bursts" and "Embedding")
match dataset:
    case "human_slice":
        min_n_bursts = 10
    case _:
        min_n_bursts = 1

# define df_distance_metric
match metric:
    case "cosine-distance":
        # which clustering to plot
        clustering_params, n_clusters = get_chosen_spectral_clustering_params(dataset)

        col_cluster = f"cluster_{n_clusters}"
        labels_params = "labels"
        cv_params = "cv"  # if cv_split is not None, chooses the cross-validation split
        cv_split = None  # set to None for plotting the whole clustering, set to int for specific split  # noqa: E501

        # load bursts
        df_bursts = load_df_bursts(burst_extraction_params)
        index_names = df_bursts.index.names[:-1]

        #  get clusters from linkage
        clustering = load_clustering_labels(
            clustering_params,
            burst_extraction_params,
            labels_params,
            cv_params,
            cv_split,
        )
        df_bursts["cluster"] = clustering.labels_[n_clusters] + 1

        #  build new dataframe df_cultures
        # with index ('batch', 'culture', 'day') and columns ('n_bursts', 'cluster_abs', 'cluster_rel')  # noqa: E501
        print("Building df_cultures...")
        df_bursts_reset = df_bursts.reset_index(
            drop=False
        )  # reset index to access columns in groupby()
        df_cultures = df_bursts_reset.groupby(index_names).agg(
            n_bursts=pd.NamedAgg(column="i_burst", aggfunc="count")
        )

        # dd cluster information
        for i_cluster in range(1, n_clusters + 1):
            col_cluster = "cluster"
            df_cultures[f"cluster_abs_{i_cluster}"] = df_bursts.groupby(index_names)[
                col_cluster
            ].agg(lambda x, i_cluster=i_cluster: np.sum(x == i_cluster))
            df_cultures[f"cluster_rel_{i_cluster}"] = (
                df_cultures[f"cluster_abs_{i_cluster}"] / df_cultures["n_bursts"]
            )

        columns = [f"cluster_rel_{i_cluster}" for i_cluster in range(1, n_clusters + 1)]

        distance_matrix = squareform(
            pdist(df_cultures[columns].values, metric="cosine")
        )
        df_distance_matrix = pd.DataFrame(
            distance_matrix,
            index=df_cultures.index,
            columns=df_cultures.index,
        )
    case "Wasserstein":
        df_cultures = load_df_cultures(burst_extraction_params)
        df_cultures = df_cultures[df_cultures["n_bursts"] >= min_n_bursts]
        df_bursts = load_df_bursts(burst_extraction_params, cv_params=None)
        burst_matrix = load_burst_matrix(burst_extraction_params)

        #
        df_cultures["average_burst"] = pd.Series(dtype="object")
        for index in df_cultures.index:
            mask_recording = get_recording_mask(df_bursts, index)
            df_cultures.at[index, "average_burst"] = burst_matrix[mask_recording].mean(
                axis=0
            )
        burst_matrix_cultures = np.vstack(df_cultures["average_burst"])

        #
        def _wasserstein_distance(a, b):
            a_cumsum = np.cumsum(a)
            b_cumsum = np.cumsum(b)
            a_cumsum /= a_cumsum[-1]
            b_cumsum /= b_cumsum[-1]
            return np.sum(np.abs(a_cumsum - b_cumsum))

        distance_matrix = squareform(
            pdist(burst_matrix_cultures, metric=_wasserstein_distance)
        )
        df_distance_matrix = pd.DataFrame(
            distance_matrix,
            index=df_cultures.index,
            columns=df_cultures.index,
        )
    case "Wasserstein-individual-bursts":
        # Entry (i, j): mean Wasserstein distance between individual bursts of
        # recording i and individual bursts of recording j.
        # Diagonal (i, i): mean distance between distinct bursts within recording i.
        df_cultures = load_df_cultures(burst_extraction_params)
        df_cultures = df_cultures[df_cultures["n_bursts"] >= min_n_bursts]
        df_bursts = load_df_bursts(burst_extraction_params, cv_params=None)
        burst_matrix = load_burst_matrix(burst_extraction_params)

        # Wasserstein distance in 1D = L1 distance of the normalized cumulative sums
        burst_cdfs = np.cumsum(burst_matrix, axis=1)
        burst_cdfs /= burst_cdfs[:, -1:]
        cdfs_recordings = [
            burst_cdfs[get_recording_mask(df_bursts, index).values]
            for index in df_cultures.index
        ]

        n_recordings = len(cdfs_recordings)
        distance_matrix = np.zeros((n_recordings, n_recordings))
        for i in range(n_recordings):
            for j in range(i, n_recordings):
                distances_bursts = cdist(
                    cdfs_recordings[i], cdfs_recordings[j], metric="cityblock"
                )
                if i == j:
                    n = len(cdfs_recordings[i])
                    distance_matrix[i, i] = distances_bursts.sum() / (n * (n - 1))
                else:
                    distance_matrix[i, j] = distance_matrix[j, i] = (
                        distances_bursts.mean()
                    )
        df_distance_matrix = pd.DataFrame(
            distance_matrix,
            index=df_cultures.index,
            columns=df_cultures.index,
        )
    case "Embedding":
        df_cultures = load_df_cultures(burst_extraction_params)
        df_cultures = df_cultures[df_cultures["n_bursts"] >= min_n_bursts]
        df_bursts = load_df_bursts(burst_extraction_params, cv_params=None)

        spectral_clustering_params = get_chosen_spectral_embedding_params(dataset)
        spectral_embedding = load_spectral_embedding(
            burst_extraction_params, spectral_clustering_params
        )
        n_spectral_dims = spectral_embedding.shape[1]
        for i_dim in range(n_spectral_dims):
            name_dim = f"shape_{i_dim + 1}"
            df_bursts[name_dim] = spectral_embedding[:, i_dim]
            df_cultures[name_dim] = pd.Series(dtype=float)
            for index in df_cultures.index:
                mask_recording = get_recording_mask(df_bursts, index)
                df_cultures.at[index, name_dim] = (
                    df_bursts[name_dim].values[mask_recording].mean()
                )

        columns = [f"shape_{i_dim + 1}" for i_dim in range(n_spectral_dims)]

        distance_matrix = squareform(
            pdist(df_cultures[columns].values, metric="euclidean")
        )
        df_distance_matrix = pd.DataFrame(
            distance_matrix,
            index=df_cultures.index,
            columns=df_cultures.index,
        )
    case _:
        raise NotImplementedError(f"Metric '{metric}' is not implemented.")


# %%
def _select_distances(
    df_distance_matrix: pd.DataFrame,
    column_separate_combo: List[str] = None,
    column_comparison_combo: List[str] = None,
    column_day_to_day: str = None,
    day_to_day_absolute: bool = True,
    special_function=None,
    special_columns: List[str] = None,
    include_diagonal: bool = False,
):
    """
    Selects the distances from the full distance matrix according to the constraints.

    This function is for example used to compute distances between and within groups.
    Each given column has to be in the index.

    :param df_distance_matrix: distances in squareform.
        Index and (!) column must be indexed with df_cultures.index.
    :param column_separate_combo: columns for which only matching combinations
        should be selected from the distance matrix (within-group distances).
    :param column_comparison_combo: columns for which only disagreeing combinations
        should be selected from the distance matrix (between-group distances).
    :param column_day_to_day: column for which consecutive samples' distances
        should be considered. This column must have an order.
    :param day_to_day_absolute: consider day before and day after, if True only
        day after
    :param special_function: function to apply to special columns.
    :param special_columns: columns for special columns.
    :param include_diagonal: whether to include diagonal distances (distance to itself)
    :return: df_selected_distances: dataframe with subsampled distances.
        It has the same index as df_distance_matrix.
        It has a single column "distances" that contains all the selected
        distances as a list.
    """
    index = df_distance_matrix.index
    level_names = df_distance_matrix.index.names

    # Prepare meshgrid of all combinations (i, j) (where i ≠ j if no diagonal)
    if include_diagonal:
        row_idx, col_idx = zip(*[(i, j) for i in index for j in index], strict=False)
    else:
        row_idx, col_idx = zip(
            *[(i, j) for i in index for j in index if i != j], strict=False
        )
    i_values = pd.DataFrame(
        row_idx, columns=pd.MultiIndex.from_product([["i"], level_names])
    )
    j_values = pd.DataFrame(
        col_idx, columns=pd.MultiIndex.from_product([["j"], level_names])
    )
    row_pos = index.get_indexer(row_idx)
    col_pos = index.get_indexer(col_idx)
    distances = df_distance_matrix.values[row_pos, col_pos]

    # create df_pairs
    df_pairs = pd.concat([i_values, j_values], axis=1)
    df_pairs["distance"] = distances

    # Apply within-group (separate) filter: i[col] == j[col]
    for col in column_separate_combo or []:
        df_pairs[("filter", col)] = df_pairs[("i", col)] == df_pairs[("j", col)]

    # Apply between-group (comparison) filter: i[col] != j[col]
    for col in column_comparison_combo or []:
        df_pairs[("filter", col)] = df_pairs[("i", col)] != df_pairs[("j", col)]

    # Apply day-to-day filter (consecutive timepoints)
    if column_day_to_day:
        unique_days = df_pairs[("i", column_day_to_day)].unique()
        unique_days.sort()
        day_map = {day: i for i, day in enumerate(unique_days)}
        day_diff = df_pairs[("i", column_day_to_day)].map(day_map) - df_pairs[
            ("j", column_day_to_day)
        ].map(day_map)
        if day_to_day_absolute is True:
            df_pairs[("filter", column_day_to_day)] = day_diff.abs() == 1
        else:
            df_pairs[("filter", column_day_to_day)] = day_diff == 1

    if special_function:
        df_pairs[("filter", "special_function")] = special_function(
            *[df_pairs[("i", special_column)] for special_column in special_columns],
            *[df_pairs[("j", special_column)] for special_column in special_columns],
        )

    # Combine all filters (AND logic)
    filter_cols = [col for col in df_pairs.columns if col[0] == "filter"]
    if filter_cols:
        combined_mask = df_pairs[filter_cols].all(axis=1)
        df_pairs = df_pairs[combined_mask]

    # Group distances by i
    df_pairs[("i", "tuple")] = list(
        zip(*[df_pairs[("i", name)] for name in level_names], strict=False)
    )
    df_selected = df_pairs.groupby(("i", "tuple"))["distance"].apply(list)

    # Ensure all original rows are present
    # df_selected_distances = df_selected.reindex(df_distance_matrix.index, fill_value=[])  # noqa: E501
    df_selected_distances = df_selected.reindex(df_distance_matrix.index)
    df_selected_distances = df_selected_distances.apply(
        lambda x: [] if not isinstance(x, list) else x
    )
    df_selected_distances = df_selected_distances.to_frame(name="distances")

    # Compute average
    df_selected_distances["distances_avg"] = df_selected_distances["distances"].apply(
        np.mean
    )

    return df_selected_distances.dropna()


# %%
def _plot_distance_distributions(
    similarities: List[pd.DataFrame],
    figsize,
    xtick_labels,
    xtick_labels_args=None,
    y_min=0,
    plot_statistical_test=False,
    plot_stats_lims=None,
):
    if xtick_labels_args is None:
        xtick_labels_args = {}
    data = [
        np.concatenate(df_similarity["distances"].values)
        for df_similarity in similarities
    ]
    data_avg = [df_similarity["distances_avg"].values for df_similarity in similarities]
    fig, ax = plt.subplots(constrained_layout=True, figsize=figsize)
    sns.despine()

    """sns.violinplot(
        data=data,
        ax=ax,
        inner=None,  # Remove internal boxplot
        facecolor=(1, 1, 1, 0),  # Transparent fill
        edgecolor="grey",
        linewidth=1.5,
    )"""
    # Overlay boxplot in red
    """sns.boxplot(
        data=data,
        ax=ax,
        showcaps=False,
        width=0.2,
        color="grey",
        boxprops={"facecolor": "grey", "edgecolor": "black"},
        whiskerprops={"color": "black"},
        medianprops={"color": "red"},
        flierprops={"markerfacecolor": "grey", "markeredgecolor": "grey"},
        fliersize=0,
    )"""
    sns.pointplot(
        data=data_avg,
        ax=ax,
        errorbar="ci",
        linestyle="",
        color="k",
        markers="D",  # Diamond marker
        capsize=0.2,  # Adds caps to error bars
        errwidth=1.5,  # (Optional) make error bars thicker
        markersize=2,
    )

    # Overlay dots for individual data points
    # sns.stripplot(data=data, ax=ax, color="black", size=0.3, jitter=True)
    # sns.boxplot(data=data, ax=ax, color="grey", size=0.3)

    # Labeling
    ax.set_xticks(list(range(len(data))))
    ax.set_xticklabels(
        xtick_labels,
        **xtick_labels_args,
    )
    ax.get_xticklabels()[0].set_transform(
        ax.get_xticklabels()[0].get_transform()
        + matplotlib.transforms.Affine2D().translate(-7, 0)
    )
    ax.get_xticklabels()[2].set_transform(
        ax.get_xticklabels()[2].get_transform()
        + matplotlib.transforms.Affine2D().translate(4, 0)
    )
    ax.set_xlim(-0.5, len(xtick_labels) - 0.5)

    for i, distribution1 in enumerate(data_avg):
        for j, distribution2 in enumerate(data_avg):
            if i >= j:
                continue
            print(f"{i} vs {j}")
            test_mannwhitneyu = scipy.stats.mannwhitneyu(
                distribution1,
                distribution2,
            )
            test_t_ind = scipy.stats.ttest_ind(
                distribution1,
                distribution2,
            )
            print(test_t_ind)
            print(test_mannwhitneyu)
            if plot_statistical_test:
                if isinstance(test_t_ind, Iterable):
                    if (i, j) in plot_statistical_test:
                        pass
                    else:
                        continue
                label_sig_diff(
                    ax=ax,
                    inds=(i, j),
                    data=plot_stats_lims
                    if plot_stats_lims is not None
                    else ax.get_ylim(),
                    text_sig=test_t_ind.pvalue,
                )

    _set_yaxis(ax, y_min=y_min)
    return fig, ax


def _set_yaxis(ax, y_min=0):
    match metric:
        case "cosine-distance":
            ax.set_ylabel("Cosine\ndistance")
            ax.set_yticks([0, 1])
        case "Wasserstein":
            ax.set_ylabel("Wasserstein\ndistance")
            ax.set_ylim(y_min, None)
        case "Wasserstein-individual-bursts":
            ax.set_ylabel("Wasserstein distance\n(individual bursts)")
            ax.set_ylim(y_min, None)
        case "Embedding":
            ax.set_ylabel("Embedding\ndistance")
            ax.set_ylim(y_min, None)
        case _:
            ax.set_ylabel("Distance")
            warnings.warn(
                f"Undefined function _set_yaxis() for metric {metric}.", stacklevel=2
            )


# %%
match dataset:
    case "inhibblock":
        similarity_random = _select_distances(df_distance_matrix)
        similarity_in_group = _select_distances(
            df_distance_matrix,
            column_separate_combo=["drug_label"],
        )
        similarity_between_group = _select_distances(
            df_distance_matrix,
            column_comparison_combo=["drug_label"],
        )
        fig, ax = _plot_distance_distributions(
            [similarity_random, similarity_between_group, similarity_in_group],
            (6 * cm, 4 * cm),
            ["random", "betw.-\ngroup", "within-\ngroup"],
        )
        fig.show()
        fig.savefig(
            os.path.join(get_fig_folder(), f"{dataset}_distances_{metric}.pdf"),
            transparent=True,
        )
    case "kapucu":
        similarity_random = _select_distances(df_distance_matrix)
        similarity_in_group = _select_distances(
            df_distance_matrix,
            column_separate_combo=["culture_type"],
        )
        similarity_between_group = _select_distances(
            df_distance_matrix,
            column_comparison_combo=["culture_type"],
        )
        similarity_day_to_day = _select_distances(
            df_distance_matrix,
            column_separate_combo=["culture_type", "mea_number", "well_id"],
            column_day_to_day="DIV",
        )
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                similarity_between_group,
                similarity_in_group,
                similarity_day_to_day,
            ],
            (5 * cm, 4.5 * cm),
            ["random", "betw.-group", "in-group", "day-over-day"],
            xtick_labels_args={"rotation": 30, "ha": "right"},
        )
        fig.show()
        fig.savefig(
            os.path.join(get_fig_folder(), f"{dataset}_distances_{metric}.pdf"),
            transparent=True,
        )
    case "wagenaar":
        similarity_random = _select_distances(df_distance_matrix)
        similarity_in_group = _select_distances(
            df_distance_matrix,
            column_separate_combo=["batch"],
            column_comparison_combo=["culture"],
        )
        similarity_between_group = _select_distances(
            df_distance_matrix,
            column_comparison_combo=["batch"],
        )
        similarity_day_to_day = _select_distances(
            df_distance_matrix,
            column_separate_combo=["batch", "culture"],
            column_day_to_day="day",
        )
        similarity_culture = _select_distances(
            df_distance_matrix,
            column_separate_combo=["batch", "culture"],
        )
        similarity_day_to_day_across_group = _select_distances(
            df_distance_matrix,
            column_separate_combo=["batch"],
            column_day_to_day="day",
        )
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                # similarity_between_group,
                similarity_in_group,
                similarity_culture,
                similarity_day_to_day,
                # similarity_day_to_day_across_group,
            ],
            (6 * cm, 6 * cm),
            [
                "Random",
                # "Betw.-litter",
                "Litter",
                "Culture",
                "Day-over-day",
                # "Day-to-day\n(across litters)"
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
            y_min=None,
            plot_statistical_test=[(0, 1), (1, 2), (2, 3)],
            plot_stats_lims=(2, 4.5),
        )
        ax.set_position([0.3, 0.5, 0.65, 0.45])
        fig.show()
        savefig(fig, f"{dataset}_distances_{metric}", file_format=["pdf", "svg"])

        # supplementary/revision: plot day-to-day distances over time
        fig, ax = plt.subplots(figsize=(8 * cm, 6 * cm), constrained_layout=True)
        sns.despine()
        # individual cultures
        for batch, culture in (
            similarity_day_to_day.reset_index()[["batch", "culture"]]
            .drop_duplicates()
            .values
        ):
            # similarity_day_to_day.loc[(2,4,slice(None))].sort_index()
            data_plot = similarity_day_to_day.loc[
                (batch, culture, slice(None))
            ].sort_index()
            ax.plot(
                data_plot.index,
                data_plot["distances_avg"],
                color=get_group_colors(dataset)[batch],
                linestyle="--",
                linewidth=1,
            )
        # batches
        for batch in similarity_day_to_day.index.get_level_values("batch").unique():
            data_plot = (
                similarity_day_to_day.loc[
                    (batch, slice(None), slice(None)), "distances_avg"
                ]
                .groupby("day")
                .mean()
            )
            ax.plot(
                data_plot.index,
                data_plot.values,
                color=get_group_colors(dataset)[batch],
                linestyle="-",
                label=batch,
            )
        # overall
        data_plot = similarity_day_to_day.groupby("day")["distances_avg"].median()
        ax.errorbar(
            data_plot.index,
            data_plot.values,
            yerr=similarity_day_to_day.groupby("day")["distances_avg"].sem().values,
            color="k",
        )
        ax.axhline(y=data_plot.mean(), color="k", linestyle="--", label="overall mean")
        ax.set_xlabel("DIV")
        ax.set_ylabel("Day-over-day\nDistance")
        fig.show()
        savefig(
            fig, f"{dataset}_distances_{metric}_development", file_format=["pdf", "svg"]
        )

        # supplementary/revision: plot day-to-day distances over time
        # weekly data
        df_tmp = df_cultures.reset_index()
        df_tmp["week"] = (df_tmp["day"] // 7).astype(int)
        index_week = df_tmp.set_index(["batch", "culture", "week", "day"]).index
        del df_tmp
        df_distance_matrix_week = pd.DataFrame(
            df_distance_matrix.values,
            index=index_week,
            columns=index_week,
        )
        # average all values with same "batch", "culture", "week" combination
        week_levels = ["batch", "culture", "week"]

        df_distance_matrix_week = df_distance_matrix_week.groupby(
            level=week_levels
        ).mean()
        df_distance_matrix_week = (
            df_distance_matrix_week.T.groupby(level=week_levels).mean().T
        )

        similarity_week_to_week = _select_distances(
            df_distance_matrix_week,
            column_separate_combo=["batch", "culture"],
            column_day_to_day="week",
            day_to_day_absolute=False,
        )

        fig, ax = plt.subplots(figsize=(8 * cm, 6 * cm), constrained_layout=True)
        sns.despine()
        data_plot = similarity_week_to_week.groupby("week")["distances_avg"].median()
        ax.errorbar(
            data_plot.index - 0.5,
            data_plot.values,
            yerr=similarity_week_to_week.groupby("week")["distances_avg"].sem(),
            color="k",
        )
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Week")
        ax.set_ylabel("Distance")
        fig.show()
        savefig(
            fig,
            f"{dataset}_distances_{metric}_development_week",
            file_format=["pdf", "svg"],
        )

        # plot distance from first recorded day (as reference day)
        reference_day = None

        # analyze whether this is a constant increase
        def _function_day_to_baseline(
            batch1,
            culture1,
            day1,
            batch2,
            culture2,
            day2,
        ):
            # find first recording day per (batch, culture)
            _min_day_per_culture = {}
            for _batch, _culture in set(zip(batch1, culture1, strict=False)):
                days = day1[(batch1 == _batch) & (culture1 == _culture)].values
                if reference_day is None:
                    # minimum day
                    _min_day_per_culture[(_batch, _culture)] = days.min()
                else:
                    # day closest to 24 (exists in most series)
                    _min_day_per_culture[(_batch, _culture)] = days[
                        np.argmin(np.abs(days - reference_day))
                    ]
            # determine if the comparison is to first day of the same culture
            _is_distance_to_baseline = [
                (_min_day_per_culture[(_batch2, _culture2)] == _day2)
                & (_batch1 == _batch2)
                & (_culture1 == _culture2)
                # & (_day2 <= _day1)
                for _batch1, _culture1, _day1, _batch2, _culture2, _day2 in zip(
                    batch1, culture1, day1, batch2, culture2, day2, strict=False
                )
            ]
            return _is_distance_to_baseline

        similarity_day_to_baseline = _select_distances(
            df_distance_matrix,
            # column_separate_combo=["batch", "culture"],
            # column_day_to_day="day",
            special_columns=["batch", "culture", "day"],
            special_function=_function_day_to_baseline,
            include_diagonal=True,
        )
        # plot per culture
        fig, ax = plt.subplots(figsize=(8 * cm, 6 * cm), constrained_layout=True)
        sns.despine()
        for batch, culture in (
            similarity_day_to_baseline.reset_index()[["batch", "culture"]]
            .drop_duplicates()
            .values
        ):
            data_plot = similarity_day_to_baseline.loc[
                (batch, culture, slice(None))
            ].sort_index()
            ax.plot(
                data_plot.index,
                data_plot["distances_avg"],
                color=get_group_colors(dataset)[batch],
                linestyle="--",
                linewidth=0.5,
            )
        # batches
        for batch in similarity_day_to_day.index.get_level_values("batch").unique():
            data_plot = (
                similarity_day_to_baseline.loc[
                    (batch, slice(None), slice(None)), "distances_avg"
                ]
                .groupby("day")
                .mean()
            )
            ax.plot(
                data_plot.index,
                data_plot.values,
                color=get_group_colors(dataset)[batch],
                linestyle="-",
                label=batch,
            )
        data_plot = similarity_day_to_baseline.groupby("day")["distances_avg"].median()
        ax.errorbar(
            data_plot.index,
            data_plot.values,
            yerr=similarity_day_to_baseline.groupby("day")["distances_avg"]
            .sem()
            .values,
            color="k",
        )

        ax.axhline(
            similarity_day_to_day["distances_avg"].mean(),
            linestyle="--",
            color="k",
            label="Mean consecutive days",
        )
        if reference_day is not None:
            ax.axvline(
                reference_day,
                linestyle="--",
                color="k",
                label="Reference day",
            )
        ax.set_xlabel("DIV")
        ax.set_ylabel("Distance\nto first recording")
        ax.set_ylim((0, None))
        fig.show()

        # %% collect distance vs timespan
        max_delta_t = 24
        threshold_unique = 10
        delta_t_list = np.arange(max_delta_t + 1, dtype=np.int64)
        distances_delta_t = np.zeros_like(delta_t_list, dtype=float)
        distances_delta_t_error = np.zeros_like(delta_t_list, dtype=float)
        n_unique_batch_culture = np.zeros_like(delta_t_list, dtype=int)
        n_unique_batch = np.zeros_like(delta_t_list, dtype=int)
        for i, delta_t in enumerate(delta_t_list):
            distances = []
            _unique_batch_culture = []
            for index_x in df_distance_matrix:
                for index_y in df_distance_matrix:
                    if (
                        (index_x[0] == index_y[0])
                        & (index_x[1] == index_y[1])
                        & (np.abs(index_y[-1] - index_x[-1]) == delta_t)
                    ):
                        distances.append(df_distance_matrix[index_x][index_y])
                        _unique_batch_culture.append(index_x[:2])
                    else:
                        continue
            n_unique_batch_culture[i] = len(set(_unique_batch_culture))
            n_unique_batch[i] = len({_batch for _batch, _ in _unique_batch_culture})
            distances_delta_t[i] = np.mean(distances)
            distances_delta_t_error[i] = np.std(distances) / np.sqrt(
                n_unique_batch_culture[i]
            )

        # cutoff day should be the day right before the number of unique
        # batch-culture combinations drops below the threshold (e.g. 10)
        if threshold_unique is not None:
            cutoff_day = delta_t_list[
                np.where(n_unique_batch_culture < threshold_unique)[0][0] - 1
            ]
        else:
            cutoff_day = max_delta_t

        fig, ax = plt.subplots(figsize=(8 * cm, 6 * cm), constrained_layout=True)
        sns.despine()
        ax.plot(
            delta_t_list,
            n_unique_batch_culture,
            color="grey",
            linestyle="-",
            label="#Cultures",
        )
        ax.plot(
            delta_t_list,
            n_unique_batch,
            color="green",
            linestyle="-",
            label="#Batches",
        )
        ax.axvline(cutoff_day, linestyle="--", color="k")
        ax.set_xlabel(r"$\Delta$ DIV")
        ax.set_ylabel("# Samples")
        ax.set_ylim((0, None))
        ax.legend(frameon=False)
        fig.show()

        fig, ax = plt.subplots(figsize=(8 * cm, 6 * cm), constrained_layout=True)
        sns.despine()
        selection = delta_t_list <= cutoff_day
        ax.errorbar(
            delta_t_list[selection],
            distances_delta_t[selection],
            yerr=distances_delta_t_error[selection],
            color="k",
        )
        ax.axhline(
            similarity_day_to_day["distances_avg"].mean(),
            linestyle="--",
            color="k",
        )
        ax.set_xlabel(r"$\Delta$ DIV")
        ax.set_ylabel("Distance")
        ax.set_ylim((0, None))
        fig.show()
        savefig(
            fig,
            f"{dataset}_distances_{metric}_timespan",
            file_format=["pdf", "svg"],
        )

    case "mossink":
        # add additional info to the index to evaluate them in terms of distance/similarity  # noqa: E501
        df_cultures_metadata = load_df_cultures(burst_extraction_params)
        df_cultures_metadata = df_cultures_metadata[
            df_cultures_metadata["n_bursts"] > 0
        ]
        assert len(df_cultures_metadata) == len(df_distance_matrix)
        index_names = df_cultures_metadata.index.names
        df_cultures_metadata.reset_index(inplace=True)
        df_cultures_metadata.set_index(
            index_names + ["gender", "age", "coating", "batch"], inplace=True
        )

        # add the index to df_distance_matrix
        df_distance_matrix.index = df_cultures_metadata.index
        df_distance_matrix.columns = df_cultures_metadata.index

        # compute and plot as usual
        # WARNING - this computation takes a couple of minutes because of the many index levels.  # noqa: E501
        similarity_random = _select_distances(df_distance_matrix)
        similarity_in_group = _select_distances(
            df_distance_matrix,
            column_separate_combo=["group"],
        )
        similarity_between_group = _select_distances(
            df_distance_matrix,
            column_comparison_combo=["group"],
        )
        similarity_in_subject = _select_distances(
            df_distance_matrix,
            column_separate_combo=["group", "subject_id"],
        )
        similarity_in_gender = _select_distances(
            df_distance_matrix,
            column_separate_combo=["gender"],
        )
        similarity_in_coating = _select_distances(
            df_distance_matrix,
            column_separate_combo=["coating"],
        )
        _isogenic_map = {
            ("KS", 3): ("Control", 9),
            ("KS", 4): ("Control", 10),
            ("MELAS", 1): ("Control", 2),
            ("MELAS", 2): ("Control", 4),
            ("MELAS", 3): ("Control", 5),
        }
        similarity_subject_pair = []
        for (group_1, subject_1), (group_2, subject_2) in _isogenic_map.items():

            def _function_subject_pair(
                group1,
                subject_id1,
                group2,
                subject_id2,
                group_1=group_1,
                subject_1=subject_1,
                group_2=group_2,
                subject_2=subject_2,
            ):
                selection = (
                    (group1 == group_1)
                    & (subject_id1 == subject_1)
                    & (group2 == group_2)
                    & (subject_id2 == subject_2)
                )
                return selection

            similarity_subject_pair.append(
                _select_distances(
                    df_distance_matrix,
                    special_columns=["group", "subject_id"],
                    special_function=_function_subject_pair,
                ).dropna()
            )

        print("\nstandard")
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                # similarity_between_group,
                similarity_in_group,
                similarity_in_subject,
                similarity_in_gender,
                similarity_in_coating,
            ],
            (7 * cm, 5 * cm),
            [
                "random",
                # "betw.-\ngroup",
                "group",  # "within-\ngroup",
                "subject",
                "gender",
                "coating",
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
            y_min=None,
            plot_statistical_test=[(0, 2)],
        )
        fig.show()
        savefig(fig, f"{dataset}_distances_{metric}", file_format=["pdf", "svg"])

        print("\nreduced for paper")
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                similarity_in_group,
                similarity_in_subject,
            ],
            (5 * cm, 6 * cm),
            [
                "Random",
                "Group",
                "Subject",
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
            y_min=None,
            plot_statistical_test=[(0, 1), (1, 2)],
            plot_stats_lims=(2.5, 4),
        )
        ax.set_position([0.4, 0.5, 0.65, 0.45])
        fig.show()
        savefig(
            fig, f"{dataset}_distances_{metric}_reduced", file_format=["pdf", "svg"]
        )

        print("\nisogenic pairs")
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                pd.concat(similarity_subject_pair),
                pd.concat(similarity_subject_pair[:2]),  # only KS pairs
                pd.concat(similarity_subject_pair[2:]),  # only MELAS pairs
                *similarity_subject_pair,
            ],
            (6 * cm, 6 * cm),
            [
                "random",
                "isogenic pairs",
                "KS pairs",
                "MELAS pairs",
                *[f"{key}-{value}" for key, value in _isogenic_map.items()],
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
        )
        fig.show()
        savefig(fig, f"{dataset}_distances_{metric}_pairs", file_format=["pdf", "svg"])

        print("\nisogenic pairs reduced")
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                pd.concat(similarity_subject_pair[2:]),  # only MELAS pairs
                pd.concat(similarity_subject_pair[:2]),  # only KS pairs
            ],
            (4 * cm, 6 * cm),
            [
                "Random",
                "MELAS pairs",
                "KS pairs",
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
            y_min=None,
            plot_statistical_test=[(0, 1), (0, 2)],
            plot_stats_lims=(2, 4.3),
        )
        ax.set_position([0.35, 0.5, 0.6, 0.45])
        fig.show()
        savefig(
            fig,
            f"{dataset}_distances_{metric}_pairs_reduced",
            file_format=["pdf", "svg"],
        )

        print("\nisogenic pairs melas")
        fig, ax = _plot_distance_distributions(
            [
                similarity_between_group,
                *similarity_subject_pair[2:],  # only MELAS pairs
            ],
            (6 * cm, 6 * cm),
            [
                "Between group",
                # *[f"{key}-{value}" for key, value in list(_isogenic_map.items())[2:]],  # only MELAS pairs  # noqa: E501
                "MELAS 1 - Contr. 2",
                "MELAS 2 - Contr. 4",
                "MELAS 3 - Contr. 5",
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
            y_min=None,
            plot_statistical_test=[(0, 1), (0, 2), (0, 3)],
            plot_stats_lims=(2, 4.3),
        )
        ax.set_position([0.35, 0.5, 0.6, 0.45])
        fig.show()
        savefig(
            fig,
            f"{dataset}_distances_{metric}_pairs_MELAS",
            file_format=["pdf", "svg"],
        )
    case "mossink_KS":
        similarity_random = _select_distances(df_distance_matrix)
        similarity_in_group = _select_distances(
            df_distance_matrix,
            column_separate_combo=["group"],
        )
        similarity_between_group = _select_distances(
            df_distance_matrix,
            column_comparison_combo=["group"],
        )
        similarity_in_subject = _select_distances(
            df_distance_matrix,
            column_separate_combo=["group", "subject_id"],
        )
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                similarity_in_group,
                similarity_in_subject,
            ],
            (5 * cm, 6 * cm),
            [
                "Random",
                "Group",
                "Subject",
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
            y_min=None,
            plot_statistical_test=[(0, 1), (1, 2)],
            plot_stats_lims=(2.5, 4),
        )
        ax.set_position([0.4, 0.5, 0.65, 0.45])
        fig.show()
        savefig(
            fig, f"{dataset}_distances_{metric}_reduced", file_format=["pdf", "svg"]
        )

    case "hommersom_binary":
        df_cultures_metadata = load_df_cultures(burst_extraction_params)
        df_cultures_metadata = df_cultures_metadata[
            df_cultures_metadata["n_bursts"] > 0
        ]
        assert len(df_cultures_metadata) == len(df_distance_matrix)
        index_names = df_cultures_metadata.index.names
        df_cultures_metadata.reset_index(inplace=True)
        df_cultures_metadata.set_index(index_names + ["group"], inplace=True)

        # add the index to df_distance_matrix
        df_distance_matrix.index = df_cultures_metadata.index
        df_distance_matrix.columns = df_cultures_metadata.index

        # compute and plot as usual
        similarity_random = _select_distances(df_distance_matrix)
        similarity_in_group = _select_distances(
            df_distance_matrix,
            column_separate_combo=["group"],
        )
        similarity_in_batch = _select_distances(
            df_distance_matrix,
            column_separate_combo=["batch"],
        )
        fig, ax = _plot_distance_distributions(
            [
                similarity_random,
                similarity_in_group,
                similarity_in_batch,
            ],
            (5 * cm, 4.5 * cm),
            [
                "random",
                "group",
                "batch",
            ],
            xtick_labels_args={"rotation": 45, "ha": "right"},
        )
        fig.show()
        fig.savefig(
            os.path.join(get_fig_folder(), f"{dataset}_distances_{metric}.pdf"),
            transparent=True,
        )
    case "human_slice":
        # Nested chain of shared identity: subject > slice > recording.
        # Condition is crossed with slice (not nested), so it is analyzed separately
        # in the crossed design below. Pooling over conditions at the subject level is
        # justified because condition has no detectable effect across slices.
        similarity_random = _select_distances(df_distance_matrix)
        similarity_subject = _select_distances(
            df_distance_matrix,
            column_separate_combo=["subject_id"],
            column_comparison_combo=["cut"],
        )
        similarity_slice = _select_distances(
            df_distance_matrix,
            column_separate_combo=["subject_id", "cut"],
            column_comparison_combo=["condition"],
        )
        similarity_recording = _select_distances(
            df_distance_matrix,
            column_separate_combo=["subject_id", "cut", "condition"],
        )
        similarities = {
            "Random": similarity_random,
            "Subject": similarity_subject,
            "Slice\n(diff. condition)": similarity_slice,
            "Recording 1 vs 2": similarity_recording,
        }
        if metric == "Wasserstein-individual-bursts":
            # noise floor: distance between bursts of the same recording (diagonal)
            within = pd.Series(
                np.diag(df_distance_matrix.values), index=df_distance_matrix.index
            )
            similarities["Within\nrecording"] = pd.DataFrame(
                {"distances": within.apply(lambda x: [x]), "distances_avg": within}
            )
        print(f"\nmin_n_bursts={min_n_bursts}, n_recordings={len(df_distance_matrix)}")
        for name, df_similarity in similarities.items():
            print(
                f"{name!r}: n_recordings={len(df_similarity)}, "
                f"n_subjects={df_similarity.index.unique('subject_id').size}, "
                f"n_pairs={df_similarity['distances'].apply(len).sum() // 2}"
                if name != "Within\nrecording"
                else ""
            )
        fig, ax = _plot_distance_distributions(
            list(similarities.values()),
            (6 * cm, 6 * cm),
            list(similarities.keys()),
            xtick_labels_args={"rotation": 45, "ha": "right"},
            y_min=0,
            plot_statistical_test=[(i, i + 1) for i in range(len(similarities) - 1)],
        )
        fig.show()
        savefig(
            fig,
            f"{dataset}_distances_{metric}_min_n_bursts_{min_n_bursts}",
            file_format=["pdf", "svg"],
        )

        # crossed design: identity (subject/slice) x condition,
        # without assuming a hierarchy between them
        identity_levels = {
            "Diff.\nsubject": dict(
                column_separate_combo=[], column_comparison_combo=["subject_id"]
            ),
            "Same subject,\ndiff. slice": dict(
                column_separate_combo=["subject_id"], column_comparison_combo=["cut"]
            ),
            "Same\nslice": dict(
                column_separate_combo=["subject_id", "cut"], column_comparison_combo=[]
            ),
        }
        condition_levels = {
            "Diff. condition": dict(
                column_separate_combo=[], column_comparison_combo=["condition"]
            ),
            "Same condition": dict(
                column_separate_combo=["condition"], column_comparison_combo=[]
            ),
        }
        grid = {}  # (identity, condition) -> per-recording mean distance
        for identity, kwargs_identity in identity_levels.items():
            for condition_level, kwargs_condition in condition_levels.items():
                grid[(identity, condition_level)] = _select_distances(
                    df_distance_matrix,
                    column_separate_combo=kwargs_identity["column_separate_combo"]
                    + kwargs_condition["column_separate_combo"],
                    column_comparison_combo=kwargs_identity["column_comparison_combo"]
                    + kwargs_condition["column_comparison_combo"],
                )["distances_avg"]

        def _paired_test(series_1, series_2):
            # paired over recordings that appear in both cells
            df_paired = pd.concat([series_1, series_2], axis=1, join="inner")
            test = scipy.stats.wilcoxon(df_paired.iloc[:, 0], df_paired.iloc[:, 1])
            diff = (df_paired.iloc[:, 1] - df_paired.iloc[:, 0]).mean()
            return test.pvalue, diff, len(df_paired)

        print("\nCrossed design: mean distance per cell (mean over recordings)")
        for (identity, condition_level), series in grid.items():
            print(
                f"{identity!r:32} {condition_level:16} "
                f"mean={series.mean():.2f} sem={series.sem():.2f} n={len(series)}"
            )
        print("\nEffect of same condition (within identity level), paired Wilcoxon:")
        for identity in identity_levels:
            p, diff, n = _paired_test(
                grid[(identity, "Diff. condition")], grid[(identity, "Same condition")]
            )
            print(f"{identity!r:32} diff={diff:+.2f} n={n} p={p:.2g}")
        print("\nEffect of shared identity (within condition level), paired Wilcoxon:")
        identity_names = list(identity_levels)
        for condition_level in condition_levels:
            for id_1, id_2 in zip(identity_names[:-1], identity_names[1:], strict=True):
                p, diff, n = _paired_test(
                    grid[(id_1, condition_level)], grid[(id_2, condition_level)]
                )
                print(
                    f"{condition_level:16} {id_1!r} -> {id_2!r}: "
                    f"diff={diff:+.2f} n={n} p={p:.2g}"
                )

        df_grid = pd.concat(
            [
                pd.DataFrame(
                    {"identity": identity, "condition": condition_level, "distance": s}
                )
                for (identity, condition_level), s in grid.items()
            ],
            ignore_index=True,
        )
        fig, ax = plt.subplots(constrained_layout=True, figsize=(8 * cm, 6 * cm))
        sns.despine()
        dodge = 0.3
        sns.pointplot(
            data=df_grid,
            x="identity",
            y="distance",
            hue="condition",
            hue_order=list(condition_levels),
            palette=["grey", "k"],
            errorbar="ci",
            dodge=dodge,
            linestyle="",
            markers="D",
            markersize=2,
            capsize=0.2,
            err_kws={"linewidth": 1.5},
            ax=ax,
        )
        y_max = df_grid.groupby(["identity", "condition"])["distance"].mean().max()
        for i_identity, identity in enumerate(identity_names):
            p, _, _ = _paired_test(
                grid[(identity, "Diff. condition")], grid[(identity, "Same condition")]
            )
            label_sig_diff(
                ax=ax,
                inds=(i_identity - dodge / 2, i_identity + dodge / 2),
                data=(0, y_max),
                text_sig=float(p),
            )
        ax.set_xlabel("")
        ax.legend(frameon=False)
        _set_yaxis(ax, y_min=0)
        fig.show()
        savefig(
            fig,
            f"{dataset}_distances_{metric}_min_n_bursts_{min_n_bursts}_crossed",
            file_format=["pdf", "svg"],
        )

        if metric == "Wasserstein-individual-bursts":
            # noise floor: distance between bursts within one recording (diagonal)
            # vs. between bursts of recording 1 and recording 2
            # (same slice and condition)
            within = pd.Series(
                np.diag(df_distance_matrix.values), index=df_distance_matrix.index
            )
            between = similarity_recording["distances_avg"]
            df_rec = pd.concat(
                [within.rename("within"), between.rename("between")],
                axis=1,
                join="inner",
            )
            print("\nWithin recording vs. between recording 1 and 2 (paired Wilcoxon):")
            data_plot = {}
            pvalues = []
            for condition in ["Spont", "HighK", "HighK_Gabazine"]:
                df_c = df_rec[df_rec.index.get_level_values("condition") == condition]
                test = scipy.stats.wilcoxon(df_c["within"], df_c["between"])
                print(
                    f"{condition}: within={df_c['within'].mean():.3f} "
                    f"between={df_c['between'].mean():.3f} "
                    f"ratio={(df_c['between'] / df_c['within']).mean():.3f} "
                    f"n={len(df_c)} p={test.pvalue:.2g}"
                )
                pvalues.append(float(test.pvalue))
                for name in ["within", "between"]:
                    data_plot[f"{condition}\n{name}"] = df_c[name]
            fig, ax = plt.subplots(constrained_layout=True, figsize=(8 * cm, 6 * cm))
            sns.despine()
            sns.pointplot(
                data=[s.values for s in data_plot.values()],
                errorbar="ci",
                linestyle="",
                color="k",
                markers="D",
                markersize=2,
                capsize=0.2,
                err_kws={"linewidth": 1.5},
                ax=ax,
            )
            ax.set_xticks(range(len(data_plot)))
            ax.set_xticklabels(list(data_plot), rotation=45, ha="right")
            y_max = max(s.mean() for s in data_plot.values())
            for i_condition, pvalue in enumerate(pvalues):
                label_sig_diff(
                    ax=ax,
                    inds=(2 * i_condition, 2 * i_condition + 1),
                    data=(0, y_max),
                    text_sig=pvalue,
                )
            _set_yaxis(ax, y_min=0)
            fig.show()
            savefig(
                fig,
                f"{dataset}_distances_{metric}_min_n_bursts_{min_n_bursts}_within_vs_between",
                file_format=["pdf", "svg"],
            )
    case _:
        raise NotImplementedError(f"dataset {dataset} not implemented")
