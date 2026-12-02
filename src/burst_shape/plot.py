import os
from collections.abc import Iterable

import met_brewer
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

from burst_shape.folders import get_fig_folder


def prepare_plotting():
    plt.rcParams["axes.edgecolor"] = "k"
    plt.rcParams["axes.facecolor"] = "w"
    plt.rcParams["axes.linewidth"] = "0.8"
    plt.rcParams.update({"font.size": 7})
    plt.rcParams["savefig.dpi"] = 300

    plt.rcParams["pdf.fonttype"] = 42  # prepare as vector graphic
    plt.rcParams["ps.fonttype"] = 42

    plt.rcParams["font.family"] = "Helvetica"

    cm = 1 / 2.54
    return cm


# Helvetica is only available in regular weight, so bold text uses Arial
BOLD_FONT = {"fontweight": "bold", "fontfamily": "Arial"}


def format_p_value(p, alpha=0.05, ns_threshold=0.1):
    """'n.s.' for p >= ns_threshold, otherwise the p-value; '*' for p < alpha."""
    if p >= ns_threshold:
        return "n.s."
    return f"p={p:.2g}" + ("*" if p < alpha else "")


def savefig(fig, filename, file_format="svg", dpi=300, transparent=True):
    if not isinstance(file_format, Iterable):
        file_format = [file_format]
    for fmt in file_format:
        fig.savefig(
            os.path.join(get_fig_folder(), f"{filename}.{fmt}"),
            dpi=dpi,
            transparent=transparent,
        )


def get_cluster_colors(n_clusters):
    if n_clusters <= 7:
        austria_custom = met_brewer.met_brew("Austria", 7, brew_type="discrete")
        # austria_custom = [austria_custom[i] for i in [1, 4, 6, 0, 2, 3, 5][:n_clusters]]  # noqa: E501
        return austria_custom[:n_clusters]
    else:
        return met_brewer.met_brew("Austria", n_clusters, brew_type="continuous")


def make_cluster_legend(n_clusters, n_cols, symbol):
    fig, ax = plt.subplots(constrained_layout=True)
    cluster_colors = get_cluster_colors(n_clusters)

    handles = []
    labels = [f"{i + 1}" for i in range(n_clusters)]

    for i in range(n_clusters):
        if symbol == "line":
            (handle,) = ax.plot(
                [], [], color=cluster_colors[i], label=labels[i], linewidth=2
            )
        elif symbol == "dot":
            handle = ax.scatter([], [], color=cluster_colors[i], label=labels[i], s=50)
        handles.append(handle)

    ax.legend(
        handles=handles,
        labels=labels,
        ncol=n_cols,
        loc="center",
        frameon=False,
        handletextpad=0.1,
        columnspacing=0.3,
        title="Cluster",
    )
    ax.axis("off")  # Hide axes since it's just a legend

    return fig, ax


def get_group_labels(dataset, group):
    if get_group_labels_dictionary(dataset) is None:
        return group
    else:
        return get_group_labels_dictionary(dataset).get(group, group)


def get_group_labels_dictionary(dataset):
    match dataset:
        case "inhibblock":
            return {
                "bic": "Inhib. Off",
                "control": "Control",
            }
        case "mossink" | "mossink_KS" | "mossink_MELAS":
            return {
                "Control": "Control",
                "MELAS": "MELAS",
                "KS": "Kleefstra",
            }
        case _:
            return None


def get_group_colors(dataset):
    match dataset:
        case "inhibblock":
            return get_inhibblock_colors()
        case "wagenaar":
            return get_wagenaar_colors()
        case "kapucu":
            return get_kapucu_colors()
        case "mossink" | "mossink_KS" | "mossink_MELAS":
            return get_mossink_colors()
        case "hommersom":
            return get_hommersom_colors()
        case "hommersom_binary":
            return get_hommersom_binary_colors()
        case "human_slice":
            return get_human_slice_colors()
        case _:
            return None


def get_inhibblock_colors():
    return {
        "bic": "#e377c2",  #  "#ff7f0e",
        "control": "#17becf",  # "#1f77b4",
    }


def get_wagenaar_colors():
    set1_colors = sns.color_palette("Set1", 8).as_hex()
    colors = {i + 1: set1_colors[i] for i in range(8)}
    return colors


def get_kapucu_colors():
    return {
        ("Rat", "MEA1"): "#03fcdf",
        ("hPSC", "MEA1"): "#fc0303",
        ("hPSC", "MEA2"): "#fc9d03",
        "Rat": "#03fcdf",
        "hPSC": "#fc9d03",
    }


def get_mossink_colors():
    control_colors = plt.cm.Blues(np.linspace(0.4, 0.9, 10))
    melas_colors = plt.cm.Greens(np.linspace(0.4, 0.9, 3))
    ks_colors = plt.cm.Reds(np.linspace(0.4, 0.9, 4))
    label_color_dict = {}

    def _rgba_to_hex(color):
        return "#{:02x}{:02x}{:02x}".format(
            int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)
        )

    for i, color in enumerate(control_colors, start=1):
        label = f"Control {i}"
        label_color_dict[label] = _rgba_to_hex(color)
    for i, color in enumerate(melas_colors, start=1):
        label = f"MELAS {i}"
        label_color_dict[label] = _rgba_to_hex(color)
    for i, color in enumerate(ks_colors, start=1):
        label = f"KS {i}"
        label_color_dict[label] = _rgba_to_hex(color)

    def _average_color(colors):
        avg = np.mean(colors[:, :3], axis=0)  # exclude alpha channel if present
        return _rgba_to_hex((*avg, 1.0))

    label_color_dict["Control"] = _average_color(control_colors)
    label_color_dict["MELAS"] = _average_color(melas_colors)
    label_color_dict["KS"] = _average_color(ks_colors)
    return label_color_dict


def get_hommersom_colors():
    # label_color_dict = {
    #     "Control": "#0fff00",  # "#d62728",  # "#7f7f7f",
    #     "CACNA1A": "#1A75A1",
    #     "Other": "#DAA520",  # "#7f7f7f",
    # }
    label_color_dict = get_hommersom_binary_colors()
    label_color_dict["Other"] = "#0fff00"
    return label_color_dict


def get_hommersom_binary_colors():
    label_color_dict = {
        "Control": "#7f7f7f",  # "#0fff00",  # "#d62728",
        "CACNA1A": "#C87533",  # "#DAA520",  # "#1A75A1",
    }
    return label_color_dict


def get_human_slice_colors():
    # keys are the pharmacological conditions (index level "condition")
    label_color_dict = {
        "Spont": "grey",
        "HighK": "orange",
        "HighK_Gabazine": "lightblue",
    }
    return label_color_dict


def get_human_slice_tissue_colors():
    # keys are the tissue origins encoded in the subject ID: tumor (CT), epilepsy (CE)
    return {"CT": "#7b3294", "CE": "#01665e"}


def label_sig_diff(
    ax,
    inds,
    data,
    text_sig,
    y_sig=None,
    length_sig=None,
    col_sig="k",
    ft_sig=10,
    lw_sig=1,
):
    if y_sig is None:
        y_sig = 0.05 * (np.max(data) - np.min(data))
    if length_sig is None:
        length_sig = 0.02 * (np.max(data) - np.min(data))
    if isinstance(text_sig, float):
        if text_sig < 0.001:
            text_sig = r"***"
        elif text_sig < 0.01:
            text_sig = r"**"
        elif text_sig < 0.05:
            text_sig = r"*"
        else:
            text_sig = "n.s."
    # Custom function to draw the diff bars
    x1, x2 = inds
    y = np.max(data) + y_sig
    h = length_sig
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw_sig, c=col_sig)
    ax.text(
        (x1 + x2) * 0.5,
        y + h,
        text_sig,
        ha="center",
        va="bottom",
        color=col_sig,
        fontsize=ft_sig,
    )
