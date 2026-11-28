import os
import re

import numpy as np
import pandas as pd

from burst_shape.folders import get_data_human_slice_folder

DATA_SELECTION = (
    # "2026_04_14_Package"
    "2026_07_15_Package"
)

path_data = get_data_human_slice_folder()
path_raw = os.path.join(path_data, DATA_SELECTION)
subject_list = [
    dir_ for dir_ in os.listdir(path_raw) if os.path.isdir(os.path.join(path_raw, dir_))
]

df_list = []

for subject_id in subject_list:
    path_subject = os.path.join(path_raw, subject_id)
    cut_list = [
        cut_name_
        for cut_name_ in os.listdir(path_subject)
        if cut_name_.startswith(subject_id)
    ]
    for cut_name in cut_list:
        path_cut = os.path.join(path_subject, cut_name)
        condition_list = [
            condition_name_
            for condition_name_ in os.listdir(path_cut)
            if os.path.isdir(os.path.join(path_cut, condition_name_))
        ]
        for condition_name in condition_list:
            file_name = os.path.join(
                path_raw,
                subject_id,
                cut_name,
                condition_name,
                "All_Spike_Times.csv",
            )
            print(f"Loading human slice data from: {file_name}")

            data = pd.read_csv(file_name)

            st = data["Time_s"]
            gid = data["Channel"]

            df_list.append(
                {
                    "subject_id": subject_id,
                    "cut": cut_name,
                    "condition": condition_name,
                    "times": np.array(st),
                    "gid": np.array(gid),
                }
            )
df = pd.DataFrame(df_list)
df.set_index(["subject_id", "cut", "condition"], inplace=True)

# print statistics of "condition" column
print("Condition value counts:")
print(df.reset_index()["condition"].value_counts())

# cleanup
# 1) remove condition = 'test'
df = df[df.index.get_level_values("condition") != "test"]

# 2) C60_1ÊM_Spont1 -> C60_Spont1  (and same for Spont2)
df = df.rename(index=lambda x: x.replace("_1ÊM", ""), level="condition")

# 3) split label into pharmacological condition and recording number, e.g.
# "HighK_Gabazine_Spont2" -> ("HighK_Gabazine", 2), "Spont1" -> ("Spont", 1)
df = df.reset_index()
label_parts = df["condition"].str.extract(
    r"^(?:(?P<pharm>.+)_)?Spont(?P<recording>\d+)$", flags=re.IGNORECASE
)
mask_unparsed = label_parts["recording"].isna()
print("\nDropping labels that do not follow '<condition>_Spont<n>':")
print(df.loc[mask_unparsed, "condition"].value_counts())
df = df[~mask_unparsed]
label_parts = label_parts[~mask_unparsed]
df["condition"] = label_parts["pharm"].fillna("Spont")
df["recording"] = label_parts["recording"].astype(int)
df.set_index(["subject_id", "cut", "condition", "recording"], inplace=True)

# 4) remove all (condition, recording) combinations with <=11 samples
value_counts = df.groupby(level=["condition", "recording"]).size()
keep = value_counts[value_counts > 11].index
df = df[df.index.droplevel(["subject_id", "cut"]).isin(keep)]

# print statistics of "condition" column
print("\nAfter cleanup")
print("(condition, recording) value counts:")
print(df.groupby(level=["condition", "recording"]).size())

# save
match DATA_SELECTION:
    case "2026_04_14_Package":
        df.to_pickle(os.path.join(path_data, "df_human_slice_half_data.pkl"))
    case "2026_07_15_Package":
        df.to_pickle(os.path.join(path_data, "df_human_slice_full_data.pkl"))
    case _:
        raise ValueError(f"Unknown DATA_SELECTION: {DATA_SELECTION}")
