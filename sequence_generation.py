# ==========================================================
# SEQUENCE GENERATION
# ==========================================================

import os
import numpy as np
import pandas as pd

from tqdm import tqdm

# ==========================================================
# PATHS
# ==========================================================

FEATURE_DIR = "Data/features"

SAVE_DIR = "Data/sequences"

os.makedirs(SAVE_DIR, exist_ok=True)

SAVE_PATH = os.path.join(SAVE_DIR, "sequence_data.npy")

# ==========================================================
# CONFIGURATION
# ==========================================================

SHORT_WINDOW = 5
LONG_WINDOW = 30

# ==========================================================
# LOAD FEATURE FILES
# ==========================================================

csv_files = [
    f
    for f in os.listdir(FEATURE_DIR)
    if f.endswith(".csv") and f not in ["metadata.csv", "feature_names.csv"]
]

print("\nTotal Feature Files :", len(csv_files))

# ==========================================================
# STORAGE
# ==========================================================

all_short_x = []

all_long_x = []

all_stock_ids = []

all_y = []

# ==========================================================
# PROCESS STOCKS
# ==========================================================

for file in tqdm(csv_files):

    file_path = os.path.join(FEATURE_DIR, file)

    try:

        df = pd.read_csv(file_path)

        if len(df) <= LONG_WINDOW:
            continue

        # --------------------------------------------------
        # FEATURE COLUMNS
        # --------------------------------------------------

        feature_cols = [
            col for col in df.columns if col not in ["Stock_ID", "Date", "Target_10"]
        ]

        # --------------------------------------------------
        # ARRAYS
        # --------------------------------------------------

        X = df[feature_cols].values.astype(np.float32)

        y = df["Target_10"].values.astype(np.float32)

        stock_ids = df["Stock_ID"].values.astype(np.float32)

        # --------------------------------------------------
        # WINDOW GENERATION
        # --------------------------------------------------

        total_rows = len(df)

        for i in range(LONG_WINDOW, total_rows):

            # ------------------------------------------
            # SHORT WINDOW
            # Shape:
            # (5, features)
            # ------------------------------------------

            short_seq = X[i - SHORT_WINDOW : i]

            # ------------------------------------------
            # LONG WINDOW
            # Shape:
            # (30, features)
            # ------------------------------------------

            long_seq = X[i - LONG_WINDOW : i]

            target = y[i]

            stock_id = stock_ids[i]

            # ------------------------------------------
            # STORE
            # ------------------------------------------

            all_short_x.append(short_seq)

            all_long_x.append(long_seq)

            all_stock_ids.append(stock_id)

            all_y.append(target)

    except Exception as e:

        print(f"\nError Processing {file}")

        print(e)

# ==========================================================
# CONVERT TO NUMPY
# ==========================================================

all_short_x = np.array(all_short_x, dtype=np.float32)

all_long_x = np.array(all_long_x, dtype=np.float32)

all_stock_ids = np.array(all_stock_ids, dtype=np.float32)

all_y = np.array(all_y, dtype=np.float32)

# ==========================================================
# SAVE
# ==========================================================

sequence_data = {
    "short_x": all_short_x,
    "long_x": all_long_x,
    "stock_ids": all_stock_ids,
    "y": all_y,
}

np.save(SAVE_PATH, sequence_data, allow_pickle=True)

# ==========================================================
# SUMMARY
# ==========================================================

print("\n" + "=" * 60)

print("SEQUENCE GENERATION COMPLETED")

print("=" * 60)

print("\nShort Sequence Shape :")

print(all_short_x.shape)

print("\nLong Sequence Shape :")

print(all_long_x.shape)

print("\nStock ID Shape :")

print(all_stock_ids.shape)

print("\nTarget Shape :")

print(all_y.shape)

print("\nNumber of Features :")

print(all_short_x.shape[-1])

print("\nSaved Sequence Data :")

print(SAVE_PATH)

# ==========================================================
# SAMPLE CHECK
# ==========================================================

print("\nSample Short Sequence Shape :")

print(all_short_x[0].shape)

print("\nSample Long Sequence Shape :")

print(all_long_x[0].shape)

print("\nSample Target :")

print(all_y[0])

print("\nUnique Stock IDs :")

print(sorted(np.unique(all_stock_ids)))
