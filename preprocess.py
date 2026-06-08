# ==========================================================
# STOCK PREPARATION + PREPROCESSING PIPELINE
# ==========================================================
#
# Stage 1:
#   Select Top-K clean and actively traded stocks
#
# Stage 2:
#   Preprocess selected stocks
#   Save cleaned CSV files into:
#       Data/preprocessed/
#
# Outputs:
#   Data/selected_stocks.csv
#   Data/preprocessed/*.csv
#   Data/preprocessed/metadata.csv
#
# ==========================================================

import os
import shutil
import numpy as np
import pandas as pd
from tqdm import tqdm

# ==========================================================
# PATHS
# ==========================================================

SOURCE_DIR = "Data/source/SCRIP"

PREPROCESS_DIR = "Data/preprocessed"

REPORT_PATH = "Data/selected_stocks.csv"
METADATA_PATH = os.path.join(PREPROCESS_DIR, "metadata.csv")

os.makedirs(PREPROCESS_DIR, exist_ok=True)

# ==========================================================
# CONFIGURATION
# ==========================================================

TOP_K = 5

MIN_ROWS = 4000
MAX_MISSING_RATIO = 0.03
MAX_ZERO_VOLUME_RATIO = 0.02
MAX_DUPLICATES = 2

FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "VWAP", "Volume", "Turnover"]

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "Turnover"]

# ==========================================================
# QUALITY EVALUATION
# ==========================================================


def evaluate_stock(file_path):

    try:

        df = pd.read_csv(file_path)

        if len(df) == 0:
            return None

        if not all(col in df.columns for col in REQUIRED_COLUMNS):
            return None

        if "Series" in df.columns:
            df = df[df["Series"] == "EQ"]

        if len(df) == 0:
            return None

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        df = df.dropna(subset=["Date"])

        duplicate_dates = df["Date"].duplicated().sum()

        missing_ratio = df[REQUIRED_COLUMNS[1:]].isnull().sum().sum() / (
            len(df) * (len(REQUIRED_COLUMNS) - 1)
        )

        zero_volume_ratio = (df["Volume"] <= 0).mean()

        negative_prices = sum(
            (df[col] <= 0).sum() for col in ["Open", "High", "Low", "Close"]
        )

        avg_volume = pd.to_numeric(df["Volume"], errors="coerce").fillna(0).mean()

        avg_turnover = pd.to_numeric(df["Turnover"], errors="coerce").fillna(0).mean()

        is_clean = (
            len(df) >= MIN_ROWS
            and missing_ratio <= MAX_MISSING_RATIO
            and zero_volume_ratio <= MAX_ZERO_VOLUME_RATIO
            and duplicate_dates <= MAX_DUPLICATES
            and negative_prices == 0
        )

        if not is_clean:
            return None

        trading_score = np.log1p(avg_turnover) + np.log1p(avg_volume)

        return {
            "Rows": len(df),
            "Avg_Volume": round(avg_volume, 2),
            "Avg_Turnover": round(avg_turnover, 2),
            "Missing_Ratio": round(missing_ratio, 5),
            "Zero_Volume_Ratio": round(zero_volume_ratio, 5),
            "Duplicate_Dates": duplicate_dates,
            "Trading_Score": round(trading_score, 4),
        }

    except Exception:

        return None


# ==========================================================
# STOCK SELECTION
# ==========================================================


def select_top_stocks():

    csv_files = [f for f in os.listdir(SOURCE_DIR) if f.endswith(".csv")]

    results = []

    print("\nScanning Stocks...")

    for file in tqdm(csv_files):

        file_path = os.path.join(SOURCE_DIR, file)

        metrics = evaluate_stock(file_path)

        if metrics is None:
            continue

        metrics["Stock"] = file.replace(".csv", "")
        metrics["File_Path"] = file_path

        results.append(metrics)

    if len(results) == 0:

        raise ValueError("No stock passed quality screening.")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(by=["Trading_Score", "Rows"], ascending=False)

    selected_df = results_df.head(TOP_K)

    selected_files = []

    print("\nCopying Selected Stocks...")

    for _, row in selected_df.iterrows():

        selected_files.append(row["File_Path"])

    selected_df.drop(columns=["File_Path"]).to_csv(REPORT_PATH, index=False)

    return selected_df, selected_files


# ==========================================================
# PREPROCESS STOCK
# ==========================================================


def preprocess_stock(df, stock_name):

    try:

        if "Series" in df.columns:

            df = df[df["Series"] == "EQ"]

        if len(df) == 0:
            return None

        required_cols = ["Date"] + FEATURE_COLUMNS

        if not all(col in df.columns for col in required_cols):
            return None

        df = df[required_cols]

        df = df.loc[:, ~df.columns.duplicated()]

        # --------------------------------------------------
        # DATE
        # --------------------------------------------------

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        df = df.dropna(subset=["Date"])

        df = df.drop_duplicates(subset=["Date"])

        df = df.sort_values(by="Date").reset_index(drop=True)

        # --------------------------------------------------
        # NUMERIC CONVERSION
        # --------------------------------------------------

        for col in FEATURE_COLUMNS:

            df[col] = pd.to_numeric(df[col], errors="coerce")

        # --------------------------------------------------
        # MISSING VALUES
        # --------------------------------------------------

        df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].ffill().bfill()

        df = df.dropna(subset=FEATURE_COLUMNS)

        # --------------------------------------------------
        # INVALID PRICES
        # --------------------------------------------------

        valid_price = (
            (df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)
        )

        df = df[valid_price]

        if len(df) < 1000:
            return None

        # --------------------------------------------------
        # LOW VARIANCE
        # --------------------------------------------------

        if df["Close"].std() < 1e-6:
            return None

        # --------------------------------------------------
        # OUTLIER CLIPPING
        # --------------------------------------------------

        for col in FEATURE_COLUMNS:

            lower = df[col].quantile(0.01)
            upper = df[col].quantile(0.99)

            df[col] = df[col].clip(lower, upper)

        return df

    except Exception as e:

        print(f"\nError Processing {stock_name}")

        print(e)

        return None


# ==========================================================
# PREPROCESS ALL STOCKS
# ==========================================================


def preprocess_selected_stocks(selected_files):

    metadata = []

    print("\nPreprocessing Stocks...")

    for file_path in tqdm(selected_files):

        stock_name = os.path.splitext(os.path.basename(file_path))[0]

        df = pd.read_csv(file_path)

        df = preprocess_stock(df, stock_name)

        if df is None:
            continue

        save_path = os.path.join(PREPROCESS_DIR, f"{stock_name}.csv")
        df.to_csv(save_path, index=False)

        metadata.append(
            {
                "Stock_ID": len(metadata),
                "Stock": stock_name,
                "Rows": len(df),
                "Start_Date": df["Date"].min(),
                "End_Date": df["Date"].max(),
            }
        )

    metadata_df = pd.DataFrame(metadata)

    metadata_df.to_csv(METADATA_PATH, index=False)

    return metadata_df


# ==========================================================
# MAIN
# ==========================================================


def main():

    print("\n" + "=" * 70)
    print("STAGE 1 : STOCK SELECTION")
    print("=" * 70)

    selected_df, selected_files = select_top_stocks()

    print("\nSelected Stocks:\n")

    for i, stock in enumerate(selected_files, start=1):

        print(f"{i:02d}. {stock}")

    print("\nTop Stocks Summary:\n")

    print(selected_df[["Stock", "Rows", "Avg_Volume", "Avg_Turnover", "Trading_Score"]])

    print("\n" + "=" * 70)
    print("STAGE 2 : PREPROCESSING")
    print("=" * 70)

    metadata_df = preprocess_selected_stocks(selected_files)

    print("\nProcessed Stocks :", len(metadata_df))

    print("\nSaved Preprocessed Files :")

    print(PREPROCESS_DIR)

    print("\nMetadata Saved :")

    print(METADATA_PATH)

    print("\nMetadata Preview:\n")

    print(metadata_df.head())

    print("\nPipeline Completed Successfully.")


if __name__ == "__main__":

    main()
