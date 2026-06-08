# ==========================================================
# FEATURE ENGINEERING + FEATURE ANALYSIS
# ==========================================================

import os
import numpy as np
import pandas as pd

from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler

plt.rcParams["font.family"] = "DM Sans"

# ==========================================================
# PATHS
# ==========================================================

INPUT_DIR = "Data/preprocessed"

METADATA_PATH = os.path.join(INPUT_DIR, "metadata.csv")

FEATURE_DIR = "Data/features"

ANALYSIS_DIR = os.path.join(FEATURE_DIR, "analysis")

FEATURE_NAME_PATH = os.path.join(FEATURE_DIR, "feature_names.csv")

FEATURE_METADATA_PATH = os.path.join(FEATURE_DIR, "metadata.csv")

os.makedirs(FEATURE_DIR, exist_ok=True)

os.makedirs(ANALYSIS_DIR, exist_ok=True)

# ==========================================================
# LOAD METADATA
# ==========================================================

metadata_df = pd.read_csv(METADATA_PATH)

csv_files = [
    f for f in os.listdir(INPUT_DIR) if f.endswith(".csv") and f != "metadata.csv"
]

print("\nTotal Stocks Loaded :", len(csv_files))

# ==========================================================
# BASE FEATURES
# ==========================================================

BASE_FEATURES = ["Open", "High", "Low", "Close", "VWAP", "Volume", "Turnover"]

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================


def engineer_features(df):

    # ------------------------------------------------------
    # RETURNS
    # ------------------------------------------------------

    df["Return"] = df["Close"].pct_change()

    safe_close = df["Close"].replace(0, np.nan)

    df["LogReturn"] = np.log(safe_close / safe_close.shift(1))

    # ------------------------------------------------------
    # VOLATILITY
    # ------------------------------------------------------

    df["Volatility_10"] = df["Return"].rolling(10).std()

    # ------------------------------------------------------
    # MOVING AVERAGES
    # ------------------------------------------------------

    df["MA_10"] = df["Close"].rolling(10).mean()

    df["MA_20"] = df["Close"].rolling(20).mean()

    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()

    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # ------------------------------------------------------
    # RSI
    # ------------------------------------------------------

    delta = df["Close"].diff()

    gain = delta.where(delta > 0, 0).rolling(14).mean()

    loss = -delta.where(delta < 0, 0).rolling(14).mean()

    rs = gain / (loss + 1e-8)

    df["RSI"] = 100 - (100 / (1 + rs))

    # ------------------------------------------------------
    # MOMENTUM
    # ------------------------------------------------------

    df["Momentum_10"] = df["Close"] - df["Close"].shift(10)

    df["ROC_10"] = df["Close"].pct_change(10)

    # ------------------------------------------------------
    # ATR
    # ------------------------------------------------------

    high_low = df["High"] - df["Low"]

    high_close = np.abs(df["High"] - df["Close"].shift(1))

    low_close = np.abs(df["Low"] - df["Close"].shift(1))

    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()

    # ------------------------------------------------------
    # VOLUME
    # ------------------------------------------------------

    df["Volume_Change"] = df["Volume"].pct_change()

    df["Volume_MA_10"] = df["Volume"].rolling(10).mean()

    df["Volume_Ratio"] = df["Volume"] / (df["Volume_MA_10"] + 1e-8)

    # ------------------------------------------------------
    # SPREAD
    # ------------------------------------------------------

    df["HighLow_Spread"] = df["High"] - df["Low"]

    df["CloseOpen_Spread"] = df["Close"] - df["Open"]

    df["VWAP_Close_Diff"] = df["VWAP"] - df["Close"]

    # ------------------------------------------------------
    # BOLLINGER WIDTH
    # ------------------------------------------------------

    rolling_std = df["Close"].rolling(20).std()

    upper_band = df["MA_20"] + 2 * rolling_std

    lower_band = df["MA_20"] - 2 * rolling_std

    df["BB_Width"] = upper_band - lower_band

    # ------------------------------------------------------
    # RANGE
    # ------------------------------------------------------

    rolling_max = df["High"].rolling(10).max()

    rolling_min = df["Low"].rolling(10).min()

    df["Rolling_Range_10"] = rolling_max - rolling_min

    # ------------------------------------------------------
    # TARGET
    # ------------------------------------------------------

    df["Target_10"] = df["Return"].rolling(10).std().shift(-10) * np.sqrt(252)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    df.dropna(inplace=True)

    df.reset_index(drop=True, inplace=True)

    return df


# ==========================================================
# PROCESS ALL STOCKS
# ==========================================================

feature_metadata = []

feature_names = None

print("\nGenerating Features...")

for file in tqdm(csv_files):

    stock_name = file.replace(".csv", "")

    file_path = os.path.join(INPUT_DIR, file)

    try:

        df = pd.read_csv(file_path)

        # ------------------------------------------
        # FEATURE ENGINEERING
        # ------------------------------------------

        df = engineer_features(df)

        if len(df) == 0:
            continue

        # ------------------------------------------
        # GET STOCK ID
        # ------------------------------------------

        stock_info = metadata_df[metadata_df["Stock"] == stock_name]

        if len(stock_info) == 0:
            continue

        stock_id = int(stock_info.iloc[0]["Stock_ID"])

        # ------------------------------------------
        # INSERT STOCK ID
        # ------------------------------------------

        df.insert(0, "Stock_ID", stock_id)

        # ------------------------------------------
        # NORMALIZATION
        # ------------------------------------------
        #

        target_cols = ["Target_10"]

        feature_cols = [
            col for col in df.columns if col not in ["Stock_ID", "Date", "Target_10"]
        ]

        scaler = MinMaxScaler()

        df[feature_cols] = scaler.fit_transform(df[feature_cols])

        # ------------------------------------------
        # SAVE FEATURE CSV
        # ------------------------------------------

        save_path = os.path.join(FEATURE_DIR, file)

        df.to_csv(save_path, index=False)

        # ------------------------------------------
        # STORE METADATA
        # ------------------------------------------

        feature_metadata.append(
            {"Stock_ID": stock_id, "Stock": stock_name, "Rows": len(df)}
        )

        # ------------------------------------------
        # FEATURE NAMES
        # ------------------------------------------

        if feature_names is None:

            feature_names = list(df.columns)

    except Exception as e:

        print(f"\nError Processing {stock_name}")

        print(e)


# ==========================================================
# SAVE FEATURE METADATA
# ==========================================================

feature_metadata_df = pd.DataFrame(feature_metadata)

feature_metadata_df.to_csv(FEATURE_METADATA_PATH, index=False)

# ==========================================================
# SAVE FEATURE NAMES
# ==========================================================

feature_name_df = pd.DataFrame({"Feature": feature_names})

feature_name_df.to_csv(FEATURE_NAME_PATH, index=False)

# ==========================================================
# SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)

print("\nTotal Stocks :", len(feature_metadata_df))

print("\nTotal Features :", len(feature_names))

print("\nFeature List:\n")

for i, feat in enumerate(feature_names):
    print(f"{i+1:02d}. {feat}")

print("\nSaved Features :")
print(FEATURE_DIR)

print("\nSaved Metadata :")
print(FEATURE_METADATA_PATH)

print("\nSaved Feature Names :")
print(FEATURE_NAME_PATH)


# ==========================================================
# LOAD FEATURE FILES
# ==========================================================

feature_files = [
    f
    for f in os.listdir(FEATURE_DIR)
    if f.endswith(".csv") and f not in ["metadata.csv", "feature_names.csv"]
]

all_feature_dfs = []

print("\nLoading Feature Files...")

for file in feature_files:

    file_path = os.path.join(FEATURE_DIR, file)

    stock_df = pd.read_csv(file_path)

    all_feature_dfs.append(stock_df)

# ==========================================================
# COMBINE
# ==========================================================

combined_df = pd.concat(all_feature_dfs, ignore_index=True)

print("\nCombined Shape :")
print(combined_df.shape)


# ==========================================================
# FEATURE DYNAMICS
# ==========================================================

selected_features = [
    "Close",
    "Return",
    "Volatility_10",
    "MA_10",
    "EMA_10",
    "EMA_20",
    "RSI",
    "Momentum_10",
    "ROC_10",
    "ATR",
    "Volume_Ratio",
    "BB_Width",
    "Rolling_Range_10",
    "Target_10",
]

selected_features = [col for col in selected_features if col in combined_df.columns]

plot_df = combined_df[selected_features].copy()

# ----------------------------------------------------------
# KEEP TEMPORAL ORDER
# ----------------------------------------------------------

plot_df = plot_df.iloc[:5000]

# ----------------------------------------------------------
# NORMALIZE FOR VISUALIZATION
# ----------------------------------------------------------

normalized_df = (plot_df - plot_df.mean()) / (plot_df.std() + 1e-8)

line_df = normalized_df.iloc[:300]

# ----------------------------------------------------------
# FEATURE GROUPS
# ----------------------------------------------------------

feature_groups = {
    "Trend Features": ["Close", "MA_10", "EMA_10", "EMA_20"],
    "Volatility Features": ["Volatility_10", "ATR", "BB_Width", "Target_10"],
    "Momentum Features": ["Return", "Momentum_10", "ROC_10", "RSI"],
    "Volume Features": ["Volume_Ratio"],
    "Range Features": ["Rolling_Range_10"],
}

# ----------------------------------------------------------
# PLOT
# ----------------------------------------------------------

fig = plt.figure(figsize=(12, 8))

gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.2, 1])

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])

ax3 = fig.add_subplot(gs[1, :])

ax4 = fig.add_subplot(gs[2, 0])
ax5 = fig.add_subplot(gs[2, 1])

axes = [ax1, ax2, ax3, ax4, ax5]

for ax, (group_name, features) in zip(axes, feature_groups.items()):

    features = [feat for feat in features if feat in line_df.columns]

    for feature in features:

        ax.plot(line_df.index, line_df[feature], linewidth=2, label=feature)

    ax.set_title(group_name, fontsize=15, weight="bold")

    ax.set_xlabel("Time Steps")

    ax.set_ylabel("Normalized Value")

    ax.grid(alpha=0.3)

    ax.legend(fontsize=9)

fig.suptitle(
    "Engineered Feature Dynamics Across Categories", fontsize=20, weight="bold"
)

plt.tight_layout()

dynamics_path = os.path.join(ANALYSIS_DIR, "feature_dynamics.png")

plt.savefig(dynamics_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nSaved :", dynamics_path)

# ==========================================================
# FEATURE CORRELATION HEATMAP
# ==========================================================

important_features = [
    "Return",
    "Volatility_10",
    "RSI",
    "Momentum_10",
    "ROC_10",
    "ATR",
    "Volume_Ratio",
    "BB_Width",
    "Rolling_Range_10",
    "Target_10",
]

important_features = [col for col in important_features if col in combined_df.columns]

corr_matrix = combined_df[important_features].corr()

plt.figure(figsize=(7, 7))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="Oranges",
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.8},
)

plt.title("Top 10 Features\nCorrelation Heatmap", fontsize=18, weight="bold")

plt.tight_layout()

heatmap_path = os.path.join(ANALYSIS_DIR, "feature_correlation_heatmap.png")

plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nSaved :", heatmap_path)

# ==========================================================
# FEATURE VS TARGET CORRELATION
# ==========================================================

corr_matrix = combined_df.corr(numeric_only=True)

target_corr = corr_matrix["Target_10"].drop("Target_10").sort_values()

# ----------------------------------------------------------
# COLOR POSITIVE / NEGATIVE
# ----------------------------------------------------------

colors = ["steelblue" if x >= 0 else "crimson" for x in target_corr.values]

# ----------------------------------------------------------
# BAR PLOT
# ----------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.barh(target_corr.index, target_corr.values, color=colors)

plt.axvline(x=0, color="black", linewidth=1)

plt.title("Feature Correlation with Target Volatility", fontsize=18, weight="bold")

plt.xlabel("Correlation")
plt.ylabel("Features")

plt.grid(linestyle="--", alpha=0.3)

plt.tight_layout()

corr_path = os.path.join(ANALYSIS_DIR, "feature_target_correlation.png")

plt.savefig(corr_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nSaved :", corr_path)

# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("FEATURE ENGINEERING & ANALYSIS COMPLETED")
print("=" * 70)

print("\nTotal Stocks Processed :", len(feature_metadata_df))

print("\nTotal Combined Samples :", len(combined_df))

print("\nTotal Features :", len(feature_names))

print("\nFeature Files Location :")

print(FEATURE_DIR)

print("\nAnalysis Files Location :")

print(ANALYSIS_DIR)

print("\nGenerated Files:")

print("1. feature_names.csv")

print("2. metadata.csv")

print("3. feature_statistics.csv")

print("4. feature_ranking.csv")

print("5. feature_dynamics.png")

print("6. feature_correlation_heatmap.png")

print("7. feature_target_correlation.png")

print("\nDone.")
