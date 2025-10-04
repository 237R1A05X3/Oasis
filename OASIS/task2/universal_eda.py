import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
print("🚀 Starting Universal EDA...")
DATA_FILES = ["retail_sales_dataset.csv", "menu.csv"]
OUTPUT_DIR = "eda_results"
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(FIG_DIR, exist_ok=True)
pd.set_option("display.max_columns", 20)

def abort(msg):
    print(f"\n❌ {msg}")
    input("Press Enter to exit...")
    sys.exit(1)

def detect_column(df, patterns):
    """
    Detect a column from list of possible patterns (case insensitive).
    """
    for p in patterns:
        for c in df.columns:
            if p.lower() in c.lower().strip():
                return c
    return None

def optimize_dtypes(df):
    for col in df.select_dtypes(include="object").columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")
    return df

def safe_plot(save_path):
    try:
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"   📊 Saved: {os.path.basename(save_path)}")
    except Exception as e:
        print(f"   ⚠️ Could not save plot: {e}")

for file in DATA_FILES:
    if not os.path.exists(file):
        print(f"⚠️ Skipping missing file: {file}")
        continue

    print(f"\n===============================")
    print(f"📂 Analyzing: {file}")
    print(f"===============================")
    try:
        df = pd.read_csv(file, low_memory=False)
    except Exception as e:
        abort(f"Error reading {file}: {e}")

    print(f"✅ Loaded {file} — {df.shape[0]} rows, {df.shape[1]} columns\n")

    df = optimize_dtypes(df)

    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_summary = pd.DataFrame({
        "MissingCount": missing,
        "MissingPercent": missing_percent
    }).sort_values("MissingPercent", ascending=False)
    missing_summary.to_csv(os.path.join(OUTPUT_DIR, f"{file}_missing_summary.csv"))
    print("🩹 Missing values summary saved.")

    date_col = detect_column(df, ["date", "time", "order", "invoice"])
    item_col = detect_column(df, ["item", "product", "menu", "dish", "name"])
    qty_col = detect_column(df, ["qty", "quantity", "units"])
    price_col = detect_column(df, ["price", "cost", "amount", "sales", "revenue", "total"])

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        print(f"🕒 Detected date column: {date_col}")
    else:
        print("⚙️ No clear date column detected.")

    for col in [price_col, qty_col]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if price_col and qty_col:
        df["sales_amount"] = df[price_col] * df[qty_col]
    elif price_col:
        df["sales_amount"] = df[price_col]

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    desc = df[numeric_cols].describe()
    desc.to_csv(os.path.join(OUTPUT_DIR, f"{file}_numeric_summary.csv"))
    print("📈 Numeric summary saved.")

    object_cols = df.select_dtypes(include="object").columns
    for col in object_cols:
        vc = df[col].value_counts(dropna=False).head(10)
        vc.to_csv(os.path.join(OUTPUT_DIR, f"{file}_top_{col}.csv"))
    print("🔠 Top categorical summaries saved.")

    sns.set(style="whitegrid")
    plt.rcParams.update({"figure.autolayout": True})

    for col in numeric_cols[:5]:
        plt.figure(figsize=(7,4))
        sns.histplot(df[col].dropna(), kde=True)
        plt.title(f"Distribution of {col}")
        safe_plot(os.path.join(FIG_DIR, f"{file}_{col}_dist.png"))

    if date_col and "sales_amount" in df.columns:
        df_time = df.dropna(subset=[date_col, "sales_amount"]).set_index(date_col)
        df_time = df_time.sort_index().resample("M")["sales_amount"].sum()
        plt.figure(figsize=(10,5))
        plt.plot(df_time.index, df_time.values)
        plt.title("Monthly Sales Trend")
        plt.xlabel("Month")
        plt.ylabel("Sales Amount")
        safe_plot(os.path.join(FIG_DIR, f"{file}_sales_trend.png"))

    if item_col and "sales_amount" in df.columns:
        top_items = df.groupby(item_col)["sales_amount"].sum().nlargest(15)
        plt.figure(figsize=(8,6))
        sns.barplot(x=top_items.values, y=top_items.index, orient="h")
        plt.title("Top 15 Items by Revenue")
        safe_plot(os.path.join(FIG_DIR, f"{file}_top_items.png"))

    if len(numeric_cols) >= 2:
        plt.figure(figsize=(10,8))
        sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
        plt.title("Correlation Heatmap")
        safe_plot(os.path.join(FIG_DIR, f"{file}_corr_heatmap.png"))

    df.to_csv(os.path.join(OUTPUT_DIR, f"{file}_cleaned.csv"), index=False)
    print(f"💾 Cleaned dataset saved: {file}_cleaned.csv\n")

print("\n✅ EDA COMPLETED SUCCESSFULLY!")
print("All results saved in:", os.path.abspath(OUTPUT_DIR))
print("Includes:")
print(" - Missing value reports")
print(" - Numeric summaries")
print(" - Top categorical values")
print(" - Plots (histograms, trends, heatmaps)")
print(" - Cleaned CSVs")
input("\nPress Enter to exit...")
