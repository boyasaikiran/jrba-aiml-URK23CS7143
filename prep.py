
# AI-assisted (ChatGPT), checked by me
# Task 1: Customer Data Cleaning and Exploratory Data Analysis

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_raw(path):
    """Load every CSV value as text without converting empty cells to NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    """Clean customer data using the eight assessment rules."""

    # Work on a copy so the original DataFrame is not modified.
    df = raw.copy()

    # R1: Remove spaces at the beginning and end of every value.
    for column in df.columns:
        df[column] = df[column].str.strip()

    # R2: Convert plan and area_type to Title case.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Remove Rs and commas from monthly_fee, then convert to integer.
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Convert churned Yes/No to 1/0 and drop unknown values.
    df["churned"] = df["churned"].str.lower().map(
        {"yes": 1, "no": 0}
    )
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customer IDs, keeping the first occurrence.
    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    # R6: Keep only valid tenure values (whole numbers >= 1).
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[
        df["tenure_months"].notna()
        & (df["tenure_months"] >= 1)
        & (df["tenure_months"] % 1 == 0)
    ].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert average speed to numeric; leave missing values as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert the three count columns to integers.
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in count_columns:
        df[column] = df[column].astype(int)

    # Return all 13 columns in their original order with a reset index.
    return df[raw.columns].reset_index(drop=True)


def churn_rate_by(df, column):
    """Calculate churn percentage for each category."""
    result = df.groupby(column)["churned"].mean() * 100
    return result.round(1).sort_index()


def main(argv=None):
    """Clean customer data, print summary and create EDA outputs."""

    if argv is None:
        argv = sys.argv[1:]

    input_path = argv[0] if argv else "data/customers.csv"

    # Load and clean the data.
    raw = load_raw(input_path)
    clean = clean_customers(raw)

    # Calculate summary values.
    raw_rows = len(raw)
    clean_rows = len(clean)
    churn_rate = clean["churned"].mean() * 100
    missing_speed = clean["avg_speed_mbps"].isna().sum()

    # Print exactly four summary lines.
    print(f"Raw rows: {raw_rows}")
    print(f"Clean rows: {clean_rows}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    # Create output folder.
    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save cleaned customer data.
    clean.to_csv(output_dir / "customers_clean.csv", index=False)

    # Calculate churn percentages for both charts.
    payment_churn = churn_rate_by(clean, "payment_mode")
    calls_churn = churn_rate_by(clean, "support_calls_last_3m")

    # Create two side-by-side bar charts.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    payment_churn.plot(
        kind="bar",
        ax=axes[0],
        title="Churn Rate by Payment Mode",
        ylabel="Churn Rate (%)",
        xlabel="Payment Mode"
    )

    calls_churn.plot(
        kind="bar",
        ax=axes[1],
        title="Churn Rate by Support Calls",
        ylabel="Churn Rate (%)",
        xlabel="Support Calls (Last 3 Months)"
    )

    fig.tight_layout()
    fig.savefig(output_dir / "eda.png", dpi=150)
    plt.close(fig)

    return 0


if __name__ == "__main__":
    sys.exit(main())
