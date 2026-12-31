
import pandas as pd
import numpy as np
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlretrieve
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

URL = (
    "https://archive.ics.uci.edu/static/"
    "public/502/online+retail+ii.zip"
)


def load_data():

    DATA_DIR.mkdir(exist_ok=True)

    archive = DATA_DIR / "online_retail.zip"

    if not archive.exists():

        print("Downloading UCI Online Retail II dataset...")

        urlretrieve(URL, archive)

    with ZipFile(archive) as z:

        workbook = BytesIO(
            z.read("online_retail_II.xlsx")
        )

        sheets = pd.read_excel(
            workbook,
            sheet_name=None
        )

    frames = []

    for i, sheet in enumerate(sheets.values(), 1):

        sheet["source_sheet"] = i

        frames.append(sheet)

    return pd.concat(frames, ignore_index=True)


def clean_data(df):

    data = df.copy()

    data["Revenue"] = (
        data["Quantity"] * data["Price"]
    )

    audit = []

    def log_stage(stage):

        audit.append({
            "Stage": stage,
            "Rows": len(data),
            "Revenue": data["Revenue"].sum()
        })

    log_stage("Original Dataset")

    original_cols = [
        "Invoice", "StockCode", "Description",
        "Quantity", "InvoiceDate", "Price",
        "Customer ID", "Country"
    ]

    data["occurrence"] = (
        data.groupby(
            ["source_sheet"] + original_cols,
            dropna=False,
            sort=False
        ).cumcount()
    )

    data = data.drop_duplicates(
        subset=original_cols + ["occurrence"]
    ).copy()

    data.drop(columns="occurrence", inplace=True)

    log_stage("Removed Worksheet Overlap")

    data = data.dropna(
        subset=["Customer ID"]
    ).copy()

    data["Customer ID"] = (
        data["Customer ID"].astype(int)
    )

    log_stage("Removed Missing Customer IDs")

    valid = (
        (data["Price"] > 0) &
        (data["Quantity"] != 0) &
        data["InvoiceDate"].notna() &
        data["Invoice"].notna()
    )

    data = data.loc[valid].copy()

    log_stage("Removed Invalid Transactions")

    data["IsCancellation"] = (
        data["Invoice"]
        .astype(str)
        .str.upper()
        .str.startswith("C")
        |
        (data["Quantity"] < 0)
    )

    mask = data["IsCancellation"]

    data.loc[mask, "Revenue"] = (
        -data.loc[mask, "Revenue"].abs()
    )

    log_stage("Final Clean Dataset")

    report = pd.DataFrame(audit)

    report["Rows Removed"] = (
        -report["Rows"].diff()
    ).fillna(0).astype(int)

    report["Revenue Removed"] = (
        -report["Revenue"].diff()
    ).fillna(0)

    assert len(df) == (
        len(data) + report["Rows Removed"].sum()
    )

    assert np.isclose(
        report.iloc[0]["Revenue"],
        data["Revenue"].sum()
        + report["Revenue Removed"].sum(),
        rtol=0,
        atol=0.001
    )

    return data, report


def create_customer_table(data):

    sales = data[
        ~data["IsCancellation"]
    ].sort_values("InvoiceDate", kind="stable")

    reference = (
        data["InvoiceDate"].max().normalize()
        + pd.Timedelta(days=1)
    )

    customers = data.groupby("Customer ID").agg(
        Net_Revenue=("Revenue", "sum"),
        Total_Transactions=("Invoice", "nunique")
    )

    purchases = sales.groupby("Customer ID").agg(
        First_Purchase=("InvoiceDate", "min"),
        Last_Purchase=("InvoiceDate", "max"),
        Purchase_Frequency=("Invoice", "nunique"),
        Gross_Revenue=("Revenue", "sum"),
        Country=("Country", "last"),
        Country_Count=("Country", "nunique")
    )

    customers = customers.join(purchases)

    customers["Recency"] = (
        reference -
        customers["Last_Purchase"].dt.normalize()
    ).dt.days

    customers["Multi_Country"] = (
        customers["Country_Count"] > 1
    )

    threshold = customers["Net_Revenue"].quantile(0.99)

    customers["Wholesale"] = (
        customers["Net_Revenue"] >= threshold
    )

    customers["Country"] = (
        customers["Country"].fillna("Unknown")
    )

    customers["Purchase_Frequency"] = (
        customers["Purchase_Frequency"]
        .fillna(0).astype(int)
    )

    customers["Gross_Revenue"] = (
        customers["Gross_Revenue"].fillna(0)
    )

    customers = customers.drop(
        columns="Country_Count"
    ).reset_index()

    assert customers["Customer ID"].is_unique

    assert np.isclose(
        customers["Net_Revenue"].sum(),
        data["Revenue"].sum(),
        rtol=0,
        atol=0.001
    )

    return customers


if __name__ == "__main__":

    RESULTS_DIR.mkdir(exist_ok=True)

    raw = load_data()

    cleaned, report = clean_data(raw)

    customers = create_customer_table(cleaned)

    report.to_csv(
        RESULTS_DIR / "data_quality_report.csv",
        index=False
    )

    customers.to_csv(
        RESULTS_DIR / "clean_customer_table.csv",
        index=False
    )

    print("Cleaning completed successfully")
    print(report)
