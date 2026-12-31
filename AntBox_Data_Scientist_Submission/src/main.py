
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from .cleaning import (
    load_data,
    clean_data,
    create_customer_table
)

from .features import create_features, create_target

from .evaluation import evaluate_model, calculate_ece

from .policies import evaluate_policy


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
DATA = ROOT / "data"

CUTOFFS = pd.to_datetime([
    "2010-06-01",
    "2010-09-01",
    "2010-12-01",
    "2011-03-01",
    "2011-06-01",
    "2011-09-01"
])

FEATURES = [
    "Recency",
    "Log_Frequency",
    "Frequency_90",
    "Log_Spend_90",
    "Tenure",
    "Log_AOV",
    "Log_Return_Value",
    "Single_Order",
    "International",
    "Multi_Country",
    "Wholesale",
    "Q4_Share"
]


def build_model():

    return Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        ))
    ])


def main():

    RESULTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)

    raw = load_data()

    cleaned, report = clean_data(raw)

    report.to_csv(
        RESULTS / "data_quality_report.csv",
        index=False
    )

    customers = create_customer_table(cleaned)

    customers.to_csv(
        RESULTS / "clean_customer_table.csv",
        index=False
    )

    datasets = []

    for a, b in zip(CUTOFFS, CUTOFFS[1:]):

        assert a + pd.Timedelta(days=90) <= b

    assert (
        CUTOFFS[-1] + pd.Timedelta(days=90)
        <= cleaned["InvoiceDate"].max()
    )

    for cutoff in CUTOFFS:

        print("Processing:", cutoff.date())

        features = create_features(
            cleaned, cutoff
        )

        past_only = cleaned[
            cleaned["InvoiceDate"] < cutoff
        ]

        pd.testing.assert_frame_equal(
            features,
            create_features(past_only, cutoff),
            check_exact=True
        )

        target = create_target(
            cleaned,
            cutoff,
            features["Customer ID"]
        )

        dataset = features.merge(
            target,
            on="Customer ID",
            validate="one_to_one"
        )

        datasets.append(dataset)

    model_data = pd.concat(
        datasets, ignore_index=True
    )

    summary = model_data.groupby("Cutoff_Date").agg(
        Active_Customers=("Customer ID", "nunique"),
        Churned_Customers=("Churn", "sum"),
        Churn_Rate=("Churn", "mean"),
        Average_Spend=("Spend_90", "mean"),
        Average_Recency=("Recency", "mean")
    ).reset_index()

    summary["Churn_Rate"] *= 100

    summary.to_csv(
        RESULTS / "backtesting_summary.csv",
        index=False
    )

    train = model_data[
        model_data["Cutoff_Date"].isin(CUTOFFS[:2])
    ].copy()

    cal = model_data[
        model_data["Cutoff_Date"] == CUTOFFS[2]
    ].copy()

    test = model_data[
        model_data["Cutoff_Date"].isin(CUTOFFS[3:])
    ].copy()

    baseline = build_model()

    baseline.fit(
        train[["Recency"]],
        train["Churn"]
    )

    model = build_model()

    model.fit(
        train[FEATURES],
        train["Churn"]
    )

    test["Baseline_Probability"] = (
        baseline.predict_proba(
            test[["Recency"]]
        )[:, 1]
    )

    test["Model_Probability"] = (
        model.predict_proba(
            test[FEATURES]
        )[:, 1]
    )

    platt = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42
    )

    platt.fit(
        model.decision_function(
            cal[FEATURES]
        ).reshape(-1, 1),
        cal["Churn"]
    )

    test["Calibrated_Probability"] = (
        platt.predict_proba(
            model.decision_function(
                test[FEATURES]
            ).reshape(-1, 1)
        )[:, 1]
    )

    test["Expected_Spend"] = test["Spend_90"]

    test["Expected_Value"] = (
        test["Model_Probability"]
        * 0.25 * 0.30
        * test["Expected_Spend"]
        - 15
    )

    test["Simulated_Profit"] = (
        test["Churn"]
        * 0.25 * 0.30
        * test["Expected_Spend"]
        - 15
    )

    test["Customer_Type"] = np.where(
        test["Wholesale"] == 1,
        "Wholesale", "Retail"
    )

    test["Purchase_Type"] = np.where(
        test["Single_Order"] == 1,
        "Single Order", "Repeat Customer"
    )

    test["Geography"] = np.where(
        test["International"] == 1,
        "International", "UK"
    )

    metrics = []
    policies = []
    calibration = []

    names = {
        "A": "Recency Heuristic",
        "B": "Churn Only",
        "C": "Expected Value"
    }

    for cutoff, group in test.groupby("Cutoff_Date"):

        for name, col in [
            ("Baseline", "Baseline_Probability"),
            ("Logistic Regression", "Model_Probability"),
            ("Platt Scaling", "Calibrated_Probability")
        ]:

            scores = evaluate_model(
                group["Churn"],
                group[col]
            )

            calibration.append({
                "Cutoff": cutoff,
                "Model": name,
                "ECE": calculate_ece(
                    group["Churn"], group[col]
                ),
                **scores
            })

            if name != "Platt Scaling":

                metrics.append({
                    "Cutoff": cutoff,
                    "Model": name,
                    "Customers": len(group),
                    **scores
                })

        for policy in ["A", "B", "C"]:

            policies.append({
                "Cutoff_Date": cutoff,
                "Policy": policy,
                "Strategy": names[policy],
                **evaluate_policy(group, policy)
            })

    pd.DataFrame(metrics).to_csv(
        RESULTS / "model_evaluation.csv",
        index=False
    )

    pd.DataFrame(calibration).to_csv(
        RESULTS / "calibration_results.csv",
        index=False
    )

    pd.DataFrame(policies).to_csv(
        RESULTS / "policy_comparison.csv",
        index=False
    )

    dashboard_columns = [
        "Customer ID",
        "Cutoff_Date",
        "Recency",
        "Frequency",
        "Spend_90",
        "Model_Probability",
        "Calibrated_Probability",
        "Churn",
        "Customer_Type",
        "Purchase_Type",
        "Geography"
    ]

    test[dashboard_columns].to_csv(
        DATA / "dashboard_data.csv",
        index=False
    )

    print("Pipeline completed successfully.")

    print(pd.DataFrame(policies))


if __name__ == "__main__":
    main()
