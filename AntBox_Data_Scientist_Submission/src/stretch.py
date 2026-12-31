
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

from .evaluation import calculate_ece

from .policies import (
    bootstrap_profit,
    select_customers,
    BUDGET_PERCENT,
    OFFER_COST,
    GROSS_MARGIN,
    SAVE_RATE
)

ROOT = Path(__file__).resolve().parents[1]

def evaluate_segment(group):

    y_true = group['Churn']

    y_prob = group['Model_Probability']

    targeted = group[group['Targeted']]

    if y_true.nunique() > 1:

        roc = roc_auc_score(y_true, y_prob)

        pr = average_precision_score(
            y_true, y_prob
        )

    else:

        roc = np.nan
        pr = np.nan

    return {

        'Customers': len(group),

        'Churn_Rate': y_true.mean() * 100,

        'Average_Spend': group['Spend_90'].mean(),

        'PR_AUC': pr,

        'ROC_AUC': roc,

        'Brier_Score': brier_score_loss(
            y_true, y_prob
        ),

        'ECE': calculate_ece(
            y_true, y_prob
        ),

        'Customers_Targeted': len(targeted),

        'Net_Profit': targeted[
            'Simulated_Profit'
        ].sum()
    }



def main():

    results = ROOT / "results"

    data = pd.read_csv(
        ROOT / "data" / "dashboard_data.csv",
        parse_dates=["Cutoff_Date"]
    )

    data["Expected_Spend"] = data["Spend_90"]

    data["Expected_Value"] = (
        data["Model_Probability"]
        * SAVE_RATE
        * GROSS_MARGIN
        * data["Expected_Spend"]
        - OFFER_COST
    )

    data["Simulated_Profit"] = (
        data["Churn"]
        * SAVE_RATE
        * GROSS_MARGIN
        * data["Expected_Spend"]
        - OFFER_COST
    )

    bootstrap_rows = []
    slice_rows = []

    names = {
        "A": "Recency Heuristic",
        "B": "Churn Only",
        "C": "Expected Value"
    }

    for cutoff, group in data.groupby("Cutoff_Date"):

        group = group.copy()

        boot = bootstrap_profit(
            group,
            n_iterations=1000,
            seed=42
        )

        for policy in ["A", "B", "C"]:

            bootstrap_rows.append({
                "Cutoff": cutoff,
                "Policy": names[policy],
                "Mean_Profit": boot[policy].mean(),
                "Lower_95_CI": boot[policy].quantile(0.025),
                "Upper_95_CI": boot[policy].quantile(0.975),
                "Positive_Profit_Percent":
                    (boot[policy] > 0).mean() * 100
            })

        selected = select_customers(
            group, "C", BUDGET_PERCENT
        )

        group["Targeted"] = group[
            "Customer ID"
        ].isin(selected["Customer ID"])

        for column in [
            "Customer_Type",
            "Purchase_Type",
            "Geography"
        ]:

            for segment, subset in group.groupby(column):

                slice_rows.append({
                    "Cutoff": cutoff,
                    "Category": column,
                    "Segment": segment,
                    **evaluate_segment(subset)
                })

    pd.DataFrame(bootstrap_rows).to_csv(
        results / "bootstrap_results.csv",
        index=False
    )

    pd.DataFrame(slice_rows).to_csv(
        results / "customer_slice_audit.csv",
        index=False
    )

    latest = data[
        data["Cutoff_Date"] == data["Cutoff_Date"].max()
    ]

    targets = select_customers(
        latest, "C", BUDGET_PERCENT
    )

    grid = pd.DataFrame(
        index=range(5, 51, 5),
        columns=range(10, 61, 5),
        dtype=float
    )

    for save in grid.index:

        for margin in grid.columns:

            grid.loc[save, margin] = (
                targets["Churn"]
                * (save / 100)
                * (margin / 100)
                * targets["Expected_Spend"]
                - OFFER_COST
            ).sum()

    grid.to_csv(
        results / "profit_sensitivity.csv"
    )

    print("Stretch analysis completed successfully")


if __name__ == "__main__":
    main()
