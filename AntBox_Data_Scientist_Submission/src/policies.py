import pandas as pd
import numpy as np

BUDGET_PERCENT = 0.10
OFFER_COST = 15
GROSS_MARGIN = 0.30
SAVE_RATE = 0.25

def select_customers(data, policy, budget_percent=0.10):

    budget = int(len(data) * budget_percent)

    if policy == 'A':

        selected = data.sort_values(
            ['Recency', 'Customer ID'],
            ascending=[False, True]
        ).head(budget)

    elif policy == 'B':

        selected = data.sort_values(
            ['Model_Probability', 'Customer ID'],
            ascending=[False, True]
        ).head(budget)

    elif policy == 'C':

        positive_customers = data[
            data['Expected_Value'] > 0
        ]

        selected = positive_customers.sort_values(
            ['Expected_Value', 'Customer ID'],
            ascending=[False, True]
        ).head(budget)

    else:

        raise ValueError("Invalid policy")

    return selected.copy()


def evaluate_policy(data, policy):

    selected = select_customers(
        data,
        policy,
        BUDGET_PERCENT
    )

    targeted = len(selected)

    total_cost = targeted * OFFER_COST

    churners_targeted = selected['Churn'].sum()

    expected_profit = selected['Expected_Value'].sum()

    simulated_profit = selected['Simulated_Profit'].sum()

    roi = (
        simulated_profit / total_cost * 100
        if total_cost > 0 else np.nan
    )

    return {
        'Customers_Targeted': targeted,
        'Actual_Churners_Targeted': churners_targeted,
        'Total_Cost': total_cost,
        'Expected_Profit': expected_profit,
        'Net_Profit': simulated_profit,
        'ROI_Percent': roi
    }


def bootstrap_profit(data, n_iterations=1000, seed=42):

    rng = np.random.default_rng(seed)

    n = len(data)
    budget = int(n * BUDGET_PERCENT)

    customer_ids = data['Customer ID'].to_numpy()

    recency = data['Recency'].to_numpy()

    probability = data['Model_Probability'].to_numpy()

    expected_value = data['Expected_Value'].to_numpy()

    profit = data['Simulated_Profit'].to_numpy()

    bootstrap_results = []

    for i in range(n_iterations):

        indices = rng.integers(0, n, size=n)

        result = {}

        for policy, score in [
            ('A', recency),
            ('B', probability),
            ('C', expected_value)
        ]:

            ranked = indices[
                np.lexsort((
                    customer_ids[indices],
                    -score[indices]
                ))
            ]

            if policy == 'C':
                ranked = ranked[
                    expected_value[ranked] > 0
                ]

            selected = ranked[:budget]

            result[policy] = profit[selected].sum()

        bootstrap_results.append(result)

    return pd.DataFrame(bootstrap_results)
