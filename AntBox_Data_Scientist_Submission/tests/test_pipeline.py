
import pandas as pd
import numpy as np

from src.features import create_features, create_target
from src.policies import select_customers


def sample_data():

    return pd.DataFrame({

        "Customer ID": [
            10001, 10001, 10002, 10002, 10003
        ],

        "Invoice": [
            "A1", "C1", "A2", "A3", "A4"
        ],

        "InvoiceDate": pd.to_datetime([
            "2011-08-20",
            "2011-09-10",
            "2011-08-15",
            "2011-09-20",
            "2011-09-25"
        ]),

        "Revenue": [
            500.0, -500.0, 300.0, 200.0, 100.0
        ],

        "IsCancellation": [
            False, True, False, False, False
        ],

        "Country": [
            "United Kingdom",
            "United Kingdom",
            "France",
            "France",
            "Germany"
        ]
    })


def test_future_data_removal():

    data = sample_data()

    cutoff = pd.Timestamp("2011-09-01")

    original = create_features(data, cutoff)

    past = data[data["InvoiceDate"] < cutoff]

    recalculated = create_features(past, cutoff)

    pd.testing.assert_frame_equal(
        original, recalculated,
        check_exact=True
    )


def test_future_data_modification():

    data = sample_data()

    cutoff = pd.Timestamp("2011-09-01")

    original = create_features(data, cutoff)

    modified = data.copy()

    modified.loc[
        modified["InvoiceDate"] >= cutoff,
        "Revenue"
    ] = 999999

    updated = create_features(modified, cutoff)

    pd.testing.assert_frame_equal(
        original, updated,
        check_exact=True
    )


def test_active_customers():

    data = sample_data()

    features = create_features(
        data, "2011-09-01"
    )

    assert len(features) == 2

    assert 10003 not in features[
        "Customer ID"
    ].values


def test_churn_labels():

    data = sample_data()

    labels = create_target(
        data,
        "2011-09-01",
        [10001, 10002]
    )

    labels = labels.set_index("Customer ID")

    assert labels.loc[10001, "Churn"] == 1

    assert labels.loc[10002, "Churn"] == 0


def test_prediction_horizon_boundary():

    cutoff = pd.Timestamp("2011-09-01")

    data = sample_data().iloc[:2].copy()

    data["Customer ID"] = [10001, 10002]

    data["IsCancellation"] = False

    data["InvoiceDate"] = [
        cutoff,
        cutoff + pd.Timedelta(days=90)
    ]

    labels = create_target(
        data, cutoff, [10001, 10002]
    )

    assert labels["Churn"].tolist() == [0, 1]


def test_non_overlapping_windows():

    cutoffs = pd.to_datetime([
        "2010-06-01",
        "2010-09-01",
        "2010-12-01",
        "2011-03-01",
        "2011-06-01",
        "2011-09-01"
    ])

    for a, b in zip(cutoffs, cutoffs[1:]):

        assert a + pd.Timedelta(days=90) <= b


def test_budget_constraints():

    data = pd.DataFrame({

        "Customer ID": range(100),

        "Recency": range(100),

        "Model_Probability": np.linspace(
            0, 1, 100
        ),

        "Expected_Value": np.linspace(
            -50, 50, 100
        )
    })

    for policy in ["A", "B", "C"]:

        selected = select_customers(
            data, policy, 0.10
        )

        assert len(selected) <= 10


def test_positive_expected_value():

    data = pd.DataFrame({

        "Customer ID": [1, 2, 3, 4],

        "Expected_Value": [-10, 0, 25, 50]
    })

    selected = select_customers(
        data, "C", 1.0
    )

    assert len(selected) == 2

    assert (selected["Expected_Value"] > 0).all()


def test_targeting_ignores_future_labels():

    data = pd.DataFrame({

        "Customer ID": range(10),

        "Recency": range(10),

        "Model_Probability": np.linspace(
            0, 1, 10
        ),

        "Expected_Value": np.arange(10),

        "Churn": [0, 1] * 5
    })

    modified = data.copy()

    modified["Churn"] = 1 - modified["Churn"]

    for policy in ["A", "B", "C"]:

        original = select_customers(
            data, policy, 0.5
        )

        updated = select_customers(
            modified, policy, 0.5
        )

        assert original["Customer ID"].tolist() == (
            updated["Customer ID"].tolist()
        )
