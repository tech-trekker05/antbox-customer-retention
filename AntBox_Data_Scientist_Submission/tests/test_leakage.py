import pandas as pd
import numpy as np
from src.features import create_features

def test_late_cancellation():

    test_data = pd.DataFrame({
        'Customer ID': [10001, 10001],
        'Invoice': ['A100', 'C100'],
        'InvoiceDate': pd.to_datetime([
            '2011-08-25',
            '2011-09-10'
        ]),
        'Revenue': [500.0, -500.0],
        'IsCancellation': [False, True],
        'Country': ['United Kingdom', 'United Kingdom']
    })

    before = create_features(
        test_data,
        '2011-09-01'
    )

    after = create_features(
        test_data,
        '2011-09-15'
    )

    assert before['Spend_90'].iloc[0] == 500

    assert before['Return_Value'].iloc[0] == 0

    assert after['Spend_90'].iloc[0] == 0

    assert after['Return_Value'].iloc[0] == 500

    print("✅ Late cancellation unit test passed")


def check_no_future_leakage(data, cutoff):

    cutoff = pd.Timestamp(cutoff)

    # Features using the complete dataset
    original_features = create_features(
        data, cutoff
    ).sort_values(
        'Customer ID'
    ).reset_index(drop=True)

    # Remove all future transactions
    past_only = data[
        data['InvoiceDate'] < cutoff
    ].copy()

    # Recalculate features
    past_features = create_features(
        past_only, cutoff
    ).sort_values(
        'Customer ID'
    ).reset_index(drop=True)

    # Compare every feature
    pd.testing.assert_frame_equal(
        original_features,
        past_features,
        check_exact=True
    )

    print(f"✅ Leakage test passed for {cutoff.date()}")
