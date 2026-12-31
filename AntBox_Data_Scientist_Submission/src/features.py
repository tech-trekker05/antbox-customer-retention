import pandas as pd
import numpy as np

def create_features(data, cutoff):

    cutoff = pd.Timestamp(cutoff)

    # Historical transactions only
    history = data[
        data['InvoiceDate'] < cutoff
    ].copy()

    history = history.sort_values(
        'InvoiceDate', kind='stable'
    )

    # Separate purchases and cancellations
    purchases = history[
        ~history['IsCancellation']
    ].copy()

    cancellations = history[
        history['IsCancellation']
    ].copy()

    # Previous 90 days
    recent = history[
        history['InvoiceDate'] >=
        cutoff - pd.Timedelta(days=90)
    ].copy()

    recent_sales = recent[
        ~recent['IsCancellation']
    ].copy()

    # Identify active customers
    active_ids = recent_sales['Customer ID'].unique()

    # Customer-level aggregation
    features = purchases.groupby('Customer ID').agg(
        First_Purchase=('InvoiceDate', 'min'),
        Last_Purchase=('InvoiceDate', 'max'),
        Frequency=('Invoice', 'nunique'),
        Gross_Revenue=('Revenue', 'sum'),
        Country=('Country', 'last'),
        Country_Count=('Country', 'nunique')
    )

    # Retain active customers only
    features = features.loc[
        features.index.isin(active_ids)
    ].copy()

    # Recency
    features['Recency'] = (
        cutoff -
        features['Last_Purchase'].dt.normalize()
    ).dt.days

    # Customer tenure
    features['Tenure'] = (
        cutoff -
        features['First_Purchase'].dt.normalize()
    ).dt.days

    # Recent purchase frequency
    features['Frequency_90'] = (
        recent_sales.groupby('Customer ID')['Invoice']
        .nunique()
    )

    # Recent net revenue including cancellations
    features['Net_Spend_90'] = (
        recent.groupby('Customer ID')['Revenue']
        .sum()
    )

    # Non-negative expected spending
    features['Spend_90'] = (
        features['Net_Spend_90'].clip(lower=0)
    )

    # Average order value
    features['Average_Order_Value'] = (
        features['Gross_Revenue'] /
        features['Frequency']
    )

    # Historical return value
    features['Return_Value'] = (
        cancellations.groupby('Customer ID')['Revenue']
        .sum()
        .abs()
    )

    features['Return_Value'] = (
        features['Return_Value'].fillna(0)
    )

    # Return rate
    features['Return_Rate'] = (
        features['Return_Value'] /
        features['Gross_Revenue']
    )

    # Single-order customer indicator
    features['Single_Order'] = (
        features['Frequency'] == 1
    ).astype(int)

    # Geographic indicators
    features['International'] = (
        features['Country'] != 'United Kingdom'
    ).astype(int)

    features['Multi_Country'] = (
        features['Country_Count'] > 1
    ).astype(int)

    # Wholesale proxy using historical active customers
    threshold = features['Spend_90'].quantile(0.99)

    features['Wholesale'] = (
        features['Spend_90'] >= threshold
    ).astype(int)

    # Seasonal purchasing behaviour
    purchases['Is_Q4'] = (
        purchases['InvoiceDate'].dt.month >= 10
    ).astype(int)

    features['Q4_Share'] = (
        purchases.groupby('Customer ID')['Is_Q4']
        .mean()
    )

    # Log transformations for skewed features
    features['Log_Spend_90'] = np.log1p(
        features['Spend_90']
    )

    features['Log_Frequency'] = np.log1p(
        features['Frequency']
    )

    features['Log_AOV'] = np.log1p(
        features['Average_Order_Value']
    )

    features['Log_Return_Value'] = np.log1p(
        features['Return_Value']
    )

    # Store prediction cutoff
    features['Cutoff_Date'] = cutoff

    return features.reset_index()


def create_target(data, cutoff, customer_ids):

    cutoff = pd.Timestamp(cutoff)

    future = data[
        (data['InvoiceDate'] >= cutoff) &
        (data['InvoiceDate'] <
         cutoff + pd.Timedelta(days=90)) &
        (~data['IsCancellation'])
    ]

    future_buyers = future['Customer ID'].unique()

    target = pd.DataFrame({
        'Customer ID': customer_ids
    })

    target['Churn'] = (
        ~target['Customer ID'].isin(future_buyers)
    ).astype(int)

    return target
