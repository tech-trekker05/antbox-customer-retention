
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="RetailIQ | Retention Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load precomputed predictions

@st.cache_data
def load_data():

    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "dashboard_data.csv"
    )

    df = pd.read_csv(path)

    df["Cutoff_Date"] = pd.to_datetime(
        df["Cutoff_Date"]
    )

    return df


data = load_data()

# Dashboard heading

st.title("📊 RetailIQ")

st.subheader("Customer Retention Intelligence")

st.caption(
    "Online Retail II | Predictive Analytics | "
    "90-Day Customer Churn Backtesting"
)

# Sidebar controls

st.sidebar.title("Campaign Settings")

dates = sorted(
    data["Cutoff_Date"].unique(),
    reverse=True
)

cutoff = st.sidebar.selectbox(
    "Test Window",
    dates,
    format_func=lambda x: pd.Timestamp(x).strftime(
        "%B %Y"
    )
)

budget = st.sidebar.slider(
    "Customer Budget (%)",
    0, 100, 10
)

cost = st.sidebar.slider(
    "Offer Cost ($)",
    0, 100, 15
)

margin = st.sidebar.slider(
    "Gross Margin (%)",
    0, 100, 30
) / 100

save_rate = st.sidebar.slider(
    "Save Rate (%)",
    0, 100, 25
) / 100

st.sidebar.divider()

st.sidebar.caption(
    "Adjust assumptions to simulate different "
    "retention campaigns."
)

# Filter selected test window

df = data[
    data["Cutoff_Date"] == cutoff
].copy()

max_targets = int(len(df) * budget / 100)

# Calculate expected value dynamically

df["Expected_Value"] = (
    df["Model_Probability"]
    * save_rate
    * margin
    * df["Spend_90"]
    - cost
)

df["Simulated_Profit"] = (
    df["Churn"]
    * save_rate
    * margin
    * df["Spend_90"]
    - cost
)

# Customer targeting policies

policy_a = df.sort_values(
    ["Recency", "Customer ID"],
    ascending=[False, True]
).head(max_targets)

policy_b = df.sort_values(
    ["Model_Probability", "Customer ID"],
    ascending=[False, True]
).head(max_targets)

policy_c = df[
    df["Expected_Value"] > 0
].sort_values(
    ["Expected_Value", "Customer ID"],
    ascending=[False, True]
).head(max_targets)

# Evaluate policies

def evaluate_policy(name, selected):

    total_cost = len(selected) * cost

    profit = selected["Simulated_Profit"].sum()

    roi = (
        profit / total_cost * 100
        if total_cost > 0 else np.nan
    )

    return {
        "Policy": name,
        "Customers": len(selected),
        "Cost": total_cost,
        "Net Profit": profit,
        "ROI (%)": roi
    }


results = pd.DataFrame([

    evaluate_policy(
        "A - Recency", policy_a
    ),

    evaluate_policy(
        "B - Churn Only", policy_b
    ),

    evaluate_policy(
        "C - Expected Value", policy_c
    )

])

# KPI section

st.divider()

st.subheader("Campaign Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Active Customers",
    f"{len(df):,}"
)

col2.metric(
    "Observed Churn",
    f"{df['Churn'].mean():.2%}"
)

col3.metric(
    "Policy C Targets",
    f"{len(policy_c):,}"
)

col4.metric(
    "Policy C Net Profit",
    f"${policy_c['Simulated_Profit'].sum():,.2f}"
)

st.divider()

# Business performance comparison

st.subheader("Retention Policy Comparison")

left, right = st.columns([1.2, 1])

with left:

    fig = px.bar(
        results,
        x="Policy",
        y="Net Profit",
        color="Policy",
        text_auto=".2f",
        color_discrete_sequence=[
            "#E76F51",
            "#E9C46A",
            "#2A9D8F"
        ],
        title="Simulated Net Profit by Policy"
    )

    fig.update_layout(
        showlegend=False,
        height=400,
        yaxis_title="Net Profit ($)",
        xaxis_title=""
    )

    fig.add_hline(
        y=0,
        line_color="gray"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with right:

    st.markdown("#### Financial Performance")

    st.dataframe(
        results.style.format({
            "Cost": "${:,.2f}",
            "Net Profit": "${:,.2f}",
            "ROI (%)": "{:.2f}%"
        }, na_rep="N/A"),
        hide_index=True,
        use_container_width=True
    )

    best = results.loc[
        results["Net Profit"].idxmax()
    ]

    if best["Net Profit"] > 0:

        st.success(
            f"Best simulated policy: {best['Policy']}"
        )

        st.metric(
            "Best Simulated Net Profit",
            f"${best['Net Profit']:,.2f}"
        )

    else:

        st.warning(
            "No policy produces positive simulated "
            "profit under these assumptions."
        )

# Customer lookup

st.divider()

st.subheader("🔍 Customer Intelligence")

customer_id = st.selectbox(
    "Search Customer ID",
    sorted(df["Customer ID"].unique())
)

customer = df[
    df["Customer ID"] == customer_id
].iloc[0]

is_targeted = customer_id in set(
    policy_c["Customer ID"]
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Churn Probability",
    f"{customer['Model_Probability']:.2%}"
)

col2.metric(
    "90-Day Spending",
    f"${customer['Spend_90']:,.2f}"
)

col3.metric(
    "Expected Net Value",
    f"${customer['Expected_Value']:,.2f}"
)

col4.metric(
    "Days Since Purchase",
    int(customer["Recency"])
)

if is_targeted:

    st.success(
        "✅ TARGET — Positive expected value "
        "and within campaign budget."
    )

elif customer["Expected_Value"] <= 0:

    st.error(
        "SKIP — Expected return does not cover "
        "the offer cost."
    )

else:

    st.warning(
        "SKIP — Positive expected value but "
        "outside the available budget."
    )

# Customer information

with st.expander("Customer Profile"):

    st.write(
        "Customer Type:",
        customer["Customer_Type"]
    )

    st.write(
        "Purchase Behaviour:",
        customer["Purchase_Type"]
    )

    st.write(
        "Geography:",
        customer["Geography"]
    )

    st.write(
        "Historical Purchases:",
        int(customer["Frequency"])
    )

# Download target list

st.divider()

st.subheader("Campaign Target List")

target_list = policy_c[[
    "Customer ID",
    "Model_Probability",
    "Spend_90",
    "Expected_Value"
]]

st.download_button(
    label="Download Target Customers",
    data=target_list.to_csv(index=False),
    file_name="target_customers.csv",
    mime="text/csv"
)

# Methodology

with st.expander("Methodology and Limitations"):

    st.markdown("""
    **Churn definition**

    No purchase during the following 90 days.

    **Expected net value**

    Churn probability × Save rate × Gross margin
    × Previous 90-day spend − Offer cost.

    **Policy evaluation**

    Targeting uses historical information and
    predicted probabilities. Simulated profit
    uses observed future churn outcomes.

    **Limitations**

    The assumed save rate has not been validated
    through a real retention experiment.

    Recorded GBP amounts are treated numerically
    as scenario dollars without currency conversion.
    """)

st.caption(
    "Data source: Chen, D. (2012), "
    "[UCI Online Retail II]"
    "(https://doi.org/10.24432/C5CG6D) | "
    "CC BY 4.0"
)
