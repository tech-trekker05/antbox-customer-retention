# RetailIQ — Customer Churn Prediction and Retention Optimization

### AntBox Data Scientist Intern | Take-Home Assignment

A customer retention analytics project that combines transaction
data cleaning, leakage-free temporal backtesting, machine learning
and budget-constrained profitability optimization.

## 1. Executive Summary

The objective is to identify customers at risk of churn and
allocate a limited retention budget to maximize financial returns.

The analysis uses more than one million transaction records from
the UCI Online Retail II dataset.

### Key Results

| Business Metric | Result |
|---|---:|
| Original transaction records | 1,067,371 |
| Clean transaction records | 809,491 |
| Unique customers | 5,939 |
| Reconciled net revenue | £16,343,669.04 |
| Prediction horizon | 90 days |
| Temporal cutoffs | 6 |
| Out-of-time test windows | 3 |
| Best targeting policy | Expected Value |
| Total simulated net profit | $9,687.98 |
| Overall simulated ROI | 123.02% |

## 2. Business Recommendation

I recommend adopting the Expected Value targeting policy,
which prioritizes customers using both predicted churn
probability and financial value.

Across three out-of-time test windows, this policy generated
approximately $9,688 in simulated net profit, with campaign
ROIs ranging from 100% to 146.5%.

The largest uncertainty is the assumed 25% save rate, so a
randomized pilot campaign should validate incremental
profitability before full-scale deployment.

## 3. Dataset

**Source:** UCI Online Retail II

- Period: December 2009 to December 2011
- Original records: 1,067,371
- Industry: Online retail
- Currency: GBP

[Official Dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

The pipeline downloads the original dataset automatically
when a local copy is unavailable.

## 4. Data Cleaning and Quality Assurance

The cleaning pipeline preserves an audit trail of all
excluded transactions and their revenue impact.

| Cleaning Stage | Remaining Rows | Rows Removed |
|---|---:|---:|
| Original dataset | 1,067,371 | 0 |
| Worksheet overlap removed | 1,044,848 | 22,523 |
| Missing customer IDs removed | 809,561 | 235,287 |
| Invalid transactions removed | 809,491 | 70 |
| Final dataset | 809,491 | 0 |

### Revenue Reconciliation

| Metric | Revenue |
|---|---:|
| Original revenue | £19,287,250.57 |
| Excluded revenue | £2,943,581.53 |
| Final net revenue | £16,343,669.04 |
| Unexplained difference | £0.00 |

### Handling Data Quality Challenges

- **Missing Customer IDs:** Excluded from customer-level
  modelling because individual purchase histories cannot
  be established reliably.

- **Cancellations:** C-prefixed invoices and negative quantities
  are treated as credits at their recorded timestamps.

- **Overlapping worksheets:** Cross-sheet duplicates are
  removed while preserving repeated transaction lines
  within each worksheet.

- **Wholesale customers:** High-value customers are retained.
  Logarithmic transformations reduce the influence of
  extreme monetary values during model fitting.

- **Multiple countries:** A single profile is maintained per
  customer ID using the latest purchase country and a
  multiple-country indicator.

- **Seasonality:** Historical Q4 purchase share is included
  as a feature. Multiple temporal test windows are evaluated.

[Data Quality Report](results/data_quality_report.csv)

[Clean Customer Table](results/clean_customer_table.csv)

## 5. Leakage-Free Backtesting

### Customer eligibility

An active customer has made at least one qualifying purchase
during the 90 days immediately preceding the prediction cutoff.

Both single-order and repeat customers are included.

### Churn Definition

A customer is labelled as churned when no qualifying purchase
occurs during the following 90 days.

| Cutoff | Purpose | Active Customers | Churn Rate |
|---|---|---:|---:|
| June 2010 | Training | 2,023 | 44.19% |
| September 2010 | Training | 1,936 | 31.30% |
| December 2010 | Calibration | 2,877 | 57.94% |
| March 2011 | Testing | 1,682 | 43.28% |
| June 2011 | Testing | 1,959 | 43.54% |
| September 2011 | Testing | 1,923 | 31.88% |

### Leakage Prevention

- All customer features use transactions strictly before
  the prediction cutoff.
- Future transactions are used only for outcome labelling.
- Prediction horizons do not overlap.
- Preprocessing is fitted exclusively on training data.
- Customer IDs are excluded from the model inputs.
- Future transactions are removed and customer features
  are recalculated to verify exact equality.
- Automated tests cover future transaction changes,
  late cancellations and prediction horizon boundaries.

### Late Cancellation Example

A purchase recorded on August 25 contributes to the
September 1 customer history.

If the cancellation arrives on September 10, the credit
becomes observable only from that date onward.

The earlier feature snapshot remains unchanged. Purchase
frequency measures orders placed, while net spending
accounts for credits recorded by the cutoff.

## 6. Feature Engineering

The predictive model uses 12 features covering:

- Purchase recency
- Historical and recent purchase frequency
- Recent net spending
- Customer tenure
- Average order value
- Historical return value
- Single-order customer indicator
- Geographic behaviour
- Wholesale purchasing proxy
- Q4 purchasing behaviour

Monetary and frequency features are log-transformed where
appropriate. Original monetary values are retained for
profitability calculations.

## 7. Machine Learning

### Models Evaluated

1. Recency-based logistic regression baseline
2. Regularized multivariate logistic regression
3. Platt-scaled logistic regression

The primary model uses standardized features and L2
regularization.

### Out-of-Time Performance

| Window | Model | PR-AUC | ROC-AUC | Brier |
|---|---|---:|---:|---:|
| March 2011 | Baseline | 0.5579 | 0.6235 | 0.2370 |
| March 2011 | Logistic | 0.6734 | 0.7659 | 0.2341 |
| June 2011 | Baseline | 0.5433 | 0.6169 | 0.2397 |
| June 2011 | Logistic | 0.6563 | 0.7486 | 0.2533 |
| September 2011 | Baseline | 0.3938 | 0.5956 | 0.2155 |
| September 2011 | Logistic | 0.4885 | 0.7071 | 0.2190 |

The multivariate model achieved higher PR-AUC and ROC-AUC
across all three test windows.

The recency baseline achieved lower Brier scores in June
and September, indicating better probability accuracy in
those windows.

PR-AUC is reported using average precision.

### Reliability Diagram

![Model Reliability](results/reliability_chart.png)

## 8. Budget-Constrained Retention Optimization

### Business Assumptions

| Parameter | Value |
|---|---:|
| Customer contact budget | 10% |
| Offer cost | $15 |
| Gross margin | 30% |
| Save rate | 25% |
| Expected spending | Previous 90-day net spend |

The original prices are recorded in GBP. For consistency
with the assignment defaults, one recorded pound is treated
as one scenario dollar without currency conversion.

### Expected Net Value

```text
Expected Value =
P(Churn) × Save Rate × Gross Margin × Expected Spend − Cost
```

### Targeting Policies

| Policy | Selection Rule |
|---|---|
| A – Recency | Longest time since last purchase |
| B – Churn Only | Highest predicted churn probability |
| C – Expected Value | Highest positive expected net value |

The original logistic regression probabilities are used
for the primary policy comparison.

Customers are ranked before observing future outcomes.

Simulated profit is calculated by replacing the predicted
probability with the observed churn indicator after the
target list is finalized.

### Profitability Results

| Window | Recency | Churn Only | Expected Value |
|---|---:|---:|---:|
| March 2011 | -$193.01 | -$846.12 | $2,973.06 |
| June 2011 | -$35.42 | -$147.56 | $4,284.74 |
| September 2011 | -$1,445.75 | -$1,296.85 | $2,430.18 |
| Total | -$1,674.17 | -$2,290.53 | $9,687.98 |

![Policy Comparison](results/policy_comparison.png)

### Key Business Finding

In September 2011, the Expected Value policy selected
162 customers from an allowance of 192.

This avoided $450 of expenditure on customers with
non-positive expected value.

The policy generated approximately $2,430 in simulated
net profit at a campaign cost of $2,430.

## 9. Stretch Objectives

### 9.1 Probability Calibration

Platt scaling was fitted using the December 2010
calibration window.

Expected Calibration Error and Brier scores are evaluated
before and after calibration on all three test windows.

![Probability Calibration](results/platt_calibration.png)

[Calibration Metrics](results/calibration_results.csv)

### 9.2 Bootstrap Confidence Intervals

Customer-level bootstrap resampling was performed
using 1,000 iterations per test window.

All three targeting policies were recalculated for
each bootstrap sample.

The 2.5th and 97.5th percentiles provide the estimated
95% profit intervals.

![Bootstrap Intervals](results/bootstrap_confidence_intervals.png)

[Bootstrap Results](results/bootstrap_results.csv)

### 9.3 Break-Even Sensitivity Analysis

The September customer list was held fixed while varying
save rates and gross margins.

| Metric | Value |
|---|---:|
| Break-even save rate at 30% margin | 12.50% |
| Break-even margin at 25% save rate | 15.00% |
| Assumed save rate | 25.00% |
| Assumed gross margin | 30.00% |

![Break-Even Heatmap](results/break_even_heatmap.png)

### 9.4 Customer Segment Audit

Performance was evaluated across wholesale and retail,
single-order and repeat, and UK and international customers.

| Segment | Churn Rate | ROC-AUC |
|---|---:|---:|
| Retail | 32.2% | 0.703 |
| Wholesale | 5.0% | 0.947 |
| Repeat customers | 29.0% | 0.699 |
| Single-order customers | 53.9% | 0.576 |
| International | 28.8% | 0.671 |
| UK | 32.2% | 0.713 |

Single-order customers displayed the highest churn rate
and weakest predictive discrimination.

Wholesale performance should be interpreted cautiously
because of the small segment size.

![Customer Slice Audit](results/customer_slice_audit.png)

## 10. Interactive Dashboard

The Streamlit application provides:

- Interactive budget adjustment
- Offer cost adjustment
- Save rate and gross margin controls
- Three selectable test windows
- Live policy profitability comparison
- ROI calculations
- Individual customer lookup
- Target or Skip recommendations
- Downloadable campaign targeting list

Precomputed predictions are used to support fast loading.

## 11. Repository Structure

| Directory | Purpose |
|---|---|
| app/ | Streamlit dashboard |
| src/ | Reproducible analytical pipeline |
| data/ | Precomputed dashboard predictions |
| results/ | Evaluation reports and visualizations |
| tests/ | Automated validation and leakage tests |

## 12. Reproducibility

Python 3.12 is recommended.

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the main pipeline

```bash
python -m src.main
```

### Run stretch analysis

```bash
python -m src.stretch
```

### Execute automated tests

```bash
python -m pytest tests/ -v
```

### Launch the dashboard

```bash
streamlit run app/app.py
```

The raw dataset is downloaded automatically when running
the main pipeline for the first time.

The included charts were generated during the Colab
analysis. The Python scripts reproduce the underlying
analytical tables and dashboard predictions.

## 13. Limitations and Future Improvements

- Churn is defined using 90-day inactivity and may include
  customers who return after the prediction horizon.
- The assumed 25% save rate has not been experimentally
  validated.
- Historical spending is a proxy for future customer value.
- Seasonal shifts may affect probability calibration.
- Anonymous transactions cannot support individual
  customer-level prediction.
- Bootstrap intervals exclude uncertainty about the true
  campaign response rate.
- A randomized retention experiment is recommended to
  estimate incremental business impact.

## 14. Technology Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib,
Seaborn, Plotly, Streamlit and Pytest.

## 15. Data Attribution

Chen, D. (2012). Online Retail II.
UCI Machine Learning Repository.

https://doi.org/10.24432/C5CG6D

License: Creative Commons Attribution 4.0 International.

The dataset was cleaned, transformed, aggregated and used
to generate customer-level predictions.

AI assistance was used during implementation, analysis
and documentation.
