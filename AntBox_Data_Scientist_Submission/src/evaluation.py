import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

def evaluate_model(y_true, y_prob):

    return {
        'PR_AUC': average_precision_score(
            y_true, y_prob
        ),
        'ROC_AUC': roc_auc_score(
            y_true, y_prob
        ),
        'Brier_Score': brier_score_loss(
            y_true, y_prob
        )
    }


def calculate_ece(y_true, y_prob, n_bins=10):

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    bin_edges = np.linspace(0, 1, n_bins + 1)

    bin_ids = np.digitize(
        y_prob,
        bin_edges[1:-1]
    )

    ece = 0.0

    for i in range(n_bins):

        mask = bin_ids == i

        if mask.sum() > 0:

            actual_rate = y_true[mask].mean()

            predicted_rate = y_prob[mask].mean()

            weight = mask.sum() / len(y_true)

            ece += weight * abs(
                actual_rate - predicted_rate
            )

    return ece
