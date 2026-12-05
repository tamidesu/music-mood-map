"""Data drift checks: Population Stability Index and the Kolmogorov-Smirnov test."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_MODERATE = 0.10
PSI_MAJOR = 0.25


def population_stability_index(reference, current, bins=10):
    """PSI of one numeric feature, with bin edges taken from reference quantiles."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, edges)[0] / len(reference)
    actual = np.histogram(current, edges)[0] / len(current)
    expected = np.clip(expected, 1e-4, None)
    actual = np.clip(actual, 1e-4, None)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def drift_report(reference, current, features):
    rows = []
    for feature in features:
        psi = population_stability_index(reference[feature], current[feature])
        test = ks_2samp(reference[feature], current[feature])
        status = "major" if psi >= PSI_MAJOR else "moderate" if psi >= PSI_MODERATE else "stable"
        rows.append({"feature": feature, "PSI": psi, "KS_statistic": test.statistic,
                     "KS_p_value": test.pvalue, "status": status})
    return pd.DataFrame(rows).set_index("feature").sort_values("PSI", ascending=False)
