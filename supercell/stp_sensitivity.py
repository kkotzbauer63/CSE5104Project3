"""Check fixed-layer STP across environmental cutoffs and report groups."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import read_soundings
from .diagnostics import HIGH_SHEAR_LIMIT, LOW_CAPE_LIMIT, STP_THRESHOLD, fixed_layer_stp


CAPE_LIMITS = (250.0, LOW_CAPE_LIMIT, 750.0)
SHEAR_LIMITS = (15.0, HIGH_SHEAR_LIMIT, 21.0)
STP_THRESHOLDS = (0.5, STP_THRESHOLD, 1.5, 2.0)


def stp_strata(observations):
    valid = observations.dropna(subset=["fixed_layer_stp"])
    yield "all", None, None, valid
    valid_environment = valid.dropna(subset=["mlcape", "bwd06"])
    for cape_limit, shear_limit in product(CAPE_LIMITS, SHEAR_LIMITS):
        selected = valid_environment["mlcape"].le(cape_limit) & valid_environment["bwd06"].ge(shear_limit)
        yield "high shear and low CAPE", cape_limit, shear_limit, valid_environment.loc[selected]
        yield "remaining", cape_limit, shear_limit, valid_environment.loc[~selected]


def evaluate_stp_sensitivity(observations):
    """Compare F/EF2–5 soundings with each comparison group in each stratum."""
    discrimination, threshold_rates = [], []
    for stratum, cape_limit, shear_limit, group in stp_strata(observations):
        significant = group["significant_tornado_report"]
        tornado = group["tornado_report"]
        positive = group.loc[significant, "fixed_layer_stp"]
        comparisons = {
            "all other reports": ~significant,
            "F/EF0–1 tornado reports": tornado & ~significant,
            "hail/wind reports only": ~tornado,
        }
        for label, mask in comparisons.items():
            comparison = group.loc[mask, "fixed_layer_stp"]
            record = dict(
                stratum=stratum, mlcape_limit_jkg=cape_limit, bwd_min_ms=shear_limit,
                comparison_group=label, n_significant=len(positive), n_comparison=len(comparison),
            )
            auc = np.nan
            if len(positive) and len(comparison):
                outcomes = np.repeat([True, False], [len(positive), len(comparison)])
                scores = pd.concat([positive, comparison])
                auc = roc_auc_score(outcomes, scores)
            discrimination.append(dict(**record, roc_auc=auc))

            for threshold in STP_THRESHOLDS:
                positive_above = positive.ge(threshold)
                comparison_above = comparison.ge(threshold)
                threshold_rates.append(dict(
                    **record, stp_threshold=threshold,
                    significant_at_or_above=int(positive_above.sum()),
                    comparison_at_or_above=int(comparison_above.sum()),
                    significant_at_or_above_fraction=positive_above.mean(),
                    comparison_at_or_above_fraction=comparison_above.mean(),
                ))
    return pd.DataFrame(discrimination), pd.DataFrame(threshold_rates)


def run_stp_sensitivity(source, output):
    observations = read_soundings(source)
    observations["fixed_layer_stp"] = fixed_layer_stp(observations)
    discrimination, rates = evaluate_stp_sensitivity(observations)
    output.mkdir(parents=True, exist_ok=True)
    discrimination.to_csv(output / "discrimination.csv", index=False)
    rates.to_csv(output / "threshold_rates.csv", index=False)
    print(f"STP sensitivity results written to {output}")
