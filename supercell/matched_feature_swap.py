"""Matched 2D embeddings that differ only in their helicity and shear inputs."""

import json
import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

from .benchmark import (
    INSPECTION_K, NEIGHBOR_COUNTS, benchmark, evaluation_sample, nearest_order, reference_ranks, score_neighbors,
)
from .data import read_soundings, sha256
from .diagnostics import REPORT_COLORS, report_scatter
from .effective_layers import derive_effective_parameters, read_profiles
from .effective_stp import MAP_SEED, compare_scores, plot_disagreement, stp_cases, summarize_disagreement
from .effective_validation import validate_invariants


LOGGER = logging.getLogger(__name__)
BACKGROUND = (
    "ml100_cape", "ml100_cin", "ml100_lcl", "lr03", "srw01", "eil_depth",
    "srh500", "swv_frac_low", "mlcape03", "bwd01", "srw36",
)
FIXED_PAIR = ("srh01", "bwd06")
EFFECTIVE_PAIR = ("esrh", "ebwd")
SWAPPED_COLUMNS = ("helicity_positive", "helicity_negative", "bulk_wind_difference")


def matched_inputs(cases):
    """Fit one pooled min–max scaler on aligned fixed and effective input columns."""
    effective = cases[list(EFFECTIVE_PAIR)].copy()
    # A diagnosed absent EIL gets a zero kinematic contribution in the input matrix.
    # An unresolved shear or an invalid profile keeps its missing values.
    effective.loc[cases["eil_status"].eq("no_eil"), :] = 0.0
    fixed = cases[list(FIXED_PAIR)]
    common = cases[list(BACKGROUND)]
    valid = np.isfinite(pd.concat((common, fixed, effective), axis=1)).all(axis=1).to_numpy()
    positions = np.flatnonzero(valid)
    if not positions.size:
        raise ValueError("No soundings have complete matched embedding inputs.")

    shared_columns = common.iloc[positions].to_numpy()
    unscaled = {}
    for variant, raw in (("fixed_inputs", fixed), ("effective_inputs", effective)):
        helicity, shear = raw.iloc[positions].to_numpy().T
        unscaled[variant] = np.column_stack((shared_columns, np.maximum(helicity, 0), np.maximum(-helicity, 0), shear))
    scaler = MinMaxScaler().fit(np.concatenate(list(unscaled.values()), axis=0))
    return positions, {variant: scaler.transform(matrix) for variant, matrix in unscaled.items()}, scaler


def neighbor_report_mix(neighbors, reports, variant, representation):
    """Describe 15-neighbor report composition conditional on the anchor report."""
    local_reports = reports[neighbors[:, :INSPECTION_K]]
    rows = []
    for origin in REPORT_COLORS:
        anchors = reports == origin
        if not anchors.any():
            continue
        for destination in REPORT_COLORS:
            neighbor_fraction = (local_reports[anchors] == destination).mean()
            background_fraction = (np.count_nonzero(reports == destination) - (origin == destination)) / (len(reports) - 1)
            rows.append(dict(
                input_variant=variant, representation=representation, k=INSPECTION_K, anchor_report=origin,
                neighbor_report=destination, anchors=int(anchors.sum()), mean_neighbor_fraction=neighbor_fraction,
                background_fraction=background_fraction, excess_fraction=neighbor_fraction - background_fraction,
            ))
    return rows


def plot_report_groups(output, cases, embeddings, *, title="Report groups on the matched 2D maps"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8), layout="constrained")
    for row, (variant, fitted) in enumerate(embeddings.items()):
        variant_label = "Fixed kinematics" if variant == "fixed_inputs" else "Effective kinematics"
        for axis, (method, points) in zip(axes[row], fitted.items(), strict=True):
            report_scatter(axis, points, cases)
            axis.set(title=f"{variant_label} · {method}", xlabel="Dimension 1", ylabel="Dimension 2", aspect="equal")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="outside lower center", frameon=False, markerscale=2)
    fig.suptitle(f"{title} · {len(cases):,} soundings")
    fig.savefig(output / "report_group_maps.png", dpi=165)
    plt.close(fig)


def load_matched_cases(source):
    observations = read_soundings(source)
    derived = derive_effective_parameters(observations, read_profiles(source, observations["sounding_id"]))
    validate_invariants(derived)
    return stp_cases(observations, derived).merge(
        observations[["sounding_id", "lr03", "srw01", "srh01"]], on="sounding_id", validate="one_to_one",
    )


def matched_sample(row_count, positions):
    original_sample = evaluation_sample(row_count, 2500, MAP_SEED)
    sample_ids = np.intersect1d(original_sample, positions, assume_unique=True)
    if len(sample_ids) <= 2 * max(NEIGHBOR_COUNTS):
        raise ValueError("Fewer than 101 eligible soundings in the original evaluation sample.")
    return np.searchsorted(positions, sample_ids), len(original_sample)


def run_matched_feature_swap(source, output):
    cases = load_matched_cases(source)
    positions, matrices, scaler = matched_inputs(cases)
    eligible = cases.iloc[positions].reset_index(drop=True)
    sample, original_sample_size = matched_sample(len(cases), positions)
    feature_names = [*BACKGROUND, *SWAPPED_COLUMNS]
    reports = eligible.iloc[sample]["report_group"].to_numpy()
    metrics_tables, mixtures, embeddings, input_neighbors = [], [], {}, {}
    with threadpool_limits(limits=1):
        common_ranks = reference_ranks(matrices["fixed_inputs"][sample, :len(BACKGROUND)])
        for variant, matrix in matrices.items():
            LOGGER.info("Fitting 2D %s on %d matched soundings", variant, len(eligible))
            metrics, _, embeddings[variant], scores = benchmark(
                matrix, feature_names, seed=MAP_SEED, sample=sample, sweep=False,
            )
            raw = nearest_order(matrix[sample])[:, :max(NEIGHBOR_COUNTS)].copy()
            input_neighbors[variant] = raw
            mixtures.extend(neighbor_report_mix(raw, reports, variant, "input_space"))
            shared = []
            for method, result in scores.items():
                mixtures.extend(neighbor_report_mix(result.closest, reports, variant, method))
                shared.extend(dict(method=method, **row) for row in score_neighbors(common_ranks, result.closest).summary)
            common_reference = pd.DataFrame(shared).rename(columns={
                "trustworthiness": "trustworthiness_common_background",
                "neighbor_preservation": "neighbor_preservation_common_background",
            })
            metrics_tables.append(metrics.merge(common_reference, on=["method", "k"], validate="one_to_one")
                                  .assign(input_variant=variant))
        input_agreement = [
            dict(k=k, mean_shared_neighbor_fraction=np.mean([
                len(np.intersect1d(a, b, assume_unique=True)) / k for a, b in zip(
                    input_neighbors["fixed_inputs"][:, :k], input_neighbors["effective_inputs"][:, :k], strict=True,
                )
            ]))
            for k in NEIGHBOR_COUNTS
        ]

    auc, thresholds = compare_scores(eligible, "stp_fixed")
    disagreements, _ = summarize_disagreement(eligible)
    coordinate_columns = ["sounding_id", "report_group", "hslc", "eil_status", "stp_fixed", "stp_eff", "stp_agreement"]
    coordinates = eligible[coordinate_columns].copy()
    for variant, method_maps in embeddings.items():
        for method, values in method_maps.items():
            coordinates[[f"{variant}_{method.lower()}_1", f"{variant}_{method.lower()}_2"]] = values

    output.mkdir(parents=True, exist_ok=True)
    plot_report_groups(output, eligible, embeddings)
    plot_disagreement(output, eligible, embeddings["effective_inputs"],
                      title="Fixed and effective STP on the 14-column effective-input maps")
    tables = {
        "benchmark_metrics": pd.concat(metrics_tables, ignore_index=True),
        "input_neighborhood_agreement": pd.DataFrame(input_agreement),
        "report_group_neighbors": pd.DataFrame(mixtures),
        "evaluation_sample": eligible.iloc[sample][["sounding_id"]],
        "excluded_soundings": cases.loc[~cases.index.isin(positions),
                                       ["sounding_id", "report_group", "hslc", "eil_status", "esrh", "ebwd", "stp_eff_status"]],
        "map_coordinates": coordinates,
        "stp_discrimination": auc,
        "stp_threshold_rates": thresholds,
        "stp_disagreement": disagreements,
        "scaling": pd.DataFrame({"column": feature_names, "pooled_min": scaler.data_min_,
                                 "pooled_max": scaler.data_max_}),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    manifest = dict(
        input_sha256=sha256(source), archive_soundings=len(cases), fitted_soundings=len(eligible),
        evaluation_size=len(sample), original_evaluation_size=original_sample_size, seed=MAP_SEED,
        common_features=BACKGROUND, fixed_pair=FIXED_PAIR, effective_pair=EFFECTIVE_PAIR,
        encoded_columns=feature_names, shared_scaling="one pooled MinMaxScaler for both matrices",
        no_eil_zero_inputs=int(eligible.eil_status.eq("no_eil").sum()), stp_paired_soundings=int(
            eligible[["stp_fixed", "stp_eff"]].notna().all(axis=1).sum(),
        ),
    )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Matched feature-swap and STP results written to {output}")
