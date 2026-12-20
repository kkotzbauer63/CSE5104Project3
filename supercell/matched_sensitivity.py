"""Test redundant low-level shear and parcel inputs on the existing matched cohort."""

import json
import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

from .benchmark import INSPECTION_K, NEIGHBOR_COUNTS, benchmark, nearest_order, reference_ranks, score_neighbors
from .data import sha256
from .diagnostics import inspect_umap_failures, plot_umap_failures
from .effective_stp import MAP_SEED, plot_disagreement
from .matched_feature_swap import (
    BACKGROUND, EFFECTIVE_PAIR, FIXED_PAIR, SWAPPED_COLUMNS, load_matched_cases, matched_inputs, matched_sample,
    neighbor_report_mix, plot_report_groups,
)


LOGGER = logging.getLogger(__name__)
MIXED = ("ml100_cape", "ml100_cin", "ml100_lcl")
SURFACE = ("sb_cape", "sb_cin", "sb_lcl")
OMIT = "bwd01"


def fit_variants(experiment, inputs, sample, reports, reference):
    """Score each fit against its own inputs and the experiment's shared background."""
    benchmark_rows, report_rows, neighbors, maps = [], [], {}, {}
    for setting, (matrices, columns) in inputs.items():
        for variant, matrix in matrices.items():
            LOGGER.info("Fitting %s / %s / %s", experiment, setting, variant)
            metrics, _, embeddings, scores = benchmark(matrix, columns, seed=MAP_SEED, sample=sample, sweep=False)
            maps[setting, variant] = embeddings
            raw = nearest_order(matrix[sample])[:, :max(NEIGHBOR_COUNTS)].copy()
            space_neighbors = {"input_space": raw, **{method: score.closest for method, score in scores.items()}}
            shared_scores = []
            for method, score in scores.items():
                shared_scores.extend(dict(method=method, **row) for row in score_neighbors(reference, score.closest).summary)
            shared = pd.DataFrame(shared_scores).rename(columns={
                "trustworthiness": "trustworthiness_common_background",
                "neighbor_preservation": "neighbor_preservation_common_background",
            })
            benchmark_rows.append(metrics.merge(shared, on=["method", "k"], validate="one_to_one").assign(
                experiment=experiment, setting=setting, input_variant=variant, fitted_columns=len(columns),
            ))
            for space, order in space_neighbors.items():
                neighbors[setting, variant, space] = order
                report_rows.extend(dict(experiment=experiment, setting=setting, **row) for row in
                                   neighbor_report_mix(order, reports, variant, space))

    before, after = inputs
    overlap = []
    for (setting, variant, space), first in neighbors.items():
        if setting != before:
            continue
        second = neighbors[after, variant, space]
        fractions = [len(np.intersect1d(left, right, assume_unique=True)) / INSPECTION_K
                     for left, right in zip(first[:, :INSPECTION_K], second[:, :INSPECTION_K], strict=True)]
        overlap.append(dict(experiment=experiment, first=before, second=after, input_variant=variant,
                            representation=space, k=INSPECTION_K, mean_shared_neighbor_fraction=np.mean(fractions)))
    return pd.concat(benchmark_rows, ignore_index=True), pd.DataFrame(report_rows), pd.DataFrame(overlap), maps


def run_matched_sensitivity(source, output):
    cases = load_matched_cases(source)
    positions, baseline, original_scaler = matched_inputs(cases)
    eligible = cases.iloc[positions].reset_index(drop=True)
    sample, _ = matched_sample(len(cases), positions)
    reports = eligible.iloc[sample]["report_group"].to_numpy()

    original_columns = [*BACKGROUND, *SWAPPED_COLUMNS]
    keep = np.array([name != OMIT for name in original_columns])
    columns = [name for name in original_columns if name != OMIT]
    reduced = {variant: matrix[:, keep] for variant, matrix in baseline.items()}
    common = [columns.index(name) for name in BACKGROUND if name != OMIT]
    ablation = {"with_bwd01": (baseline, original_columns), "without_bwd01": (reduced, columns)}

    # For the parcel contrast, pool the three comparable parcel ranges and freeze all other columns.
    parcel_cols = [columns.index(name) for name in MIXED]
    parcel_raw = {"mixed_layer": eligible[list(MIXED)].to_numpy(), "surface_based": eligible[list(SURFACE)].to_numpy()}
    if not all(np.isfinite(values).all() for values in parcel_raw.values()):
        raise ValueError("A parcel-swap input is missing on the matched cohort.")
    parcel_scaler = MinMaxScaler().fit(np.concatenate(list(parcel_raw.values()), axis=0))
    parcel_inputs = {}
    for setting, values in parcel_raw.items():
        replacement = parcel_scaler.transform(values)
        matrices = {variant: matrix.copy() for variant, matrix in reduced.items()}
        for matrix in matrices.values():
            matrix[:, parcel_cols] = replacement
        names = list(columns)
        if setting == "surface_based":
            for index, name in zip(parcel_cols, SURFACE, strict=True):
                names[index] = name
        parcel_inputs[setting] = matrices, names

    audit_fields = ["sounding_id", "report_group", "hslc", "eil_status", "mlcape", "stp_fixed", "stp_eff",
                    *(name for name in BACKGROUND if name != OMIT), *FIXED_PAIR, *EFFECTIVE_PAIR]
    audit_cases = eligible.iloc[sample][audit_fields]
    audit_tables, failure_tables = [], []
    with threadpool_limits(limits=1):
        fixed_sample = reduced["fixed_inputs"][sample]
        baseline_reference = reference_ranks(fixed_sample[:, common])
        geometry, groups, overlap, maps = fit_variants("bwd01_ablation", ablation, sample, reports, baseline_reference)
        parcel_reference = reference_ranks(fixed_sample[:, [index for index in common if index not in parcel_cols]])
        parcel_geometry, parcel_groups, parcel_overlap, _ = fit_variants(
            "parcel_swap", parcel_inputs, sample, reports, parcel_reference,
        )
        for variant, matrix in reduced.items():
            embedding = maps["without_bwd01", variant]["UMAP"]
            audit, failures = inspect_umap_failures(audit_cases, matrix[sample], embedding[sample])
            audit_tables.append(audit.assign(input_variant=variant))
            failure_tables.append(failures.assign(input_variant=variant))

    output.mkdir(parents=True, exist_ok=True)
    failures = pd.concat(failure_tables, ignore_index=True)
    plot_umap_failures(output / "umap_neighbor_failures.pdf", failures.loc[failures["input_variant"].eq("effective_inputs")],
                       len(sample))
    without_bwd01_maps = {variant: maps["without_bwd01", variant] for variant in reduced}
    plot_report_groups(output, eligible, without_bwd01_maps,
                       title="Report groups on 2D maps without 0–1 km bulk wind difference")
    plot_disagreement(output, eligible, without_bwd01_maps["effective_inputs"],
                      title="Fixed and effective STP on the 13-column effective-input maps")
    coordinate_columns = ["sounding_id", "report_group", "hslc", "eil_status", "stp_fixed", "stp_eff", "stp_agreement"]
    coordinates = eligible[coordinate_columns].copy()
    for variant, method_maps in without_bwd01_maps.items():
        for method, values in method_maps.items():
            coordinates[[f"{variant}_{method.lower()}_1", f"{variant}_{method.lower()}_2"]] = values
    tables = {
        "benchmark_metrics": pd.concat((geometry, parcel_geometry), ignore_index=True),
        "report_group_neighbors": pd.concat((groups, parcel_groups), ignore_index=True),
        "before_after_neighbor_overlap": pd.concat((overlap, parcel_overlap), ignore_index=True),
        "evaluation_sample": eligible.iloc[sample][["sounding_id"]],
        "fit_sample": eligible[["sounding_id"]],
        "map_coordinates": coordinates,
        "umap_neighborhood_audit": pd.concat(audit_tables, ignore_index=True),
        "umap_failure_cases": failures,
        "ablation_scaling": pd.DataFrame(dict(column=original_columns, pooled_min=original_scaler.data_min_,
                                              pooled_max=original_scaler.data_max_, retained=keep)),
        "parcel_scaling": pd.DataFrame(dict(mixed_column=MIXED, surface_column=SURFACE,
                                            pooled_min=parcel_scaler.data_min_, pooled_max=parcel_scaler.data_max_)),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    manifest = dict(input_sha256=sha256(source), seed=MAP_SEED, fitted_soundings=len(eligible),
                    evaluation_size=len(sample), omitted_column=OMIT, retained_columns=columns,
                    ablation_reference=[columns[i] for i in common],
                    parcel_reference=[columns[i] for i in common if i not in parcel_cols],
                    parcel_mixed_columns=MIXED, parcel_surface_columns=SURFACE)
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Matched feature sensitivity results written to {output}")
