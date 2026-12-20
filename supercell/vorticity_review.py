"""Compare 2D geometry and STP overlays after auditing streamwise vorticity."""

import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from .benchmark import INSPECTION_K, benchmark, evaluation_sample, nearest_order, reference_ranks, score_embedding
from .data import FEATURES, preprocess, read_soundings, sha256
from .diagnostics import HIGH_SHEAR_LIMIT, LOW_CAPE_LIMIT, STP_THRESHOLD, fixed_layer_stp
from .vorticity import VORTICITY_FIELDS, plot_vorticity, reconstruct_vorticity, summarize_vorticity


LOGGER = logging.getLogger(__name__)
NO_VORTICITY = tuple(name for name in FEATURES if name not in VORTICITY_FIELDS)
LOG_FEATURES = (
    "sbcape", "mlcape", "mucape", "sbcin", "mlcin", "mucin", "sblcl", "mllcl", "mulcl", "srh01", "srh03",
)
POCKET_ANCHOR_ID = 4381
POCKET_RADIUS = 0.15


def inspect_pocket(observations, original_embedding, spaces):
    """Inspect the points near the pictured outlier and compare their neighborhoods."""
    anchor = np.flatnonzero(observations["sounding_id"].eq(POCKET_ANCHOR_ID))
    if not anchor.size:
        return pd.DataFrame(), {}
    distance = np.linalg.norm(original_embedding - original_embedding[anchor[0]], axis=1)
    in_pocket = distance <= POCKET_RADIUS
    selected = np.flatnonzero(in_pocket)
    fields = ["sounding_id", "date_utc", "hour_utc", "report_group", "mlcape", "bwd06", "swv01", "swv03",
              "fixed_layer_stp"]
    details = observations.loc[in_pocket, fields].copy()
    details[["umap_1", "umap_2"]] = original_embedding[in_pocket]
    for name, space in spaces.items():
        distances = pairwise_distances(space[in_pocket], space)
        distances[np.arange(len(selected)), selected] = np.inf
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, :INSPECTION_K]
        details[f"{name}_pocket_neighbor_fraction"] = in_pocket[neighbors].mean(axis=1)
    nearest_external = (
        float(pairwise_distances(original_embedding[in_pocket], original_embedding[~in_pocket]).min())
        if not in_pocket.all() else None
    )
    summary = dict(anchor_sounding_id=POCKET_ANCHOR_ID, selection_radius=POCKET_RADIUS,
                   points=len(selected), nearest_external_2d_distance=nearest_external)
    return details, summary


def stp_overlay(output, observations, inputs, embeddings):
    """Show matched STP groups and score their local concentration within HSLC."""
    import matplotlib.pyplot as plt

    hslc = (observations["mlcape"].le(LOW_CAPE_LIMIT) & observations["bwd06"].ge(HIGH_SHEAR_LIMIT)).to_numpy()
    significant = observations["significant_tornado_report"].to_numpy()
    stp = observations["fixed_layer_stp"]
    below = hslc & significant & stp.lt(STP_THRESHOLD).to_numpy()
    above = hslc & significant & stp.ge(STP_THRESHOLD).to_numpy()
    groups = (
        ("Other environments", ~hslc, "#a3aab4", ".", 5, 0.20),
        ("HSLC · other reports", hslc & ~significant, "#546879", ".", 8, 0.35),
        ("HSLC · F/EF2–5 · STP ≥ 1", above, "#15798b", "o", 15, 0.87),
        ("HSLC · F/EF2–5 · STP < 1", below, "#ad482c", "^", 19, 0.90),
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained")
    for axis, method in zip(axes, ("PCA", "UMAP"), strict=True):
        embedding = embeddings[method]
        for label, mask, color, marker, size, alpha in groups:
            axis.scatter(*embedding[mask].T, label=f"{label} ({mask.sum():,})", c=color,
                         marker=marker, s=size, alpha=alpha, linewidths=0)
        axis.set(title=method, xlabel=f"{method} dimension 1", ylabel=f"{method} dimension 2", aspect="equal")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=2, loc="outside lower center", markerscale=1.7, frameon=False)
    figure.suptitle("Fixed-layer STP in high-shear, low-CAPE soundings\n2D fits omit both archived vorticity variables")
    figure.savefig(output / "matched_stp_overlay.png", dpi=165)
    plt.close(figure)

    # Use the same HSLC cohort for both methods and the input-space comparison.
    target = below[hslc]
    k = min(INSPECTION_K, max(0, len(target) - 1))
    rows = []
    for name, space in {"atmospheric inputs": inputs, "PCA": embeddings["PCA"], "UMAP": embeddings["UMAP"]}.items():
        concentration = np.nan
        if k and target.any():
            neighbors = nearest_order(space[hslc])[:, :k]
            concentration = target[neighbors[target]].mean()
        rows.append(dict(space=name, hslc_soundings=int(hslc.sum()), focal_soundings=int(below.sum()),
                         significant_at_or_above=int(above.sum()), k=k,
                         mean_focal_neighbor_fraction=concentration,
                         random_neighbor_fraction=(target.sum() - 1) / (len(target) - 1)
                         if k and target.any() else np.nan))
    return pd.DataFrame(rows)


def run_vorticity_audit(source, output, seed, sample_size):
    observations = read_soundings(source)
    sample = evaluation_sample(len(observations), sample_size, seed)
    observations["fixed_layer_stp"] = fixed_layer_stp(observations)
    values, metadata = reconstruct_vorticity(source, observations)
    comparisons, quantiles = summarize_vorticity(values)
    output.mkdir(parents=True, exist_ok=True)

    inputs = {
        "full": preprocess(observations),
        "no_vorticity": preprocess(observations, NO_VORTICITY),
        "no_vorticity_log": preprocess(observations, NO_VORTICITY, log_features=LOG_FEATURES),
    }
    benchmark_tables, embeddings = [], {}
    with threadpool_limits(limits=1):
        reference = reference_ranks(inputs["no_vorticity"][0][sample])
        for name, (matrix, features, _) in inputs.items():
            LOGGER.info("Benchmarking 2D embeddings using %s", name)
            metrics, _, embeddings[name], _ = benchmark(
                matrix, features, seed=seed, sample=sample, sweep=False,
                ranks=reference if name == "no_vorticity" else None,
            )
            shared = []
            for method, embedding in embeddings[name].items():
                for row in score_embedding(reference, embedding[sample]).summary:
                    shared.append(dict(method=method, **row))
            fixed_scores = pd.DataFrame(shared).rename(columns={
                "trustworthiness": "trustworthiness_fixed_reference",
                "neighbor_preservation": "neighbor_preservation_fixed_reference",
            })
            benchmark_tables.append(metrics.merge(fixed_scores, on=["method", "k"], validate="one_to_one")
                                    .assign(input_variant=name, fitted_features=len(features)))

        original = embeddings["full"]["UMAP"]
        pocket, pocket_summary = inspect_pocket(observations, original, {
            "full_input": inputs["full"][0], "full_umap": original,
            "no_vorticity_umap": embeddings["no_vorticity"]["UMAP"],
        })

    plot_vorticity(output / "vorticity_distributions_and_reconstruction.png", values)
    overlays = stp_overlay(output, observations, inputs["no_vorticity"][0], embeddings["no_vorticity"])
    tables = {
        "vorticity_pairs": values,
        "reconstruction_summary": comparisons,
        "vorticity_quantiles": quantiles,
        "benchmark_metrics": pd.concat(benchmark_tables, ignore_index=True),
        "evaluation_sample": observations.iloc[sample][["sounding_id"]],
        "pictured_pocket": pocket,
        "hslc_neighborhoods": overlays,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "netcdf_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    manifest = dict(
        input_sha256=sha256(source), soundings=len(observations), sample_size=len(sample), seed=seed,
        feature_names={name: value[1] for name, value in inputs.items()},
        log1p_columns=list(LOG_FEATURES), fixed_reference="no_vorticity",
        overlay_input="no_vorticity", pictured_pocket=pocket_summary,
    )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Vorticity audit and comparisons written to {output}")
