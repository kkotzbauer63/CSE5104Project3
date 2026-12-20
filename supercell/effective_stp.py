"""Paired effective- and fixed-layer STP comparison on the established maps."""

from importlib.metadata import version
from itertools import combinations
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .benchmark import PRIMARY_UMAP, fit_reducer
from .data import preprocess, read_soundings, sha256
from .diagnostics import HIGH_SHEAR_LIMIT, LOW_CAPE_LIMIT, STP_THRESHOLD
from .effective_layers import derive_effective_parameters, read_profiles
from .effective_validation import archive_validation, metpy_validation, validate_invariants
from .stp_sensitivity import evaluate_stp_sensitivity, stp_strata
from .vorticity_review import NO_VORTICITY


LOGGER = logging.getLogger(__name__)
MAP_SEED = 42
DISAGREEMENT = ("both_at_least_one", "effective_only", "fixed_only", "both_below_one", "unavailable")


def cached_profiles(source, output, observations, profiles):
    """Reuse only derived profiles from the same source, solver and runtime."""
    folder = Path(__file__).parent
    modules = ("parcels.py", "effective_layers.py", "vorticity.py", "diagnostics.py")
    key = dict(source_sha256=sha256(source), modules={name: sha256(folder / name) for name in modules},
               packages={name: version(name) for name in ("numpy", "numba", "scipy", "pandas")})
    destination = output / "derived_soundings.csv"
    cache_manifest = output / "derived_cache.json"
    if destination.is_file() and cache_manifest.is_file():
        try:
            manifest = json.loads(cache_manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
        if manifest == {"inputs": key, "derived_sha256": sha256(destination)}:
            table = pd.read_csv(destination)
            if table["sounding_id"].equals(observations["sounding_id"]):
                LOGGER.info("Using cached effective-layer parameters")
                return table, key

    LOGGER.info("Deriving parcel and effective-layer parameters for %d soundings", len(observations))
    table = derive_effective_parameters(observations, profiles)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / destination.name
        table.to_csv(staged, index=False)
        manifest = {"inputs": key, "derived_sha256": sha256(staged)}
        manifest_path = Path(temp) / cache_manifest.name
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.replace(destination)
        manifest_path.replace(cache_manifest)
    return table, key


def compare_scores(cases, fixed_field):
    """Score both indices on the intersection of their valid sounding IDs."""
    cohort = cases.dropna(subset=[fixed_field, "stp_eff"])
    fixed_auc, fixed_rates = evaluate_stp_sensitivity(cohort.assign(fixed_layer_stp=cohort[fixed_field]))
    effective_auc, effective_rates = evaluate_stp_sensitivity(cohort.assign(fixed_layer_stp=cohort["stp_eff"]))
    keys = ["stratum", "mlcape_limit_jkg", "bwd_min_ms", "comparison_group", "n_significant", "n_comparison"]
    auc = fixed_auc.merge(effective_auc, on=keys, suffixes=("_fixed", "_effective"), validate="one_to_one")
    auc["roc_auc_difference"] = auc["roc_auc_effective"] - auc["roc_auc_fixed"]
    rates = fixed_rates.merge(effective_rates, on=keys + ["stp_threshold"], suffixes=("_fixed", "_effective"),
                              validate="one_to_one")
    return auc.assign(fixed_source=fixed_field), rates.assign(fixed_source=fixed_field)


def summarize_disagreement(cases):
    """Count statuses and paired cutoff categories over the STP sensitivity strata."""
    rows, statuses = [], []
    for stratum, cape_limit, shear_limit, group in stp_strata(cases.assign(fixed_layer_stp=cases["stp_fixed"])):
        strata = dict(stratum=stratum, mlcape_limit_jkg=cape_limit, bwd_min_ms=shear_limit)
        scopes = [("All report groups", group), *group.groupby("report_group", sort=False)]
        for label, subset in scopes:
            counts = subset["stp_agreement"].value_counts()
            rows.append(dict(
                **strata, report_group=label, soundings=len(subset),
                **{category: int(counts.get(category, 0)) for category in DISAGREEMENT},
            ))
            for status, count in subset["stp_eff_status"].value_counts().items():
                statuses.append(dict(**strata, report_group=label, soundings=len(subset), status=status,
                                     count=count, fraction=count / len(subset)))
    return pd.DataFrame(rows), pd.DataFrame(statuses)


def stp_cases(observations, derived):
    """Join report labels and score each sounding under the fixed HSLC and STP definitions."""
    cases = observations[["sounding_id", "mlcape", "bwd06", "tornado_report", "significant_tornado_report",
                          "report_group"]].merge(derived, on="sounding_id", validate="one_to_one")
    cases["hslc"] = cases["mlcape"].le(LOW_CAPE_LIMIT) & cases["bwd06"].ge(HIGH_SHEAR_LIMIT)
    fixed_above, effective_above = cases["stp_fixed"].ge(STP_THRESHOLD), cases["stp_eff"].ge(STP_THRESHOLD)
    cases["stp_agreement"] = np.select(
        [cases[["stp_fixed", "stp_eff"]].isna().any(axis=1), fixed_above & effective_above,
         effective_above, fixed_above],
        [DISAGREEMENT[4], DISAGREEMENT[0], DISAGREEMENT[1], DISAGREEMENT[2]], default=DISAGREEMENT[3],
    )
    return cases


def diagnostic_correlations(cases):
    features = ("esrh", "ebwd", "eil_base", "eil_depth", "srh500", "swv_frac_low",
                "mlcape03", "lfc_lcl_depth", "bwd01", "srw36", "ml100_cape", "ml100_cin")
    rows = []
    for left, right in combinations(features, 2):
        paired = cases[[left, right]].dropna()
        correlation = paired[left].corr(paired[right])
        rows.append(dict(left=left, right=right, paired=len(paired), pearson_r=correlation, abs_ge_0_8=abs(correlation) >= 0.8))
    return pd.DataFrame(rows)


def established_maps(observations):
    """Regenerate the deterministic 25-feature maps used in the Experiment Card."""
    matrix, features, _ = preprocess(observations, NO_VORTICITY)
    embeddings = {}
    with threadpool_limits(limits=1):
        for settings in (("PCA", 2, None, None), PRIMARY_UMAP):
            _, embedding, _, _ = fit_reducer(matrix, *settings, MAP_SEED)
            embeddings[settings[0]] = embedding
    return embeddings, features


def plot_disagreement(output, cases, embeddings, *, title="Effective and fixed-layer STP on the same PCA and UMAP maps"):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    groups = (
        ("Both ≥ 1", "#167b74", "o"),
        ("Effective only ≥ 1", "#2864a6", "^"),
        ("Fixed only ≥ 1", "#b4542e", "s"),
        ("Both < 1", "#715893", "D"),
        ("Effective score unavailable", "#414b58", "x"),
    )
    fig, axes = plt.subplots(2, len(embeddings), figsize=(5.7 * len(embeddings), 9.3),
                             layout="constrained", squeeze=False)
    significant = cases["significant_tornado_report"].to_numpy()
    visible_groups = list(zip(DISAGREEMENT, groups, strict=True))
    if not cases.loc[significant, "stp_agreement"].eq("unavailable").any():
        visible_groups = visible_groups[:-1]
    for row, (name, focus) in enumerate((
        ("All F/EF2–5", significant),
        ("HSLC F/EF2–5", significant & cases["hslc"].to_numpy()),
    )):
        for axis, (method, embedding) in zip(axes[row], embeddings.items(), strict=True):
            axis.scatter(*embedding[~focus].T, s=2.5, c="#7e8b96", alpha=0.19, linewidths=0)
            for category, (_, color, marker) in visible_groups:
                selected = focus & cases["stp_agreement"].eq(category).to_numpy()
                axis.scatter(*embedding[selected].T, s=16, c=color, marker=marker, alpha=0.76,
                             linewidths=0.8 if marker == "x" else 0)
            axis.set(title=f"{method} · {name} (n={focus.sum():,})",
                     xlabel=f"{method} dimension 1", ylabel=f"{method} dimension 2", aspect="equal")
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=name)
               for _, (name, color, marker) in visible_groups]
    handles.append(Line2D([], [], color="#7e8b96", marker=".", linestyle="none", label="Other soundings"))
    fig.legend(handles=handles, ncols=3, loc="outside lower center", frameon=False)
    fig.suptitle(title + "\n"
                 "Matched threshold of 1 · HSLC uses archived MLCAPE ≤ 500 J/kg and 0–6 km shear ≥ 18 m/s")
    fig.savefig(output / "stp_disagreement_maps.png", dpi=165)
    plt.close(fig)


def run_effective_stp(source, output):
    observations = read_soundings(source)
    profiles = read_profiles(source, observations["sounding_id"])
    output.mkdir(parents=True, exist_ok=True)
    derived, cache_inputs = cached_profiles(source, output, observations, profiles)
    invariants = list(validate_invariants(derived))
    archive_checks = archive_validation(observations, derived)
    cases = stp_cases(observations, derived)
    LOGGER.info("Checking parcel, inflow-layer and wind calculations against MetPy")
    reference_cases, reference_checks = metpy_validation(profiles, derived, cases["hslc"])
    agreement, status = summarize_disagreement(cases)
    auc, thresholds = compare_scores(cases, "stp_fixed")
    profile_auc, profile_thresholds = compare_scores(cases, "stp_fixed_profile")

    LOGGER.info("Reproducing the existing 2D PCA and UMAP maps")
    embeddings, features = established_maps(observations)
    coordinates = cases[["sounding_id", "report_group", "hslc", "stp_fixed", "stp_eff", "stp_eff_status", "stp_agreement"]].copy()
    for method, embedding in embeddings.items():
        coordinates[[f"{method.lower()}_1", f"{method.lower()}_2"]] = embedding
    plot_disagreement(output, cases, embeddings)

    tables = {
        "archive_validation": archive_checks, "metpy_sample": reference_cases, "metpy_validation": reference_checks,
        "stp_discrimination": pd.concat([auc, profile_auc], ignore_index=True),
        "stp_threshold_rates": pd.concat([thresholds, profile_thresholds], ignore_index=True),
        "stp_disagreement": agreement, "stp_eff_status": status, "map_coordinates": coordinates,
        "diagnostic_correlations": diagnostic_correlations(cases),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    manifest = dict(
        cache_inputs=cache_inputs, soundings=len(cases), map_seed=MAP_SEED, map_features=features,
        umap_neighbors=PRIMARY_UMAP[2], umap_min_dist=PRIMARY_UMAP[3], fixed_score="stp_fixed",
        effective_score="stp_eff", hslc_definition="archived MLCAPE <= 500 J/kg and BWD06 >= 18 m/s",
        cutoff=STP_THRESHOLD, metpy_version=version("metpy"), metpy_sample_size=len(reference_cases),
        validated_invariants=invariants,
    )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Effective-layer validation and paired STP results written to {output}")
