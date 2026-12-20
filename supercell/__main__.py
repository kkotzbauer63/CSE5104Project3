"""Command-line entry point for the Part B workflow."""

import argparse
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform

from .data import DATA_PATH, DATA_URL, FEATURES, fetch_data, preprocess, read_soundings, sha256


LOGGER = logging.getLogger("supercell")


def run_analysis(source, output, seed, sample_size, sweep):
    from threadpoolctl import threadpool_limits

    from .benchmark import NEIGHBOR_COUNTS, benchmark, evaluation_sample
    from .diagnostics import fixed_layer_stp, inspect_neighbors, inspect_stp, save_figures

    observations = read_soundings(source)
    matrix, feature_names, audit = preprocess(observations)
    sample = evaluation_sample(len(observations), sample_size, seed)
    LOGGER.info("Loaded %d soundings and %d processed features", *matrix.shape)
    with threadpool_limits(limits=1):
        metrics, loadings, embeddings, scores = benchmark(
            matrix, feature_names, seed=seed, sample=sample, sweep=sweep,
        )

    observations["fixed_layer_stp"] = fixed_layer_stp(observations)
    overlaps, failures = inspect_neighbors(observations, matrix, sample, scores)
    stp_summary, stp_examples = inspect_stp(observations)
    coordinates = observations.copy()
    for method, embedding in embeddings.items():
        coordinates[[f"{method.lower()}_1", f"{method.lower()}_2"]] = embedding

    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "benchmark_metrics": metrics,
        "feature_audit": audit,
        "component_loadings": loadings,
        "embeddings": coordinates,
        "neighborhood_overlap": overlaps,
        "neighborhood_failure_cases": failures,
        "fixed_stp_summary": stp_summary,
        "fixed_stp_examples": stp_examples,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    save_figures(output, observations, embeddings, failures)
    manifest = {
        "dataset_url": DATA_URL,
        "input_file": str(source),
        "input_sha256": sha256(source),
        "analysis": "exploratory in-sample comparison",
        "soundings": len(observations),
        "source_features": list(FEATURES),
        "processed_features": feature_names,
        "significant_tornado_reports": int(observations["significant_tornado_report"].sum()),
        "seed": seed,
        "metric_sample_size": len(sample),
        "metric_neighbor_counts": NEIGHBOR_COUNTS,
        "sweep": sweep,
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
                "umap-learn", "numba", "pynndescent", "llvmlite", "threadpoolctl",
            )
        },
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(metrics.loc[metrics["primary"] & metrics["k"].eq(15),
                      ["method", "trustworthiness", "neighbor_preservation", "fit_seconds"]].to_string(index=False))
    print(f"Results written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Verify and extract the published NetCDF release.")
    download.add_argument("--archive", type=Path, help="Use a locally downloaded Figshare archive.")
    download.add_argument("--data", type=Path, default=DATA_PATH, help="Destination NetCDF path.")
    run = commands.add_parser("run", help="Compare PCA, NMF, and UMAP and inspect failures.")
    run.add_argument("--sweep", action="store_true", help="Also evaluate the UMAP grid and 5D/10D embeddings.")
    audit = commands.add_parser("vorticity-audit", help="Audit vorticity and compare 2D embeddings without it.")
    swap = commands.add_parser(
        "matched-feature-swap", help="Compare matched fixed and effective kinematic inputs and overlay STP.",
    )
    matched_sensitivity = commands.add_parser(
        "matched-sensitivity", help="Omit redundant 0–1 km shear and test a matched parcel swap.",
    )
    for command, output in (
        (run, "results"),
        (audit, "results/vorticity_audit"),
        (swap, "results/matched_feature_swap"),
        (matched_sensitivity, "results/matched_sensitivity"),
    ):
        command.add_argument("--data", type=Path, default=DATA_PATH, help="Input NetCDF path.")
        command.add_argument("--output", type=Path, default=Path(output), help="Output directory.")
    for command in (run, audit):
        command.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
        command.add_argument("--sample-size", type=int, default=2500, help="Soundings in metric sample (default: 2500).")
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")
    LOGGER.setLevel(logging.INFO)
    try:
        if args.command == "download":
            fetch_data(args.data, args.archive)
            print(f"Verified dataset at {args.data}")
        else:
            if args.command in ("run", "vorticity-audit"):
                if not 0 <= args.seed < 2**32:
                    parser.error("--seed must be between 0 and 4294967295.")
            if not args.data.is_file():
                parser.error(f"Data file not found: {args.data}. Run 'python -m supercell download' first.")
            if args.command == "run":
                run_analysis(args.data, args.output, args.seed, args.sample_size, args.sweep)
            elif args.command == "vorticity-audit":
                from .vorticity_review import run_vorticity_audit

                run_vorticity_audit(args.data, args.output, args.seed, args.sample_size)
            elif args.command == "matched-feature-swap":
                from .matched_feature_swap import run_matched_feature_swap

                run_matched_feature_swap(args.data, args.output)
            else:
                from .matched_sensitivity import run_matched_sensitivity

                run_matched_sensitivity(args.data, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
