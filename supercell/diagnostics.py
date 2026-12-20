"""Inspect neighborhood failures and overlay the fixed-layer tornado index."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .benchmark import INSPECTION_K, nearest_order, reference_ranks


REPORT_COLORS = {
    "Hail/wind reports only": "#60768a",
    "F/EF0–1 tornado report": "#147d8d",
    "F/EF2–5 tornado report": "#ac352c",
}
CASE_FIELDS = ["sounding_id", "date_utc", "hour_utc", "report_group", "tornado_rating",
               "fixed_layer_stp", "mlcape", "bwd06", "srh01", "mllcl", "mlcin"]
STP_THRESHOLD = 1.0
LOW_CAPE_LIMIT = 500.0
HIGH_SHEAR_LIMIT = 18.0


def fixed_layer_stp(observations):
    """Compute the four-term fixed-layer formulation documented by MetPy."""
    lcl_factor = ((2000 - observations["sblcl"]) / 1000).clip(0, 1)
    shear = observations["bwd06"]
    shear_factor = shear.clip(upper=30).where(shear.ge(12.5) | shear.isna(), 0) / 20
    return (observations["sbcape"] / 1500) * lcl_factor * (observations["srh01"] / 150) * shear_factor


# Part B: Error or failure-mode inspection
def inspect_neighbors(observations, matrix, sample, scores):
    """Find weak UMAP neighborhoods and give concrete sounding comparisons."""
    sample_observations = observations.iloc[sample]
    overlaps = sample_observations[["sounding_id"]].reset_index(drop=True)
    for method, method_scores in scores.items():
        overlaps[f"{method.lower()}_overlap"] = method_scores.overlap_at_inspection_k
    overlaps["k"] = INSPECTION_K
    overlaps["best_baseline_overlap"] = overlaps[["pca_overlap", "nmf_overlap"]].max(axis=1)
    weak_points = overlaps.sort_values(
        ["umap_overlap", "best_baseline_overlap", "sounding_id"], ascending=[True, False, True],
    ).head(3)

    sampled_matrix = matrix[sample]
    records = []
    for number, (point, case) in enumerate(weak_points.iterrows(), start=1):
        distances = np.linalg.norm(sampled_matrix - sampled_matrix[point], axis=1)
        ordered = np.argsort(distances, kind="stable")
        original_neighbors = ordered[ordered != point]
        ranks = np.zeros(len(sample), dtype=int)
        ranks[original_neighbors] = np.arange(1, len(sample))
        umap_neighbors = scores["UMAP"].closest[point, :INSPECTION_K]
        furthest_in_input = umap_neighbors[ranks[umap_neighbors].argmax()]
        examples = [
            ("anchor", point),
            ("nearest in atmospheric features", original_neighbors[0]),
            ("UMAP neighbor furthest in atmospheric features", furthest_in_input),
        ]
        for role, index in examples:
            umap_rank = np.flatnonzero(umap_neighbors == index)
            records.append(
                dict(case=number, role=role, anchor_id=int(case["sounding_id"]),
                     input_neighbor_rank=int(ranks[index]) if index != point else None,
                     umap_neighbor_rank=int(umap_rank[0]) + 1 if umap_rank.size else None,
                     scaled_input_distance=distances[index],
                     umap_overlap=case["umap_overlap"], pca_overlap=case["pca_overlap"],
                     nmf_overlap=case["nmf_overlap"], **sample_observations.iloc[index][CASE_FIELDS].to_dict())
            )
    return overlaps, pd.DataFrame(records)


def inspect_umap_failures(cases, matrix, embedding):
    """Rank sampled UMAP anchors by retention, then by the trustworthiness penalty."""
    k = INSPECTION_K
    input_ranks = reference_ranks(matrix)
    map_order = nearest_order(embedding)
    map_neighbors = map_order[:, :k]
    neighbor_ranks = np.take_along_axis(input_ranks, map_neighbors, axis=1)
    audit = pd.DataFrame({
        "sounding_id": cases["sounding_id"].to_numpy(),
        "k": k,
        "retained_neighbors": (neighbor_ranks <= k).sum(axis=1),
        "rank_penalty": np.maximum(neighbor_ranks - k, 0).sum(axis=1),
    })
    worst = audit.sort_values(["retained_neighbors", "rank_penalty", "sounding_id"],
                              ascending=[True, False, True]).head(3)
    details = []
    for number, (anchor, scores) in enumerate(worst.iterrows(), start=1):
        furthest = neighbor_ranks[anchor].argmax()
        for role, point in (
            ("anchor", anchor),
            ("nearest in input space", input_ranks[anchor].argmin()),
            ("UMAP neighbor furthest in input space", map_neighbors[anchor, furthest]),
        ):
            details.append(dict(
                case=number, role=role, anchor_id=scores["sounding_id"], k=k,
                retained_neighbors=scores["retained_neighbors"], rank_penalty=scores["rank_penalty"],
                input_neighbor_rank=input_ranks[anchor, point] if point != anchor else None,
                umap_neighbor_rank=np.flatnonzero(map_order[anchor] == point)[0] + 1 if point != anchor else None,
                scaled_input_distance=np.linalg.norm(matrix[anchor] - matrix[point]),
                **cases.iloc[point].to_dict(),
            ))
    return audit, pd.DataFrame(details)


def plot_umap_failures(destination, details, sample_size):
    """Show how far the selected map neighbors rank in the 13-column input space."""
    close = details.loc[details["role"].eq("nearest in input space")]
    far = details.loc[details["role"].eq("UMAP neighbor furthest in input space")]
    k = far["k"].iat[0]
    y = np.arange(len(far))
    ink, muted = "#142631", "#425966"
    fig, axis = plt.subplots(figsize=(3.85, 2.25))
    fig.subplots_adjust(left=0.26, right=0.99, top=0.70, bottom=0.21)
    fig.text(0.26, 0.97, "UMAP neighbor failures", fontsize=11.5, weight="bold", va="top", color=ink)
    fig.text(0.26, 0.86, "13 columns · effective kinematics", fontsize=9, va="top", color=muted)
    axis.hlines(y, close["input_neighbor_rank"], far["input_neighbor_rank"], color="#c5d5dc", linewidth=3)
    axis.scatter(close["input_neighbor_rank"], y, color="#195971", s=46, zorder=3, label="Input #1")
    axis.scatter(far["input_neighbor_rank"], y, color="#b4542e", s=42, marker="s", zorder=3, label="UMAP neighbor")
    for row, rank, map_rank in zip(y, far["input_neighbor_rank"], far["umap_neighbor_rank"], strict=True):
        axis.annotate(f"#{rank:,.0f} (map #{map_rank:.0f})", (rank, row), xytext=(-6, -6),
                      textcoords="offset points", ha="right", va="top", fontsize=8.3, color=ink)
    labels = [f"ID {row.anchor_id}\n({row.retained_neighbors}/{k} kept)" for row in far.itertuples()]
    axis.set_yticks(y, labels)
    axis.set_xticks(np.arange(0, sample_size - 1, 500))
    axis.set(xlim=(-70, sample_size - 1 + 40), ylim=(len(y) - 0.46, -0.45),
             xlabel=f"Input rank among {sample_size - 1:,} other soundings")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False,
                fontsize=8, handletextpad=0.35, borderaxespad=0)
    axis.tick_params(labelsize=8.5, colors=muted)
    axis.tick_params(axis="y", length=0)
    axis.xaxis.label.set(size=8.7, color=muted)
    axis.grid(axis="x", color="#e7eef1", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    for name in ("bottom", "left"):
        axis.spines[name].set_color("#cad8dd")
    fig.savefig(destination)
    plt.close(fig)


def inspect_stp(observations):
    """Describe STP discrimination and threshold exceptions in predefined strata."""
    valid = observations.dropna(subset=["fixed_layer_stp"])
    valid_environment = valid.dropna(subset=["mlcape", "bwd06"])
    high_shear_low_cape = valid_environment["mlcape"].le(LOW_CAPE_LIMIT) & valid_environment["bwd06"].ge(HIGH_SHEAR_LIMIT)
    strata = {
        "all soundings with STP": valid,
        "high shear and low CAPE": valid_environment.loc[high_shear_low_cape],
        "remaining soundings with CAPE and shear": valid_environment.loc[~high_shear_low_cape],
    }
    rows = []
    for name, group in strata.items():
        outcome = group["significant_tornado_report"]
        above = group["fixed_layer_stp"].ge(STP_THRESHOLD)
        positives, other = int(outcome.sum()), int((~outcome).sum())
        rows.append(
            dict(group=name, soundings=len(group), significant_tornado_reports=positives,
                 other_reports=other, fixed_stp_threshold=STP_THRESHOLD,
                 roc_auc=roc_auc_score(outcome, group["fixed_layer_stp"]) if positives and other else np.nan,
                 significant_reports_below_threshold=int((outcome & ~above).sum()),
                 other_reports_at_or_above_threshold=int((~outcome & above).sum()),
                 significant_reports_at_or_above_threshold_fraction=above[outcome].mean(),
                 other_reports_at_or_above_threshold_fraction=above[~outcome].mean())
        )

    cases = []
    for name, group in list(strata.items())[1:]:
        outcome = group["significant_tornado_report"]
        above = group["fixed_layer_stp"].ge(STP_THRESHOLD)
        for description, mask, ascending in [
            ("F/EF2–5 report below threshold", outcome & ~above, True),
            ("other report at or above threshold", ~outcome & above, False),
        ]:
            selected = group.loc[mask, CASE_FIELDS].sort_values(
                ["fixed_layer_stp", "sounding_id"], ascending=[ascending, True],
            ).head(3)
            cases.append(selected.assign(group=name, example=description))
    return pd.DataFrame(rows), pd.concat(cases, ignore_index=True)


def report_scatter(axis, embedding, observations):
    for label, color in REPORT_COLORS.items():
        mask = observations["report_group"].eq(label).to_numpy()
        axis.scatter(*embedding[mask].T, s=5, c=color, alpha=0.45, linewidths=0, label=label)


def label_embedding(axis, method):
    axis.set(xlabel=f"{method} dimension 1", ylabel=f"{method} dimension 2")


def save_figures(output, observations, embeddings, failures):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for axis, (method, embedding) in zip(axes, embeddings.items(), strict=True):
        report_scatter(axis, embedding, observations)
        axis.set_title(method)
        label_embedding(axis, method)
    axes[-1].legend(loc="best", fontsize=8, markerscale=2)
    figure.suptitle("Severe weather reports across the three embeddings")
    figure.savefig(output / "embedding_comparison.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    embedding = embeddings["UMAP"]
    report_scatter(axes[0, 0], embedding, observations)
    axes[0, 0].set_title("Reported hazards and tornado ratings")
    axes[0, 0].legend(loc="best", fontsize=8, markerscale=2)
    anchor_ids = failures.loc[failures["role"].eq("anchor"), "sounding_id"]
    for number, sounding_id in enumerate(anchor_ids, start=1):
        position = np.flatnonzero(observations["sounding_id"].to_numpy() == sounding_id)[0]
        x, y = embedding[position]
        axes[0, 0].scatter(x, y, facecolors="none", edgecolors="black", s=60, linewidths=1)
        axes[0, 0].annotate(str(number), (x, y), xytext=(5, 5), textcoords="offset points")
    for axis, (column, title, units) in zip(
        axes.flat[1:],
        [("fixed_layer_stp", "Fixed-layer STP", "unitless"),
         ("mlcape", "Mixed-layer CAPE", "J/kg"),
         ("srh01", "0–1 km storm-relative helicity", "m²/s²")],
        strict=True,
    ):
        values = observations[column].to_numpy()
        known = np.isfinite(values)
        axis.scatter(*embedding[~known].T, s=5, c="lightgray", linewidths=0)
        colors = axis.scatter(*embedding[known].T, c=values[known], cmap="viridis", s=5, linewidths=0)
        figure.colorbar(colors, ax=axis, label=units, shrink=0.87)
        axis.set_title(title)
    for axis in axes.flat:
        label_embedding(axis, "UMAP")
    figure.suptitle("Atmospheric conditions and report groups on the same UMAP embedding")
    figure.savefig(output / "umap_overlays.png", dpi=160)
    plt.close(figure)
