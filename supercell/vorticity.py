"""Audit archived vorticity against an independent wind-profile calculation."""

import numpy as np
import pandas as pd
from scipy.io import netcdf_file
from sklearn.preprocessing import minmax_scale


VORTICITY_FIELDS = ("swv01", "swv03")
HELICITY_FIELDS = ("srh01", "srh03")
DEPTHS_METERS = (1000, 3000)


def wind_layer_mean(height, wind, low, high):
    """Height-weighted mean on a grid that includes both layer boundaries."""
    layer = (height >= low) & (height <= high)
    return np.trapezoid(wind[layer], height[layer], axis=0) / (high - low)


def bunkers_relative_winds(height, u, v):
    """Return winds in the estimated Bunkers right-mover frame."""
    if not np.isin((0, 500, 5500, 6000), height).all():
        raise ValueError("Expected Bunkers layer boundaries on the sounding grid.")
    du = wind_layer_mean(height, u, 5500, 6000) - wind_layer_mean(height, u, 0, 500)
    dv = wind_layer_mean(height, v, 5500, 6000) - wind_layer_mean(height, v, 0, 500)
    shear = np.hypot(du, dv)
    shear = np.where(shear > 0, shear, np.nan)
    u_motion = wind_layer_mean(height, u, 0, 6000) + 7.5 * dv / shear
    v_motion = wind_layer_mean(height, v, 0, 6000) - 7.5 * du / shear
    return u - u_motion, v - v_motion


def helicity_increments(u, v, u_relative, v_relative):
    """Integrate horizontal vorticity dotted with storm-relative flow per segment."""
    u_mid = (u_relative[:-1] + u_relative[1:]) / 2
    v_mid = (v_relative[:-1] + v_relative[1:]) / 2
    return v_mid * np.diff(u, axis=0) - u_mid * np.diff(v, axis=0)


def reconstruct_vorticity(source, observations):
    """Use Bunkers right-mover motion and midpoint winds on archived height levels."""
    fields = (*VORTICITY_FIELDS, *HELICITY_FIELDS, "hght", "uwnd", "vwnd")
    with netcdf_file(source, mmap=False, maskandscale=True) as archive:
        metadata = {
            name: {
                key: value.decode("utf-8") if isinstance(value, bytes) else np.asarray(value).tolist()
                for key, value in archive.variables[name]._attributes.items()
            }
            for name in fields
        }
        heights = archive.variables["hght"][:].astype(float)
        grid = heights <= 6000
        height = heights[grid]
        u, v = [archive.variables[name][grid].astype(float) for name in ("uwnd", "vwnd")]

    boundaries = (0, 500, *DEPTHS_METERS, 5500, 6000)
    if not np.isin(boundaries, height).all() or not np.all(np.diff(height) > 0):
        raise ValueError("Expected increasing archived heights with the required layer boundaries.")
    if len(observations) != u.shape[1] or u.shape != v.shape:
        raise ValueError("Wind profiles must align with sounding rows.")

    u_relative, v_relative = bunkers_relative_winds(height, u, v)
    u_mid = (u_relative[:-1] + u_relative[1:]) / 2
    v_mid = (v_relative[:-1] + v_relative[1:]) / 2
    helicity_increment = helicity_increments(u, v, u_relative, v_relative)
    speed = np.hypot(u_mid, v_mid)
    streamwise_increment = helicity_increment / np.where(speed > 0, speed, np.nan)

    values = observations[["sounding_id", *VORTICITY_FIELDS, *HELICITY_FIELDS]].copy()
    for depth, swv, srh in zip(DEPTHS_METERS, VORTICITY_FIELDS, HELICITY_FIELDS, strict=True):
        layer = height[1:] <= depth
        values[f"{swv}_reconstructed"] = streamwise_increment[layer].sum(axis=0) / depth
        values[f"{srh}_reconstructed"] = helicity_increment[layer].sum(axis=0)
    return values, metadata


def summarize_vorticity(values):
    comparisons, quantiles = [], []
    probabilities = [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
    for name in (*VORTICITY_FIELDS, *HELICITY_FIELDS):
        paired = values[[name, f"{name}_reconstructed"]].replace([np.inf, -np.inf], np.nan).dropna()
        archived, reconstructed = paired.iloc[:, 0], paired.iloc[:, 1]
        comparisons.append(dict(
            variable=name, paired_soundings=len(paired), correlation=archived.corr(reconstructed),
            median_absolute_difference=(archived - reconstructed).abs().median(),
            archived_negative=int(archived.lt(0).sum()), reconstructed_negative=int(reconstructed.lt(0).sum()),
            sign_agreement=np.sign(archived).eq(np.sign(reconstructed)).mean(),
        ))
        if name in VORTICITY_FIELDS:
            for series, source in ((archived, "archived"), (reconstructed, "reconstructed")):
                quantiles.extend(dict(variable=name, source=source, percentile=100 * q, value=value)
                                 for q, value in series.quantile(probabilities).items())
            original = archived.to_numpy()
            negative = archived.lt(0)
            away_from_zero = archived.lt(-0.00001)
            ratio = reconstructed[away_from_zero] / archived[away_from_zero]
            # A slope near -60 is visible on one branch of both scatterplots.
            near_branch = (reconstructed + 60 * archived).abs().le(0.05 * reconstructed.abs())
            comparisons[-1].update(
                archived_unique=archived.nunique(), archived_zero=int(archived.eq(0).sum()),
                archived_value_max_repetitions=int(archived.value_counts().max()),
                negative_branch_median_ratio=ratio.median(),
                negative_values_near_minus_60_branch=int((negative & near_branch).sum()),
                all_values_near_minus_60_branch=int(near_branch.sum()),
                shift_check_max_absolute_difference=float(np.max(np.abs(
                    minmax_scale(original) - minmax_scale(original + 0.01),
                ))),
            )
    return pd.DataFrame(comparisons), pd.DataFrame(quantiles)


def plot_vorticity(path, values):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(13.4, 7.3), layout="constrained")
    for row, (name, depth) in enumerate(zip(VORTICITY_FIELDS, DEPTHS_METERS, strict=True)):
        archived = 1000 * values[name]
        derived = 1000 * values[f"{name}_reconstructed"]
        hist, reconstruction, zoom = axes[row]
        hist.hist(archived.dropna(), bins=90, color="#2c6e93")
        hist.axvline(0, color="#334155", linewidth=0.8, linestyle="--")
        hist.set(title=f"Archived 0–{depth // 1000} km distribution",
                 xlabel="Archived vorticity (10⁻³ s⁻¹)", ylabel="Soundings")

        for axis in (reconstruction, zoom):
            axis.scatter(archived, derived, s=4, alpha=0.16, linewidths=0, color="#2c6e93")
            axis.axvline(0, color="#334155", linewidth=0.8, linestyle="--")
            axis.axhline(0, color="#334155", linewidth=0.8, linestyle="--")
            axis.set(xlabel="Archived vorticity (10⁻³ s⁻¹)", ylabel="Reconstructed (10⁻³ s⁻¹)")
        reconstruction.set_title("Archived and reconstructed")
        zoom.set(title="Near archived zero", xlim=(-0.1, 0.1), xticks=[-0.1, -0.05, 0, 0.05, 0.1])
    figure.suptitle("Vorticity audit of supercell proximity soundings")
    figure.savefig(path, dpi=165)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.7, 4.6), layout="constrained")
    axis.scatter(1000 * values["swv01"], 1000 * values["swv03"], s=4, alpha=0.2, linewidths=0, color="#2c6e93")
    axis.axhline(0, color="#334155", linewidth=0.8, linestyle="--")
    axis.axvline(0, color="#334155", linewidth=0.8, linestyle="--")
    axis.set(title="The two archived vorticity variables",
             xlabel="0–1 km vorticity (10⁻³ s⁻¹)", ylabel="0–3 km vorticity (10⁻³ s⁻¹)")
    figure.savefig(path.with_name("archived_vorticity_relationship.png"), dpi=165)
    plt.close(figure)
