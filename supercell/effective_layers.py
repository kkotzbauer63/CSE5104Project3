"""Derive effective-layer and shallow parameters from the archived profiles."""

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

from .diagnostics import fixed_layer_stp
from .parcels import parcel_batch
from .vorticity import bunkers_relative_winds, helicity_increments, wind_layer_mean


PROFILE_UNITS = {"pres": b"hPa", "temp": b"degC", "dwpt": b"degC", "uwnd": b"m/s", "vwnd": b"m/s"}


def read_profiles(source, sounding_ids):
    """Return the common AGL grid and aligned level-by-sounding arrays."""
    with netcdf_file(source, mmap=False, maskandscale=True) as archive:
        if not np.array_equal(archive.variables["indx"][:], sounding_ids):
            raise ValueError("Profile sounding IDs do not match the atmospheric table.")
        height_variable = archive.variables["hght"]
        if height_variable.dimensions != ("hght",) or getattr(height_variable, "units", None) != b"m":
            raise ValueError("Expected a shared height grid in meters.")
        height = height_variable[:].astype(float)
        arrays = []
        for name, units in PROFILE_UNITS.items():
            variable = archive.variables[name]
            if variable.dimensions != ("hght", "indx") or getattr(variable, "units", None) != units:
                raise ValueError(f"Unexpected profile dimensions or units for {name}.")
            arrays.append(variable[:].astype(float))
    bounds = (0, 500, 1000, 3000, 5500, 6000)
    if height[0] != 0 or not np.all(np.diff(height) > 0) or not np.isin(bounds, height).all():
        raise ValueError("Expected increasing AGL heights with the diagnostic layer boundaries.")
    return height, *arrays


def effective_layer_stp(cape, cin, lcl, esrh, ebwd, eil_base, no_eil):
    """Apply the northern-hemisphere effective STP formula with the surface-inflow gate."""
    lcl_factor = np.clip((2000 - lcl) / 1000, 0, 1)
    cin_factor = np.clip((200 - cin) / 150, 0, 1)
    shear_factor = np.where(ebwd < 12.5, 0, np.minimum(ebwd, 30) / 20)
    score = (cape / 1500) * lcl_factor * np.maximum(esrh, 0) / 150 * shear_factor * cin_factor
    return np.where(no_eil | (eil_base > 0), 0.0, score)


def derive_effective_parameters(observations, profiles):
    """Derive statuses, continuous fields, and matched fixed/effective indices."""
    height, pressure, temperature, dewpoint, u, v = profiles
    n = len(observations)
    valid = (
        np.isfinite(pressure).all(axis=0) & np.isfinite(temperature).all(axis=0)
        & np.isfinite(dewpoint).all(axis=0) & (pressure > 0).all(axis=0)
        & (np.diff(pressure, axis=0) < 0).all(axis=0)
        & ((pressure[0] - pressure[-1]) >= 300)
        & (dewpoint <= temperature).all(axis=0)
    )
    lifts = np.full((n, 4, 6), np.nan)
    boundaries = np.full((n, 3), -1, dtype=int)
    lifts[valid], boundaries[valid] = parcel_batch(
        height,
        np.ascontiguousarray(pressure[:, valid].T * 100),
        np.ascontiguousarray(temperature[:, valid].T + 273.15),
        np.ascontiguousarray(dewpoint[:, valid].T + 273.15),
    )
    mu_level, base, top = boundaries.T
    has_eil = valid & (base >= 0)
    no_eil = valid & ~has_eil
    eil_base = np.where(has_eil, height[base], np.nan)
    eil_top = np.where(has_eil, height[top], np.nan)
    eil_depth = np.where(no_eil, 0, eil_top - eil_base)
    mu_el = lifts[:, 3, 4]
    midpoint = (eil_base + mu_el) / 2
    midpoint[(mu_el <= eil_base) | ~has_eil] = np.nan

    u_rel, v_rel = bunkers_relative_winds(height, u, v)
    inc = helicity_increments(u, v, u_rel, v_rel)
    integrated = np.vstack((np.zeros(n), np.cumsum(inc, axis=0)))
    i500, i1000, i3000, i6000 = np.searchsorted(height, (500, 1000, 3000, 6000))
    columns = np.arange(n)
    esrh = np.where(has_eil, integrated[top, columns] - integrated[base, columns], np.nan)
    ebwd = np.full(n, np.nan)
    for row in np.flatnonzero(np.isfinite(midpoint)):
        ebwd[row] = np.hypot(
            np.interp(midpoint[row], height, u[:, row]) - u[base[row], row],
            np.interp(midpoint[row], height, v[:, row]) - v[base[row], row],
        )

    wind_speed = np.hypot(u_rel, v_rel)
    mid_speed = np.hypot((u_rel[:i500] + u_rel[1:i500 + 1]) / 2,
                         (v_rel[:i500] + v_rel[1:i500 + 1]) / 2)
    shear_step = np.hypot(np.diff(u[:i500 + 1], axis=0), np.diff(v[:i500 + 1], axis=0))
    streamwise = np.divide(inc[:i500], mid_speed, out=np.full_like(mid_speed, np.nan), where=mid_speed > 0)
    streamwise[(mid_speed == 0) & (shear_step == 0)] = 0
    total_shear = shear_step.sum(axis=0)
    swv_frac_low = np.divide(streamwise.sum(axis=0), total_shear, out=np.full(n, np.nan), where=total_shear > 0)

    names = ["cape", "cin", "lcl", "lfc", "el", "cape03"]
    derived = pd.DataFrame({"sounding_id": observations["sounding_id"]})
    for i, suffix in enumerate(("sb", "ml100", "ml500", "mu")):
        for j, name in enumerate(names):
            derived[f"{suffix}_{name}"] = lifts[:, i, j]
    derived["mu_parcel_base"] = np.where(valid, height[mu_level], np.nan)
    derived["eil_base"], derived["eil_top"], derived["eil_depth"] = eil_base, eil_top, eil_depth
    derived["eil_status"] = np.select(
        [no_eil, has_eil & (base == 0), has_eil], ["no_eil", "surface", "elevated"], default="invalid_profile",
    )
    derived["ebwd_top"] = midpoint
    derived["esrh"], derived["ebwd"] = esrh, ebwd
    derived["srh500"], derived["srh01_profile"], derived["srh03_profile"] = integrated[[i500, i1000, i3000]]
    derived["swv_frac_low"] = swv_frac_low
    derived["mlcape03"] = derived["ml100_cape03"]
    derived["lfc_lcl_depth"] = derived["ml100_lfc"] - derived["ml100_lcl"]
    derived["bwd01"] = np.hypot(u[i1000] - u[0], v[i1000] - v[0])
    derived["srw36"] = wind_layer_mean(height, wind_speed, 3000, 6000)
    for depth in (1000, 3000):
        label = f"srw0{depth // 1000}"
        derived[f"{label}_mean_speed"] = wind_layer_mean(height, wind_speed, 0, depth)
        derived[f"{label}_speed_of_mean"] = np.hypot(
            wind_layer_mean(height, u_rel, 0, depth), wind_layer_mean(height, v_rel, 0, depth),
        )

    derived["stp_eff"] = effective_layer_stp(
        derived["ml100_cape"], derived["ml100_cin"], derived["ml100_lcl"], esrh, ebwd, eil_base, no_eil,
    )
    derived["stp_eff_status"] = np.select(
        [~valid, no_eil, has_eil & (base > 0), ~np.isfinite(midpoint), ~np.isfinite(derived["stp_eff"])],
        ["invalid_profile", "zero_no_eil", "zero_elevated_eil", "missing_mu_el", "missing_wind"],
        default="computed",
    )
    derived["stp_fixed"] = fixed_layer_stp(observations)
    derived["stp_fixed_profile"] = fixed_layer_stp(pd.DataFrame({
        "sbcape": derived["sb_cape"], "sblcl": derived["sb_lcl"], "srh01": derived["srh01_profile"],
        "bwd06": np.hypot(u[i6000] - u[0], v[i6000] - v[0]),
    }))
    return derived
