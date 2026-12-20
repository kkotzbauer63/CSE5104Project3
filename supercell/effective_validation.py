"""Validate derived profile parameters against the archive and MetPy."""

import numpy as np
import pandas as pd

from .parcels import MAX_INFLOW_CIN, MIN_INFLOW_CAPE
from .vorticity import bunkers_relative_winds


def summarize_pairs(frame, comparisons):
    rows = []
    for label, reference, estimate in comparisons:
        paired = frame[[reference, estimate]].dropna()
        error = paired[estimate] - paired[reference]
        rows.append(dict(
            parameter=label, reference=reference, estimate=estimate, paired=len(paired),
            pearson_r=paired[reference].corr(paired[estimate]),
            mean_absolute_error=error.abs().mean(), median_absolute_error=error.abs().median(),
            mean_bias=error.mean(), sign_agreement=np.sign(paired[reference]).eq(np.sign(paired[estimate])).mean(),
        ))
    return pd.DataFrame(rows)


def archive_validation(observations, derived):
    archive_pairs = [
        ("surface CAPE", "sbcape", "sb_cape"),
        ("archived 500 m mixed-layer CAPE", "mlcape", "ml500_cape"),
        ("most-unstable CAPE", "mucape", "mu_cape"),
        ("surface CIN magnitude", "sbcin", "sb_cin"),
        ("archived 500 m mixed-layer CIN magnitude", "mlcin", "ml500_cin"),
        ("most-unstable CIN magnitude", "mucin", "mu_cin"),
        ("surface LCL", "sblcl", "sb_lcl"),
        ("archived 500 m mixed-layer LCL", "mllcl", "ml500_lcl"),
        ("0-1 km SRH", "srh01", "srh01_profile"),
        ("0-3 km SRH", "srh03", "srh03_profile"),
        ("0-1 km SRW using mean speed", "srw01", "srw01_mean_speed"),
        ("0-1 km SRW using speed of mean", "srw01", "srw01_speed_of_mean"),
        ("0-3 km SRW using mean speed", "srw03", "srw03_mean_speed"),
        ("0-3 km SRW using speed of mean", "srw03", "srw03_speed_of_mean"),
    ]
    return summarize_pairs(observations.merge(derived, on="sounding_id", validate="one_to_one"), archive_pairs)


def validate_invariants(data):
    checks = {
        "nonnegative eBWD": data["ebwd"].dropna().ge(0).all(),
        "eBWD top above inflow base": data.loc[data.ebwd.notna(), "ebwd_top"].gt(
            data.loc[data.ebwd.notna(), "eil_base"],
        ).all(),
        "nonnegative depth": data["eil_depth"].dropna().ge(0).all(),
        "absent EIL has undefined heights and winds": data.loc[
            data.eil_status.eq("no_eil"), ["eil_base", "eil_top", "esrh", "ebwd"],
        ].isna().all().all(),
        "surface inflow gate": data.loc[data.eil_status.isin(["no_eil", "elevated"]), "stp_eff"].eq(0).all(),
        "no unresolved STP treated as zero": data.loc[
            data.stp_eff_status.isin(["invalid_profile", "missing_mu_el", "missing_wind"]), "stp_eff",
        ].isna().all(),
        "streamwise fraction bounded": data["swv_frac_low"].dropna().abs().le(1 + 1e-12).all(),
        "nonnegative LFC-LCL depth": data["lfc_lcl_depth"].dropna().ge(-1e-8).all(),
        "shallow CAPE bounded by total CAPE": data["mlcape03"].le(data["ml100_cape"] + 1e-8).sum()
        == data["ml100_cape"].notna().sum(),
    }
    failed = [name for name, result in checks.items() if not result]
    if failed:
        raise ValueError(f"Failed sounding invariants: {', '.join(failed)}")
    return checks.keys()


def reference_sample(derived, hslc):
    """Use a fixed sample spanning HSLC, EIL types, and unresolved ELs."""
    rng = np.random.default_rng(42)
    sample = []
    for _, group in derived.assign(hslc=hslc).groupby(["hslc", "eil_status"]):
        sample.extend(rng.choice(group.index, min(len(group), 8), replace=False))
    for _, group in derived.loc[derived.stp_eff_status.eq("missing_mu_el")].assign(hslc=hslc).groupby("hslc"):
        sample.extend(rng.choice(group.index, min(len(group), 4), replace=False))
    return sorted(set(sample))


def metpy_mixed_energy(calc, units, pressure, temperature, dewpoint, parcel_temperature, parcel_dewpoint):
    """Integrate a MetPy parcel on a fine grid while preserving the environment below 100 hPa."""
    log_p = np.log(pressure.to("hPa").magnitude)
    lcl_pressure = calc.lcl(pressure[0], parcel_temperature, parcel_dewpoint)[0].to("hPa").magnitude
    if lcl_pressure < np.exp(log_p[-1]):
        return 0.0, 0.0
    fine = np.unique(np.r_[np.linspace(log_p[-1], log_p[0], 4001), log_p, np.log(lcl_pressure)])[::-1]
    fine_pressure = np.exp(fine) * units.hPa
    lift = calc.parcel_profile(fine_pressure, parcel_temperature, parcel_dewpoint)
    vapor = calc.saturation_mixing_ratio(fine_pressure, lift).magnitude
    vapor[fine > np.log(lcl_pressure)] = calc.saturation_mixing_ratio(pressure[0], parcel_dewpoint).magnitude
    lifted_tv = calc.virtual_temperature(lift, vapor).to("K").magnitude
    environment_tv = calc.virtual_temperature_from_dewpoint(pressure, temperature, dewpoint).to("K").magnitude
    delta = lifted_tv - np.interp(fine, log_p[::-1], environment_tv[::-1])
    positive = (fine <= np.log(lcl_pressure)) & (delta > 0)
    if not positive.any():
        return 0.0, 0.0
    lfc = np.flatnonzero(positive)[0]
    cape = 287.05 * np.trapezoid(np.maximum(delta[lfc:], 0), -fine[lfc:])
    cin = 287.05 * np.trapezoid(np.maximum(-delta[:lfc+1], 0), -fine[:lfc+1])
    return cape, cin


def metpy_validation(profiles, derived, hslc):
    from metpy import calc
    from metpy.units import units

    height, pressure, temperature, dewpoint, u, v = profiles
    u_rel, v_rel = bunkers_relative_winds(height, u, v)
    z = height * units.m
    rows = []
    for row in reference_sample(derived, hslc):
        p = pressure[:, row] * units.hPa
        t = temperature[:, row] * units.degC
        td = dewpoint[:, row] * units.degC
        wind_u, wind_v = u[:, row] * units("m/s"), v[:, row] * units("m/s")
        storm_u = (u[0, row] - u_rel[0, row]) * units("m/s")
        storm_v = (v[0, row] - v_rel[0, row]) * units("m/s")
        result = derived.iloc[row]

        def helicity(low, high):
            if high == low:
                return 0.0
            return calc.storm_relative_helicity(
                z, wind_u, wind_v, depth=(high - low) * units.m,
                bottom=low * units.m, storm_u=storm_u, storm_v=storm_v,
            )[2].to("m^2/s^2").magnitude

        sb_cape, sb_cin = calc.surface_based_cape_cin(p, t, td)
        ml_cape, ml_cin = calc.mixed_layer_cape_cin(p, t, td, depth=100 * units.hPa)
        mu_cape, mu_cin = calc.most_unstable_cape_cin(p, t, td, depth=300 * units.hPa)
        mp, mt, mtd = calc.mixed_parcel(p, t, td, depth=100 * units.hPa)
        ml_env_cape, ml_env_cin = metpy_mixed_energy(calc, units, p, t, td, mt, mtd)
        ml_lcl_p = calc.lcl(mp, mt, mtd)[0].to("hPa").magnitude
        inverted_pressure = np.log(p.magnitude[::-1])
        ml_lcl = np.interp(np.log(ml_lcl_p), inverted_pressure, height[::-1], left=np.nan)
        mu_p0, mu_t0, mu_td0, mu_index = calc.most_unstable_parcel(p, t, td, depth=300 * units.hPa)
        mu_temperature = calc.parcel_profile(p[mu_index:], mu_t0, mu_td0)
        mu_el_p = calc.el(p[mu_index:], t[mu_index:], td[mu_index:], mu_temperature)[0].to("hPa").magnitude
        mu_el = np.interp(np.log(mu_el_p), inverted_pressure, height[::-1], left=np.nan)

        reference_base, reference_top = np.nan, np.nan
        for i, level in enumerate(height[:-1]):
            parcel = calc.parcel_profile(p[i:], t[i], td[i])
            cape, cin = calc.cape_cin(p[i:], t[i:], td[i:], parcel)
            if cape.magnitude >= MIN_INFLOW_CAPE and -cin.magnitude <= MAX_INFLOW_CIN:
                if np.isnan(reference_base):
                    reference_base = level
                reference_top = level
            elif np.isfinite(reference_base):
                break

        reference_ebwd = reference_esrh = np.nan
        if np.isfinite(result.eil_base):
            reference_esrh = helicity(result.eil_base, result.eil_top)
            if np.isfinite(result.ebwd_top):
                _, bwd_u, bwd_v = calc.get_layer_heights(
                    z, (result.ebwd_top - result.eil_base) * units.m, wind_u, wind_v,
                    bottom=result.eil_base * units.m,
                )
                reference_ebwd = calc.wind_speed(bwd_u[-1] - bwd_u[0], bwd_v[-1] - bwd_v[0]).to("m/s").magnitude
        rows.append(dict(
            sounding_id=result.sounding_id, hslc=bool(hslc.iloc[row]), eil_status=result.eil_status,
            metpy_sb_cape=sb_cape.magnitude, metpy_sb_cin=-sb_cin.magnitude,
            metpy_ml100_cape=ml_cape.magnitude, metpy_ml100_cin=-ml_cin.magnitude, metpy_ml100_lcl=ml_lcl,
            metpy_ml100_cape_same_environment=ml_env_cape, metpy_ml100_cin_same_environment=ml_env_cin,
            metpy_mu_cape=mu_cape.magnitude, metpy_mu_cin=-mu_cin.magnitude, metpy_mu_el=mu_el,
            metpy_eil_base=reference_base, metpy_eil_top=reference_top,
            metpy_srh500=helicity(0, 500), metpy_esrh_same_bounds=reference_esrh,
            metpy_ebwd_same_bounds=reference_ebwd,
        ))

    pairs = pd.DataFrame(rows).merge(derived.drop(columns="eil_status"), on="sounding_id", validate="one_to_one")
    fields = ["sb_cape", "sb_cin", "ml100_cape", "ml100_cin", "ml100_lcl", "mu_cape", "mu_cin", "mu_el",
              "eil_base", "eil_top", "srh500"]
    comparisons = [(name, f"metpy_{name}", name) for name in fields]
    comparisons += [(f"{name}_same_environment", f"metpy_{name}_same_environment", name)
                    for name in ("ml100_cape", "ml100_cin")]
    comparisons += [(name, f"metpy_{name}_same_bounds", name) for name in ("esrh", "ebwd")]
    columns = list(dict.fromkeys(value for row in comparisons for value in row[1:]))
    return pairs[["sounding_id", "hslc", "eil_status", *columns]], summarize_pairs(pairs, comparisons)
