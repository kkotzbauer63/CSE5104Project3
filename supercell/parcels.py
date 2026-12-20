"""Pseudoadiabatic parcel integration on the archive's common height grid."""

import numpy as np
from numba import njit


RD = 287.05
CP = 1004.67
EPSILON = 0.622
LV = 2.50084e6
KAPPA = RD / CP
MIN_INFLOW_CAPE = 100.0
MAX_INFLOW_CIN = 250.0
BUOYANCY_CUTOFF_M = 3000.0


@njit(cache=True)
def vapor_pressure(temperature):
    """Bolton saturation vapor pressure over liquid water (K to Pa)."""
    return 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))


@njit(cache=True)
def mixing_ratio(pressure, vapor):
    return EPSILON * vapor / (pressure - vapor)


@njit(cache=True)
def virtual_temperature(temperature, ratio):
    return temperature * (1 + ratio / EPSILON) / (1 + ratio)


@njit(cache=True)
def moist_derivative(log_pressure, temperature):
    ratio = mixing_ratio(np.exp(log_pressure), vapor_pressure(temperature))
    return (RD * temperature + LV * ratio) / (CP + EPSILON * LV**2 * ratio / (RD * temperature**2))


@njit(cache=True)
def moist_step(log_pressure, temperature, step):
    """Fourth-order Runge–Kutta step in natural log pressure."""
    k1 = moist_derivative(log_pressure, temperature)
    k2 = moist_derivative(log_pressure + step / 2, temperature + step * k1 / 2)
    k3 = moist_derivative(log_pressure + step / 2, temperature + step * k2 / 2)
    k4 = moist_derivative(log_pressure + step, temperature + step * k3)
    return temperature + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6


@njit(cache=True)
def positive_trapezoid(left, right):
    """Area above zero for a linear segment whose width is one."""
    if left >= 0 and right >= 0:
        return (left + right) / 2
    if left > 0:
        return left**2 / (2 * (left - right))
    if right > 0:
        return right**2 / (2 * (right - left))
    return 0.0


@njit(cache=True)
def parcel_profile(height, log_pressure, environment_tv, start, temperature, dewpoint):
    """Return parcel CAPE, CIN magnitude, LCL, LFC, EL and CAPE below 3 km.

    Insert the LCL into the grid. Integrate positive virtual-temperature
    excess from the first LFC through the top EL and negative excess below
    the LFC. Interpolate crossings in log pressure, using the paired height
    grid to report boundaries. CAPE is integrated to the profile top when
    the EL is unresolved, and that EL is left undefined.
    """
    dewpoint = min(dewpoint, temperature)
    pressure_start = log_pressure[start]
    ratio = mixing_ratio(np.exp(pressure_start), vapor_pressure(dewpoint))
    t_lcl = 1 / (1 / (dewpoint - 56) + np.log(temperature / dewpoint) / 800) + 56
    p_lcl = min(pressure_start, pressure_start + np.log(t_lcl / temperature) / KAPPA)
    z_lcl = np.nan
    if p_lcl >= log_pressure[-1]:
        z_lcl = np.interp(p_lcl, log_pressure[::-1], height[::-1])

    previous_p = pressure_start
    previous_z = height[start]
    previous_delta = virtual_temperature(temperature, ratio) - environment_tv[start]
    moist_p, moist_t = p_lcl, t_lcl
    cape, cin, cape03 = 0.0, 0.0, 0.0
    lfc, el = np.nan, np.nan

    for level in range(start + 1, len(height)):
        grid_p = log_pressure[level]
        grid_z = height[level]
        # Split only the interval crossing the lifting condensation level.
        steps = 2 if previous_p > p_lcl > grid_p else 1
        for piece in range(steps):
            current_p, current_z, current_tv = grid_p, grid_z, environment_tv[level]
            if steps == 2 and piece == 0:
                current_p, current_z = p_lcl, z_lcl
                weight = (current_p - previous_p) / (grid_p - previous_p)
                current_tv = environment_tv[level - 1] + weight * (current_tv - environment_tv[level - 1])

            if current_p >= p_lcl:
                parcel_t = temperature * np.exp(KAPPA * (current_p - pressure_start))
                parcel_ratio = ratio
            else:
                moist_t = moist_step(moist_p, moist_t, current_p - moist_p)
                moist_p = current_p
                parcel_t = moist_t
                parcel_ratio = mixing_ratio(np.exp(current_p), vapor_pressure(parcel_t))
            delta = virtual_temperature(parcel_t, parcel_ratio) - current_tv
            weight = RD * (previous_p - current_p)
            if np.isnan(lfc) and (previous_p > p_lcl or previous_delta <= 0):
                cin += weight * positive_trapezoid(-previous_delta, -delta)

            if previous_p <= p_lcl:
                positive = positive_trapezoid(previous_delta, delta)
                if positive > 0:
                    if np.isnan(lfc):
                        lfc = previous_z
                        if previous_delta < 0:
                            lfc += (current_z - previous_z) * (-previous_delta / (delta - previous_delta))
                    el = current_z
                    if delta < 0:
                        el = previous_z + (current_z - previous_z) * (previous_delta / (previous_delta - delta))
                    cape += weight * positive
                    if previous_z < BUOYANCY_CUTOFF_M:
                        fraction = min(1.0, (BUOYANCY_CUTOFF_M - previous_z) / (current_z - previous_z))
                        partial_delta = previous_delta + fraction * (delta - previous_delta)
                        cape03 += weight * fraction * positive_trapezoid(previous_delta, partial_delta)
            previous_p, previous_z, previous_delta = current_p, current_z, delta

    if np.isnan(lfc):
        cin = 0.0
    if previous_delta > 0:
        el = np.nan
    return cape, cin, z_lcl, lfc, el, cape03


@njit(cache=True)
def mixed_parcel(pressure, temperature, dewpoint, coordinate, depth):
    """Mix potential temperature and water-vapor mixing ratio, then lift from the surface."""
    vapor = vapor_pressure(dewpoint)
    ratios = mixing_ratio(pressure, vapor)
    theta = temperature * (pressure[0] / pressure)**KAPPA
    mean_theta, mean_ratio = 0.0, 0.0
    for upper in range(1, len(coordinate)):
        lower = upper - 1
        width = min(depth, coordinate[upper]) - coordinate[lower]
        fraction = width / (coordinate[upper] - coordinate[lower])
        edge_theta = theta[lower] + fraction * (theta[upper] - theta[lower])
        edge_ratio = ratios[lower] + fraction * (ratios[upper] - ratios[lower])
        mean_theta += width * (theta[lower] + edge_theta) / 2
        mean_ratio += width * (ratios[lower] + edge_ratio) / 2
        if coordinate[upper] >= depth:
            break
    ratio = mean_ratio / depth
    vapor = pressure[0] * ratio / (EPSILON + ratio)
    term = np.log(vapor / 611.2)
    return mean_theta / depth, 273.15 + 243.5 * term / (17.67 - term)


@njit(cache=True)
def most_unstable_level(pressure, temperature, dewpoint):
    """Select maximum Bolton equivalent potential temperature in the lowest 300 hPa."""
    selected, best = 0, 0.0
    for level in range(len(pressure)):
        p, t, td = pressure[level], temperature[level], dewpoint[level]
        if pressure[0] - p > 30000:
            break
        e = vapor_pressure(td)
        r = mixing_ratio(p, e)
        tl = 56 + 1 / (1 / (td - 56) + np.log(t / td) / 800)
        theta_e = t * (100000 / (p - e))**KAPPA * (t / tl)**(0.28 * r)
        theta_e *= np.exp((3036 / tl - 1.78) * r * (1 + 0.448 * r))
        if theta_e > best:
            selected, best = level, theta_e
    return selected


@njit(cache=True)
def sounding_parcels(height, pressure, temperature, dewpoint):
    """Evaluate four parcel conventions and the first contiguous inflow layer."""
    log_p = np.log(pressure)
    tv = virtual_temperature(temperature, mixing_ratio(pressure, vapor_pressure(dewpoint)))
    surface = parcel_profile(height, log_p, tv, 0, temperature[0], dewpoint[0])
    t100, td100 = mixed_parcel(pressure, temperature, dewpoint, pressure[0] - pressure, 10000)
    ml100 = parcel_profile(height, log_p, tv, 0, t100, td100)
    t500, td500 = mixed_parcel(pressure, temperature, dewpoint, height, 500)
    ml500 = parcel_profile(height, log_p, tv, 0, t500, td500)
    mu_level = most_unstable_level(pressure, temperature, dewpoint)
    mu = parcel_profile(height, log_p, tv, mu_level, temperature[mu_level], dewpoint[mu_level])

    base, top = -1, -1
    for start in range(len(height) - 1):
        if start == 0:
            result = surface
        elif start == mu_level:
            result = mu
        else:
            result = parcel_profile(height, log_p, tv, start, temperature[start], dewpoint[start])
        if result[0] >= MIN_INFLOW_CAPE and result[1] <= MAX_INFLOW_CIN:
            if base == -1:
                base = start
            top = start
        elif base >= 0:
            break
    return surface, ml100, ml500, mu, mu_level, base, top


@njit(cache=True, nogil=True)
def parcel_batch(height, pressure, temperature, dewpoint):
    """Evaluate profiles with contiguous sounding rows."""
    outputs = np.empty((len(pressure), 4, 6))
    indices = np.empty((len(pressure), 3), np.int32)
    for row in range(len(pressure)):
        sb, ml100, ml500, mu, mu_level, base, top = sounding_parcels(
            height, pressure[row], temperature[row], dewpoint[row],
        )
        for field in range(6):
            outputs[row, 0, field] = sb[field]
            outputs[row, 1, field] = ml100[field]
            outputs[row, 2, field] = ml500[field]
            outputs[row, 3, field] = mu[field]
        indices[row, 0], indices[row, 1], indices[row, 2] = mu_level, base, top
    return outputs, indices
