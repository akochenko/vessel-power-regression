"""
Generate a synthetic vessel dataset with the same schema as the original.

The dataset used during the internship is confidential, so this script
produces stand-in data with equivalent structure and plausible physical
relationships. Power is generated from speed through water following the
roughly cubic relationship expected from hydrodynamic drag, plus noise and
a weather penalty, so the modelling scripts exercise the same behaviour
they were written against.

Usage:
    python src/generate_synthetic_data.py
"""

import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_ROWS = 10_000
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "vessel_data.csv")


def generate(n: int = N_ROWS) -> pd.DataFrame:
    # Voyage timeline at 10-minute intervals
    datetime = pd.date_range("2024-01-01", periods=n, freq="10min")

    # Position drifting along a plausible route
    latitude = 37.9 + np.cumsum(RNG.normal(0, 0.002, n))
    longitude = 23.6 + np.cumsum(RNG.normal(0, 0.003, n))

    # Heading and speed over ground
    direction = RNG.uniform(0, 360, n)
    speed_overground = np.clip(RNG.normal(13, 3, n), 0, 24)

    # Sea current vector components (knots)
    current_ucomp = RNG.normal(0, 0.6, n)
    current_vcomp = RNG.normal(0, 0.6, n)

    # Combined wind/swell wave height (metres) - long tail, deliberately
    # left unfiltered by the outlier logic in the modelling scripts
    comb_wind_swell_wave_height = np.abs(RNG.gamma(2.0, 0.6, n))

    # Speed through water, derived the same way the analysis does
    dir_rad = np.radians(direction)
    sog_u = speed_overground * np.cos(dir_rad)
    sog_v = speed_overground * np.sin(dir_rad)
    stw = np.sqrt((sog_u + current_ucomp) ** 2 + (sog_v + current_vcomp) ** 2)

    # Power demand: dominated by a cubic drag term, with a weather penalty
    power = (
        9.0 * stw**3
        + 120.0 * stw
        + 250.0 * comb_wind_swell_wave_height
        + RNG.normal(0, 400, n)
    )
    power = np.clip(power, 0, None)

    df = pd.DataFrame(
        {
            "Unnamed: 0": np.arange(n),
            "datetime": datetime,
            "latitude": latitude,
            "longitude": longitude,
            "direction": direction,
            "speed_overground": speed_overground,
            "current_ucomp": current_ucomp,
            "current_vcomp": current_vcomp,
            "comb_wind_swell_wave_height": comb_wind_swell_wave_height,
            "stw": stw,
            "power": power,
        }
    )

    # Sprinkle missing values so the cleaning code has something to handle
    for col in ["speed_overground", "current_ucomp", "comb_wind_swell_wave_height"]:
        df.loc[RNG.choice(n, size=n // 100, replace=False), col] = np.nan

    return df


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    generate().to_csv(OUT_PATH, index=False)
    print(f"Wrote {N_ROWS:,} rows to {os.path.normpath(OUT_PATH)}")
