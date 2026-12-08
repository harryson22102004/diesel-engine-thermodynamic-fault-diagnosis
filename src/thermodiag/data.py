"""Synthetic thermodynamic telemetry and CSV schema validation."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

SENSOR_COLUMNS = [
    "rpm", "load_pct", "cylinder_pressure_bar", "cylinder_temperature_c",
    "blowby_l_min", "blowby_heat_kw", "head_wall_heat_kw", "piston_wall_heat_kw",
    "intake_pressure_kpa", "turbine_inlet_pressure_kpa", "turbine_outlet_pressure_kpa",
    "turbine_outlet_temp_c", "turbine_power_kw", "outlet_pressure_kpa",
    "head_temperature_c", "coolant_temp_c", "oil_pressure_kpa", "fuel_rate_g_s",
]
REQUIRED = ["run_id", "sample", *SENSOR_COLUMNS, "fault_type", "severity"]
FAULTS = ["normal", "head_crack", "liner_wear", "piston_ablation", "ring_adhesion", "ring_wear"]


def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    x = frame[REQUIRED].copy()
    for col in ["sample", *SENSOR_COLUMNS, "severity"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    if x[["sample", *SENSOR_COLUMNS, "severity"]].isna().any().any():
        raise ValueError("Numeric columns contain missing or non-numeric values")
    if (x.load_pct.lt(0) | x.load_pct.gt(100)).any():
        raise ValueError("load_pct must be in [0, 100]")
    if (x.severity.lt(0) | x.severity.gt(3)).any():
        raise ValueError("severity must be within [0, 3]")
    if x.run_id.isna().any() or x.fault_type.isna().any():
        raise ValueError("run_id and fault_type cannot be missing")
    return x.sort_values(["run_id", "sample"]).reset_index(drop=True)


def load_csv(path: str | Path) -> pd.DataFrame:
    return validate_frame(pd.read_csv(path))


def make_demo_data(n_runs: int = 180, samples_per_run: int = 60, seed: int = 42) -> pd.DataFrame:
    """Create transparent synthetic perturbations for pipeline development."""
    if n_runs < len(FAULTS) * 4 or samples_per_run < 20:
        raise ValueError("Use at least 24 runs and 20 samples per run")
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for rid in range(n_runs):
        fault = FAULTS[rid % len(FAULTS)]
        severity = 0 if fault == "normal" else int(1 + (rid // len(FAULTS)) % 3)
        s = severity / 3.0
        t = np.arange(samples_per_run)
        load = np.clip(52 + 20 * np.sin(t / 10 + rid) + rng.normal(0, 4, samples_per_run), 8, 96)
        rpm = 800 + 13.5 * load + rng.normal(0, 30, samples_per_run)
        fuel = 1.5 + 0.07 * load + rng.normal(0, 0.12, samples_per_run)
        cyl_p = 72 + 0.34 * load + rng.normal(0, 1.8, samples_per_run)
        cyl_t = 170 + 1.15 * load + rng.normal(0, 3, samples_per_run)
        blowby = 7 + 0.13 * load + rng.normal(0, 0.8, samples_per_run)
        blowby_heat = 1.8 + 0.045 * load + rng.normal(0, 0.3, samples_per_run)
        head_wall = 4 + 0.08 * load + rng.normal(0, 0.4, samples_per_run)
        piston_wall = 3.2 + 0.07 * load + rng.normal(0, 0.4, samples_per_run)
        intake = 100 + 0.42 * load + rng.normal(0, 1.8, samples_per_run)
        turbine_in = 118 + 0.65 * load + rng.normal(0, 2, samples_per_run)
        turbine_out = 106 + 0.44 * load + rng.normal(0, 1.8, samples_per_run)
        turbine_temp = 230 + 1.55 * load + rng.normal(0, 4, samples_per_run)
        turbine_power = 8 + 0.19 * load + rng.normal(0, 0.6, samples_per_run)
        outlet_p = 101 + 0.22 * load + rng.normal(0, 1.3, samples_per_run)
        head_temp = 85 + 0.19 * load + rng.normal(0, 1.5, samples_per_run)
        coolant = 76 + 0.12 * load + rng.normal(0, 1.1, samples_per_run)
        oil_p = 3.6 - 0.004 * load + rng.normal(0, 0.08, samples_per_run)

        if fault == "head_crack":
            cyl_p -= 8 * s
            coolant += 3.5 * s
            head_temp += 6 * s
        elif fault == "liner_wear":
            blowby += 13 * s
            blowby_heat += 1.8 * s
            oil_p -= 0.35 * s
        elif fault == "piston_ablation":
            cyl_p -= 4.5 * s
            cyl_t += 15 * s
            piston_wall += 2.0 * s
            turbine_temp += 6 * s
        elif fault == "ring_adhesion":
            blowby += 6.0 * s
            blowby_heat += 1.0 * s
            fuel += 0.45 * s
            cyl_t += 7 * s
        elif fault == "ring_wear":
            blowby += 9.0 * s
            oil_p -= 0.55 * s
            turbine_temp += 7 * s
            fuel += 0.25 * s

        for i in range(samples_per_run):
            rows.append({
                "run_id": f"run_{rid:04d}", "sample": int(t[i]), "rpm": rpm[i],
                "load_pct": load[i], "cylinder_pressure_bar": cyl_p[i],
                "cylinder_temperature_c": cyl_t[i], "blowby_l_min": blowby[i],
                "blowby_heat_kw": blowby_heat[i], "head_wall_heat_kw": head_wall[i],
                "piston_wall_heat_kw": piston_wall[i], "intake_pressure_kpa": intake[i],
                "turbine_inlet_pressure_kpa": turbine_in[i],
                "turbine_outlet_pressure_kpa": turbine_out[i],
                "turbine_outlet_temp_c": turbine_temp[i], "turbine_power_kw": turbine_power[i],
                "outlet_pressure_kpa": outlet_p[i], "head_temperature_c": head_temp[i],
                "coolant_temp_c": coolant[i], "oil_pressure_kpa": oil_p[i],
                "fuel_rate_g_s": fuel[i], "fault_type": fault, "severity": severity,
            })
    return validate_frame(pd.DataFrame(rows))
