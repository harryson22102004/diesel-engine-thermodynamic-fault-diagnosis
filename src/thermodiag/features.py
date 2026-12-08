"""Derived thermodynamic and gas-path diagnostic features."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .data import SENSOR_COLUMNS

META = {"run_id", "sample", "fault_type", "severity"}


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    eps = 1e-6
    x["exhaust_coolant_delta_c"] = x["turbine_outlet_temp_c"] - x["coolant_temp_c"]
    x["cylinder_head_delta_c"] = x["cylinder_temperature_c"] - x["head_temperature_c"]
    x["pressure_drop_kpa"] = x["turbine_inlet_pressure_kpa"] - x["turbine_outlet_pressure_kpa"]
    x["boost_to_intake_ratio"] = x["intake_pressure_kpa"] / (x["outlet_pressure_kpa"] + eps)
    x["blowby_per_fuel"] = x["blowby_l_min"] / (x["fuel_rate_g_s"] + eps)
    x["heat_transfer_ratio"] = (x["head_wall_heat_kw"] + x["piston_wall_heat_kw"]) / (x["fuel_rate_g_s"] + eps)
    x["turbine_power_per_fuel"] = x["turbine_power_kw"] / (x["fuel_rate_g_s"] + eps)
    x["cylinder_pressure_per_load"] = x["cylinder_pressure_bar"] / (x["load_pct"] + 5)
    x["oil_pressure_per_rpm"] = x["oil_pressure_kpa"] / (x["rpm"] + eps)
    return x.replace([np.inf, -np.inf], np.nan).fillna(0)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.select_dtypes(include=[np.number]).columns if c not in META]
