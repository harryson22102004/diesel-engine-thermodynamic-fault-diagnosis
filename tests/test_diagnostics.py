import numpy as np
import pandas as pd
import pytest
from thermodiag.data import make_demo_data, validate_frame
from thermodiag.features import engineer_features, feature_columns
from thermodiag.modeling import fit_experiment, split_by_run


def test_demo_generator_is_repeatable():
    a = make_demo_data(n_runs=48, samples_per_run=24, seed=11)
    b = make_demo_data(n_runs=48, samples_per_run=24, seed=11)
    pd.testing.assert_frame_equal(a, b)


def test_schema_validation():
    frame = make_demo_data(n_runs=48, samples_per_run=24)
    with pytest.raises(ValueError, match="Missing required"):
        validate_frame(frame.drop(columns=["blowby_l_min"]))


def test_features_include_physical_ratios_but_not_targets():
    x = engineer_features(make_demo_data(n_runs=48, samples_per_run=24))
    cols = feature_columns(x)
    assert "blowby_per_fuel" in cols
    assert "pressure_drop_kpa" in cols
    assert "severity" not in cols
    assert "fault_type" not in cols


def test_grouped_split():
    frame = make_demo_data(n_runs=48, samples_per_run=24)
    train, test = split_by_run(frame)
    assert set(train.run_id).isdisjoint(set(test.run_id))


def test_training_reports_macro_and_noise_scores():
    frame = make_demo_data(n_runs=60, samples_per_run=24)
    result = fit_experiment(frame)
    assert np.isfinite(result["macro_f1"])
    assert np.isfinite(result["noise_macro_f1"])
    assert 0 <= result["macro_f1"] <= 1
    assert len(result["feature_importance"]) > 0
