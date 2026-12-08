# Diesel Engine Thermodynamic Fault Diagnosis

An interpretable Python benchmark for classifying diesel-engine combustion and gas-path fault scenarios from thermodynamic and operating measurements, with a separate severity estimator and sensor-noise stress test.

## Implemented

- Deterministic synthetic run generator for six states: normal, head crack, liner wear, piston ablation, ring adhesion and ring wear.
- Explicit schema validation and CSV loading for mapped pressure, temperature, blow-by, turbocharger and fuel measurements.
- Physics-motivated ratios and temperature/pressure residual features.
- Run-grouped stratified evaluation to prevent windows from the same simulated test entering both partitions.
- Random Forest multi-class diagnosis and a severity regressor trained only on faulty examples.
- Macro-F1, class-wise precision/recall, confusion matrix, severity MAE and noise-stress macro-F1.
- Permutation-free model feature ranking, CLI, Streamlit review app, tests and CI.

## Dataset options

The built-in data generator is **synthetic**. It applies transparent perturbations to thermodynamic channels; it does not solve a full engine-cycle model and does not prove real-engine diagnostic accuracy.

For further research, see:
- Thermodynamic simulation-assisted marine diesel combustion fault diagnosis: https://github.com/TS-RF/TSRF
- Diesel Engine Faults Features Dataset (3500-DEFault): https://data.mendeley.com/datasets/k22zxz29kr/1

Those are external resources and are not bundled here. Check their licences, citations and data documentation. A dataset with already-engineered features may not satisfy this project's raw-signal schema directly; construct and document a valid mapping rather than silently relabelling features.

## Quick start

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m thermodiag.pipeline --demo --output artifacts
pytest -q
streamlit run app.py
~~~

CSV use:

~~~bash
python -m thermodiag.pipeline --input data/mapped_engine_runs.csv --output artifacts
~~~

## CSV schema

Required columns: run_id, sample, rpm, load_pct, cylinder_pressure_bar, cylinder_temperature_c, blowby_l_min, blowby_heat_kw, head_wall_heat_kw, piston_wall_heat_kw, intake_pressure_kpa, turbine_inlet_pressure_kpa, turbine_outlet_pressure_kpa, turbine_outlet_temp_c, turbine_power_kw, outlet_pressure_kpa, head_temperature_c, coolant_temp_c, oil_pressure_kpa, fuel_rate_g_s, fault_type, severity.

The names above are canonical units for this project, not a claim that all source datasets use the same channels. A dataset adapter must document conversions and sensor provenance. Labels are excluded from model predictors.

## Evaluation

- Split by unique run_id, stratifying by one fault label per run.
- Fit the classifier and severity estimator on training runs only.
- Estimate severity on held-out faulty windows; report MAE separately.
- Perturb held-out predictors by a small fraction of training standard deviation and report the resulting macro-F1 as a stress test.
- Review class-wise recall and confusion, not accuracy alone.

## Limitations

The simulator is illustrative, the synthetic scenarios are separable by design, and the noise experiment is not a substitute for validation on measured engine data. Fault labels and severity are assumed to be available for supervised training. This code is not an engine-control or safety system. Do not use its outputs to operate, repair or certify equipment.
