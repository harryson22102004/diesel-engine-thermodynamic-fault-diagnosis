# Thermodynamic diagnostic methodology

## Synthetic scenario definitions

The demo generator simulates run-level operating trajectories and perturbs subsets of cylinder pressure, temperature, blow-by, heat-transfer, oil-pressure and turbine channels according to six pedagogical labels. It is a compact feature-pipeline test harness, not a first-principles combustion, gas-path or heat-transfer solver.

## Derived channels

Features include exhaust-to-coolant temperature difference, cylinder-to-head temperature difference, turbine pressure drop, intake/outlet pressure ratio, blow-by per unit fuel, heat-transfer per unit fuel, turbine power per fuel, cylinder pressure per load and oil pressure per RPM. Ratios are guarded against zero denominators.

## Split and metrics

Unique run IDs are split before model fitting, stratified by run-level class. The Random Forest classifier estimates fault class. The severity regressor uses only faulty training rows and estimates the synthetic ordinal severity from 1 to 3. Macro-F1 exposes class imbalance more clearly than overall accuracy. The 3% standard-deviation perturbation is a small robustness stress test, not a measurement of real sensor tolerance.

## Feature importance caveat

The reported feature ranking is Random Forest impurity importance. Correlated sensor channels can share or distort importance. Do not interpret it as a causal fault mechanism. Add permutation importance, SHAP, calibration and domain-reviewed residual analysis for deeper work.

## Real-data adaptation

External feature tables and raw sensor data may use different channels, units, sampling rates and fault labels. Build a dedicated adapter, document units and conversions, and validate sensor semantics before mapping values into the canonical schema. Do not relabel unknown features to force compatibility.

## Safety

No model in this repository should be used to control, certify or protect a real engine. Safety-critical use requires validated measurement chains, independent engine testing, hazard analysis and qualified engineering review.
