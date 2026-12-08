"""CLI experiment runner."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
from .data import load_csv, make_demo_data
from .modeling import fit_experiment


def run(input_path: str | None, demo: bool, output: str, seed: int = 42):
    frame = make_demo_data(seed=seed) if demo else load_csv(input_path)
    result = fit_experiment(frame, seed=seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "classifier": result["classifier"], "severity_model": result["severity_model"],
        "feature_names": result["feature_names"]
    }, out / "thermodiag_models.joblib")
    result["predictions"].to_csv(out / "heldout_predictions.csv", index=False)
    summary = {k: result[k] for k in [
        "macro_f1", "noise_macro_f1", "severity_mae", "classification_report",
        "confusion_matrix", "labels", "feature_importance",
        "train_run_count", "test_run_count"
    ]}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Thermodynamic diesel fault diagnosis")
    parser.add_argument("--input", help="Mapped CSV using the canonical schema")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.demo and not args.input:
        parser.error("Provide --demo or --input")
    print(json.dumps(run(args.input, args.demo, args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
