"""Train and save the selected churn model for local API serving."""

from pathlib import Path

from churn_prediction.data import load_clean_data
from churn_prediction.serving import DEFAULT_MODEL_PATH, save_model_bundle, train_selected_model


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = load_clean_data(ROOT / "data" / "raw")
    bundle = train_selected_model(data)
    output_path = ROOT / DEFAULT_MODEL_PATH
    save_model_bundle(bundle, output_path)
    print(f"Wrote {output_path.relative_to(ROOT)}")
    print(f"Model: {bundle['model_name']} ({bundle['model_version']})")
    print(f"Threshold: {bundle['threshold']:.2f}")


if __name__ == "__main__":
    main()
