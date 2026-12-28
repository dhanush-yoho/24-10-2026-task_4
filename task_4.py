from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
def add_employee_features(frame):
    result = frame.copy()
    result["TenureGroup"] = pd.cut(
        result["YearsAtCompany"],
        bins=[-1, 1, 3, 10, np.inf],
        labels=["0-1 years", "2-3 years", "4-10 years", "11+ years"],
    )
    result["IncomePerJobLevel"] = result["MonthlyIncome"] / result["JobLevel"].clip(lower=1)
    result["SatisfactionAverage"] = result[[
        "EnvironmentSatisfaction", "JobSatisfaction",
        "RelationshipSatisfaction", "WorkLifeBalance",
    ]].mean(axis=1)
    result["PromotionGapRatio"] = result["YearsSinceLastPromotion"] / (result["YearsAtCompany"] + 1)
    return result.drop(
        columns=["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours", "Attrition"],
        errors="ignore",
    )

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "champion_attrition_pipeline.joblib"
if not DEFAULT_MODEL.exists():
    DEFAULT_MODEL = ROOT / "champion_attrition_pipeline.joblib"

def main():
    parser = argparse.ArgumentParser(
        description="Predict employee attrition probabilities from a raw employee CSV."
    )
    parser.add_argument("input_csv", help="CSV containing raw employee feature columns")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV path")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Saved joblib pipeline path")
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_path = Path(args.output)
    artifact = joblib.load(args.model)
    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])

    raw = pd.read_csv(input_path)
    features = add_employee_features(raw)
    expected = list(pipeline.named_steps["preprocessor"].feature_names_in_)
    missing = [column for column in expected if column not in features.columns]
    if missing:
        raise ValueError(
            "Input CSV is missing required employee columns after feature engineering: "
            + ", ".join(missing)
        )
    features = features[expected]

    probabilities = pipeline.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    result = raw.copy()
    result["attrition_probability"] = probabilities
    result["predicted_attrition"] = np.where(predictions == 1, "Yes", "No")
    result.to_csv(output_path, index=False)
    print(f"Saved {len(result)} predictions to {output_path.resolve()}")
    print(f"Decision threshold: {threshold:.4f}")

if __name__ == "__main__":
    main()

