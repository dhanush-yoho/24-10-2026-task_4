from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_employee_features(frame):
    result = frame.copy()
    result["TenureGroup"] = pd.cut(
        result["YearsAtCompany"],
        bins=[-1, 1, 3, 10, np.inf],
        labels=["0-1 years", "2-3 years", "4-10 years", "11+ years"],
    )
    result["IncomePerJobLevel"] = result["MonthlyIncome"] / result["JobLevel"].clip(lower=1)
    result["SatisfactionAverage"] = result[[
        "EnvironmentSatisfaction",
        "JobSatisfaction",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
    ]].mean(axis=1)
    result["PromotionGapRatio"] = (
        result["YearsSinceLastPromotion"] / (result["YearsAtCompany"] + 1)
    )
    return result.drop(
        columns=["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours", "Attrition"],
        errors="ignore",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train and save the employee attrition model."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=r"..\task_1\data\WA_Fn-UseC_-HR-Employee-Attrition.csv",
        help="Path to the IBM HR Attrition CSV",
    )
    parser.add_argument(
        "--model-output",
        default="champion_attrition_pipeline.joblib",
        help="Path for the saved joblib model",
    )
    parser.add_argument(
        "--reports-dir",
        default="reports",
        help="Folder for test metrics and predictions",
    )
    args = parser.parse_args()

    data_path = Path(args.input_csv)
    if not data_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {data_path.resolve()}")

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["Attrition"],
    )

    y_train = train_df["Attrition"].map({"No": 0, "Yes": 1})
    y_test = test_df["Attrition"].map({"No": 0, "Yes": 1})
    X_train = add_employee_features(train_df.drop(columns="Attrition"))
    X_test = add_employee_features(test_df.drop(columns="Attrition"))

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()
    numeric_features = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features),
        ("categorical", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=1,
            class_weight=None,
            solver="lbfgs",
            max_iter=2000,
            random_state=42,
        )),
    ])

    # Select the business threshold from training-only out-of-fold predictions.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(
        y_train,
        oof_probabilities,
    )
    eligible = np.flatnonzero(recalls[:-1] >= 0.85)
    if len(eligible) == 0:
        raise RuntimeError("No training CV threshold achieved at least 85% recall.")
    best_index = eligible[np.argmax(precisions[:-1][eligible])]
    threshold = float(thresholds[best_index])

    # Fit on training data and evaluate once on the held-out test set.
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    metrics = pd.DataFrame([{
        "Model": "Tuned Logistic Regression",
        "Threshold": threshold,
        "Test ROC-AUC": roc_auc_score(y_test, probabilities),
        "Test F1": f1_score(y_test, predictions),
        "Test precision": precision_score(y_test, predictions, zero_division=0),
        "Test recall": recall_score(y_test, predictions, zero_division=0),
        "TN": matrix[0, 0],
        "FP": matrix[0, 1],
        "FN": matrix[1, 0],
        "TP": matrix[1, 1],
    }])
    metrics.to_csv(reports_dir / "final_test_metrics.csv", index=False)
    (reports_dir / "classification_report.txt").write_text(
        classification_report(
            y_test,
            predictions,
            target_names=["No attrition", "Attrition"],
            digits=3,
        ),
        encoding="utf-8",
    )

    output = test_df.drop(columns="Attrition").copy()
    output["actual_attrition"] = test_df["Attrition"].to_numpy()
    output["attrition_probability"] = probabilities
    output["predicted_attrition"] = np.where(predictions == 1, "Yes", "No")
    output.to_csv(reports_dir / "predictions.csv", index=False)

    joblib.dump({"pipeline": model, "threshold": threshold}, model_path)
    (reports_dir / "decision_threshold.json").write_text(
        json.dumps({"threshold": threshold}, indent=2),
        encoding="utf-8",
    )

    print("Saved model:", model_path.resolve())
    print("Reports folder:", reports_dir.resolve())
    print("Held-out test metrics:")
    print(metrics.round(3).to_string(index=False))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)


if __name__ == "__main__":
    main()
