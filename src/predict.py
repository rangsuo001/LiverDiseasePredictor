import argparse
import joblib
import numpy as np
import pandas as pd


def predict_single(model_path: str, **kwargs):
    # Load model
    bundle = joblib.load(model_path)
    model = bundle["model"]
    scaler = bundle["scaler"]

    # Convert input to DataFrame
    df = pd.DataFrame([kwargs])

    # One-hot encode gender (same as training)
    if df["Gender"][0] == "Male":
        df["Gender_Male"] = 1
    else:
        df["Gender_Male"] = 0

    df = df.drop("Gender", axis=1)

    # Scale using saved scaler
    X_scaled = scaler.transform(df)

    # Predict
    pred = model.predict(X_scaled)[0]

    if pred == 1:
        return "Likely Liver Disease"
    else:
        return "No Liver Disease Detected"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--age", type=float, required=True)
    parser.add_argument("--gender", type=str, choices=["Male", "Female"], required=True)
    parser.add_argument("--total_bilirubin", type=float, required=True)
    parser.add_argument("--direct_bilirubin", type=float, required=True)
    parser.add_argument("--alkaline_phosphotase", type=float, required=True)
    parser.add_argument("--alamine_aminotransferase", type=float, required=True)
    parser.add_argument("--aspartate_aminotransferase", type=float, required=True)
    parser.add_argument("--total_protiens", type=float, required=True)
    parser.add_argument("--albumin", type=float, required=True)
    parser.add_argument("--albumin_and_globulin_ratio", type=float, required=True)

    args = parser.parse_args()

    # Convert args to dict for DataFrame
    input_data = vars(args)

    result = predict_single("../model.pkl", **input_data)
    print("Prediction:", result)
