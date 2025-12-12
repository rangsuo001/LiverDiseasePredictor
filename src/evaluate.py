import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import DataPreprocessor
from train_model import train_and_save_model


def evaluate_model(model_path: str, data_path: str, output_image_path: str):
    # Load model
    bundle = joblib.load(model_path)
    clf = bundle["model"]
    scaler = bundle["scaler"]

    pre = DataPreprocessor()

    # Load and preprocess dataset again
    df = pre.load_data(data_path)
    df = pre.clean_data(df)
    X, y = pre.split_X_y(df)

    # Test split (same seeds as training)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    X_test_scaled = scaler.transform(X_test)

    # Predictions
    preds = clf.predict(X_test_scaled)

    # Print metrics
    print("Accuracy:", accuracy_score(y_test, preds))
    print("\nClassification Report:\n", classification_report(y_test, preds))

    # Confusion matrix heatmap
    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Has LD", "Does not have LD"],
        yticklabels=["Has LD", "Does not have LD"],
    )
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(output_image_path)
    plt.show()

    print(f"Confusion matrix saved to {output_image_path}")


if __name__ == "__main__":
    evaluate_model(
        model_path="../model.pkl",
        data_path="../data/indian_liver_patient.csv",
        output_image_path="../assets/confusion_matrix.png"
    )
