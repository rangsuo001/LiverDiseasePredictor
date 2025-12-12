import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE

from data_preprocessing import DataPreprocessor


def train_and_save_model(data_path: str, model_path: str):
    pre = DataPreprocessor()
    
    # Load & clean dataset
    df = pre.load_data(data_path)
    df = pre.clean_data(df)

    # Split X and y
    X, y = pre.split_X_y(df)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Scale features
    X_train_scaled, X_test_scaled = pre.scale_features(X_train, X_test)

    # Apply SMOTE
    sm = SMOTE(random_state=2)
    X_train_res, y_train_res = sm.fit_resample(X_train_scaled, y_train)

    # Train SVM model
    clf = SVC(kernel="linear", random_state=0)
    clf.fit(X_train_res, y_train_res)

    # Save model + scaler
    joblib.dump({"model": clf, "scaler": pre.scaler}, model_path)

    print(f"Model saved to {model_path}")
    return clf, X_test_scaled, y_test


if __name__ == "__main__":
    train_and_save_model(
        data_path="../data/indian_liver_patient.csv",
        model_path="../model.pkl"
    )
