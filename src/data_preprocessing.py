import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def load_data(self, path: str):
        """Load dataset from CSV file."""
        df = pd.read_csv(path)
        return df

    def clean_data(self, df: pd.DataFrame):
        """Handle missing values and encode categorical features."""
        # Replace missing A/G ratio with mean
        df["Albumin_and_Globulin_Ratio"] = df["Albumin_and_Globulin_Ratio"].fillna(
            df["Albumin_and_Globulin_Ratio"].mean()
        )

        # One-hot encode Gender
        df = pd.get_dummies(df, columns=["Gender"], drop_first=True)

        return df

    def split_X_y(self, df: pd.DataFrame):
        """Split independent (X) and dependent (y) variables."""
        X = df.drop("Dataset", axis=1)
        y = df["Dataset"]
        return X, y

    def scale_features(self, X_train, X_test):
        """Fit scaler on training data and transform both."""
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled
