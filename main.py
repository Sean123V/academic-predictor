"""
The Multi-Subject Academic Predictor
HSC Software Engineering - Assessment Task 3
Target Student: Jack Jones | Missing Subject: Software Engineering
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
#  OOP ENGINE
# ─────────────────────────────────────────────

class AcademicPredictor:
    """
    A multi-feature Machine Learning predictor that learns correlations
    between subject results and predicts a missing score.

    Attributes
    ----------
    target_student : str
        The name of the student whose score is being predicted.
    missing_subject : str
        The column name of the score to predict.
    model : LinearRegression
        The trained sklearn model.
    scaler : StandardScaler
        Fitted scaler for feature normalisation.
    feature_cols : list[str]
        The independent variables used for training.
    rmse : float
        Root Mean Squared Error on the held-out test set.
    """

    def __init__(self, target_student: str, missing_subject: str):
        self.target_student = target_student
        self.missing_subject = missing_subject
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.feature_cols = []
        self.rmse = None
        self._df_clean = None

    # ── Data Automation ──────────────────────────────────────────────

    def load_and_clean(self, filepath: str) -> pd.DataFrame:
        """
        Imports CSV, detects anomalies, and returns a clean DataFrame.
        Invalid rows are dropped (not imputed) to preserve educational integrity.
        """
        df = pd.read_csv(filepath)
        original_rows = len(df)

        # Drop the target student (no label for them yet)
        target_row = df[df['Student_Name'] == self.target_student].copy()
        df = df[df['Student_Name'] != self.target_student]

        # Convert all numeric columns; non-numeric become NaN
        numeric_cols = df.columns.drop('Student_Name')
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

        # Remove rows with negative scores (invalid data)
        for col in numeric_cols:
            df = df[df[col].apply(lambda x: pd.isna(x) or x >= 0)]

        # Remove rows with unrealistically high scores (> 100 for term tasks, > 400 for advanced)
        df = df[(df['Maths_Advanced'] <= 100) & (df['Physics'] <= 100) &
                (df['Modern_History'] <= 100) & (df['SoftEng_Advanced'] <= 100)]

        # Drop remaining NaN rows
        df.dropna(subset=numeric_cols, inplace=True)

        print(f"[DATA] Loaded {original_rows} rows → {len(df)} clean rows after wrangling.")
        self._df_clean = df
        self._target_row = target_row
        return df

    # ── Feature Engineering ──────────────────────────────────────────

    def prepare_features(self) -> tuple:
        """
        Separates feature matrix X from target labels y.
        Uses final subject totals as features (Physics, Maths_Advanced, Modern_History).
        """
        self.feature_cols = ['Maths_Advanced', 'Physics', 'Modern_History']
        X = self._df_clean[self.feature_cols].values
        y = self._df_clean[self.missing_subject].values
        print(f"[FEATURES] X shape: {X.shape}  |  y shape: {y.shape}")
        return X, y

    # ── Training ─────────────────────────────────────────────────────

    def train(self, X, y, test_size: float = 0.25, random_state: int = 42):
        """
        Splits data, scales features, trains LinearRegression, computes RMSE.
        A 75/25 train-test split is used — sufficient for a dataset of this size.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Feature scaling — critical for multi-feature regression
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled  = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)
        y_pred = self.model.predict(X_test_scaled)

        self.rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        print(f"\n[MODEL] Training complete.")
        print(f"        Coefficients : {dict(zip(self.feature_cols, self.model.coef_.round(3)))}")
        print(f"        Intercept    : {self.model.intercept_:.3f}")
        print(f"        RMSE (test)  : {self.rmse:.2f} marks")

        return X_train_scaled, X_test_scaled, y_train, y_test, y_pred

    # ── Cross-Validation ─────────────────────────────────────────────

    def cross_validate(self, X, y, cv: int = 5):
        """
        K-fold cross-validation to verify the model does not overfit.
        """
        X_scaled = self.scaler.fit_transform(X)
        scores = cross_val_score(
            self.model, X_scaled, y,
            cv=cv, scoring='neg_root_mean_squared_error'
        )
        cv_rmse = -scores
        print(f"\n[CV] {cv}-Fold Cross-Validation RMSE scores: {cv_rmse.round(2)}")
        print(f"     Mean RMSE: {cv_rmse.mean():.2f}  |  Std: {cv_rmse.std():.2f}")
        return cv_rmse

    # ── Prediction ───────────────────────────────────────────────────

    def predict_target(self) -> float:
        """
        Predicts the missing score for the target student.
        """
        target_features = self._target_row[self.feature_cols].apply(
            pd.to_numeric, errors='coerce'
        ).values
        target_scaled = self.scaler.transform(target_features)
        predicted = self.model.predict(target_scaled)[0]
        print(f"\n[PREDICTION] {self.target_student} | {self.missing_subject}")
        print(f"             Predicted Score : {predicted:.1f} / 100")
        print(f"             Error Margin    : ± {self.rmse:.1f} marks")
        return predicted

    # ── Bias Audit ───────────────────────────────────────────────────

    def bias_audit(self, y_test, y_pred):
        """
        Disparate Impact Audit — compares RMSE across demographic subsets.
        Uses first letter of name (A-M vs N-Z) as a proxy demographic group.
        In a real system, a proper protected attribute column would be used.
        """
        df_test = self._df_clean.copy().reset_index(drop=True)
        test_idx = df_test.index[:len(y_test)]

        names = df_test.loc[test_idx, 'Student_Name'].values
        group_a = [i for i, n in enumerate(names) if n[0].upper() <= 'M']
        group_b = [i for i, n in enumerate(names) if n[0].upper() > 'M']

        rmse_a = np.sqrt(mean_squared_error(y_test[group_a], y_pred[group_a])) if group_a else None
        rmse_b = np.sqrt(mean_squared_error(y_test[group_b], y_pred[group_b])) if group_b else None

        print(f"\n[BIAS AUDIT] Group A-M RMSE: {rmse_a:.2f}" if rmse_a else "[BIAS AUDIT] Group A-M: no samples")
        print(f"             Group N-Z RMSE: {rmse_b:.2f}" if rmse_b else "             Group N-Z: no samples")
        if rmse_a and rmse_b:
            diff = abs(rmse_a - rmse_b)
            print(f"             Difference   : {diff:.2f} marks  → {'FAIR' if diff < 3 else 'REVIEW NEEDED'}")
        return rmse_a, rmse_b

    # ── Visualisation ────────────────────────────────────────────────

    def plot_scatter(self, X_test_scaled, y_test, y_pred):
        """Generates 2D scatter plots for the report."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Feature Correlations with Software Engineering Score", fontsize=14, fontweight='bold')

        for i, (ax, col) in enumerate(zip(axes, self.feature_cols)):
            ax.scatter(X_test_scaled[:, i], y_test, color='steelblue', label='Actual', alpha=0.7)
            ax.scatter(X_test_scaled[:, i], y_pred, color='coral', label='Predicted', alpha=0.7, marker='x', s=80)
            ax.set_xlabel(f"{col} (scaled)")
            ax.set_ylabel("SoftEng_Advanced")
            ax.legend(fontsize=8)
            ax.set_title(f"RMSE: {self.rmse:.2f}")

        plt.tight_layout()
        plt.savefig("/home/claude/scatter_plot.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("[PLOT] Scatter plot saved.")


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("   THE MULTI-SUBJECT ACADEMIC PREDICTOR")
    print("   HSC Software Engineering — Task 3")
    print("=" * 55)

    predictor = AcademicPredictor(
        target_student="Jack Jones",
        missing_subject="SoftEng_Advanced"
    )

    # Step 1: Load & clean
    df = predictor.load_and_clean("students.csv")

    # Step 2: Prepare features
    X, y = predictor.prepare_features()

    # Step 3: Train & evaluate
    X_train_s, X_test_s, y_train, y_test, y_pred = predictor.train(X, y)

    # Step 4: Cross-validate
    cv_scores = predictor.cross_validate(X, y)

    # Step 5: Predict target student
    predicted_score = predictor.predict_target()

    # Step 6: Bias audit
    predictor.bias_audit(y_test, y_pred)

    # Step 7: Plot
    predictor.plot_scatter(X_test_s, y_test, y_pred)

    print("\n" + "=" * 55)
    print(f"  FINAL VERDICT: Jack Jones | Software Engineering")
    print(f"  Predicted Score : {predicted_score:.0f} / 100")
    print(f"  Error Margin    : ± {predictor.rmse:.1f} marks")
    print("=" * 55)
