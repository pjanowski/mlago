"""
End-to-End Machine Learning Pipeline with Pandas.

This example demonstrates a complete ML workflow:
1. Create synthetic dataset
2. Data exploration with pandas
3. Data preprocessing (normalization, standardization, one-hot encoding)
4. Train logistic regression model
5. Evaluate with multiple metrics (accuracy, precision, recall, F1)

Use case: Customer churn prediction
Features: age, income, subscription_type, usage_hours
Target: churned (0 = stayed, 1 = left)
"""

import numpy as np
import pandas as pd
from logistic_regression import LogisticRegression


def create_synthetic_dataset(n_samples: int = 300, random_state: int = 42) -> pd.DataFrame:
    """
    Create synthetic customer churn dataset.

    Args:
        n_samples: Number of samples to generate
        random_state: Random seed for reproducibility

    Returns:
        DataFrame with customer data
    """
    np.random.seed(random_state)

    # Generate features
    age = np.random.randint(18, 70, n_samples)
    income = np.random.normal(50000, 20000, n_samples).clip(20000, 150000)
    subscription_type = np.random.choice(["Basic", "Premium", "Enterprise"], n_samples)
    usage_hours = np.random.exponential(20, n_samples).clip(0, 100)

    # Generate target with some logic
    # Higher churn probability for: younger age, lower income, Basic plan, low usage
    churn_probability = (
        0.1
        + (age < 30) * 0.2
        + (income < 40000) * 0.2
        + (subscription_type == "Basic") * 0.15
        + (usage_hours < 10) * 0.25
    )

    churned = (np.random.random(n_samples) < churn_probability).astype(int)

    # Create DataFrame
    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "subscription_type": subscription_type,
            "usage_hours": usage_hours,
            "churned": churned,
        }
    )

    return df


def explore_data(df: pd.DataFrame) -> None:
    """
    Perform basic exploratory data analysis.

    Args:
        df: DataFrame to explore
    """
    print("\n" + "=" * 70)
    print("STEP 1: DATA EXPLORATION")
    print("=" * 70)

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Dataset Info ---")
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nColumn types:")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n--- Numerical Statistics ---")
    print(df.describe())

    print("\n--- Target Distribution ---")
    print(df["churned"].value_counts())
    print(f"Churn rate: {df['churned'].mean():.1%}")

    print("\n--- Subscription Type Distribution ---")
    print(df["subscription_type"].value_counts())


def preprocess_data(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Preprocess the data with different techniques.

    Steps:
    1. Normalize age (min-max scaling to [0, 1])
    2. Standardize income (z-score: mean=0, std=1)
    3. One-hot encode subscription_type
    4. Keep usage_hours as is
    5. Extract target variable

    Args:
        df: Raw DataFrame

    Returns:
        Tuple of (X, y) where X is features and y is target
    """
    print("\n" + "=" * 70)
    print("STEP 2: DATA PREPROCESSING")
    print("=" * 70)

    df_processed = df.copy()

    # 1. Normalize age: (x - min) / (max - min)
    age_min = df_processed["age"].min()
    age_max = df_processed["age"].max()
    df_processed["age_normalized"] = (df_processed["age"] - age_min) / (age_max - age_min)
    print(f"\n--- Normalization (Min-Max Scaling) ---")
    print(f"Original age range: [{age_min}, {age_max}]")
    print(f"Normalized age range: [{df_processed['age_normalized'].min():.2f}, {df_processed['age_normalized'].max():.2f}]")
    print(f"Formula: (x - {age_min}) / ({age_max} - {age_min})")

    # 2. Standardize income: (x - mean) / std
    income_mean = df_processed["income"].mean()
    income_std = df_processed["income"].std()
    df_processed["income_standardized"] = (df_processed["income"] - income_mean) / income_std
    print(f"\n--- Standardization (Z-Score) ---")
    print(f"Original income - mean: {income_mean:.2f}, std: {income_std:.2f}")
    print(f"Standardized income - mean: {df_processed['income_standardized'].mean():.2f}, std: {df_processed['income_standardized'].std():.2f}")
    print(f"Formula: (x - {income_mean:.2f}) / {income_std:.2f}")

    # 3. One-hot encode subscription_type
    print(f"\n--- One-Hot Encoding ---")
    print(f"Original column: subscription_type")
    print(f"Unique values: {df_processed['subscription_type'].unique()}")

    subscription_dummies = pd.get_dummies(df_processed["subscription_type"], prefix="sub")
    df_processed = pd.concat([df_processed, subscription_dummies], axis=1)

    print(f"Created columns: {list(subscription_dummies.columns)}")
    print(f"\nExample encoding:")
    print(df_processed[["subscription_type"] + list(subscription_dummies.columns)].head(3))

    # 4. Select final features
    feature_columns = [
        "age_normalized",
        "income_standardized",
        "usage_hours",
        "sub_Basic",
        "sub_Enterprise",
        "sub_Premium",
    ]

    X = df_processed[feature_columns].values.astype(np.float64)
    y = df_processed["churned"].values.astype(np.float64)

    print(f"\n--- Final Feature Matrix ---")
    print(f"Shape: {X.shape}")
    print(f"Features: {feature_columns}")

    return X, y


def train_test_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and testing sets.

    Args:
        X: Features
        y: Target
        test_size: Proportion of data for testing
        random_state: Random seed

    Returns:
        X_train, X_test, y_train, y_test
    """
    np.random.seed(random_state)
    n_samples = len(X)
    n_test = int(n_samples * test_size)

    # Shuffle indices
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate classification metrics.

    Metrics:
    - Accuracy: (TP + TN) / (TP + TN + FP + FN)
    - Precision: TP / (TP + FP) - Of predicted positives, how many are correct?
    - Recall: TP / (TP + FN) - Of actual positives, how many did we find?
    - F1 Score: 2 * (Precision * Recall) / (Precision + Recall) - Harmonic mean

    Where:
    - TP (True Positive): Predicted 1, actual 1
    - TN (True Negative): Predicted 0, actual 0
    - FP (False Positive): Predicted 1, actual 0
    - FN (False Negative): Predicted 0, actual 1

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Dictionary with metrics
    """
    # Confusion matrix components
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))

    # Calculate metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def train_and_evaluate(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> None:
    """
    Train logistic regression and evaluate performance.

    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
    """
    print("\n" + "=" * 70)
    print("STEP 3: MODEL TRAINING")
    print("=" * 70)

    # Train model
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X_train, y_train)
    print("✓ Training complete")

    print("\n" + "=" * 70)
    print("STEP 4: MODEL EVALUATION")
    print("=" * 70)

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    # Display results
    print("\n--- Training Set Performance ---")
    print(f"Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"Precision: {train_metrics['precision']:.4f}")
    print(f"Recall:    {train_metrics['recall']:.4f}")
    print(f"F1 Score:  {train_metrics['f1']:.4f}")

    print("\n--- Test Set Performance ---")
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1 Score:  {test_metrics['f1']:.4f}")

    print("\n--- Confusion Matrix (Test Set) ---")
    cm = test_metrics["confusion_matrix"]
    print(f"                Predicted")
    print(f"                0     1")
    print(f"Actual   0     {cm['tn']:3d}   {cm['fp']:3d}")
    print(f"         1     {cm['fn']:3d}   {cm['tp']:3d}")

    print("\n--- Metric Explanations ---")
    print(f"• Accuracy:  Overall correctness - {test_metrics['accuracy']:.1%} of predictions were correct")
    print(f"• Precision: Of predicted churners, {test_metrics['precision']:.1%} actually churned")
    print(f"• Recall:    Of actual churners, we identified {test_metrics['recall']:.1%}")
    print(f"• F1 Score:  Harmonic mean of precision and recall")


def main():
    """Run the complete ML pipeline."""
    print("\n" + "=" * 70)
    print("END-TO-END MACHINE LEARNING PIPELINE")
    print("Use Case: Customer Churn Prediction")
    print("=" * 70)

    # Create dataset
    df = create_synthetic_dataset(n_samples=300, random_state=42)

    # Save to CSV (optional, for demonstration)
    csv_path = "customer_churn_data.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Dataset created and saved to '{csv_path}'")

    # Load from CSV (demonstrating pandas workflow)
    df_loaded = pd.read_csv(csv_path)
    print(f"✓ Dataset loaded from '{csv_path}'")

    # Explore data
    explore_data(df_loaded)

    # Preprocess
    X, y = preprocess_data(df_loaded)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n--- Train/Test Split ---")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # Train and evaluate
    train_and_evaluate(X_train, X_test, y_train, y_test)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
