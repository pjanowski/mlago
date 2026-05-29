"""
Linear Regression implementation from scratch using NumPy.

Linear regression fits a line (or hyperplane) to data by minimizing
the sum of squared errors between predictions and actual values.

Formula: y = X @ w + b
where:
    - y: predictions (n_samples,)
    - X: features (n_samples, n_features)
    - w: weights (n_features,)
    - b: bias (scalar)
"""

import numpy as np


class LinearRegression:
    """
    Simple linear regression using gradient descent.

    Example:
        >>> X = np.array([[1], [2], [3], [4], [5]])
        >>> y = np.array([2, 4, 5, 4, 5])
        >>> model = LinearRegression(learning_rate=0.01, n_iterations=1000)
        >>> model.fit(X, y)
        >>> predictions = model.predict(X)
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        """
        Initialize linear regression model.

        Args:
            learning_rate: Step size for gradient descent
            n_iterations: Number of training iterations
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the model using gradient descent.

        Args:
            X: Training features of shape (n_samples, n_features)
            y: Target values of shape (n_samples,)
        """
        n_samples, n_features = X.shape

        # Initialize parameters to zeros
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent optimization
        for _ in range(self.n_iterations):
            # Forward pass: compute predictions
            # y_pred = X @ w + b
            y_pred = np.dot(X, self.weights) + self.bias

            # Compute gradients
            # Loss = (1/n) * sum((y_pred - y)^2)
            # dL/dw = (2/n) * X.T @ (y_pred - y)
            # dL/db = (2/n) * sum(y_pred - y)
            error = y_pred - y
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Features of shape (n_samples, n_features)

        Returns:
            Predictions of shape (n_samples,)
        """
        return np.dot(X, self.weights) + self.bias

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate R² score (coefficient of determination).

        R² = 1 - (SS_res / SS_tot)
        where:
            SS_res = sum of squared residuals
            SS_tot = total sum of squares

        R² = 1 means perfect predictions
        R² = 0 means model is no better than predicting the mean

        Args:
            X: Features of shape (n_samples, n_features)
            y: True values of shape (n_samples,)

        Returns:
            R² score
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)  # Residual sum of squares
        ss_tot = np.sum((y - np.mean(y)) ** 2)  # Total sum of squares
        return 1 - (ss_res / ss_tot)


def main():
    """Example usage of linear regression."""
    # Generate synthetic data: y = 2x + 1 + noise
    np.random.seed(42)
    X = np.random.randn(100, 1)
    y = 2 * X.squeeze() + 1 + np.random.randn(100) * 0.1

    # Train model
    model = LinearRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    # Print results
    print(f"Learned weights: {model.weights[0]:.4f} (true: 2.0)")
    print(f"Learned bias: {model.bias:.4f} (true: 1.0)")
    print(f"R² score: {model.score(X, y):.4f}")


if __name__ == "__main__":
    main()
