"""
Ridge Regression (Linear Regression with L2 Regularization).

Ridge regression adds a penalty term to linear regression to prevent overfitting
by discouraging large weights. This is especially useful when features are correlated
or when the number of features is large relative to the number of samples.

Loss = MSE + λ * ||w||²
     = (1/n) * sum((y_pred - y)²) + λ * sum(w²)

where:
    - MSE: Mean squared error (same as linear regression)
    - λ (lambda/alpha): Regularization strength (higher = more regularization)
    - ||w||²: L2 norm (sum of squared weights)
"""

import numpy as np


class RidgeRegression:
    """
    Ridge regression using gradient descent.

    The regularization term penalizes large weights, which helps:
    1. Prevent overfitting
    2. Handle multicollinearity (correlated features)
    3. Make the model more stable

    Example:
        >>> X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        >>> y = np.array([2, 4, 5, 4])
        >>> model = RidgeRegression(alpha=1.0, learning_rate=0.01, n_iterations=1000)
        >>> model.fit(X, y)
        >>> predictions = model.predict(X)
    """

    def __init__(self, alpha: float = 1.0, learning_rate: float = 0.01, n_iterations: int = 1000):
        """
        Initialize ridge regression model.

        Args:
            alpha: Regularization strength (λ). Higher values = more regularization
                   alpha = 0 is equivalent to ordinary linear regression
            learning_rate: Step size for gradient descent
            n_iterations: Number of training iterations
        """
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the model using gradient descent with L2 regularization.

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
            y_pred = np.dot(X, self.weights) + self.bias

            # Compute gradients
            # Loss = (1/n) * sum((y_pred - y)^2) + alpha * sum(w^2)
            # dL/dw = (2/n) * X.T @ (y_pred - y) + 2 * alpha * w
            # dL/db = (2/n) * sum(y_pred - y)
            # Note: bias is NOT regularized (common practice)
            error = y_pred - y
            dw = (2 / n_samples) * np.dot(X.T, error) + 2 * self.alpha * self.weights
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

        Args:
            X: Features of shape (n_samples, n_features)
            y: True values of shape (n_samples,)

        Returns:
            R² score
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)


def main():
    """Example comparing ridge regression with different regularization strengths."""
    # Generate synthetic data with noise
    np.random.seed(42)
    X = np.random.randn(100, 5)  # 5 features
    # True relationship: y = 3*x1 + 2*x2 + 0*x3 + 0*x4 + 0*x5 + noise
    true_weights = np.array([3, 2, 0, 0, 0])
    y = np.dot(X, true_weights) + np.random.randn(100) * 0.5

    # Compare different regularization strengths
    # Note: with high regularization, we need lower learning rate for stability
    configs = [
        (0.0, 0.1),    # No regularization, normal learning rate
        (0.1, 0.1),    # Low regularization
        (1.0, 0.05),   # Medium regularization, lower learning rate
        (5.0, 0.01),   # High regularization, much lower learning rate
    ]

    for alpha, lr in configs:
        model = RidgeRegression(alpha=alpha, learning_rate=lr, n_iterations=1000)
        model.fit(X, y)
        r2 = model.score(X, y)
        weights_l2_norm = np.linalg.norm(model.weights)

        print(f"\nAlpha = {alpha}, Learning Rate = {lr}")
        print(f"  Learned weights: {model.weights}")
        print(f"  L2 norm of weights: {weights_l2_norm:.4f}")
        print(f"  R² score: {r2:.4f}")

    print(f"\nTrue weights: {true_weights}")
    print("\nNotice: Higher alpha → smaller weights (more regularization)")
    print("Also: Higher alpha requires lower learning rate for stable training")


if __name__ == "__main__":
    main()
