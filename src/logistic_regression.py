"""
Logistic Regression implementation from scratch using NumPy.

Logistic regression is used for binary classification (predicting 0 or 1).
Unlike linear regression, it uses the sigmoid function to output probabilities
between 0 and 1.

Key components:
1. Linear combination: z = X @ w + b
2. Sigmoid activation: σ(z) = 1 / (1 + e^(-z))
3. Output: probability that y = 1

The sigmoid function "squashes" any input to be between 0 and 1,
making it suitable for probability estimation.
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid activation function.

    σ(z) = 1 / (1 + e^(-z))

    Properties:
    - Output range: (0, 1)
    - σ(0) = 0.5
    - σ(large positive) → 1
    - σ(large negative) → 0

    Args:
        z: Input values of any shape

    Returns:
        Sigmoid of input, same shape as z
    """
    return 1 / (1 + np.exp(-z))


class LogisticRegression:
    """
    Binary logistic regression using gradient descent.

    Uses binary cross-entropy loss:
    Loss = -(1/n) * sum(y*log(p) + (1-y)*log(1-p))
    where p = σ(X @ w + b)

    This loss penalizes:
    - When y=1 but p is low (model predicts 0 incorrectly)
    - When y=0 but p is high (model predicts 1 incorrectly)

    Example:
        >>> X = np.array([[1, 2], [2, 3], [3, 1], [4, 5]])
        >>> y = np.array([0, 0, 0, 1])  # Binary labels
        >>> model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
        >>> model.fit(X, y)
        >>> predictions = model.predict(X)
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        """
        Initialize logistic regression model.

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
            y: Binary labels of shape (n_samples,) with values in {0, 1}
        """
        n_samples, n_features = X.shape

        # Initialize parameters to zeros
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent optimization
        for _ in range(self.n_iterations):
            # Forward pass
            # 1. Linear combination
            z = np.dot(X, self.weights) + self.bias
            # 2. Apply sigmoid to get probabilities
            y_pred = sigmoid(z)

            # Compute gradients
            # For binary cross-entropy loss with sigmoid:
            # dL/dw = (1/n) * X.T @ (y_pred - y)
            # dL/db = (1/n) * sum(y_pred - y)
            # (The derivative simplifies nicely!)
            error = y_pred - y
            dw = (1 / n_samples) * np.dot(X.T, error)
            db = (1 / n_samples) * np.sum(error)

            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities for class 1.

        Args:
            X: Features of shape (n_samples, n_features)

        Returns:
            Probabilities of shape (n_samples,), values in [0, 1]
        """
        z = np.dot(X, self.weights) + self.bias
        return sigmoid(z)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary class labels.

        Args:
            X: Features of shape (n_samples, n_features)
            threshold: Decision threshold (default 0.5)
                      If P(y=1) >= threshold, predict 1, else 0

        Returns:
            Binary predictions of shape (n_samples,) with values in {0, 1}
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score.

        Accuracy = (number of correct predictions) / (total predictions)

        Args:
            X: Features of shape (n_samples, n_features)
            y: True labels of shape (n_samples,)

        Returns:
            Accuracy in [0, 1]
        """
        predictions = self.predict(X)
        return np.mean(predictions == y)


def main():
    """Example usage of logistic regression for binary classification."""
    # Generate synthetic binary classification data
    np.random.seed(42)

    # Class 0: centered at (-2, -2)
    X_class0 = np.random.randn(50, 2) - 2
    y_class0 = np.zeros(50)

    # Class 1: centered at (2, 2)
    X_class1 = np.random.randn(50, 2) + 2
    y_class1 = np.ones(50)

    # Combine data
    X = np.vstack([X_class0, X_class1])
    y = np.concatenate([y_class0, y_class1])

    # Shuffle
    indices = np.random.permutation(len(y))
    X, y = X[indices], y[indices]

    # Train model
    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    # Evaluate
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    accuracy = model.score(X, y)

    print(f"Learned weights: {model.weights}")
    print(f"Learned bias: {model.bias:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nExample predictions (first 5 samples):")
    print(f"  True labels: {y[:5]}")
    print(f"  Probabilities: {probabilities[:5]}")
    print(f"  Predictions: {predictions[:5]}")


if __name__ == "__main__":
    main()
