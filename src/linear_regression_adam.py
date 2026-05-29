"""
Linear Regression with Adam Optimizer.

This example shows how to use the Adam optimizer with linear regression,
demonstrating the difference between standard gradient descent and Adam.

Adam typically:
- Converges faster
- Is less sensitive to learning rate
- Requires less hyperparameter tuning
"""

import numpy as np
from adam_optimizer import Adam, SGD


class LinearRegressionWithOptimizer:
    """
    Linear regression that can use different optimizers.

    Example:
        >>> X = np.array([[1], [2], [3], [4], [5]])
        >>> y = np.array([2, 4, 5, 4, 5])
        >>> model = LinearRegressionWithOptimizer(optimizer='adam', n_iterations=1000)
        >>> model.fit(X, y)
    """

    def __init__(
        self,
        optimizer: str = "adam",
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
    ):
        """
        Initialize linear regression with choice of optimizer.

        Args:
            optimizer: 'adam' or 'sgd'
            learning_rate: Learning rate for the optimizer
            n_iterations: Number of training iterations
        """
        self.optimizer_name = optimizer
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.optimizer_w = None
        self.optimizer_b = None
        self.loss_history = []

    def _create_optimizer(self):
        """Create optimizer instances for weights and bias."""
        if self.optimizer_name == "adam":
            self.optimizer_w = Adam(learning_rate=self.learning_rate)
            self.optimizer_b = Adam(learning_rate=self.learning_rate)
        elif self.optimizer_name == "sgd":
            self.optimizer_w = SGD(learning_rate=self.learning_rate)
            self.optimizer_b = SGD(learning_rate=self.learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the model using the specified optimizer.

        Args:
            X: Training features of shape (n_samples, n_features)
            y: Target values of shape (n_samples,)
        """
        n_samples, n_features = X.shape

        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # Create optimizers
        self._create_optimizer()

        # Training loop
        for iteration in range(self.n_iterations):
            # Forward pass
            y_pred = np.dot(X, self.weights) + self.bias

            # Compute loss (MSE)
            loss = np.mean((y_pred - y) ** 2)
            self.loss_history.append(loss)

            # Compute gradients
            error = y_pred - y
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Update parameters using optimizer
            self.weights = self.optimizer_w.update(self.weights, dw)
            self.bias = self.optimizer_b.update(np.array([self.bias]), np.array([db]))[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return np.dot(X, self.weights) + self.bias

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate R² score."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)


def main():
    """Compare Adam and SGD for linear regression."""
    # Generate synthetic data: y = 3x₁ + 2x₂ + 1 + noise
    np.random.seed(42)
    n_samples = 200
    X = np.random.randn(n_samples, 2)
    true_weights = np.array([3.0, 2.0])
    true_bias = 1.0
    y = np.dot(X, true_weights) + true_bias + np.random.randn(n_samples) * 0.5

    print("=" * 70)
    print("Linear Regression: Comparing Adam vs SGD")
    print("=" * 70)
    print(f"\nTrue parameters:")
    print(f"  Weights: {true_weights}")
    print(f"  Bias: {true_bias}")
    print(f"\nTraining on {n_samples} samples with 2 features\n")

    n_iterations = 1000
    learning_rate = 0.01

    # Train with Adam
    print("--- Training with Adam ---")
    model_adam = LinearRegressionWithOptimizer(
        optimizer="adam",
        learning_rate=learning_rate,
        n_iterations=n_iterations,
    )
    model_adam.fit(X, y)
    r2_adam = model_adam.score(X, y)

    print(f"Learned weights: {model_adam.weights}")
    print(f"Learned bias: {model_adam.bias:.4f}")
    print(f"R² score: {r2_adam:.6f}")
    print(f"Final loss: {model_adam.loss_history[-1]:.6f}")

    # Train with SGD (same learning rate)
    print("\n--- Training with SGD (same learning rate) ---")
    model_sgd = LinearRegressionWithOptimizer(
        optimizer="sgd",
        learning_rate=learning_rate,
        n_iterations=n_iterations,
    )
    model_sgd.fit(X, y)
    r2_sgd = model_sgd.score(X, y)

    print(f"Learned weights: {model_sgd.weights}")
    print(f"Learned bias: {model_sgd.bias:.4f}")
    print(f"R² score: {r2_sgd:.6f}")
    print(f"Final loss: {model_sgd.loss_history[-1]:.6f}")

    # Compare convergence speed
    print("\n" + "=" * 70)
    print("Convergence Comparison (Loss over iterations)")
    print("=" * 70)

    milestones = [0, 50, 100, 200, 500, 1000]
    print(f"\n{'Iteration':<12} {'Adam Loss':<15} {'SGD Loss':<15}")
    print("-" * 42)
    for i in milestones:
        if i < len(model_adam.loss_history):
            adam_loss = model_adam.loss_history[i - 1] if i > 0 else model_adam.loss_history[0]
            sgd_loss = model_sgd.loss_history[i - 1] if i > 0 else model_sgd.loss_history[0]
            print(f"{i:<12} {adam_loss:<15.6f} {sgd_loss:<15.6f}")

    print("\n" + "=" * 70)
    print("Key Observations:")
    print("1. Adam typically converges faster than SGD")
    print("2. Both achieve similar final results with good learning rate")
    print("3. Adam is more robust to learning rate choice")
    print("=" * 70)


if __name__ == "__main__":
    main()
