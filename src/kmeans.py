"""
K-Means Clustering implementation from scratch using NumPy.

K-Means is an unsupervised learning algorithm that groups data into K clusters.
Each cluster is represented by its centroid (center point).

Algorithm:
1. Initialize: Randomly select K points as initial centroids
2. Assignment: Assign each point to the nearest centroid
3. Update: Recalculate centroids as the mean of assigned points
4. Repeat steps 2-3 until convergence (centroids stop moving)

The algorithm minimizes within-cluster variance (inertia):
    sum of squared distances from points to their assigned centroids
"""

import numpy as np


class KMeans:
    """
    K-Means clustering using Lloyd's algorithm.

    Example:
        >>> X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8], [1, 0.6], [9, 11]])
        >>> kmeans = KMeans(n_clusters=2, random_state=42)
        >>> labels = kmeans.fit_predict(X)
        >>> print(labels)  # Cluster assignments for each point
        >>> print(kmeans.centroids)  # Final cluster centers
    """

    def __init__(self, n_clusters: int = 3, max_iterations: int = 100, random_state: int = None):
        """
        Initialize K-Means clustering.

        Args:
            n_clusters: Number of clusters (K)
            max_iterations: Maximum number of iterations
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None

    def _initialize_centroids(self, X: np.ndarray) -> np.ndarray:
        """
        Initialize centroids by randomly selecting K points from the data.

        Args:
            X: Data of shape (n_samples, n_features)

        Returns:
            Initial centroids of shape (n_clusters, n_features)
        """
        np.random.seed(self.random_state)
        # Randomly select K indices without replacement
        random_indices = np.random.choice(len(X), self.n_clusters, replace=False)
        return X[random_indices]

    def _assign_clusters(self, X: np.ndarray) -> np.ndarray:
        """
        Assign each point to the nearest centroid.

        Uses Euclidean distance: ||x - centroid||²

        Args:
            X: Data of shape (n_samples, n_features)

        Returns:
            Cluster labels of shape (n_samples,)
        """
        # Compute distances from each point to each centroid
        # Shape: (n_samples, n_clusters)
        distances = np.zeros((len(X), self.n_clusters))
        for i, centroid in enumerate(self.centroids):
            # Euclidean distance: sqrt(sum((x - c)²))
            # We can skip sqrt since we only care about relative distances
            distances[:, i] = np.sum((X - centroid) ** 2, axis=1)

        # Assign each point to the closest centroid
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Update centroids as the mean of points in each cluster.

        Args:
            X: Data of shape (n_samples, n_features)
            labels: Cluster assignments of shape (n_samples,)

        Returns:
            New centroids of shape (n_clusters, n_features)
        """
        new_centroids = np.zeros((self.n_clusters, X.shape[1]))
        for k in range(self.n_clusters):
            # Get all points assigned to cluster k
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                # Centroid = mean of all points in the cluster
                new_centroids[k] = np.mean(cluster_points, axis=0)
            else:
                # If cluster is empty, keep the old centroid
                # (or could reinitialize randomly)
                new_centroids[k] = self.centroids[k]

        return new_centroids

    def _compute_inertia(self, X: np.ndarray, labels: np.ndarray) -> float:
        """
        Compute inertia (within-cluster sum of squares).

        Inertia = sum of squared distances from each point to its centroid

        Lower inertia = tighter clusters

        Args:
            X: Data of shape (n_samples, n_features)
            labels: Cluster assignments of shape (n_samples,)

        Returns:
            Inertia value
        """
        inertia = 0.0
        for k in range(self.n_clusters):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                # Sum of squared distances to centroid
                inertia += np.sum((cluster_points - self.centroids[k]) ** 2)
        return inertia

    def fit(self, X: np.ndarray) -> "KMeans":
        """
        Fit K-Means clustering to data.

        Args:
            X: Training data of shape (n_samples, n_features)

        Returns:
            self
        """
        # Step 1: Initialize centroids randomly
        self.centroids = self._initialize_centroids(X)

        # Iterate until convergence or max iterations
        for iteration in range(self.max_iterations):
            # Step 2: Assign points to nearest centroid
            labels = self._assign_clusters(X)

            # Step 3: Update centroids
            new_centroids = self._update_centroids(X, labels)

            # Check for convergence (centroids don't change)
            if np.allclose(self.centroids, new_centroids):
                print(f"Converged after {iteration + 1} iterations")
                break

            self.centroids = new_centroids

        # Final assignments and inertia
        self.labels_ = self._assign_clusters(X)
        self.inertia_ = self._compute_inertia(X, self.labels_)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Data of shape (n_samples, n_features)

        Returns:
            Cluster labels of shape (n_samples,)
        """
        return self._assign_clusters(X)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the model and return cluster labels.

        Args:
            X: Training data of shape (n_samples, n_features)

        Returns:
            Cluster labels of shape (n_samples,)
        """
        self.fit(X)
        return self.labels_


def main():
    """Example usage of K-Means clustering."""
    # Generate synthetic data with 3 clear clusters
    np.random.seed(42)

    # Cluster 1: centered at (0, 0)
    cluster1 = np.random.randn(30, 2) * 0.5 + np.array([0, 0])

    # Cluster 2: centered at (5, 5)
    cluster2 = np.random.randn(30, 2) * 0.5 + np.array([5, 5])

    # Cluster 3: centered at (5, 0)
    cluster3 = np.random.randn(30, 2) * 0.5 + np.array([5, 0])

    # Combine all data
    X = np.vstack([cluster1, cluster2, cluster3])

    # Apply K-Means
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X)

    print(f"Cluster centroids:\n{kmeans.centroids}\n")
    print(f"Inertia (within-cluster sum of squares): {kmeans.inertia_:.4f}\n")
    print(f"Cluster assignments (first 10 points): {labels[:10]}")
    print(f"\nCluster sizes:")
    for k in range(3):
        print(f"  Cluster {k}: {np.sum(labels == k)} points")

    # Demonstrate the elbow method (finding optimal K)
    print("\n--- Elbow Method (finding optimal K) ---")
    inertias = []
    K_range = range(1, 8)
    for k in K_range:
        kmeans_temp = KMeans(n_clusters=k, random_state=42)
        kmeans_temp.fit(X)
        inertias.append(kmeans_temp.inertia_)
        print(f"K={k}: inertia={kmeans_temp.inertia_:.4f}")

    print("\nLook for the 'elbow' - where inertia stops decreasing rapidly")
    print("For this data, K=3 should be optimal (where we generated the data)")


if __name__ == "__main__":
    main()
