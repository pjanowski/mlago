import sys
from pathlib import Path

import numpy as np
import pytest

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from kmeans import KMeans  # noqa: E402


def test_fit_predict_flow(clustering_data):
    """Test basic fit and predict flow without errors."""
    X = clustering_data
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)
    labels = kmeans.predict(X)

    assert labels is not None
    assert labels.shape == (len(X),)


def test_centroids_shape(clustering_data):
    """Test that centroids have correct shape."""
    X = clustering_data
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)

    assert kmeans.centroids is not None
    assert kmeans.centroids.shape == (3, 2)  # 3 clusters, 2 features


def test_labels_range(clustering_data):
    """Test that all labels are in valid range [0, n_clusters-1]."""
    X = clustering_data
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X)

    assert np.all(labels >= 0)
    assert np.all(labels < 3)


def test_reproducibility_with_seed(clustering_data):
    """Test that same random_state produces same results."""
    X = clustering_data

    kmeans1 = KMeans(n_clusters=3, random_state=42)
    labels1 = kmeans1.fit_predict(X)

    kmeans2 = KMeans(n_clusters=3, random_state=42)
    labels2 = kmeans2.fit_predict(X)

    assert np.array_equal(labels1, labels2)


def test_inertia_decreases_with_more_clusters():
    """Test that inertia decreases as number of clusters increases."""
    np.random.seed(42)
    X = np.random.randn(100, 2)

    inertias = []
    for k in [2, 3, 5]:
        kmeans = KMeans(n_clusters=k, random_state=42, max_iterations=100)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)

    # More clusters should give lower inertia
    assert inertias[0] > inertias[1] > inertias[2]


def test_empty_cluster_handling():
    """Test behavior when using more clusters than reasonable."""
    np.random.seed(42)
    X = np.random.randn(20, 2)  # Small dataset

    # Many clusters relative to data size
    kmeans = KMeans(n_clusters=10, random_state=42, max_iterations=100)
    kmeans.fit(X)

    # Should not crash
    assert kmeans.centroids.shape[0] == 10
    assert kmeans.labels_ is not None


def test_single_cluster():
    """Test with n_clusters=1 (all points in same cluster)."""
    np.random.seed(42)
    X = np.random.randn(30, 2)

    kmeans = KMeans(n_clusters=1, random_state=42)
    labels = kmeans.fit_predict(X)

    # All points should be labeled 0
    assert np.all(labels == 0)

    # Centroid should be close to mean of data
    assert np.allclose(kmeans.centroids[0], np.mean(X, axis=0), atol=0.1)


def test_fit_predict_equivalence(clustering_data):
    """Test that fit_predict() gives same result as fit() then predict()."""
    X = clustering_data

    # Method 1: fit_predict
    kmeans1 = KMeans(n_clusters=3, random_state=42)
    labels1 = kmeans1.fit_predict(X)

    # Method 2: fit then predict
    kmeans2 = KMeans(n_clusters=3, random_state=42)
    kmeans2.fit(X)
    labels2 = kmeans2.predict(X)

    assert np.array_equal(labels1, labels2)


def test_inertia_is_nonnegative(clustering_data):
    """Test that inertia is always non-negative."""
    X = clustering_data
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)

    assert kmeans.inertia_ >= 0.0


def test_perfect_clustering_low_inertia():
    """Test that well-separated clusters have low inertia."""
    np.random.seed(42)
    # Create very tight, well-separated clusters
    cluster1 = np.random.randn(20, 2) * 0.1
    cluster2 = np.random.randn(20, 2) * 0.1 + np.array([10, 10])
    cluster3 = np.random.randn(20, 2) * 0.1 + np.array([10, 0])
    X = np.vstack([cluster1, cluster2, cluster3])

    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)

    # Inertia should be low for tight clusters
    assert kmeans.inertia_ < 20.0
