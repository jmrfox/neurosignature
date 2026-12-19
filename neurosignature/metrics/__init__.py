"""Distance metrics for comparing system descriptors."""

from .distances import (
    euclidean_distance,
    cosine_distance,
    mahalanobis_distance,
    compute_pairwise_distance_matrix,
    compute_distance_statistics,
)
from .spike_trains import (
    van_rossum_distance,
    schreiber_similarity,
    schreiber_reliability,
    spike_times_ms,
)

__all__ = [
    "van_rossum_distance",
    "schreiber_similarity",
    "schreiber_reliability",
    "spike_times_ms",
    "euclidean_distance",
    "cosine_distance",
    "mahalanobis_distance",
    "compute_pairwise_distance_matrix",
    "compute_distance_statistics",
]
