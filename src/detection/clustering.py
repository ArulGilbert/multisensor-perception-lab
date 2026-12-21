from collections import deque

import numpy as np
from scipy.spatial import cKDTree

def range_based_eps(points, k=1.3, eps_min=0.2, eps_max=1.0):
    """One eps per point, growing with its distance from the sensor."""
    ranges = np.linalg.norm(points, axis=1)
    return np.clip(k * ranges * 0.0232, eps_min, eps_max)


def euclidean_clustering(points, eps=0.5, min_size=10, max_size=5000):
    """Group points into clusters. Returns a list of index arrays, one per cluster."""
    tree = cKDTree(points)
    eps = np.broadcast_to(eps, len(points))
    visited = np.zeros(len(points), dtype=bool)
    clusters = []

    for seed in range(len(points)):
        if visited[seed]:
            continue

        # start a new cluster from an unvisited point
        visited[seed] = True
        queue = deque([seed])
        members = []

        while queue:
            current = queue.popleft()
            members.append(current)

            # all points within eps of the current point (includes itself)
            for neighbour in tree.query_ball_point(points[current], r=eps[current]):
                if not visited[neighbour]:
                    visited[neighbour] = True  # mark when queued, not when popped
                    queue.append(neighbour)

        # keep only clusters of a sensible size
        if min_size <= len(members) <= max_size:
            clusters.append(np.array(members))

    return clusters