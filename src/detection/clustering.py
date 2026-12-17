from collections import deque

import numpy as np
from scipy.spatial import cKDTree


def euclidean_clustering(points, eps=0.5, min_size=10, max_size=5000):
    """Group points into clusters. Returns a list of index arrays, one per cluster."""
    tree = cKDTree(points)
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
            for neighbour in tree.query_ball_point(points[current], r=eps):
                if not visited[neighbour]:
                    visited[neighbour] = True  # mark when queued, not when popped
                    queue.append(neighbour)

        # keep only clusters of a sensible size
        if min_size <= len(members) <= max_size:
            clusters.append(np.array(members))

    return clusters