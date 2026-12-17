import numpy as np

from src.detection.clustering import euclidean_clustering

rng = np.random.default_rng(0)

# blob A: 30 points around the origin, blob B: 40 points 5 m away
blob_a = rng.normal([0, 0, 0], 0.1, size=(30, 3))
blob_b = rng.normal([5, 0, 0], 0.1, size=(40, 3))

# 5 isolated points (too few) and one lone point
small = rng.normal([10, 0, 0], 0.1, size=(5, 3))
lone = np.array([[20.0, 20.0, 0.0]])

points = np.vstack([blob_a, blob_b, small, lone])

clusters = euclidean_clustering(points, eps=0.5, min_size=10, max_size=5000)
print("clusters found:", len(clusters))
print("sizes:", [len(c) for c in clusters])  # expect [30, 40]

# the far pedestrian from Lesson 4: two slices of 6 points, 0.9 m apart
slice_1 = np.column_stack([np.linspace(0, 0.5, 6), np.zeros(6), np.zeros(6)])
slice_2 = slice_1 + [0, 0, 0.9]
pedestrian = np.vstack([slice_1, slice_2])

print("pedestrian, eps=0.5:", len(euclidean_clustering(pedestrian, eps=0.5, min_size=10)))  # expect 0
print("pedestrian, eps=1.0:", len(euclidean_clustering(pedestrian, eps=1.0, min_size=10)))  # expect 1