import time
from pathlib import Path

import numpy as np

from src.detection.clustering import euclidean_clustering
from src.detection.ground_segmentation import fit_plane_ransac

# 1. load the first keyframe scan (x, y, z, intensity, ring)
lidar_dir = Path("data/raw/nuscenes/samples/LIDAR_TOP")
lidar_path = sorted(lidar_dir.glob("*.pcd.bin"))[0]
points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
print("total points:", len(points))
# print("Points:", points)

# 2. crop the car-roof returns within 1 m of the sensor
distance = np.linalg.norm(points, axis=1)
points = points[distance > 1.0]
print("after crop:", len(points))

# 3. remove the ground
plane, ground_mask = fit_plane_ransac(
    points, num_iterations=1000, distance_threshold=0.15, max_angle_degrees=15
)
non_ground = points[~ground_mask]
print("non-ground points:", len(non_ground))
print("ground points:", ground_mask.sum())

# 4. cluster the non-ground points and time it
start = time.perf_counter()
clusters = euclidean_clustering(non_ground, eps=0.5, min_size=10, max_size=5000)
elapsed = time.perf_counter() - start

sizes = sorted((len(c) for c in clusters), reverse=True)
print(f"clusters: {len(clusters)}  (took {elapsed:.2f} s)")
print("sizes:", sizes)
print("points in clusters:", sum(sizes), "of", len(non_ground))

for eps in [0.3, 0.5, 0.8, 1.2]:
    result = euclidean_clustering(non_ground, eps=eps, min_size=10, max_size=5000)
    sizes = sorted((len(c) for c in result), reverse=True)
    print(f"eps={eps}: {len(result)} clusters, largest {sizes[:3]}, "
          f"clustered {sum(sizes)} of {len(non_ground)}")

# bounding-box size of every cluster
extents = np.array([non_ground[c].max(axis=0) - non_ground[c].min(axis=0)
                    for c in clusters])
length = extents[:, :2].max(axis=1)   # longest horizontal side
height = extents[:, 2]

# keep only clusters that could be a vehicle, pedestrian or similar
is_object = (length <= 12.0) & (height <= 4.0)
print("object-sized clusters:", is_object.sum(), "of", len(clusters))

# object clusters get random colours, rejected structures are red
rng = np.random.default_rng(0)
colors = np.full((len(non_ground), 3), 0.6)
for c, ok in zip(clusters, is_object):
    colors[c] = rng.random(3) if ok else [1.0, 0.0, 0.0]

import open3d as o3d

# size of the three biggest clusters in metres (x, y, z extent)
for c in sorted(clusters, key=len, reverse=True)[:3]:
    extent = non_ground[c].max(axis=0) - non_ground[c].min(axis=0)
    print(len(c), "points, extent (m):", extent.round(1))

# # colour each cluster randomly, unclustered points grey
# rng = np.random.default_rng(0)
# colors = np.full((len(non_ground), 3), 0.6)
# for c in clusters:
#     colors[c] = rng.random(3)

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(non_ground)
pcd.colors = o3d.utility.Vector3dVector(colors)

axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)
o3d.visualization.draw_geometries([pcd, axes], window_name="Euclidean clusters")