# Existing LIDAR inspection
from nuscenes.nuscenes import NuScenes

from src.dataset.pointcloud import load_lidar_points

import numpy as np

# Initialize nuScenes
nusc = NuScenes(
    version="v1.0-mini",
    dataroot="data/raw/nuscenes",
    verbose=True
)

# Select the first scene and its first sample
scene = nusc.scene[0]

sample = nusc.get(
    "sample",
    scene["first_sample_token"]
)

# Load the LiDAR point cloud
points, lidar_record = load_lidar_points(
    nusc,
    sample
)

# Inspect the results
print("\nLiDAR file:", lidar_record["filename"])

print("Timestamp:", lidar_record["timestamp"])

print("Total points:", len(points))

print("Point cloud shape:", points.shape)

print("\nFirst 5 points:")
print(points[:5])

print("\nXYZ minimum:")
print(points[:, :3].min(axis=0))

print("\nXYZ maximum:")
print(points[:, :3].max(axis=0))


print("\nData type:", points.dtype)

print("Memory usage:", points.nbytes, "bytes")

xyz = points[:, :3]

print("XYZ shape:", xyz.shape)

print("Intensity range:")
print(points[:, 3].min(), points[:, 3].max())

print("Unique ring indices:")
print(np.unique(points[:, 4]))

print("Number of unique rings:")
print(len(np.unique(points[:, 4])))

import open3d as o3d
# Extract XYZ coordinates
xyz = points[:, :3]

# Create an Open3D point cloud
pcd = o3d.geometry.PointCloud()

# Convert NumPy coordinates into Open3D format
pcd.points = o3d.utility.Vector3dVector(xyz)

# Assign a uniform color
pcd.paint_uniform_color([0.2, 0.7, 1.0])

# Display coordinate axes
coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=3.0,
    origin=[0, 0, 0]
)

# Visualize
o3d.visualization.draw_geometries(
    [pcd, coordinate_frame],
    window_name="nuScenes LiDAR Point Cloud",
    width=1280,
    height=800
)

# Calculate horizontal distance from LiDAR
distances = np.sqrt(
    xyz[:, 0]**2 + xyz[:, 1]**2
)

print("\nDistance statistics")

print("Minimum:", distances.min())
print("Maximum:", distances.max())
print("Mean:", distances.mean())
print("Median:", np.median(distances))

# Divide the environment into distance bands
distance_bands = [
    (0, 10),
    (10, 20),
    (20, 30),
    (30, 40),
    (40, 50),
    (50, 75),
    (75, 100),
    (100, float("inf"))
]

for lower, upper in distance_bands:

    count = np.sum(
        (distances >= lower) &
        (distances < upper)
    )

    print(
        f"{lower:>3}-{upper:>6} metres: "
        f"{count:>6} points"
    )

print("\nVertical distribution")

print("Minimum Z:", xyz[:, 2].min())
print("Maximum Z:", xyz[:, 2].max())

print("Z percentiles:")

for p in [0, 10, 25, 50, 75, 90, 100]:

    value = np.percentile(xyz[:, 2], p)

    print(f"{p}%: {value:.2f} metres")

# Find the 10 points closest to the LiDAR origin

closest_indices = np.argsort(distances)[:10]

print("\n10 closest points:")

for idx in closest_indices:

    print(
        f"XYZ: {xyz[idx]}, "
        f"Horizontal distance: {distances[idx]:.6f}, "
        f"Intensity: {points[idx, 3]}, "
        f"Ring: {points[idx, 4]}"
    )

print("\nApproximate radial point density")

for lower, upper in distance_bands:

    if upper == float("inf"):
        continue

    count = np.sum(
        (distances >= lower) &
        (distances < upper)
    )

    area = np.pi * (upper**2 - lower**2)

    density = count / area

    print(
        f"{lower:>2}-{upper:>2} m: "
        f"{density:.2f} points/m²"
    )

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.hist(
    xyz[:, 2],
    bins=100
)

plt.xlabel("Z coordinate (metres)")
plt.ylabel("Number of points")
plt.title("LiDAR Vertical Point Distribution")

plt.grid(alpha=0.3)
plt.show()