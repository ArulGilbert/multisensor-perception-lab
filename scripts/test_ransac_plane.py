# Generate synthetic data and test RANSAC

import numpy as np

from src.detection.ground_segmentation import (
    fit_plane_ransac
)


# Reproducible synthetic dataset
rng = np.random.default_rng(42)


# 1. Generate ground points
num_ground = 5000

ground_x = rng.uniform(-20, 20, num_ground)
ground_y = rng.uniform(-20, 20, num_ground)

ground_z = (
    -1.8 +
    rng.normal(0, 0.03, num_ground)
)

ground_points = np.column_stack((
    ground_x,
    ground_y,
    ground_z
))


# 2. Generate obstacle points
num_obstacles = 1500

obstacle_x = rng.uniform(-20, 20, num_obstacles)
obstacle_y = rng.uniform(-20, 20, num_obstacles)

obstacle_z = rng.uniform(
    -0.5,
    4.0,
    num_obstacles
)

obstacle_points = np.column_stack((
    obstacle_x,
    obstacle_y,
    obstacle_z
))


# 3. Combine both datasets
points = np.vstack((
    ground_points,
    obstacle_points
))

# Shuffle points
rng.shuffle(points)


print("Total points:", len(points))


# 4. Run RANSAC
plane, inliers = fit_plane_ransac(
    points,
    num_iterations=500,
    distance_threshold=0.15
)


# 5. Separate ground and non-ground
ground = points[inliers]
non_ground = points[~inliers]


# 6. Display results
print("\nEstimated plane:")
print(plane)

print("\nSegmentation results:")

print("Total points:", len(points))
print("Ground candidates:", len(ground))
print("Non-ground candidates:", len(non_ground))

print(
    "Ground percentage:",
    round(len(ground) / len(points) * 100, 2),
    "%"
)


import open3d as o3d

# Separate points using the RANSAC inlier mask
ground_points = points[inliers]
non_ground_points = points[~inliers]

# Create Open3D point clouds
ground_pcd = o3d.geometry.PointCloud()
ground_pcd.points = o3d.utility.Vector3dVector(ground_points)
ground_pcd.paint_uniform_color([0.1, 0.8, 0.1])  # Green

non_ground_pcd = o3d.geometry.PointCloud()
non_ground_pcd.points = o3d.utility.Vector3dVector(non_ground_points)
non_ground_pcd.paint_uniform_color([0.9, 0.2, 0.2])  # Red

# Add coordinate axes
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=1.0,
    origin=[0, 0, 0]
)

# Visualize
o3d.visualization.draw_geometries([
    ground_pcd,
    non_ground_pcd,
    axes
])


