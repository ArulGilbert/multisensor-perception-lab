
import numpy as np
import open3d as o3d
from pathlib import Path

from src.detection.ground_segmentation import fit_plane_ransac


# --------------------------------------------------
# 1. Load nuScenes LiDAR data
# --------------------------------------------------

lidar_dir = Path("data/raw/nuscenes/samples/LIDAR_TOP")
lidar_files = sorted(lidar_dir.glob("*.pcd.bin"))

if not lidar_files:
    raise FileNotFoundError(f"No LiDAR files found in {lidar_dir}")

lidar_path = lidar_files[0]

print("Selected LiDAR file:", lidar_path)

# Each point contains: x, y, z, intensity, ring
lidar_data = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)

# Extract XYZ coordinates
points = lidar_data[:, :3]


# --------------------------------------------------
# 2. Inspect point cloud statistics
# --------------------------------------------------

print("\nPoint cloud statistics")
print("Total points:", len(points))

for axis, name in enumerate(["X", "Y", "Z"]):
    print(f"{name} range:", points[:, axis].min(), points[:, axis].max())
    print(f"{name} percentiles:",
          np.percentile(points[:, axis], [0, 10, 25, 50, 75, 90, 100]))



# --------------------------------------------------
# 3. Run RANSAC plane fitting
# --------------------------------------------------

plane, inliers = fit_plane_ransac(
    points,
    num_iterations=1000,
    distance_threshold=0.15,
    max_angle_degrees=15
)

ground_points = points[inliers]
non_ground_points = points[~inliers]

print("\nRANSAC results")
print("Estimated plane:", plane)
print("Ground candidates:", len(ground_points))
print("Non-ground candidates:", len(non_ground_points))

# Inspect the points selected as RANSAC inliers
print("\nGround candidate Z range:")
print(ground_points[:, 2].min(), ground_points[:, 2].max())

print("\nGround candidate XYZ percentiles:")
print(np.percentile(
    ground_points,
    [5, 25, 50, 75, 95],
    axis=0
))

# Visualize only RANSAC inliers
ground_candidates_pcd = o3d.geometry.PointCloud()
ground_candidates_pcd.points = o3d.utility.Vector3dVector(ground_points)
ground_candidates_pcd.paint_uniform_color([0.0, 1.0, 0.0])

o3d.visualization.draw_geometries(
    [ground_candidates_pcd],
    window_name="RANSAC Inliers Only",
    width=1280,
    height=720
)

# --------------------------------------------------
# 4. Inspect estimated plane orientation
# --------------------------------------------------

normal = plane[:3]
vertical = np.array([0, 0, 1])

cos_angle = abs(np.dot(normal, vertical)) / (
    np.linalg.norm(normal) * np.linalg.norm(vertical)
)

angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

print("Plane normal:", normal)
print("Plane angle relative to vertical:", angle, "degrees")


# --------------------------------------------------
# 5. Visualize original point cloud by height
# --------------------------------------------------

original_pcd = o3d.geometry.PointCloud()
original_pcd.points = o3d.utility.Vector3dVector(points)

z_values = points[:, 2]
z_normalized = (z_values - z_values.min()) / (
    z_values.max() - z_values.min()
)

colors = np.zeros((len(points), 3))
colors[:, 0] = z_normalized
colors[:, 1] = 1 - z_normalized
colors[:, 2] = 0.5

original_pcd.colors = o3d.utility.Vector3dVector(colors)

axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)

o3d.visualization.draw_geometries(
    [original_pcd, axes],
    window_name="Original nuScenes LiDAR - Height",
    width=1280,
    height=720
)


# --------------------------------------------------
# 6. Visualize RANSAC segmentation
# --------------------------------------------------

ground_pcd = o3d.geometry.PointCloud()
ground_pcd.points = o3d.utility.Vector3dVector(ground_points)
ground_pcd.paint_uniform_color([0.1, 0.8, 0.1])

non_ground_pcd = o3d.geometry.PointCloud()
non_ground_pcd.points = o3d.utility.Vector3dVector(non_ground_points)
non_ground_pcd.paint_uniform_color([0.9, 0.2, 0.2])

o3d.visualization.draw_geometries(
    [
        ground_pcd,
        non_ground_pcd,
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)
    ],
    window_name="RANSAC Ground Segmentation",
    width=1280,
    height=720
)


# --------------------------------------------------
# 7. Visualize estimated plane over original cloud
# --------------------------------------------------

a, b, c, d = plane

x_range = np.linspace(-20, 20, 50)
y_range = np.linspace(-20, 20, 50)

xx, yy = np.meshgrid(x_range, y_range)
zz = -(a * xx + b * yy + d) / c

print("\nPlane mesh Z range:", zz.min(), zz.max())

vertices = np.column_stack((
    xx.ravel(),
    yy.ravel(),
    zz.ravel()
))

triangles = []

for i in range(len(x_range) - 1):
    for j in range(len(y_range) - 1):
        idx = i * len(y_range) + j

        triangles.append([idx, idx + len(y_range), idx + 1])
        triangles.append([
            idx + 1,
            idx + len(y_range),
            idx + len(y_range) + 1
        ])

mesh = o3d.geometry.TriangleMesh(
    vertices=o3d.utility.Vector3dVector(vertices),
    triangles=o3d.utility.Vector3iVector(triangles)
)

mesh.paint_uniform_color([0.0, 0.0, 1.0])
mesh.compute_vertex_normals()

# Visualize only the plane mesh
mesh.paint_uniform_color([0.0, 0.0, 1.0])
mesh.compute_vertex_normals()

o3d.visualization.draw_geometries(
    [mesh],
    window_name="RANSAC Plane Only",
    width=1280,
    height=720
)

# Make the original cloud smaller and lighter
original_gray = o3d.geometry.PointCloud()
original_gray.points = o3d.utility.Vector3dVector(points)
original_gray.paint_uniform_color([0.7, 0.7, 0.7])

vis = o3d.visualization.Visualizer()
vis.create_window(
    window_name="Plane and LiDAR Cloud",
    width=1280,
    height=720
)

vis.add_geometry(original_gray)
vis.add_geometry(mesh)

vis.run()
vis.destroy_window()


# Top-down view of RANSAC inliers

vis = o3d.visualization.Visualizer()
vis.create_window(
    window_name="RANSAC Inliers - Top View",
    width=1280,
    height=720
)

vis.add_geometry(ground_candidates_pcd)

view_control = vis.get_view_control()
view_control.set_up([0, 0, 1])
view_control.set_front([0, 1, 0])
view_control.set_lookat([0, 0, 0])
view_control.set_zoom(0.15)

vis.run()
vis.destroy_window()
# Spatial spread of RANSAC inliers

print("\nGround candidate spatial spread:")

for axis, name in enumerate(["X", "Y", "Z"]):
    print(
        f"{name} spread:",
        ground_points[:, axis].min(),
        "to",
        ground_points[:, axis].max()
    )

# Standard deviation tells us how dispersed the points are
print("\nGround candidate standard deviation:")
print(np.std(ground_points, axis=0))

# Count inliers in X-coordinate bins

print("\nInlier distribution along X:")

x_bins = np.arange(-110, 111, 10)
x_counts, _ = np.histogram(ground_points[:, 0], bins=x_bins)

for i in range(len(x_counts)):
    if x_counts[i] > 0:
        print(
            f"X: {x_bins[i]:6.1f} to {x_bins[i+1]:6.1f} m"
            f" | Points: {x_counts[i]}"
        )