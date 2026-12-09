# Existing statistical experiments
import numpy as np
import matplotlib.pyplot as plt

from nuscenes.nuscenes import NuScenes

from src.dataset.pointcloud import load_lidar_points


# Initialize dataset
nusc = NuScenes(
    version="v1.0-mini",
    dataroot="data/raw/nuscenes",
    verbose=False
)

# Get first sample
scene = nusc.scene[0]

sample = nusc.get(
    "sample",
    scene["first_sample_token"]
)

# Load point cloud
points, lidar_record = load_lidar_points(
    nusc,
    sample
)

xyz = points[:, :3]

# Calculate horizontal distances
distances = np.sqrt(
    xyz[:, 0]**2 + xyz[:, 1]**2
)


# Plot vertical distribution
plt.figure(figsize=(10, 5))

plt.hist(
    xyz[:, 2],
    bins=100
)

plt.xlabel("Z coordinate (metres)")
plt.ylabel("Number of points")
plt.title("LiDAR Vertical Point Distribution")
plt.grid(alpha=0.3)

plt.tight_layout()

# plt.savefig(
#     "assets/screenshots/lidar_vertical_distribution.png",
#     dpi=150,
#     bbox_inches="tight"
# )
# Investigate points near the sensor origin

thresholds = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]

print("\nNear-origin point analysis")

for threshold in thresholds:

    count = np.sum(distances < threshold)

    print(
        f"Within {threshold} metres: {count} points"
    )
# plt.show()

# plt.close()
# Actual 3D distance from LiDAR origin

ranges_3d = np.linalg.norm(xyz, axis=1)

print("\n3D distance analysis")

for threshold in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]:

    count = np.sum(ranges_3d < threshold)

    print(f"Within {threshold} metres: {count} points")