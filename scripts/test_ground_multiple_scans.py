
import numpy as np
from pathlib import Path

from src.detection.ground_segmentation import fit_plane_ransac


lidar_dir = Path("data/raw/nuscenes/samples/LIDAR_TOP")
lidar_files = sorted(lidar_dir.glob("*.pcd.bin"))

# Select five scans distributed across the available files
indices = np.linspace(
    0, len(lidar_files) - 1, 5, dtype=int
)

print("Testing ground segmentation on 5 scans\n")

for index in indices:

    lidar_path = lidar_files[index]

    lidar_data = np.fromfile(
        lidar_path, dtype=np.float32
    ).reshape(-1, 5)

    points = lidar_data[:, :3]

    plane, inliers = fit_plane_ransac(
        points,
        num_iterations=1000,
        distance_threshold=0.15,
        max_angle_degrees=15
    )

    angle = np.degrees(
        np.arccos(
            np.clip(
                abs(plane[2]) / np.linalg.norm(plane[:3]),
                0.0,
                1.0
            )
        )
    )

    ground_count = np.count_nonzero(inliers)
    ground_percentage = ground_count / len(points) * 100

    print("--------------------------------------")
    print("File:", lidar_path.name)
    print("Total points:", len(points))
    print("Ground points:", ground_count)
    print(f"Ground percentage: {ground_percentage:.2f}%")
    print(f"Plane angle: {angle:.2f} degrees")
    print("Plane:", plane)
