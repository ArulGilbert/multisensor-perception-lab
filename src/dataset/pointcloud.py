
import os
import numpy as np


def load_lidar_points(nusc, sample, channel="LIDAR_TOP"):
    """
    Load a LiDAR point cloud from a nuScenes sample.

    Returns:
        points: NumPy array with shape (N, 5)
                Columns: x, y, z, intensity, ring index

        lidar_record: Original nuScenes sample_data record
    """

    # Get the sample_data token for the requested sensor
    lidar_token = sample["data"][channel]

    # Retrieve metadata for this sensor measurement
    lidar_record = nusc.get("sample_data", lidar_token)

    # Construct the actual file path
    lidar_path = os.path.join(
        nusc.dataroot,
        lidar_record["filename"]
    )

    # Read binary data as float32
    raw_points = np.fromfile(
        lidar_path,
        dtype=np.float32
    )

    # Group every five values into one point
    points = raw_points.reshape(-1, 5)

    return points, lidar_record
