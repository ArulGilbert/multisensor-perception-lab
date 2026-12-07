from nuscenes.nuscenes import NuScenes

nusc = NuScenes(
    version="v1.0-mini",
    dataroot="data/raw/nuscenes",
    verbose=True
)

#Explore scenes
print("\n NUmber of Scenes:", len(nusc.scene))

#get the first scene
scene = nusc.scene[0]

print("\nScene name:",scene["name"])
print("\nScene description:",scene["description"])

#Get the first sample of this scene
sample = nusc.get(
    "sample",
    scene["first_sample_token"]
)

print("\nSensor channels:")

for channel, token in sample["data"].items():
    print(channel, "->", token)

print("---- Inspecting Front Camera -----")
camera_token = sample["data"]["CAM_FRONT"]
camera_record = nusc.get(
    "sample_data",
    camera_token
)

for key, value in camera_record.items():
    print(f"{key}: {value}")



# Retrieve the ego pose
print("\n--- EGO POSE ---")

ego_pose = nusc.get(
    "ego_pose",
    camera_record["ego_pose_token"]
)

for key, value in ego_pose.items():
    print(f"{key}: {value}")


# Retrieve camera calibration
print("\n--- CALIBRATED SENSOR ---")

calibration = nusc.get(
    "calibrated_sensor",
    camera_record["calibrated_sensor_token"]
)

for key, value in calibration.items():
    print(f"{key}: {value}")


print("\n--- LIDAR CALIBRATION ---")

lidar_token = sample["data"]["LIDAR_TOP"]

lidar_record = nusc.get("sample_data", lidar_token)

lidar_calibration = nusc.get(
    "calibrated_sensor",
    lidar_record["calibrated_sensor_token"]
)

for key, value in lidar_calibration.items():
    print(f"{key}: {value}")



print("\n--- SENSOR TIMESTAMPS ---")

for channel in ["CAM_FRONT", "LIDAR_TOP"]:
    token = sample["data"][channel]
    record = nusc.get("sample_data", token)

    print(f"\n{channel}")
    print("Timestamp:", record["timestamp"])
    print("Ego pose token:", record["ego_pose_token"])
    print("Is keyframe:", record["is_key_frame"])

camera_data = nusc.get(
    "sample_data",
    sample["data"]["CAM_FRONT"]
)

lidar_data = nusc.get(
    "sample_data",
    sample["data"]["LIDAR_TOP"]
)

difference_us = abs(
    camera_data["timestamp"] - lidar_data["timestamp"]
)

print("\nTimestamp difference:", difference_us, "microseconds")
print("Timestamp difference:", difference_us / 1000, "milliseconds")



print("\n--- CAMERA EGO POSE ---")

camera_ego_pose = nusc.get(
    "ego_pose",
    camera_data["ego_pose_token"]
)

for key, value in camera_ego_pose.items():
    print(f"{key}: {value}")


print("\n--- LIDAR EGO POSE ---")

lidar_ego_pose = nusc.get(
    "ego_pose",
    lidar_data["ego_pose_token"]
)

for key, value in lidar_ego_pose.items():
    print(f"{key}: {value}")


import numpy as np
from pyquaternion import Quaternion


def create_transform(translation, rotation):
    """
    Create a 4x4 homogeneous transformation matrix.

    translation: [x, y, z]
    rotation: quaternion [w, x, y, z]
    """

    T = np.eye(4)

    # Convert quaternion into a 3x3 rotation matrix
    T[:3, :3] = Quaternion(rotation).rotation_matrix

    # Insert translation into the last column
    T[:3, 3] = translation

    return T


# Vehicle at camera capture time -> Global
T_global_from_ego_camera = create_transform(
    camera_ego_pose["translation"],
    camera_ego_pose["rotation"]
)

# Vehicle at LiDAR capture time -> Global
T_global_from_ego_lidar = create_transform(
    lidar_ego_pose["translation"],
    lidar_ego_pose["rotation"]
)

# LiDAR -> Vehicle
T_ego_from_lidar = create_transform(
    lidar_calibration["translation"],
    lidar_calibration["rotation"]
)

# Camera -> Vehicle
T_ego_from_camera = create_transform(
    calibration["translation"],
    calibration["rotation"]
)


print("LiDAR to Ego:")
print(T_ego_from_lidar)

print("\nCamera to Ego:")
print(T_ego_from_camera)

print("\nEgo at Camera Time to Global:")
print(T_global_from_ego_camera)

print("\nEgo at LiDAR Time to Global:")
print(T_global_from_ego_lidar)


# Inverse transformation: Ego -> Camera
T_camera_from_ego = np.linalg.inv(T_ego_from_camera)

print("\nEgo to Camera:")
print(T_camera_from_ego)

identity_check = T_camera_from_ego @ T_ego_from_camera

print("Inverse verification:")
print(identity_check)

print("\nIs it approximately identity?")
print(np.allclose(identity_check, np.eye(4)))


# Step 1: Invert the camera-time ego pose
T_ego_camera_from_global = np.linalg.inv(
    T_global_from_ego_camera
)

# Step 2: Invert the camera calibration
T_camera_from_ego_camera = np.linalg.inv(
    T_ego_from_camera
)

# Step 3: Chain all transformations
T_camera_from_lidar = (
    T_camera_from_ego_camera
    @ T_ego_camera_from_global
    @ T_global_from_ego_lidar
    @ T_ego_from_lidar
)

print("LiDAR -> Camera transformation:")
print(T_camera_from_lidar)

print("\nRotation determinant:")
print(np.linalg.det(T_camera_from_lidar[:3, :3]))

print("\nHomogeneous last row:")
print(T_camera_from_lidar[3, :])

print("\nRotation orthogonality check:")
R = T_camera_from_lidar[:3, :3]

print(np.allclose(R.T @ R, np.eye(3)))