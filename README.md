# Multisensor Perception Lab

An end-to-end autonomous perception project exploring how cameras and LiDAR work together to understand dynamic environments.

Using the **nuScenes Mini dataset**, this project focuses on building a camera–LiDAR perception pipeline, covering:

- **Dataset Exploration:** Understand multi-sensor data, timestamps, scenes, and annotations.
- **Point Cloud Processing:** Load, filter, downsample, and visualize 3D LiDAR data.
- **Camera–LiDAR Calibration:** Understand coordinate transformations and project LiDAR points onto camera images.
- **3D Visualization:** Visualize object annotations and 3D bounding boxes across sensor views.
- **Multi-Object Tracking:** Track persistent object IDs, estimate velocities, and analyze trajectories.
- **Sensor Fusion:** Combine camera and LiDAR information for improved object perception.

### Final Goal

Build an interactive **Streamlit dashboard** to explore scenes, camera images, LiDAR point clouds, 3D bounding boxes, object tracking, and sensor fusion results.

The project is structured as a progressive learning journey, moving from understanding raw sensor data to implementing an integrated multisensor perception system.