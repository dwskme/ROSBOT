# ROSBOT — Autonomous Lane-Following Robot (ROS 2 + PyTorch U-Net)

End-to-end computer vision and autonomous steering stack built for a **Wheeltec ROSbot / NVIDIA Jetson Nano** running **ROS 2**. Combines a custom-trained **PyTorch U-Net** semantic lane segmentation model with real-time ROS 2 perception, **PID steering control**, and live debug visualization.

---

## System Architecture

```mermaid
flowchart LR
    Cam["RGB Camera (sensor_msgs/Image)"] --> LF["lane_follower_node\n(PyTorch U-Net + CUDA)"]
    LF -->|"/lane_center (Float32)"| SC["steering_controller_node\n(PID: kp=0.005, kd=0.002)"]
    Odom["/odom (Odometry)"] --> SC
    SC -->|"/cmd_vel (Twist)"| Base["Wheeltec / Jetson Nano Base"]
    LF -->|"/lane_debug (Image)"| RQT["rqt_image_view"]
    SC -->|"/steering_viz (Image)"| RQT
```

---

## Key Features

- **Real-Time U-Net Lane Segmentation**: Runs PyTorch U-Net inference on **Jetson Nano CUDA** (with automatic CPU fallback) to isolate lane markings and compute the lateral lane center offset.
- **Closed-Loop PID Steering Control**: `steering_controller_node` fuses `/lane_center` and `/odom` through a tuned PID controller (`kp=0.005, ki=0.0, kd=0.002`) to publish smooth `/cmd_vel` (`geometry_msgs/Twist`) commands.
- **Live Visual Telemetry**: Publishes segmented lane masks to `/lane_debug` and steering overlays to `/steering_viz`, auto-launched via `rqt_image_view` in `lane_follower.launch.py`.
- **Complete Offline Training & Testing Pipeline**: Includes CVAT XML annotation parsing (`cvat_parser.py`), PyTorch training (`train.py`), and offline video inference (`test_video_inference.py`) so models can be iterated and validated without robot hardware.

---

## ROS 2 Interface

| Node | Subscribed Topics | Published Topics | Parameters |
| --- | --- | --- | --- |
| `lane_follower_node` | Camera RGB `Image` | `/lane_center` (`Float32`), `/lane_debug` (`Image`) | `model_path` (path to `lane_unet.pth`) |
| `steering_controller_node` | `/lane_center` (`Float32`), `/odom` (`Odometry`) | `/cmd_vel` (`Twist`), `/steering_viz` (`Image`) | PID (`kp=0.005`, `ki=0.0`, `kd=0.002`) |

---

## Repository Structure (Standard ROS 2 `colcon` Layout)

```text
ROSBOT/
├── ros2_ws/
│   └── src/
│       └── rosbot_lane_follower_v2/     # Standard ROS 2 package (Jetson Nano / Wheeltec)
│           ├── launch/lane_follower.launch.py
│           ├── models/check_model.py
│           ├── rosbot_lane_follower_v2/
│           │   ├── lane_follower_node.py
│           │   ├── steering_controller_node.py
│           │   ├── unet_model.py
│           │   ├── postprocess.py
│           │   ├── transforms.py
│           │   └── utils.py
│           ├── package.xml
│           └── setup.py
├── training/                            # Offline U-Net training & video inference
│   ├── model/unet.py
│   ├── cvat_parser.py                   # Parse CVAT XML lane annotations into masks
│   ├── train.py                         # Train U-Net lane segmentation model
│   ├── transforms.py
│   ├── postprocess.py
│   ├── utils.py
│   └── test_video_inference.py          # Test trained weights offline on video files
├── experiments/
│   └── lane_follower_node_modified.py   # Experimental node variant
├── requirements.txt
└── .gitignore
```

> **Note**: The original early prototype (`v2.py`, `train_unet.py`, raw sample frames) is preserved on branch `archive/v1-prototype`. Large datasets, videos, and `.pth` weights are excluded via `.gitignore` to keep the repository lightweight.

---

## Deployment on Jetson Nano / Wheeltec ROSbot

1. **Build the ROS 2 package** inside `ros2_ws/`:
   ```bash
   cd ros2_ws
   colcon build --packages-select rosbot_lane_follower_v2
   source install/setup.bash
   ```
2. **Place your trained weights** at `ros2_ws/src/rosbot_lane_follower_v2/models/lane_unet.pth` (or override `model_path` in `launch/lane_follower.launch.py`).
3. **Launch the full perception + steering + visualization stack**:
   ```bash
   ros2 launch rosbot_lane_follower_v2 lane_follower.launch.py
   ```

---

## Offline Training & Video Inference (No Robot Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Convert CVAT XML lane annotations into binary masks
python training/cvat_parser.py

# 2. Train the U-Net model (outputs lane_unet.pth)
python training/train.py

# 3. Validate trained weights on a recorded driving video
python training/test_video_inference.py
```
