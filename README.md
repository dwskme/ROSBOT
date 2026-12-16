# ROSBOT (Mator) — Autonomous Lane-Following Robot

<p align="center">
  <img src="assets/mator.jpg" alt="Mator — Autonomous Lane-Following ROSbot on Track" width="420">
  <img src="assets/demo.gif" alt="Mator Lane-Following Demo" width="420">
</p>

End-to-end computer vision and autonomous steering stack built for **Mator** — a **Wheeltec ROSbot / NVIDIA Jetson Nano** running **ROS 2**. Combines a custom-trained **PyTorch U-Net** (~26,000-image dataset), an OpenCV preprocessing pipeline (**Gaussian Blur, Canny Edge Detection, Hough Line Transform**), and closed-loop **PID steering control**.

---

## System Architecture

```mermaid
flowchart LR
    Cam["RGB Camera (sensor_msgs/Image)"] --> LF["lane_follower_node\n(OpenCV + PyTorch U-Net / CUDA)"]
    LF -->|"/lane_center (Float32)"| SC["steering_controller_node\n(PID: kp=0.005, kd=0.002)"]
    Odom["/odom (Odometry)"] --> SC
    SC -->|"/cmd_vel (Twist)"| Base["Wheeltec / Jetson Nano Base"]
    LF -->|"/lane_debug (Image)"| Viz["RViz & rqt_image_view"]
    SC -->|"/steering_viz (Image)"| Viz
```

---

## Key Technical Highlights

- **Custom U-Net Segmentation**: Trained on a custom **~26,000-image** lane dataset and deployed on **Jetson Nano CUDA** (with CPU fallback).
- **Real-Time Image Preprocessing**: OpenCV pipeline combining **Gaussian Blur**, **Canny Edge Detection**, and **Hough Line Transform** alongside U-Net inference to extract stable lane centers.
- **Closed-Loop PID Steering**: `steering_controller_node` fuses `/lane_center` and `/odom` through a custom PID controller (`kp=0.005, ki=0.0, kd=0.002`) publishing `/cmd_vel` (`geometry_msgs/Twist`).
- **Live Telemetry & Visualization**: Real-time debugging via **RViz** and `rqt_image_view` on `/lane_debug` and `/steering_viz`.
- **Offline Training & Video Inference**: Full CVAT XML parsing (`cvat_parser.py`), PyTorch training (`train.py`), and video validation (`test_video_inference.py`) without requiring robot hardware.

---

## Model & Training Specs

| Component | Details |
| --- | --- |
| **Architecture** | Lightweight 2-stage PyTorch U-Net (`64 → 128 → 256 → 128 → 64 → 1`, `Sigmoid`) |
| **Input Resolution** | `256 × 256` RGB (YCrCb histogram equalization + Gaussian Blur + Albumentations) |
| **Loss Function** | `0.5 × BCELoss + 0.5 × DiceLoss` (handles thin-lane class imbalance) |
| **Optimizer & Epochs** | `Adam` (`lr = 1e-3`), `batch_size = 4`, `30 epochs` |
| **Dataset & Pipeline** | ~26,000 custom frames annotated in CVAT (`cvat_parser.py` → `train.py` → `lane_unet.pth`) |

> Original standalone training & dataset archive: [dwskme/trainmodel](https://github.com/dwskme/trainmodel)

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
├── assets/mator.jpg                     # Robot on track
├── ros2_ws/
│   └── src/
│       └── rosbot_lane_follower_v2/     # Standard ROS 2 package (Jetson Nano / Wheeltec)
│           ├── config/params.yaml       # PID gains, speed limits, watchdog timeout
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
│   └── test_video_inference.py          # Validate weights on recorded video
├── tests/
│   └── test_vision_and_control.py       # Unit tests for PID, lane center, post-processing
├── experiments/
│   └── lane_follower_node_modified.py   # Experimental node variant
├── requirements.txt
└── .gitignore
```

> **Branches**: `v2-hardware-tested` preserves the exact code that ran on the robot; `archive/v1-prototype` preserves the earliest prototype. Large datasets, videos, and `.pth` weights are excluded via `.gitignore`.

---

## Deployment on Jetson Nano / Wheeltec ROSbot

```bash
cd ros2_ws
colcon build --packages-select rosbot_lane_follower_v2
source install/setup.bash
ros2 launch rosbot_lane_follower_v2 lane_follower.launch.py
```

Place trained weights at `ros2_ws/src/rosbot_lane_follower_v2/models/lane_unet.pth` (or pass `model_path:=/path/to/lane_unet.pth`). PID gains, speed limits, and the `/lane_center` safety watchdog timeout can be tuned in `config/params.yaml`.

---

## Offline Training, Inference & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python training/cvat_parser.py
python training/train.py
python training/test_video_inference.py

# Run unit tests
pytest tests/
```

---

## Engineering Trade-offs & Planned Improvements

Built under limited time on Jetson Nano hardware, the initial focus was getting a reliable, observable closed-loop system running end-to-end:

- **What worked well**: Decoupled ROS 2 perception and steering nodes via `/lane_center`, live `/lane_debug` & `/steering_viz` telemetry for rapid tuning, and multi-row lane-center smoothing with a centroid fallback.
- **Recent cleanup**: Replaced hardcoded paths with `config/params.yaml` and package-relative resolution, added a `/lane_center` timeout safety watchdog, and added offline `pytest` unit tests.
- **Planned improvements**:
  - **TensorRT / ONNX (FP16) export** for higher inference FPS on Jetson Nano.
  - **Unified shared module** for `transforms.py`, `postprocess.py`, and `utils.py` across `training/` and `ros2_ws/`.
  - **Curvature-based adaptive speed** to slow down smoothly on sharp turns.
  - **`ros2 bag` replay & Gazebo simulation** for automated end-to-end testing without physical robot hardware.

---

## Team & Acknowledgments

Built by **Samir K C**, **Kartik Wakekar**, **Abhishek Rawat**, and **Aayush Safi**, with guidance from **Prof. Dr.-Ing. habil. Ulrich Büker** and **Ramakrishnan Subramanian**.
