# ROSBOT (Mator) — Autonomous Lane-Following Robot

<p align="center">
  <img src="assets/mator.jpg" alt="Mator — Autonomous Lane-Following ROSbot on Track" width="600">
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
├── experiments/
│   └── lane_follower_node_modified.py   # Experimental node variant
├── requirements.txt
└── .gitignore
```

> **Note**: The original early prototype (`v2.py`, `train_unet.py`, raw sample frames) is preserved on branch `archive/v1-prototype`. Large datasets, videos, and `.pth` weights are excluded via `.gitignore`.

---

## Deployment on Jetson Nano / Wheeltec ROSbot

```bash
cd ros2_ws
colcon build --packages-select rosbot_lane_follower_v2
source install/setup.bash
ros2 launch rosbot_lane_follower_v2 lane_follower.launch.py
```

Place trained weights at `ros2_ws/src/rosbot_lane_follower_v2/models/lane_unet.pth` (or override `model_path` in `lane_follower.launch.py`).

---

## Offline Training & Video Inference

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python training/cvat_parser.py
python training/train.py
python training/test_video_inference.py
```

---

## Team & Acknowledgments

Built by **Samir K C**, **Kartik Wakekar**, **Abhishek Rawat**, and **Aayush Safi**, with guidance from **Prof. Dr.-Ing. habil. Ulrich Büker** and **Ramakrishnan Subramanian**.
