# ROSBOT — Autonomous Lane-Following Robot (ROS 2 + PyTorch U-Net)

End-to-end computer vision and autonomous steering pipeline for a ROS 2 mobile robot, combining a **PyTorch U-Net** semantic lane segmentation model with real-time **ROS 2** perception and steering control nodes.

---

## Architecture

```mermaid
flowchart LR
    Cam["RGB Camera Topic"] --> Node["lane_follower_node (ROS 2)"]
    Node --> UNet["PyTorch U-Net Inference"]
    UNet --> Post["Post-Processing & Lane Center"]
    Post --> Steer["steering_controller_node"]
    Steer --> Cmd["/cmd_vel (Twist)"]
```

---

## Repository Structure

```text
ROSBOT/
├── ros2_ws/
│   └── src/
│       └── rosbot_lane_follower_v2/     # ROS 2 package (perception, steering, launch)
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

> **Note**: The original early prototype (`v2.py`, `train_unet.py`) is preserved on branch `archive/v1-prototype`. Large raw datasets, videos, and `.pth` weights are excluded via `.gitignore` to keep the repository lightweight.

---

## Quick Start

### 1. Offline Training & Video Inference (No Robot Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Convert CVAT XML annotations to binary lane masks
python training/cvat_parser.py

# 2. Train the U-Net model (outputs lane_unet.pth)
python training/train.py

# 3. Run offline inference on a recorded test video
python training/test_video_inference.py
```

### 2. ROS 2 Deployment

Requires **ROS 2** (Humble / Iron / Jazzy) and `colcon`:

```bash
cd ros2_ws
colcon build --packages-select rosbot_lane_follower_v2
source install/setup.bash
ros2 launch rosbot_lane_follower_v2 lane_follower.launch.py
```

Place your trained `lane_unet.pth` weights inside `ros2_ws/src/rosbot_lane_follower_v2/models/` before launching.
