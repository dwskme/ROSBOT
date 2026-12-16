"""Unit tests for core lane-following vision and PID control utilities."""

import sys
from pathlib import Path
import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "rosbot_lane_follower_v2"
sys.path.insert(0, str(PKG_ROOT))

from rosbot_lane_follower_v2.postprocess import hough_lines, postprocess_mask  # noqa: E402
from rosbot_lane_follower_v2.utils import PID, find_lane_center  # noqa: E402


def test_pid_proportional_response():
    pid = PID(kp=0.01, ki=0.0, kd=0.0)
    out = pid.update(error=50.0, dt=0.1)
    assert out == pytest.approx(0.5)


def test_pid_zero_error_returns_zero():
    pid = PID(kp=0.005, ki=0.0, kd=0.002)
    assert pid.update(error=0.0, dt=0.1) == pytest.approx(0.0)


def test_find_lane_center_returns_none_on_blank_mask():
    blank = np.zeros((256, 256), dtype=np.uint8)
    assert find_lane_center(blank) is None


def test_find_lane_center_detects_centered_lane():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[:, 118:138] = 255
    center = find_lane_center(mask)
    assert center is not None
    assert 120 <= center <= 136


def test_postprocess_mask_preserves_shape():
    raw = np.zeros((128, 128), dtype=np.uint8)
    raw[60:80, 50:70] = 255
    out = postprocess_mask(raw)
    assert out.shape == raw.shape
    assert out.max() == 255


def test_hough_lines_handles_empty_mask_gracefully():
    blank = np.zeros((128, 128), dtype=np.uint8)
    line_img, angle = hough_lines(blank)
    assert line_img.shape == blank.shape
    assert angle == 0.0
