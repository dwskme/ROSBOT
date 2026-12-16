"""Launch file for the ROSbot lane-following perception, steering, and debug stack."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('rosbot_lane_follower_v2')
    default_params = os.path.join(pkg_share, 'config', 'params.yaml')
    default_model = os.path.join(pkg_share, 'models', 'lane_unet.pth')

    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value=default_model,
        description='Path to trained PyTorch U-Net weights (.pth)',
    )

    return LaunchDescription([
        model_path_arg,
        Node(
            package='rosbot_lane_follower_v2',
            executable='lane_follower_node',
            name='lane_follower_node',
            output='screen',
            parameters=[
                default_params,
                {'model_path': LaunchConfiguration('model_path')},
            ],
        ),
        Node(
            package='rosbot_lane_follower_v2',
            executable='steering_controller_node',
            name='steering_controller_node',
            output='screen',
            parameters=[default_params],
        ),
        TimerAction(
            period=3.0,
            actions=[
                ExecuteProcess(
                    cmd=['ros2', 'run', 'rqt_image_view', 'rqt_image_view', '/lane_debug'],
                    output='screen',
                )
            ],
        ),
    ])
