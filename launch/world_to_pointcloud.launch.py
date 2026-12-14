from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.actions import Node
from launch.substitutions import PathJoinSubstitution
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    world_file_path = PathJoinSubstitution([
        get_package_share_directory('gazebo_worlds'),
        'worlds',
        'rcjo2025_arena.world.xacro'
    ])

    return LaunchDescription([
        Node(
            package='gazebo_worlds',
            executable='sdf_to_pcd.py',
            name='sdf_to_pcd',
            parameters=[
                {
                    "topic_name": "env_pointcloud",
                    "world_file": world_file_path,
                    "use_floor_pointcloud": True,
                    "sample_resolution": 0.05,
                    "base_tf_frame": "dummy_base",
                },
            ],
            output="screen",
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(get_package_share_directory(
                "gazebo_worlds"), 'rviz', 'gazebo_to_pointcloud.rviz')],
            output='screen',
        )
    ])
