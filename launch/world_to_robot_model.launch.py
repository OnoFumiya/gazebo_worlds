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
            executable='sdf_to_robot_model.py',
            name='sdf_to_robot_model',
            parameters=[
                {
                    "topic_name": "environment_description",
                    "world_file": world_file_path,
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
                "gazebo_worlds"), 'rviz', 'gazebo_to_robot_model.rviz')],
            output='screen',
        )
    ])
