from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    detector_type = LaunchConfiguration("detector_type")
    workspace_mode = LaunchConfiguration("workspace_mode")
    yolo_conf = LaunchConfiguration("yolo_conf")
    use_realsense_ros = LaunchConfiguration("use_realsense_ros")
    publish_approx_tf = LaunchConfiguration("publish_approx_tf")
    use_real_extrinsics = LaunchConfiguration("use_real_extrinsics")

    # Optional external realsense2_camera_node (off by default: direct pyrealsense2 avoids DDS 3Hz bottleneck)
    realsense_node = Node(
        package="realsense2_camera",
        executable="realsense2_camera_node",
        namespace="",
        name="camera",
        condition=IfCondition(use_realsense_ros),
        parameters=[{
            "align_depth.enable": True,
            "enable_color": True,
            "enable_depth": True,
            "enable_gyro": False,
            "enable_accel": False,
            "enable_motion": False,
            "rgb_camera.color_profile": "640x480x30",
            "depth_module.depth_profile": "640x480x30",
            "color_qos": "SENSOR_DATA",
            "depth_qos": "SENSOR_DATA",
            "publish_tf": True,
        }],
        output="screen",
    )

    # Approximate overhead bench TF (-X convention matching real cell) vs Calibrated Real Robot TF (-X convention)
    approx_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="tf_base_to_real_camera",
        condition=UnlessCondition(use_real_extrinsics),
        arguments=[
            "--x", "-0.45", "--y", "0.0", "--z", "1.147",
            "--roll", "0.0", "--pitch", "1.5707963", "--yaw", "0.0",
            "--frame-id", "base_link",
            "--child-frame-id", "camera_link",
        ],
        output="screen",
    )

    calibrated_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="tf_base_to_real_camera",
        condition=IfCondition(use_real_extrinsics),
        arguments=[
            "--x", "-0.56988", "--y", "-0.06220", "--z", "1.10159",
            "--roll", "1.757308", "--pitch", "1.560671", "--yaw", "1.764780",
            "--frame-id", "base_link",
            "--child-frame-id", "camera_link",
        ],
        output="screen",
    )

    optical_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="tf_real_camera_to_optical",
        condition=IfCondition(publish_approx_tf),
        arguments=[
            "--x", "0.0", "--y", "0.0", "--z", "0.0",
            "--roll", "-1.5707963", "--pitch", "0.0", "--yaw", "-1.5707963",
            "--frame-id", "camera_link",
            "--child-frame-id", "camera_color_optical_frame",
        ],
        output="screen",
    )

    # Modular Vision Node running 30 FPS Direct D435I + YOLOv8-Seg V6 (3-Tier + Multi-Obs + Hand)
    vision_node = Node(
        package="dsr_m0609_nmpc",
        executable="dsr_vision_node.py",
        name="dsr_vision_node",
        parameters=[{
            "base_frame": "base_link",
            "camera_frame": "camera_color_optical_frame",
            "camera_source": "auto",
            "auto_publish_nmpc_obstacle": True,
            "detector_type": detector_type,
            "workspace_mode": workspace_mode,
            "yolo_conf": ParameterValue(yolo_conf, value_type=float),
            "table_z_base_m": -0.035,
        }],
        output="screen",
    )

    return LaunchDescription([
        DeclareLaunchArgument("detector_type", default_value="auto"),
        DeclareLaunchArgument("workspace_mode", default_value="real"),
        DeclareLaunchArgument("yolo_conf", default_value="0.45"),
        DeclareLaunchArgument("use_realsense_ros", default_value="false"),
        DeclareLaunchArgument("publish_approx_tf", default_value="true"),
        DeclareLaunchArgument("use_real_extrinsics", default_value="false"),
        realsense_node,
        approx_tf_node,
        calibrated_tf_node,
        optical_tf_node,
        vision_node,
    ])
