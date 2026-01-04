"""
Visualizer Module
Visualizes 3D scenes and camera poses using Open3D
"""

import numpy as np
import open3d as o3d
from typing import List, Optional


def rotation_axis_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """
    Create rotation matrix from axis and angle (Rodrigues' rotation formula)

    Args:
        axis: 3D rotation axis (normalized)
        angle: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    I = np.eye(3)
    return I + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rotation_matrix_3d(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Create 3D rotation matrix from roll, pitch, yaw angles

    Args:
        roll: Rotation around X axis (up/down flip), in radians
        pitch: Rotation around Z axis (forward/backward tilt), in radians
        yaw: Rotation around Y axis (left/right rotation), in radians

    Returns:
        3x3 rotation matrix
    """
    # Rotation around X axis (roll)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])

    # Rotation around Z axis (pitch)
    Rz = np.array([
        [np.cos(pitch), -np.sin(pitch), 0],
        [np.sin(pitch), np.cos(pitch), 0],
        [0, 0, 1]
    ])

    # Rotation around Y axis (yaw)
    Ry = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])

    # Combined rotation: R = Ry * Rz * Rx
    return Ry @ Rz @ Rx


class Visualizer:
    def __init__(self, config):
        self.config = config
        self.gt_color = config['visualization']['gt_color']
        self.pred_color = config['visualization']['pred_color']
        self.sc_color = config['visualization'].get('sc_color', [0.0, 0.0, 1.0])  # Default blue for SC
        self.camera_scale = config['visualization']['camera_scale']
        self.axis_length = config['visualization']['axis_length']
        self.axis_radius = config['visualization'].get('axis_radius', 0.008)
        self.point_size = config['visualization']['point_size']
        self.invert_yz_for_pred = config['visualization'].get('invert_yz', False)

        # Colors for camera coordinate axes
        self.x_axis_color = [1, 0, 0]  # Red for X
        self.y_axis_color = [0, 1, 0]  # Green for Y
        self.z_axis_color = [0, 0, 1]  # Blue for Z

    def compute_error_color(self, pose_4x4, gt_pose_4x4, error_mode: str, is_sc_model: bool = False) -> list:
        """
        Compute color for a prediction based on error compared to ground truth

        Args:
            pose_4x4: Predicted pose as 4x4 matrix
            gt_pose_4x4: Corresponding ground truth pose as 4x4 matrix (same index)
            error_mode: 'pos' for position error, 'deg' for rotation error
            is_sc_model: Whether this is an SC model (affects rotation error calculation)

        Returns:
            Color as RGB list [r, g, b]
        """
        if error_mode == 'pos':
            # Color based on position error (distance in meters)
            # 0m = green [0, 1, 0]
            # 0.3m+ = red [1, 0, 0]
            # 0-0.3m = gradient from green to red

            min_error = 0.0
            max_error = 0.3

            # Compute distance to corresponding GT pose (same index)
            pred_pos = pose_4x4[0:3, 3]
            gt_pos = gt_pose_4x4[0:3, 3]
            dist = np.linalg.norm(pred_pos - gt_pos)

            # Normalize error to [0, 1]
            error = min(dist, max_error)
            normalized_error = (error - min_error) / (max_error - min_error) if max_error > min_error else 0

            # Interpolate between green and red
            # Green: [0, 1, 0], Red: [1, 0, 0]
            r = normalized_error
            g = 1.0 - normalized_error
            b = 0.0

            return [r, g, b]

        elif error_mode == 'deg':
            # Color based on rotation error (degrees)
            # 0° = green [0, 1, 0]
            # 15°+ = red [1, 0, 0]
            # 0-15° = gradient from green to red

            min_error = 0.0
            max_error = 15.0

            # Compute rotation error to corresponding GT pose (same index)
            pred_R = pose_4x4[0:3, 0:3]
            gt_R = gt_pose_4x4[0:3, 0:3]

            # Compute rotation matrix difference
            R_diff = pred_R @ gt_R.T

            # Convert to rotation vector (angle)
            # For small rotations, we can use the trace formula
            trace_R = np.trace(R_diff)
            angle = np.arccos(np.clip((trace_R - 1) / 2, -1.0, 1.0))

            # Convert to degrees
            error_deg = np.degrees(angle)

            # For non-SC models (6D/4D), handle angle flipping due to invert_yz
            if not is_sc_model:
                # Subtract 180 degrees and take absolute value to handle angle wrap-around
                error_deg = abs(error_deg - 180.0)

            # Normalize error to [0, 1]
            error = min(error_deg, max_error)
            normalized_error = (error - min_error) / (max_error - min_error) if max_error > min_error else 0

            # Interpolate between green and red
            # Green: [0, 1, 0], Red: [1, 0, 0]
            r = normalized_error
            g = 1.0 - normalized_error
            b = 0.0

            return [r, g, b]

        else:
            # Default to pred_color
            return self.pred_color

    def create_camera_frustum(self, pose_4x4: np.ndarray, color: List[float], invert_yz: bool = False):
        """
        Create a camera frustum representation with coordinate axes (using cylinders for thickness control)

        Args:
            pose_4x4: 4x4 transformation matrix
            color: Color for the camera position marker
            invert_yz: Whether to invert Y and Z axis directions (for predicted poses with format errors)

        Returns:
            Tuple of (x_cylinder, y_cylinder, z_cylinder, sphere)
        """
        # Camera origin (position)
        origin = pose_4x4[0:3, 3]

        # Rotation matrix
        R = pose_4x4[0:3, 0:3]

        # Create coordinate axes
        x_axis = origin + R @ np.array([self.axis_length, 0, 0])

        # Invert Y and Z directions if needed
        if invert_yz:
            y_axis = origin + R @ np.array([0, -self.axis_length, 0])
            z_axis = origin + R @ np.array([0, 0, -self.axis_length])
        else:
            y_axis = origin + R @ np.array([0, self.axis_length, 0])
            z_axis = origin + R @ np.array([0, 0, self.axis_length])

        # Create cylinders for axes (with controllable thickness)
        def create_cylinder_axis(start, end, color):
            direction = end - start
            length = np.linalg.norm(direction)
            cylinder = o3d.geometry.TriangleMesh.create_cylinder(
                radius=self.axis_radius,
                height=length
            )
            cylinder.paint_uniform_color(color)
            cylinder.compute_vertex_normals()

            # First, translate cylinder up by half its height so its bottom is at origin
            cylinder.translate([0, 0, length / 2])

            # Align cylinder with axis direction
            z_axis = np.array([0, 0, 1])
            direction_norm = direction / length

            # Compute rotation axis and angle
            rotation_axis = np.cross(z_axis, direction_norm)
            rotation_angle = np.arccos(np.dot(z_axis, direction_norm))

            if np.linalg.norm(rotation_axis) > 1e-6:
                rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
                cylinder.rotate(
                    R=rotation_axis_to_matrix(rotation_axis, rotation_angle),
                    center=[0, 0, 0]
                )

            # Translate to start position
            cylinder.translate(start)
            return cylinder

        x_cylinder = create_cylinder_axis(origin, x_axis, self.x_axis_color)
        y_cylinder = create_cylinder_axis(origin, y_axis, self.y_axis_color)
        z_cylinder = create_cylinder_axis(origin, z_axis, self.z_axis_color)

        # Add a sphere at camera position
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=self.camera_scale * 5)
        sphere.paint_uniform_color(color)
        sphere.translate(origin)
        sphere.compute_vertex_normals()

        return x_cylinder, y_cylinder, z_cylinder, sphere

    def create_camera_trail(self, poses: List[np.ndarray], color: List[float]) -> o3d.geometry.LineSet:
        """
        Create a trail connecting all camera positions
        
        Args:
            poses: List of 4x4 transformation matrices
            color: Color for the trail
            
        Returns:
            Open3D LineSet representing the camera trail
        """
        if len(poses) < 2:
            return None
        
        points = [pose[0:3, 3] for pose in poses]
        lines = [[i, i+1] for i in range(len(points)-1)]
        colors = [color] * len(lines)
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set

    def create_coordinate_axes(self, length: float = 1.0) -> o3d.geometry.LineSet:
        """
        Create RGB coordinate axes (Red=X, Green=Y, Blue=Z)

        Args:
            length: Length of each axis

        Returns:
            Open3D LineSet representing coordinate axes
        """
        # Origin
        origin = np.array([0.0, 0.0, 0.0])

        # Axis endpoints
        x_end = np.array([length, 0.0, 0.0])
        y_end = np.array([0.0, length, 0.0])
        z_end = np.array([0.0, 0.0, length])

        # Create line segments
        points = [origin, x_end, origin, y_end, origin, z_end]
        lines = [[0, 1], [2, 3], [4, 5]]
        colors = [self.x_axis_color, self.y_axis_color, self.z_axis_color]

        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)

        return line_set

    def visualize(self, scene_mesh: o3d.geometry.TriangleMesh,
                  gt_poses: np.ndarray,
                  pred_poses: Optional[np.ndarray] = None,
                  sc_poses: Optional[np.ndarray] = None,
                  gt_poses_4x4: Optional[List[np.ndarray]] = None,
                  pred_poses_4x4: Optional[List[np.ndarray]] = None,
                  sc_poses_4x4: Optional[List[np.ndarray]] = None,
                  show_scene_axes: bool = False,
                  error_color: str = None,
                  gt_poses_for_error: Optional[np.ndarray] = None) -> None:
        """
        Visualize 3D scene with camera poses

        Args:
            scene_mesh: Open3D TriangleMesh of the 3D scene
            gt_poses: Ground truth poses (7-DOF format) - for visualization
            pred_poses: Predicted poses (7-DOF format, optional)
            sc_poses: SC method poses (7-DOF format, optional)
            gt_poses_4x4: Ground truth poses as 4x4 matrices (optional, computed if not provided)
            pred_poses_4x4: Predicted poses as 4x4 matrices (optional, computed if not provided)
            sc_poses_4x4: SC poses as 4x4 matrices (optional, computed if not provided)
            show_scene_axes: Whether to show scene coordinate axes
            error_color: 'pos' for position error coloring, 'deg' for rotation error coloring
            gt_poses_for_error: Ground truth poses (7-DOF format) - for error calculation only (used when GT is hidden but error coloring is needed)
        """
        # Convert 7-DOF poses to 4x4 if needed
        if gt_poses is not None and gt_poses_4x4 is None:
            from eval_3d_viz.pose_loader import PoseLoader
            pose_loader = PoseLoader(self.config)
            gt_poses_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in gt_poses]
        elif gt_poses is None:
            gt_poses_4x4 = []

        # Convert gt_poses_for_error to 4x4 if needed (for error calculation)
        gt_poses_for_error_4x4 = None
        if gt_poses_for_error is not None:
            from eval_3d_viz.pose_loader import PoseLoader
            pose_loader = PoseLoader(self.config)
            gt_poses_for_error_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in gt_poses_for_error]

        if pred_poses is not None and pred_poses_4x4 is None:
            from eval_3d_viz.pose_loader import PoseLoader
            pose_loader = PoseLoader(self.config)
            pred_poses_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in pred_poses]

        if sc_poses is not None and sc_poses_4x4 is None:
            from eval_3d_viz.pose_loader import PoseLoader
            pose_loader = PoseLoader(self.config)
            sc_poses_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in sc_poses]

        # Visualize
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name='3D Camera Pose Visualization', width=1280, height=720)

        # Add scene mesh
        vis.add_geometry(scene_mesh)

        # Add GT cameras
        gt_meshes = []
        if gt_poses_4x4:
            for pose_4x4 in gt_poses_4x4:
                x_cyl, y_cyl, z_cyl, sphere = self.create_camera_frustum(pose_4x4, self.gt_color, invert_yz=False)
                gt_meshes.extend([x_cyl, y_cyl, z_cyl, sphere])
                vis.add_geometry(x_cyl)
                vis.add_geometry(y_cyl)
                vis.add_geometry(z_cyl)
                vis.add_geometry(sphere)

            # Add GT trail
            gt_trail = self.create_camera_trail(gt_poses_4x4, self.gt_color)
            if gt_trail is not None:
                vis.add_geometry(gt_trail)

        # Add predicted cameras if available
        if pred_poses is not None and pred_poses_4x4 is not None:
            pred_meshes = []
            for i, pose_4x4 in enumerate(pred_poses_4x4):
                # Determine color based on error if error_color mode is enabled
                # Use gt_poses_for_error_4x4 if available (for --noGT case), otherwise use gt_poses_4x4
                gt_for_error = gt_poses_for_error_4x4 if gt_poses_for_error_4x4 is not None else gt_poses_4x4
                if error_color and gt_for_error and i < len(gt_for_error):
                    # Use corresponding GT pose at same index (is_sc_model=False for regular models)
                    color = self.compute_error_color(pose_4x4, gt_for_error[i], error_color, is_sc_model=False)
                else:
                    color = self.pred_color

                x_cyl, y_cyl, z_cyl, sphere = self.create_camera_frustum(pose_4x4, color, invert_yz=self.invert_yz_for_pred)
                pred_meshes.extend([x_cyl, y_cyl, z_cyl, sphere])
                vis.add_geometry(x_cyl)
                vis.add_geometry(y_cyl)
                vis.add_geometry(z_cyl)
                vis.add_geometry(sphere)

            # Add predicted trail (use default color for trail)
            pred_trail = self.create_camera_trail(pred_poses_4x4, self.pred_color)
            if pred_trail is not None:
                vis.add_geometry(pred_trail)

        # Add SC cameras if available
        if sc_poses is not None and sc_poses_4x4 is not None:
            sc_meshes = []
            for i, pose_4x4 in enumerate(sc_poses_4x4):
                # Determine color based on error if error_color mode is enabled
                # Use gt_poses_for_error_4x4 if available (for --noGT case), otherwise use gt_poses_4x4
                gt_for_error = gt_poses_for_error_4x4 if gt_poses_for_error_4x4 is not None else gt_poses_4x4
                if error_color and gt_for_error and i < len(gt_for_error):
                    # Use corresponding GT pose at same index (is_sc_model=True for SC models)
                    color = self.compute_error_color(pose_4x4, gt_for_error[i], error_color, is_sc_model=True)
                else:
                    color = self.sc_color

                x_cyl, y_cyl, z_cyl, sphere = self.create_camera_frustum(pose_4x4, color, invert_yz=False)
                sc_meshes.extend([x_cyl, y_cyl, z_cyl, sphere])
                vis.add_geometry(x_cyl)
                vis.add_geometry(y_cyl)
                vis.add_geometry(z_cyl)
                vis.add_geometry(sphere)

            # Add SC trail (use default color for trail)
            sc_trail = self.create_camera_trail(sc_poses_4x4, self.sc_color)
            if sc_trail is not None:
                vis.add_geometry(sc_trail)

        # Set up camera view
        vis.get_render_option().point_size = self.point_size
        vis.get_render_option().mesh_show_wireframe = False
        vis.get_render_option().mesh_show_back_face = True

        # Set initial camera view rotation if configured
        if 'initial_view_rotation' in self.config['visualization']:
            rotation_config = self.config['visualization']['initial_view_rotation']
            roll = rotation_config.get('roll', 0)
            pitch = rotation_config.get('pitch', 0)
            yaw = rotation_config.get('yaw', 0)

            if roll != 0 or pitch != 0 or yaw != 0:
                view_control = vis.get_view_control()
                # Create 3D rotation matrix
                R = rotation_matrix_3d(np.radians(roll), np.radians(pitch), np.radians(yaw))

                # Default camera direction (looking along negative Z)
                default_front = np.array([0, 0, -1])
                default_up = np.array([0, 1, 0])

                # Apply rotation to camera direction and up vector
                new_front = R @ default_front
                new_up = R @ default_up

                # Set new camera orientation
                view_control.set_front(new_front)
                view_control.set_up(new_up)

        # Run visualization
        vis.run()
        vis.destroy_window()

    def visualize_error(self, scene_mesh: o3d.geometry.TriangleMesh,
                       gt_poses: np.ndarray,
                       pred_poses: np.ndarray) -> None:
        """
        Visualize scene with error lines between GT and predicted poses
        
        Args:
            scene_mesh: Open3D TriangleMesh of the 3D scene
            gt_poses: Ground truth poses (7-DOF format)
            pred_poses: Predicted poses (7-DOF format)
        """
        from eval_3d_viz.pose_loader import PoseLoader
        pose_loader = PoseLoader(self.config)

        gt_poses_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in gt_poses]
        pred_poses_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in pred_poses]

        # Create visualizer
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name='3D Camera Pose Error Visualization', width=1280, height=720)

        # Add scene mesh
        vis.add_geometry(scene_mesh)

        # Add error lines
        points = []
        lines = []
        colors = []

        for gt_pose, pred_pose in zip(gt_poses_4x4, pred_poses_4x4):
            gt_pos = gt_pose[0:3, 3]
            pred_pos = pred_pose[0:3, 3]

            # Calculate distance
            distance = np.linalg.norm(gt_pos - pred_pos)

            # Color based on distance (green = small error, red = large error)
            normalized_error = min(distance / 0.5, 1.0)  # Normalize to [0, 1]
            color = [normalized_error, 1.0 - normalized_error, 0.0]

            points.append(gt_pos)
            points.append(pred_pos)
            lines.append([len(points)-2, len(points)-1])
            colors.append(color)

        if lines:
            error_lines = o3d.geometry.LineSet()
            error_lines.points = o3d.utility.Vector3dVector(points)
            error_lines.lines = o3d.utility.Vector2iVector(lines)
            error_lines.colors = o3d.utility.Vector3dVector(colors)
            vis.add_geometry(error_lines)

        # Set initial camera view rotation if configured
        if 'initial_view_rotation' in self.config['visualization']:
            rotation_config = self.config['visualization']['initial_view_rotation']
            roll = rotation_config.get('roll', 0)
            pitch = rotation_config.get('pitch', 0)
            yaw = rotation_config.get('yaw', 0)

            if roll != 0 or pitch != 0 or yaw != 0:
                view_control = vis.get_view_control()
                # Create 3D rotation matrix
                R = rotation_matrix_3d(np.radians(roll), np.radians(pitch), np.radians(yaw))

                # Default camera direction (looking along negative Z)
                default_front = np.array([0, 0, -1])
                default_up = np.array([0, 1, 0])

                # Apply rotation to camera direction and up vector
                new_front = R @ default_front
                new_up = R @ default_up

                # Set new camera orientation
                view_control.set_front(new_front)
                view_control.set_up(new_up)

        # Run visualization
        vis.run()
        vis.destroy_window()
