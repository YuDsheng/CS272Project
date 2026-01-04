#!/usr/bin/env python3
"""
3D Pose Visualization Evaluation Script

This script loads 3D scene models and visualizes camera poses
(ground truth and predictions) in 3D space.

Usage:
    # Visualize ground truth poses only
    python eval_3d_viz_main.py --scene chess

    #debug trans
    python eval_3d_viz_main.py --scene chess --debug-transform

    # Visualize with model predictions
    python eval_3d_viz_main.py --scene chess --model path/to/model.pth

    # Visualize with auto-detected best checkpoint
    python eval_3d_viz_main.py --scene chess --auto-model

    # Visualize with auto-detected best checkpoint (no GT, only predictions)
    python eval_3d_viz_main.py --scene chess --auto-model --noGT

    # Visualize with SC (Scene Coordinate) method (blue color)
    python eval_3d_viz_main.py --scene chess --sc-checkpoint C:\\Users\\DELL\\Desktop\\Project_enhance\\checkpoints_sc\\chess\\resnet34_sc\\best_loss.pth --index 41

    # Visualize with both predictions and SC method
    python eval_3d_viz_main.py --scene chess --model checkpoints_final\\7scenes\\chess\\resnet34_cbam_6d_fpn\\best_loss.pth --sc-checkpoint C:\\Users\\DELL\\Desktop\\Project_enhance\\checkpoints_sc\\chess\\resnet34_sc\\best_loss.pth --index 41

    # Visualize with error lines between GT and predictions
    python eval_3d_viz_main.py --scene chess --model path/to/model.pth --show-error

    # Visualize predictions with color based on position error (pos mode)
    python eval_3d_viz_main.py --scene chess --model checkpoints_final\\7scenes\\chess\\resnet34_cbam_6d_fpn\\best_loss.pth --error-color pos --noGT
    # Green = 0m error, Red = 0.3m+ error, gradient in between

    # Visualize predictions with color based on rotation error (deg mode)
    python eval_3d_viz_main.py --scene chess --model checkpoints_final\\7scenes\\chess\\resnet34_cbam_6d_fpn\\best_loss.pth --error-color deg --noGT
    # Green = 0° error, Red = 15°+ error, gradient in between

    # Visualize only predictions without GT
    python eval_3d_viz_main.py --scene chess --auto-model --noGT
    python eval_3d_viz_main.py --scene chess --model path/to/model.pth --noGT

    # 只可视化第42张图（索引41，因为从0开始）
    python eval_3d_viz_main.py --scene chess --index 41
    python eval_3d_viz_main.py --scene chess --auto-model --index 41
    python eval_3d_viz_main.py --scene chess --auto-model --index 41 --noGT
    python eval_3d_viz_main.py --scene chess --model checkpoints_final\\7scenes\\chess\\resnet34_cbam_6d_fpn\\best_pos.pth --index 41
    python eval_3d_viz_main.py --scene chess --sc-checkpoint checkpoints_sc\\7scenes\\chess\\best_model.pth --index 41

    # List available scenes
    python eval_3d_viz_main.py --list-scenes 
"""

import argparse
import os
import sys
import yaml
import numpy as np
import open3d as o3d

from eval_3d_viz.scene_loader import SceneLoader
from eval_3d_viz.pose_loader import PoseLoader
from eval_3d_viz.visualizer import Visualizer
from eval_3d_viz.predictor import Predictor
from eval_3d_viz.sc_predictor import SCPredictor


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def list_available_scenes(config: dict) -> None:
    """List all available scenes"""
    print("Available scenes:")
    for i, scene in enumerate(config['scenes'], 1):
        print(f"  {i}. {scene}")


def interactive_transform_prompt(scene_name: str) -> list:
    """
    Interactive prompt for coordinate transform selection

    Returns:
        List of 3 integers representing axis mapping [x, y, z]
    """
    print(f"\n{'='*60}")
    print(f"Coordinate Transform Configuration for: {scene_name.upper()}")
    print(f"{'='*60}")
    print("\nScene Coordinate Axes (shown in visualization):")
    print("  Red axis: X axis of 3D model")
    print("  Green axis: Y axis of 3D model")
    print("  Blue axis: Z axis of 3D model")
    print("\nGreen GT points show the actual camera positions.")
    print("Configure how to map the 3D model axes to match GT poses.")
    print("\nTransform options for each axis of the 3D model:")
    print("  1: Map to X axis")
    print("  2: Map to Y axis")
    print("  3: Map to Z axis")
    print(" -1: Map to X axis and flip (negate)")
    print(" -2: Map to Y axis and flip (negate)")
    print(" -3: Map to Z axis and flip (negate)")
    print("\nExamples:")
    print("  [1, 2, 3] -> No transformation (X->X, Y->Y, Z->Z)")
    print("  [1, -3, -2] -> Swap Y and Z, negate both (X->X, Y->-Z, Z->-Y)")
    print("  [-2, 1, 3] -> Swap X and Y, negate Y (X->-Y, Y->X, Z->Z)")

    axis_mapping = []

    for i, axis_name in enumerate(['new_X', 'new_Y', 'new_Z']):
        while True:
            prompt = f"\nWhat should the {axis_name} axis be mapped from? (1/2/3/-1/-2/-3): "
            choice = input(prompt).strip()

            if choice in ['1', '2', '3', '-1', '-2', '-3']:
                axis_mapping.append(int(choice))
                break

            print("Invalid input. Please enter 1, 2, 3, -1, -2, or -3")

    print(f"\nSelected transform: {axis_mapping}")
    print("This means:")
    print(f"  new_X = {'-' if axis_mapping[0] < 0 else ''}{['X', 'Y', 'Z'][abs(axis_mapping[0]) - 1]}")
    print(f"  new_Y = {'-' if axis_mapping[1] < 0 else ''}{['X', 'Y', 'Z'][abs(axis_mapping[1]) - 1]}")
    print(f"  new_Z = {'-' if axis_mapping[2] < 0 else ''}{['X', 'Y', 'Z'][abs(axis_mapping[2]) - 1]}")

    confirm = input("\nSave this transform? (y/n): ").strip().lower()

    if confirm == 'y':
        return axis_mapping
    else:
            return None


def show_preview_window(title, scene_mesh, gt_poses_7dof, pred_poses_7dof, show_axes, config):
    """
    Show a temporary preview window with the current scene

    Args:
        title: Window title
        scene_mesh: 3D scene mesh
        gt_poses_7dof: Ground truth poses (7-DOF format)
        pred_poses_7dof: Predicted poses (7-DOF format, optional)
        show_axes: Whether to show coordinate axes
        config: Configuration dict
    """
    from eval_3d_viz.pose_loader import PoseLoader

    pose_loader = PoseLoader(config)

    # Convert 7-DOF poses to 4x4
    gt_poses_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in gt_poses_7dof]
    if pred_poses_7dof is not None:
        pred_poses_4x4 = [pose_loader.pose_7dof_to_4x4(pose) for pose in pred_poses_7dof]
    else:
        pred_poses_4x4 = None

    # Get visualization options
    gt_color = config['visualization'].get('gt_color', [0, 1, 0])
    pred_color = config['visualization'].get('pred_color', [1, 0, 0])
    camera_scale = config['visualization'].get('camera_scale', 0.05)
    axis_length = config['visualization'].get('axis_length', 0.3)
    line_width = config['visualization'].get('line_width', 1.0)
    invert_yz_for_pred = config['visualization'].get('invert_yz', False)

    # Create visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=720)

    # Add scene mesh
    vis.add_geometry(scene_mesh)

    # Add GT cameras
    x_axis_color = [1, 0, 0]
    y_axis_color = [0, 1, 0]
    z_axis_color = [0, 0, 1]

    for pose_4x4 in gt_poses_4x4:
        origin = pose_4x4[0:3, 3]
        R = pose_4x4[0:3, 0:3]

        # Create coordinate axes
        x_axis = origin + R @ np.array([axis_length, 0, 0])
        y_axis = origin + R @ np.array([0, axis_length, 0])
        z_axis = origin + R @ np.array([0, 0, axis_length])

        points = [origin, x_axis, origin, y_axis, origin, z_axis]
        lines = [[0, 1], [2, 3], [4, 5]]
        colors = [x_axis_color, y_axis_color, z_axis_color]

        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)

        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=camera_scale * 5)
        sphere.paint_uniform_color(gt_color)
        sphere.translate(origin)
        sphere.compute_vertex_normals()

        vis.add_geometry(line_set)
        vis.add_geometry(sphere)

    # Add GT trail
    if len(gt_poses_4x4) >= 2:
        trail_points = [pose[0:3, 3] for pose in gt_poses_4x4]
        trail_lines = [[i, i+1] for i in range(len(trail_points)-1)]
        trail_colors = [gt_color] * len(trail_lines)

        trail_line_set = o3d.geometry.LineSet()
        trail_line_set.points = o3d.utility.Vector3dVector(trail_points)
        trail_line_set.lines = o3d.utility.Vector2iVector(trail_lines)
        trail_line_set.colors = o3d.utility.Vector3dVector(trail_colors)

        vis.add_geometry(trail_line_set)

    # Add predicted cameras if available
    if pred_poses_4x4 is not None:
        for pose_4x4 in pred_poses_4x4:
            origin = pose_4x4[0:3, 3]
            R = pose_4x4[0:3, 0:3]

            x_axis = origin + R @ np.array([axis_length, 0, 0])
            
            # Invert Y and Z directions if configured
            if invert_yz_for_pred:
                y_axis = origin + R @ np.array([0, -axis_length, 0])
                z_axis = origin + R @ np.array([0, 0, -axis_length])
            else:
                y_axis = origin + R @ np.array([0, axis_length, 0])
                z_axis = origin + R @ np.array([0, 0, axis_length])

            points = [origin, x_axis, origin, y_axis, origin, z_axis]
            lines = [[0, 1], [2, 3], [4, 5]]
            colors = [x_axis_color, y_axis_color, z_axis_color]

            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(points)
            line_set.lines = o3d.utility.Vector2iVector(lines)
            line_set.colors = o3d.utility.Vector3dVector(colors)

            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=camera_scale * 5)
            sphere.paint_uniform_color(pred_color)
            sphere.translate(origin)
            sphere.compute_vertex_normals()

            vis.add_geometry(line_set)
            vis.add_geometry(sphere)

        # Add predicted trail
        if len(pred_poses_4x4) >= 2:
            pred_trail_points = [pose[0:3, 3] for pose in pred_poses_4x4]
            pred_trail_lines = [[i, i+1] for i in range(len(pred_trail_points)-1)]
            pred_trail_colors = [pred_color] * len(pred_trail_lines)

            pred_trail_line_set = o3d.geometry.LineSet()
            pred_trail_line_set.points = o3d.utility.Vector3dVector(pred_trail_points)
            pred_trail_line_set.lines = o3d.utility.Vector2iVector(pred_trail_lines)
            pred_trail_line_set.colors = o3d.utility.Vector3dVector(pred_trail_colors)

            vis.add_geometry(pred_trail_line_set)

    # Add coordinate axes if requested
    if show_axes:
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
        vis.add_geometry(axes)

    # Set line width
    vis.get_render_option().line_width = line_width

    # Set initial camera view rotation if configured
    if 'initial_view_rotation' in config['visualization']:
        rotation_config = config['visualization']['initial_view_rotation']
        roll = rotation_config.get('roll', 0)
        pitch = rotation_config.get('pitch', 0)
        yaw = rotation_config.get('yaw', 0)

        if roll != 0 or pitch != 0 or yaw != 0:
            # Import the rotation matrix function
            from eval_3d_viz.visualizer import rotation_matrix_3d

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

    # Run visualization (blocks until window is closed)
    vis.run()
    vis.destroy_window()


def interactive_translation_prompt(scene_name: str, initial_translation: list = None,
                             scene_mesh=None, gt_poses=None, pred_poses=None,
                             visualizer=None, show_axes=False, config=None) -> list:
    """
    Interactive prompt for translation configuration with real-time preview

    Args:
        scene_name: Name of scene
        initial_translation: Optional initial translation values to start with
        scene_mesh: 3D scene mesh for visualization
        gt_poses: Ground truth poses for visualization
        pred_poses: Predicted poses for visualization (optional)
        visualizer: Visualizer instance (not used in this mode)
        show_axes: Whether to show coordinate axes
        config: Configuration dict for visualization settings

    Returns:
        List of 3 floats representing translation [x, y, z]
    """
    import copy
    import trimesh

    print(f"\n{'='*60}")
    print(f"Translation Configuration for: {scene_name.upper()}")
    print(f"{'='*60}")
    print("\nFine-tune the position of 3D model to align with GT poses.")
    print("Positive values move the model in +X, +Y, or +Z direction.")
    print("Negative values move the model in -X, -Y, or -Z direction.")
    print("\nRecommended range: -1.0 to 1.0 for each axis")
    print("(Adjust step size as needed: smaller values for fine-tuning)")
    print("\nNote: Each adjustment will auto-open a preview window.")
    print("Close the preview window to continue adjusting.")

    if initial_translation:
        translation = list(initial_translation)
    else:
        translation = [0.0, 0.0, 0.0]

    # Apply initial translation
    vertices = np.asarray(scene_mesh.vertices)
    faces = np.asarray(scene_mesh.triangles)
    trimesh_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    trimesh_mesh.vertices = vertices + np.array(translation)

    initial_mesh = copy.deepcopy(scene_mesh)
    initial_mesh.vertices = o3d.utility.Vector3dVector(trimesh_mesh.vertices)

    # Show initial preview
    print("\nShowing initial preview...")
    show_preview_window(
        f"Translation Preview - {scene_name} (X={translation[0]:.3f}, Y={translation[1]:.3f}, Z={translation[2]:.3f})",
        initial_mesh, gt_poses, pred_poses, show_axes, config
    )

    while True:
        print(f"\nCurrent translation: X={translation[0]:.3f}, Y={translation[1]:.3f}, Z={translation[2]:.3f}")
        print("\nOptions:")
        print("  x/<value> - Set X translation (e.g., x0.1 or x-0.05)")
        print("  y/<value> - Set Y translation (e.g., y0.1 or y-0.05)")
        print("  z/<value> - Set Z translation (e.g., z0.1 or z-0.05)")
        print("  dx/<value> - Adjust X by delta (e.g., dx0.01 or dx-0.01)")
        print("  dy/<value> - Adjust Y by delta (e.g., dy0.01 or dy-0.01)")
        print("  dz/<value> - Adjust Z by delta (e.g., dz0.01 or dz-0.01)")
        print("  reset - Reset all translations to 0")
        print("  done - Save and finish")
        print("  cancel - Cancel and discard changes")

        choice = input("\nEnter command: ").strip().lower()

        translation_changed = False

        if choice == 'reset':
            translation = [0.0, 0.0, 0.0]
            print("Translation reset to [0, 0, 0]")
            translation_changed = True
        elif choice == 'done':
            return translation
        elif choice == 'cancel':
            return None
        elif choice.startswith('x/'):
            try:
                translation[0] = float(choice[2:])
                translation_changed = True
            except ValueError:
                print("Invalid value. Please enter a number.")
        elif choice.startswith('y/'):
            try:
                translation[1] = float(choice[2:])
                translation_changed = True
            except ValueError:
                print("Invalid value. Please enter a number.")
        elif choice.startswith('z/'):
            try:
                translation[2] = float(choice[2:])
                translation_changed = True
            except ValueError:
                print("Invalid value. Please enter a number.")
        elif choice.startswith('dx/'):
            try:
                delta = float(choice[3:])
                translation[0] += delta
                translation_changed = True
            except ValueError:
                print("Invalid value. Please enter a number.")
        elif choice.startswith('dy/'):
            try:
                delta = float(choice[3:])
                translation[1] += delta
                translation_changed = True
            except ValueError:
                print("Invalid value. Please enter a number.")
        elif choice.startswith('dz/'):
            try:
                delta = float(choice[3:])
                translation[2] += delta
                translation_changed = True
            except ValueError:
                print("Invalid value. Please enter a number.")
        else:
            print("Invalid command. Please try again.")

        # Auto-open preview after each valid change
        if translation_changed:
            vertices = np.asarray(scene_mesh.vertices)
            faces = np.asarray(scene_mesh.triangles)
            trimesh_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            trimesh_mesh.vertices = vertices + np.array(translation)

            updated_mesh = copy.deepcopy(scene_mesh)
            updated_mesh.vertices = o3d.utility.Vector3dVector(trimesh_mesh.vertices)

            print("\nOpening preview window...")
            show_preview_window(
                f"Translation Preview - {scene_name} (X={translation[0]:.3f}, Y={translation[1]:.3f}, Z={translation[2]:.3f})",
                updated_mesh, gt_poses, pred_poses, show_axes, config
            )
            print("Preview closed. Continue adjusting...")


def save_transform_config(scene_name: str, transform_config: dict, model_type: str = None) -> None:
    """
    Save transform configuration to YAML file

    Args:
        scene_name: Name of the scene
        transform_config: Dictionary with 'axis_mapping' and 'translation'
        model_type: Model type ('recon3d' or 'sam3d'). If None, try to determine from scene_loader
    """
    config_path = os.path.join(os.path.dirname(__file__), 'eval_3d_viz', 'scene_transform.yaml')

    # Determine model type if not provided
    if model_type is None:
        # Try to get from current config
        try:
            from eval_3d_viz.scene_loader import SceneLoader
            temp_loader = SceneLoader(load_config(args.config))
            model_type = temp_loader.get_model_type()
        except:
            # Default to recon3d if can't determine
            model_type = 'recon3d'
            print(f"Warning: Could not determine model type, defaulting to 'recon3d'")

    # Load existing config
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f) or {}
    else:
        config = {}

    # Ensure model_type section exists
    if model_type not in config:
        config[model_type] = {}

    # Update scene transform for the specific model type
    config[model_type][scene_name] = transform_config

    # Save config
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Transform saved to: {config_path} (model type: {model_type})")


def main():
    parser = argparse.ArgumentParser(
        description='3D Pose Visualization Evaluation Script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Scene selection
    parser.add_argument('--scene', type=str, default=None,
                        help='Scene name (e.g., chess, fire, heads, office, pumpkin, redkitchen, stairs)')
    parser.add_argument('--list-scenes', action='store_true',
                        help='List all available scenes')
    
    # Model prediction
    parser.add_argument('--model', type=str, default=None,
                        help='Path to trained model checkpoint (.pth)')
    parser.add_argument('--auto-model', action='store_true',
                        help='Automatically find the best checkpoint for the scene')
    parser.add_argument('--sc-checkpoint', type=str, default=None,
                        help='Path to SC (Scene Coordinate) method checkpoint (.pth)')
    parser.add_argument('--sc-backbone', type=str, default='resnet34',
                        help='Backbone for SC model (default: resnet34)')
    
    # Visualization options
    parser.add_argument('--show-error', action='store_true',
                        help='Show error lines between GT and predictions instead of side-by-side')
    parser.add_argument('--error-color', type=str, default=None, choices=['pos', 'deg'],
                        help='Color predictions based on error: pos (position error in meters), deg (rotation error in degrees)')
    parser.add_argument('--noGT', action='store_true',
                        help='Do not show ground truth poses in visualization (only show predictions)')
    parser.add_argument('--mode', type=str, default='test', choices=['train', 'test'],
                        help='Dataset split to visualize (default: test)')
    parser.add_argument('--index', type=int, default=None,
                        help='Index of specific pose to visualize (0-based). If not specified, show all poses')
    parser.add_argument('--config', type=str, default='eval_3d_viz/config.yaml',
                        help='Path to configuration file')
    
    # Other options
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='Device to use for model inference (default: auto)')
    parser.add_argument('--debug-transform', action='store_true',
                        help='Debug mode to configure coordinate transform. Shows scene coordinate axes for orientation reference.')

    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # List scenes if requested
    if args.list_scenes:
        list_available_scenes(config)
        return
    
    # Validate scene argument
    if args.scene is None:
        parser.error("--scene is required (use --list-scenes to see available scenes)")
    
    if args.scene not in config['scenes']:
        print(f"Error: Scene '{args.scene}' not found.")
        print(f"Available scenes: {', '.join(config['scenes'])}")
        sys.exit(1)
    
    # Override device if specified
    if args.device is not None:
        config['model']['device'] = args.device
    
    print("=" * 60)
    print(f"3D Pose Visualization for scene: {args.scene}")
    print("=" * 60)
    
    # Initialize loaders
    scene_loader = SceneLoader(config)
    pose_loader = PoseLoader(config)
    visualizer = Visualizer(config)
    predictor = Predictor(config)
    sc_predictor = SCPredictor(config)
    
    # Load 3D scene
    print(f"\n[1/4] Loading 3D scene model...")
    try:
        scene_mesh = scene_loader.load_scene(args.scene)
        print(f"      Scene loaded successfully")
    except FileNotFoundError as e:
        print(f"      Error: {e}")
        sys.exit(1)
    
    # Load ground truth poses
    print(f"\n[2/4] Loading ground truth poses ({args.mode} split)...")
    try:
        gt_poses = pose_loader.load_gt_poses(args.scene, mode=args.mode)
        print(f"      Loaded {len(gt_poses)} ground truth poses")
    except FileNotFoundError as e:
        print(f"      Error: {e}")
        sys.exit(1)
    
    # Load predictions if model is provided
    pred_poses = None
    if args.model or args.auto_model:
        print(f"\n[3/4] Loading model and generating predictions...")

        # Find checkpoint path
        if args.auto_model:
            checkpoint_path = predictor.find_best_checkpoint(args.scene)
            if checkpoint_path is None:
                print(f"      Warning: No checkpoint found for scene '{args.scene}'")
                print(f"      Skipping predictions...")
            else:
                print(f"      Found checkpoint: {checkpoint_path}")
        else:
            checkpoint_path = args.model

        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                pred_poses = predictor.predict(checkpoint_path, args.scene, mode=args.mode, index=args.index)
                print(f"      Generated {len(pred_poses)} predictions")

                # Validate number of predictions
                if len(pred_poses) != len(gt_poses):
                    print(f"      Warning: Number of predictions ({len(pred_poses)}) "
                          f"does not match GT poses ({len(gt_poses)})")
            except Exception as e:
                print(f"      Error during prediction: {e}")
                print(f"      Skipping predictions...")
                pred_poses = None
        else:
            print(f"      Error: Model checkpoint not found: {checkpoint_path}")
            sys.exit(1)
    else:
        print(f"\n[3/4] No model specified, skipping predictions...")
        print(f"      Use --model or --auto-model to enable predictions")

    # Load SC predictions if SC checkpoint is provided
    sc_poses = None
    if args.sc_checkpoint:
        print(f"\n[3.5/4] Loading SC model and generating predictions...")

        data_root = config['paths']['dataset_root']

        if os.path.exists(args.sc_checkpoint):
            try:
                sc_poses = sc_predictor.predict(
                    args.sc_checkpoint, args.scene,
                    data_root=data_root,
                    mode=args.mode,
                    backbone=args.sc_backbone,
                    index=args.index
                )
                print(f"      Generated {len(sc_poses)} SC predictions")

                # Validate number of predictions
                if len(sc_poses) != len(gt_poses):
                    print(f"      Warning: Number of SC predictions ({len(sc_poses)}) "
                          f"does not match GT poses ({len(gt_poses)})")
            except Exception as e:
                print(f"      Error during SC prediction: {e}")
                print(f"      Skipping SC predictions...")
                sc_poses = None
        else:
            print(f"      Error: SC checkpoint not found: {args.sc_checkpoint}")
            sys.exit(1)
    else:
        if args.model or args.auto_model:
            print(f"\n[3.5/4] No SC checkpoint specified, skipping SC predictions...")
            print(f"      Use --sc-checkpoint to enable SC method visualization")
    
    # Visualize
    print(f"\n[4/4] Launching visualization...")

    # Handle --noGT flag - only hide GT from visualization, don't skip loading
    if args.noGT:
        print(f"      Ground truth poses: loaded but hidden (--noGT)")
        gt_poses_for_viz = None
    else:
        gt_poses_for_viz = gt_poses

    # Filter by index if specified
    if args.index is not None:
        if args.index < 0 or args.index >= len(gt_poses):
            print(f"Error: Index {args.index} is out of range. Total poses: {len(gt_poses)}")
            sys.exit(1)
        # Filter gt_poses for validation (always loaded)
        gt_poses = gt_poses[args.index:args.index+1]
        # Filter gt_poses_for_viz (only if not None)
        if gt_poses_for_viz is not None:
            gt_poses_for_viz = gt_poses_for_viz[args.index:args.index+1]
        # Note: pred_poses was already filtered by predictor.predict() if index was specified
        # Only filter pred_poses if it's the full dataset (len > 1 and no index was used in prediction)
        if pred_poses is not None and len(pred_poses) > 1:
            pred_poses = pred_poses[args.index:args.index+1]
        # Only filter sc_poses if it's the full dataset
        if sc_poses is not None and len(sc_poses) > 1:
            sc_poses = sc_poses[args.index:args.index+1]
        print(f"      Showing pose at index: {args.index}")

    if pred_poses is not None and args.show_error:
        print(f"      Mode: Error visualization (GT vs Prediction)")
        if gt_poses_for_viz is None:
            print(f"      Error: --show-error requires ground truth poses to be visible")
            print(f"      Remove --show-error flag or disable --noGT")
            sys.exit(1)
        visualizer.visualize_error(scene_mesh, gt_poses, pred_poses)
    else:
        # Show color legend
        print(f"      Mode: Side-by-side comparison")
        print(f"      Colors:")
        if not args.noGT:
            print(f"        Green  = Ground Truth")
        if pred_poses is not None:
            print(f"        Red    = Predictions (your model)")
        if sc_poses is not None:
            print(f"        Blue   = SC (Scene Coordinate) method")

        # Show scene coordinate axes in debug mode
        show_axes = args.debug_transform
        if show_axes:
            print(f"      Red axis: X | Green axis: Y | Blue axis: Z (Scene coordinate system)")

        # Pass error_color mode if specified
        # Pass gt_poses for error calculation even if GT is hidden (--noGT)
        visualizer.visualize(scene_mesh, gt_poses_for_viz, pred_poses, sc_poses,
                          show_scene_axes=show_axes, error_color=args.error_color,
                          gt_poses_for_error=gt_poses if args.noGT else None)

    # Debug mode: prompt for coordinate transform
    if args.debug_transform:
        print(f"\n{'='*60}")
        print("Coordinate Transform Configuration")
        print(f"{'='*60}")
        print("\nBased on the visualization, configure the coordinate transform.")
        print("Look at the scene coordinate axes (Red=X, Green=Y, Blue=Z)")
        if not args.noGT:
            print("and the green GT points to determine how to align them.")
        else:
            print("(Note: GT poses are loaded but hidden from visualization)")

        axis_mapping = interactive_transform_prompt(args.scene)

        if axis_mapping is not None:
            # Load existing config to preserve translation if it exists
            config_path = os.path.join(os.path.dirname(__file__), 'eval_3d_viz', 'scene_transform.yaml')
            existing_translation = [0.0, 0.0, 0.0]
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r') as f:
                        transform_config = yaml.safe_load(f)
                    # Get model type from scene_loader
                    model_type = scene_loader.get_model_type()
                    # Try new format (model_type.scene)
                    if transform_config and model_type in transform_config and args.scene in transform_config[model_type]:
                        existing_config = transform_config[model_type][args.scene]
                        if isinstance(existing_config, dict) and 'translation' in existing_config:
                            existing_translation = existing_config['translation']
                    # Fall back to old format (scene directly)
                    elif transform_config and args.scene in transform_config:
                        existing_config = transform_config[args.scene]
                        if isinstance(existing_config, dict) and 'translation' in existing_config:
                            existing_translation = existing_config['translation']
                except Exception as e:
                    print(f"Warning: Could not load existing translation: {e}")

            # For debug mode, reload scene without applying translation to avoid double translation
            print("\nReloading scene for translation adjustment...")
            scene_mesh_for_translation = scene_loader.load_scene(args.scene, apply_translation=False)
            print(f"      Scene reloaded (without existing translation)")

            # Prompt for translation with existing values and visualization
            # Always pass gt_poses (the loaded ones) for debug, even if hidden from main viz
            translation = interactive_translation_prompt(
                args.scene, existing_translation,
                scene_mesh_for_translation, gt_poses, pred_poses, visualizer, show_axes, config
            )

            if translation is not None:
                # Get model type from scene_loader
                model_type = scene_loader.get_model_type()

                # Save combined configuration
                transform_config = {
                    'axis_mapping': axis_mapping,
                    'translation': translation
                }
                save_transform_config(args.scene, transform_config, model_type)
                print(f"\nTransform saved for model type '{model_type}'! Run again without --debug-transform to see the result.")
                print(f"Example: python eval_3d_viz_main.py --scene {args.scene}")
            else:
                print("\nTranslation not saved. Axis mapping not saved either.")
        else:
            print("\nAxis mapping not saved. Translation not configured.")
    else:
        print(f"\nVisualization completed.")


if __name__ == '__main__':
    main()
