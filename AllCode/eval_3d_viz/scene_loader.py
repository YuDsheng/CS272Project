"""
Scene Loader Module
Loads GLB 3D models for visualization
"""

import os
import trimesh
import open3d as o3d
import numpy as np
import yaml
from typing import Optional


class SceneLoader:
    def __init__(self, config):
        self.models_dir = config['paths']['models_dir']
        self.config = config

    def get_model_type(self) -> str:
        """
        Get the model type from models_dir path

        Returns:
            'recon3d' or 'sam3d'
        """
        models_dir = self.models_dir.lower()
        if 'recon3d' in models_dir:
            return 'recon3d'
        elif 'sam3d' in models_dir:
            return 'sam3d'
        else:
            # Default to recon3d if not specified
            print(f"Warning: Could not determine model type from {models_dir}, defaulting to 'recon3d'")
            return 'recon3d'

    def load_transform_config(self, scene_name: str) -> Optional[dict]:
        """
        Load transform configuration from YAML file for a specific scene

        Args:
            scene_name: Name of the scene (e.g., 'chess', 'fire')

        Returns:
            Dictionary with 'axis_mapping' and 'translation', or None if not found
        """
        config_path = os.path.join(os.path.dirname(__file__), 'scene_transform.yaml')

        if not os.path.exists(config_path):
            return None

        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)

            if config is None:
                return None

            # Get model type
            model_type = self.get_model_type()

            # Check if model_type exists in config (new format)
            if model_type in config:
                model_config = config[model_type]
                if scene_name in model_config:
                    transform = model_config[scene_name]
                    if isinstance(transform, dict):
                        print(f"      Loaded transform for {scene_name} (model: {model_type}): {transform}")
                        return transform
            # Fall back to old format for backward compatibility
            elif scene_name in config:
                transform = config[scene_name]
                # Handle both old format (list) and new format (dict)
                if isinstance(transform, dict):
                    print(f"      Loaded transform for {scene_name} (old format): {transform}")
                    return transform
                elif isinstance(transform, list):
                    # Convert old list format to new dict format
                    new_transform = {'axis_mapping': transform, 'translation': [0.0, 0.0, 0.0]}
                    print(f"      Loaded transform for {scene_name} (old format): {new_transform}")
                    return new_transform
            else:
                print(f"      Warning: No transform config found for scene '{scene_name}' in model type '{model_type}'")
        except Exception as e:
            print(f"      Warning: Failed to load transform config: {e}")

        return None

    def apply_coordinate_transform(self, mesh: o3d.geometry.TriangleMesh, transform: list) -> o3d.geometry.TriangleMesh:
        """
        Apply coordinate transformation to mesh based on axis mapping

        Args:
            mesh: Open3D TriangleMesh to transform
            transform: List of 3 integers representing axis mapping [x, y, z]
                      Values: 1,2,3 for X,Y,Z; -1,-2,-3 for negated X,Y,Z

        Returns:
            Transformed mesh
        """
        vertices = np.asarray(mesh.vertices)
        transformed_vertices = np.zeros_like(vertices)

        # Apply transformation for each axis
        for i, mapping in enumerate(transform):
            # Convert 1,2,3 to 0,1,2 for array indexing
            src_axis = abs(mapping) - 1
            negate = mapping < 0

            # Map the source axis to destination axis
            transformed_vertices[:, i] = vertices[:, src_axis]

            # Apply negation if needed
            if negate:
                transformed_vertices[:, i] = -transformed_vertices[:, i]

        mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
        return mesh

    def apply_translation(self, mesh: o3d.geometry.TriangleMesh, translation: list) -> o3d.geometry.TriangleMesh:
        """
        Apply translation to mesh

        Args:
            mesh: Open3D TriangleMesh to translate
            translation: List of 3 floats [x, y, z] representing translation in each axis

        Returns:
            Translated mesh
        """
        mesh.translate(translation)
        return mesh

    def apply_scene_scale(self, mesh: o3d.geometry.TriangleMesh, scale: float) -> o3d.geometry.TriangleMesh:
        """
        Apply scene-specific scaling to mesh

        Args:
            mesh: Open3D TriangleMesh to scale
            scale: Scale factor (e.g., 1.5 for 1.5x larger, 2.0 for 2x larger)

        Returns:
            Scaled mesh
        """
        if scale != 1.0:
            mesh.scale(scale, center=[0, 0, 0])
        return mesh

    def load_scene(self, scene_name: str, apply_translation: bool = True) -> o3d.geometry.TriangleMesh:
        """
        Load 3D scene from GLB file and convert to Open3D format

        Args:
            scene_name: Name of the scene (e.g., 'chess', 'fire')
            apply_translation: Whether to apply translation from config (default: True)
                               Set to False for debug mode to avoid double translation

        Returns:
            Open3D TriangleMesh object
        """
        glb_path = os.path.join(self.models_dir, f"{scene_name}.glb")

        if not os.path.exists(glb_path):
            raise FileNotFoundError(f"Scene GLB file not found: {glb_path}")

        # Load GLB file using trimesh
        trimesh_scene = trimesh.load(glb_path)

        # Extract mesh from trimesh scene
        if hasattr(trimesh_scene, 'geometry'):
            # Scene with multiple geometries
            meshes = list(trimesh_scene.geometry.values())
            if len(meshes) > 1:
                merged_mesh = trimesh.util.concatenate(meshes)
            else:
                merged_mesh = meshes[0]
        else:
            # Single mesh
            merged_mesh = trimesh_scene

        # Convert to Open3D format
        vertices = np.asarray(merged_mesh.vertices)
        faces = np.asarray(merged_mesh.faces)

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(faces)

        # Add colors/texture if available
        if hasattr(merged_mesh, 'visual') and merged_mesh.visual is not None:
            if hasattr(merged_mesh.visual, 'face_colors'):
                face_colors = merged_mesh.visual.face_colors
                if face_colors is not None:
                   # 1. 获取 numpy 数组
                    fn = merged_mesh.face_normals

                    # 2. 检查是否可写，如果不可写或不连续，强制深拷贝一份
                    if not fn.flags['WRITEABLE'] or not fn.flags['C_CONTIGUOUS']:
                        fn = np.ascontiguousarray(fn).copy()

                    # 3. 再传给 Open3D
                    o3d_mesh.triangle_normals = o3d.utility.Vector3dVector(fn)


        # Compute normals for better visualization
        o3d_mesh.compute_vertex_normals()

        # Apply coordinate transform if available
        transform_config = self.load_transform_config(scene_name)
        if transform_config is not None:
            # Apply axis mapping if available
            if 'axis_mapping' in transform_config:
                self.apply_coordinate_transform(o3d_mesh, transform_config['axis_mapping'])

        # Normalize scene to reasonable scale
        scale_factor = self._normalize_scene(o3d_mesh)

        # Apply translation AFTER normalization
        # Note: translation values are meant to be applied to the normalized (scaled) mesh,
        # so we don't scale the translation itself
        if apply_translation and transform_config is not None and 'translation' in transform_config:
            translation = transform_config['translation']
            if any(t != 0 for t in translation):
                print(f"      Applying translation: {translation}")
                self.apply_translation(o3d_mesh, translation)

        # Apply scene-specific scaling AFTER all other transforms
        if transform_config is not None and 'scale' in transform_config:
            scene_scale = transform_config['scale']
            if scene_scale != 1.0:
                print(f"      Applying scene scale: {scene_scale}")
                self.apply_scene_scale(o3d_mesh, scene_scale)

        return o3d_mesh

    def _normalize_scene(self, mesh: o3d.geometry.TriangleMesh) -> float:
        """
        Normalize scene scale and center

        Returns:
            Scale factor applied to the mesh
        """
        vertices = np.asarray(mesh.vertices)

        # Center the mesh
        center = np.mean(vertices, axis=0)
        mesh.translate(-center)

        # Scale to reasonable size
        max_extent = np.max(np.abs(vertices - center))
        scale_factor = 1.0
        if max_extent > 0:
            scale_factor = 2.0 / max_extent
            mesh.scale(scale_factor, center=[0, 0, 0])

        return scale_factor
