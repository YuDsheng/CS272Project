import open3d as o3d
import numpy as np
import os
import glob
import trimesh  # 关键库：用于生成标准兼容的 GLB

def load_7scenes_pose(pose_file):
    """读取 4x4 矩阵"""
    pose = np.loadtxt(pose_file)
    return pose

def reconstruct_full_scene(data_root, scene_name="chess", voxel_size=0.01, output_format="glb"):
    """
    遍历 data_root/scene_name 下的所有 seq-xx 并融合成一个完整的 mesh
    """
    scene_path = os.path.join(data_root, scene_name)
    if not os.path.exists(scene_path):
        print(f"Error: 路径不存在 {scene_path}")
        return

    # 1. 初始化全局 TSDF Volume
    # voxel_length 越小细节越好，但内存消耗越大。建议 0.01 (1cm)
    print(f"初始化 TSDF Volume (Voxel Size: {voxel_size}m)...")
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=0.04,  # 截断距离，通常设为 voxel_length 的 3-5 倍
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )

    # 2. 7-Scenes 相机内参
    intrinsics = o3d.camera.PinholeCameraIntrinsic(
        width=640, height=480,
        fx=585.0, fy=585.0,
        cx=320.0, cy=240.0
    )

    # 3. 查找所有 sequence 文件夹 (seq-01, seq-02, ...)
    seq_dirs = sorted([d for d in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, d)) and "seq" in d])
    
    if not seq_dirs:
        print(f"未找到任何 sequence 文件夹在 {scene_path}")
        return

    print(f"找到 {len(seq_dirs)} 个序列: {seq_dirs}")

    # 4. 遍历所有 Sequence
    total_frames_processed = 0
    
    for seq_id in seq_dirs:
        current_seq_root = os.path.join(scene_path, seq_id)
        print(f"--> 正在处理 {seq_id} ...")
        
        # 路径结构适配: data/chess/seq-01/seq-01/frame... 
        # 如果你的文件夹里还有一层 seq-xx，请保留这行；如果没有，请注释掉
        seq_inner_path = os.path.join(current_seq_root, seq_id)
        if os.path.exists(seq_inner_path) and os.path.isdir(seq_inner_path):
             work_path = seq_inner_path
        else:
             work_path = current_seq_root

        color_files = sorted(glob.glob(os.path.join(work_path, "*.color.png")))
        
        for color_path in color_files:
            # 解析 frame id
            basename = os.path.basename(color_path)
            frame_idx = basename.split('-')[1].split('.')[0]
            
            depth_path = os.path.join(work_path, f"frame-{frame_idx}.depth.png")
            pose_path = os.path.join(work_path, f"frame-{frame_idx}.pose.txt")
            
            if not os.path.exists(depth_path) or not os.path.exists(pose_path):
                continue
            
            # 读取数据
            color = o3d.io.read_image(color_path)
            depth = o3d.io.read_image(depth_path)
            pose = load_7scenes_pose(pose_path) # Camera-to-World
            
            # 计算 World-to-Camera
            try:
                w2c = np.linalg.inv(pose)
            except np.linalg.LinAlgError:
                print(f"跳过帧 {seq_id}/{frame_idx}: Pose矩阵不可逆")
                continue

            # 创建 RGBD
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color, depth, 
                depth_scale=1000.0, 
                depth_trunc=3.0, 
                convert_rgb_to_intensity=False
            )
            
            # 融合
            volume.integrate(rgbd, intrinsics, w2c)
            total_frames_processed += 1
            
            if total_frames_processed % 500 == 0:
                print(f"   已累计融合 {total_frames_processed} 帧...")

    # 5. 提取 Mesh
    print(f"所有序列处理完毕 (共 {total_frames_processed} 帧)，正在生成 Mesh...")
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    
    # ==========================================
    # 使用 Trimesh 进行安全的 GLB 导出
    # ==========================================
    output_filename = f"{scene_name}.{output_format}"
    print(f"正在转换并保存为兼容性更好的 {output_filename} ...")
    
    # 1. 先保存为临时 PLY (Open3D 的原生强项)
    temp_ply = f"temp_{scene_name}.ply"
    o3d.io.write_triangle_mesh(temp_ply, mesh)
    
    try:
        # 2. 用 Trimesh 重新加载 (会清洗内存布局)
        t_mesh = trimesh.load(temp_ply)
        
        # 3. 确保颜色数据类型安全 
        # 检查是否定义了颜色且颜色模式是顶点颜色
        if hasattr(t_mesh.visual, 'vertex_colors') and t_mesh.visual.vertex_colors is not None:
            # 获取颜色数组
            colors = t_mesh.visual.vertex_colors
            
            # 关键修改：检查 dtype.kind 而不是 kind
            # 'f' 表示浮点数 (float), 'u' 表示无符号整数 (uint)
            if colors.dtype.kind == 'f':
                 # 如果是 float (0.0-1.0)，转为 uint8 (0-255)
                 t_mesh.visual.vertex_colors = (colors * 255).astype(np.uint8)
            elif colors.max() <= 1.0 and colors.dtype.kind != 'u':
                 # 双重保险：有时候 dtype 是 object 或其他，但数值范围是 0-1
                 t_mesh.visual.vertex_colors = (colors * 255).astype(np.uint8)

        # 4. 导出为 GLB
        print(f"正在导出 GLB: {output_filename}")
        t_mesh.export(output_filename)
        print("GLB 保存成功！")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Trimesh 导出失败: {e}")
        # 如果失败，回退到 Open3D 导出 (虽然可能有兼容性问题，但总比没有好)
        print("尝试使用 Open3D 回退导出...")
        o3d.io.write_triangle_mesh(output_filename, mesh, write_vertex_colors=True)
    
    # 清理临时文件
    if os.path.exists(temp_ply):
        os.remove(temp_ply)
    
    # 可视化检查 (可选)
    o3d.visualization.draw_geometries([mesh])

# 配置路径运行
if __name__ == "__main__":
    DATA_ROOT = "./datasets/7scenes" 
    SCENE = "chess" 
    
    reconstruct_full_scene(DATA_ROOT, SCENE, voxel_size=0.01, output_format="glb")
