#!/usr/bin/env python3
"""Automated AI-3D-to-MuJoCo Robotics Pipeline (KINETIC-WEAVER).
Converts raw AI-generated PBR GLB meshes (chassis + rescue beacon) into:
  1. Axis-aligned, real-world-scaled visual meshes (.glb & .obj)
  2. CoACD convex-hull collision decompositions (individual .obj hulls for MuJoCo + combined colored .glb for WebGL inspector)
  3. Complete 23-DOF MuJoCo 4.1 MJCF XML (6x 3-DOF bionic legs + dorsal 4-DOF rescue arm + 2-finger gripper + rubble terrain + sensors)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import coacd
import numpy as np
import trimesh


def load_and_normalize_glb(
    glb_path: Path,
    target_extent_x: float,
    align_longest_to_x: bool = True,
    rotate_z_deg: float = 0.0,
    rotate_x_deg: float = 0.0,
) -> tuple[trimesh.Trimesh, trimesh.Scene, dict]:
    """Load a GLB scene, compute exact Z-up meter alignment transform, and return both merged mesh (for CoACD) and PBR-intact Scene."""
    scene_orig = trimesh.load(str(glb_path), force="scene")
    mesh = trimesh.util.concatenate(
        [g for g in scene_orig.dump() if isinstance(g, trimesh.Trimesh)]
    )

    T = np.eye(4)
    # GLB is Y-up -> MuJoCo Z-up (+90 deg around X)
    R_yup_to_zup = trimesh.transformations.rotation_matrix(math.radians(90.0), [1, 0, 0])
    T = R_yup_to_zup @ T
    mesh.apply_transform(R_yup_to_zup)

    if align_longest_to_x:
        pts_xy = mesh.vertices[:, :2]
        pts_xy = pts_xy - pts_xy.mean(axis=0)
        cov = np.cov(pts_xy.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, np.argmax(eigvals)]
        angle = math.atan2(major[1], major[0])
        R_align = trimesh.transformations.rotation_matrix(-angle, [0, 0, 1])
        T = R_align @ T
        mesh.apply_transform(R_align)

    if abs(rotate_x_deg) > 1e-3:
        Rx = trimesh.transformations.rotation_matrix(math.radians(rotate_x_deg), [1, 0, 0])
        T = Rx @ T
        mesh.apply_transform(Rx)

    if abs(rotate_z_deg) > 1e-3:
        Rz = trimesh.transformations.rotation_matrix(math.radians(rotate_z_deg), [0, 0, 1])
        T = Rz @ T
        mesh.apply_transform(Rz)

    bounds = mesh.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    T_trans = trimesh.transformations.translation_matrix(-center)
    T = T_trans @ T
    mesh.apply_translation(-center)

    ext = mesh.extents
    scale = target_extent_x / max(float(ext[0]), 1e-6)
    T_scale = trimesh.transformations.scale_matrix(scale)
    T = T_scale @ T
    mesh.apply_scale(scale)

    # Apply the exact same rigid+scale transform to the PBR-textured Scene!
    scene_aligned = scene_orig.copy()
    scene_aligned.apply_transform(T)

    meta = {
        "source": str(glb_path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "extents_m": [round(float(v), 4) for v in mesh.extents],
        "scale_applied": round(float(scale), 6),
    }
    return mesh, scene_aligned, meta


def decompose_coacd(
    mesh: trimesh.Trimesh,
    out_dir: Path,
    prefix: str,
    threshold: float = 0.06,
    max_hulls: int = 10,
) -> tuple[list[Path], Path]:
    """Run CoACD convex hull decomposition and export MuJoCo OBJ hulls + colored WebGL inspection GLB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = coacd.Mesh(mesh.vertices.astype(np.float64), mesh.faces.astype(np.int32))
    parts = coacd.run_coacd(cm, threshold=threshold, max_convex_hull=max_hulls)

    hull_paths: list[Path] = []
    colored_hulls: list[trimesh.Trimesh] = []
    palette = [
        [255, 106, 0, 190],
        [0, 212, 255, 190],
        [255, 180, 0, 190],
        [40, 230, 160, 190],
        [255, 80, 120, 190],
        [140, 180, 255, 190],
    ]
    for i, (verts, faces) in enumerate(parts):
        hm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        obj_path = out_dir / f"{prefix}_hull_{i:02d}.obj"
        hm.export(str(obj_path))
        hull_paths.append(obj_path)

        cmesh = hm.copy()
        col = palette[i % len(palette)]
        cmesh.visual.face_colors = np.tile(np.array(col, dtype=np.uint8), (len(cmesh.faces), 1))
        colored_hulls.append(cmesh)

    combined_glb = out_dir / f"{prefix}_collision_hulls.glb"
    trimesh.Scene(colored_hulls).export(str(combined_glb))
    return hull_paths, combined_glb


def generate_mjcf_xml(
    out_dir: Path,
    chassis_ext: list[float],
    chassis_hulls: list[Path],
    beacon_ext: list[float],
    beacon_hulls: list[Path],
) -> Path:
    """Write complete 23-DOF KINETIC-WEAVER MuJoCo 4.1 MJCF XML."""
    cx, cy, cz = chassis_ext
    bx, by, bz = beacon_ext

    # Asset mesh declarations
    mesh_assets = [
        f'    <mesh name="chassis_vis" file="meshes/chassis_visual.obj"/>',
        f'    <mesh name="beacon_vis" file="meshes/beacon_visual.obj"/>',
    ]
    chassis_col_geoms = []
    for i, hp in enumerate(chassis_hulls):
        mname = f"chassis_hull_{i:02d}"
        mesh_assets.append(f'    <mesh name="{mname}" file="hulls/{hp.name}"/>')
        chassis_col_geoms.append(
            f'      <geom name="{mname}_col" type="mesh" mesh="{mname}" group="3" contype="1" conaffinity="1" rgba="1 0.42 0 0.25"/>'
        )
    beacon_col_geoms = []
    for i, hp in enumerate(beacon_hulls):
        mname = f"beacon_hull_{i:02d}"
        mesh_assets.append(f'    <mesh name="{mname}" file="hulls/{hp.name}"/>')
        beacon_col_geoms.append(
            f'      <geom name="{mname}_col" type="mesh" mesh="{mname}" group="3" contype="1" conaffinity="1" rgba="0 0.85 1 0.25"/>'
        )

    # 6 bionic legs bolted DEAD-CENTER into the 6 circular harmonic-drive sockets of the AI chassis
    socket_x = [cx * 0.305, 0.0, -cx * 0.305]
    socket_y = cy * 0.475
    leg_defs = [
        ("FL", socket_x[0], +socket_y, +1, +0.32),
        ("ML", socket_x[1], +socket_y, +1, 0.0),
        ("RL", socket_x[2], +socket_y, +1, -0.32),
        ("FR", socket_x[0], -socket_y, -1, -0.32),
        ("MR", socket_x[1], -socket_y, -1, 0.0),
        ("RR", socket_x[2], -socket_y, -1, +0.32),
    ]

    L_coxa = 0.068
    L_femur = 0.175
    L_tibia = 0.245

    leg_bodies_xml = []
    actuators_xml = []
    sensors_xml = []

    for lname, sx, sy, side, base_yaw in leg_defs:
        leg_bodies_xml.append(f"""
      <!-- Leg {lname} -->
      <body name="leg_{lname}_coxa" pos="{sx:.4f} {sy:.4f} 0.0000" euler="0 0 {base_yaw:.3f}">
        <joint name="{lname}_coxa" type="hinge" axis="0 0 1" range="-0.95 0.95" damping="3.0" armature="0.025"/>
        <geom name="{lname}_coxa_housing" type="cylinder" size="0.032 0.026" material="mat_titanium" mass="0.18"/>
        <geom name="{lname}_coxa_link" type="capsule" fromto="0 0 0 0 {side*L_coxa:.4f} 0" size="0.021" material="mat_carbon" mass="0.15"/>
        <body name="leg_{lname}_femur" pos="0 {side*L_coxa:.4f} 0">
          <joint name="{lname}_femur" type="hinge" axis="{side} 0 0" range="-1.2 1.3" damping="3.5" armature="0.03"/>
          <geom name="{lname}_femur_joint" type="cylinder" euler="0 1.5708 0" size="0.026 0.024" material="mat_orange" mass="0.12"/>
          <geom name="{lname}_femur_link" type="capsule" fromto="0 0 0 0 {side*L_femur:.4f} 0.030" size="0.019" material="mat_carbon" mass="0.26"/>
          <geom name="{lname}_femur_piston" type="capsule" fromto="0 {side*0.02:.4f} 0.028 0 {side*(L_femur-0.02):.4f} 0.048" size="0.008" material="mat_titanium" contype="0" conaffinity="0"/>
          <body name="leg_{lname}_tibia" pos="0 {side*L_femur:.4f} 0.030">
            <joint name="{lname}_tibia" type="hinge" axis="{side} 0 0" range="-2.1 0.9" damping="3.0" armature="0.025"/>
            <geom name="{lname}_knee" type="sphere" size="0.024" material="mat_orange" mass="0.10"/>
            <geom name="{lname}_tibia_link" type="capsule" fromto="0 0 0 0 {side*0.03:.4f} {-L_tibia:.4f}" size="0.015" material="mat_titanium" mass="0.22"/>
            <geom name="{lname}_foot" type="sphere" pos="0 {side*0.03:.4f} {-L_tibia:.4f}" size="0.025" material="mat_rubber" friction="1.6 0.03 0.01" mass="0.08"/>
            <site name="foot_{lname}_site" pos="0 {side*0.03:.4f} {-L_tibia:.4f}" size="0.028" rgba="0 0.9 1 0.4"/>
          </body>
        </body>
      </body>""")
        actuators_xml.extend([
            f'    <position name="act_{lname}_coxa" joint="{lname}_coxa" kp="130" kv="12" forcerange="-90 90"/>',
            f'    <position name="act_{lname}_femur" joint="{lname}_femur" kp="160" kv="15" forcerange="-110 110"/>',
            f'    <position name="act_{lname}_tibia" joint="{lname}_tibia" kp="140" kv="13" forcerange="-95 95"/>',
        ])
        sensors_xml.append(f'    <touch name="touch_{lname}" site="foot_{lname}_site"/>')

    # Dorsal 4-DOF rescue manipulator arm mounted on top circular turret ring
    turret_z = cz * 0.48
    arm_xml = f"""
      <!-- Dorsal LiDAR + 4-DOF Rescue Manipulator Arm -->
      <body name="arm_turret" pos="0.02 0 {turret_z:.4f}">
        <joint name="arm_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.5" armature="0.015"/>
        <geom name="turret_ring" type="cylinder" size="0.062 0.022" material="mat_titanium" mass="0.25"/>
        <geom name="lidar_pod" type="cylinder" pos="-0.025 0 0.042" size="0.032 0.020" material="mat_carbon" mass="0.12"/>
        <geom name="lidar_lens" type="cylinder" pos="-0.025 0 0.044" size="0.033 0.008" material="mat_cyan" contype="0" conaffinity="0"/>
        <body name="arm_upper" pos="0.025 0 0.035">
          <joint name="arm_shoulder" type="hinge" axis="0 1 0" range="-1.4 1.6" damping="1.8" armature="0.015"/>
          <geom name="arm_sh_joint" type="cylinder" euler="1.5708 0 0" size="0.024 0.024" material="mat_orange" mass="0.10"/>
          <geom name="arm_upper_link" type="capsule" fromto="0 0 0 0.19 0 0.08" size="0.016" material="mat_carbon" mass="0.22"/>
          <body name="arm_forearm" pos="0.19 0 0.08">
            <joint name="arm_elbow" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="1.2" armature="0.01"/>
            <geom name="arm_el_joint" type="cylinder" euler="1.5708 0 0" size="0.020 0.020" material="mat_orange" mass="0.08"/>
            <geom name="arm_fore_link" type="capsule" fromto="0 0 0 0.18 0 -0.04" size="0.013" material="mat_titanium" mass="0.18"/>
            <body name="arm_wrist" pos="0.18 0 -0.04">
              <joint name="arm_wrist_pitch" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="0.8" armature="0.008"/>
              <geom name="wrist_hub" type="box" size="0.022 0.028 0.016" material="mat_carbon" mass="0.08"/>
              <site name="ee_site" pos="0.055 0 0" size="0.012" rgba="1 0.42 0 0.8"/>
              <body name="finger_left" pos="0.025 0.022 0">
                <joint name="grip_left" type="slide" axis="0 1 0" range="-0.018 0.030" damping="0.5"/>
                <geom name="finger_l_geom" type="box" pos="0.028 0 0" size="0.030 0.006 0.010" material="mat_orange" friction="1.6 0.02 0.01" mass="0.04"/>
              </body>
              <body name="finger_right" pos="0.025 -0.022 0">
                <joint name="grip_right" type="slide" axis="0 -1 0" range="-0.018 0.030" damping="0.5"/>
                <geom name="finger_r_geom" type="box" pos="0.028 0 0" size="0.030 0.006 0.010" material="mat_orange" friction="1.6 0.02 0.01" mass="0.04"/>
              </body>
            </body>
          </body>
        </body>
      </body>"""

    actuators_xml.extend([
        '    <position name="act_arm_yaw" joint="arm_yaw" kp="45" kv="5" forcerange="-25 25"/>',
        '    <position name="act_arm_shoulder" joint="arm_shoulder" kp="55" kv="6" forcerange="-35 35"/>',
        '    <position name="act_arm_elbow" joint="arm_elbow" kp="45" kv="5" forcerange="-25 25"/>',
        '    <position name="act_arm_wrist" joint="arm_wrist_pitch" kp="30" kv="3" forcerange="-15 15"/>',
        '    <position name="act_grip_l" joint="grip_left" kp="35" kv="3" forcerange="-15 15"/>',
        '    <position name="act_grip_r" joint="grip_right" kp="35" kv="3" forcerange="-15 15"/>',
    ])

    xml = f"""<mujoco model="kinetic_weaver">
  <compiler angle="radian" meshdir="." autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60"/>

  <visual>
    <headlight ambient="0.35 0.38 0.42" diffuse="0.7 0.72 0.75" specular="0.2 0.2 0.2"/>
    <rgba haze="0.06 0.08 0.11 1"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.11 0.13 0.16" rgb2="0.15 0.17 0.21" width="512" height="512"/>
    <material name="mat_floor" texture="grid" texrepeat="12 12" reflectance="0.12"/>
    <material name="mat_carbon" rgba="0.11 0.12 0.14 1" specular="0.35" shininess="0.4"/>
    <material name="mat_orange" rgba="1.0 0.42 0.0 1" specular="0.4" shininess="0.5"/>
    <material name="mat_titanium" rgba="0.55 0.58 0.62 1" specular="0.7" shininess="0.75"/>
    <material name="mat_rubber" rgba="0.06 0.06 0.07 1" specular="0.1"/>
    <material name="mat_cyan" rgba="0.0 0.88 1.0 1" emission="0.9"/>
    <material name="mat_concrete" rgba="0.30 0.31 0.33 1" specular="0.1"/>
    <material name="mat_helipad" rgba="0.08 0.55 0.42 0.9"/>
{chr(10).join(mesh_assets)}
  </asset>

  <worldbody>
    <light pos="2.5 -2.5 4.0" dir="-0.5 0.5 -1" diffuse="0.9 0.85 0.78" specular="0.3 0.3 0.3" castshadow="true"/>
    <light pos="-3.0 2.0 3.0" dir="0.6 -0.4 -0.8" diffuse="0.35 0.65 0.9" specular="0.2 0.2 0.2"/>

    <!-- Ground + Disaster Rubble Course -->
    <geom name="ground" type="plane" size="8 8 0.1" material="mat_floor" friction="1.2 0.02 0.01"/>
    <geom name="extraction_pad" type="cylinder" pos="-0.65 0 0.002" size="0.42 0.002" material="mat_helipad" contype="0" conaffinity="0"/>

    <!-- Low concrete rubble slabs for adaptive gait traversal -->
    <geom name="rubble_slab_1" type="box" pos="0.48 0.06 0.020" euler="0 0.05 0.22" size="0.22 0.38 0.020" material="mat_concrete" friction="1.3 0.02 0.01"/>
    <geom name="rubble_slab_2" type="box" pos="0.78 -0.10 0.028" euler="0.04 -0.06 -0.30" size="0.22 0.34 0.028" material="mat_concrete" friction="1.3 0.02 0.01"/>
    <geom name="rubble_slab_3" type="box" pos="1.08 0.08 0.020" euler="-0.03 0.04 0.16" size="0.20 0.34 0.020" material="mat_concrete" friction="1.3 0.02 0.01"/>

    <!-- KINETIC-WEAVER Hero Hexapod Robot (AI-Generated Carapace + 23-DOF Mechanism) -->
    <body name="chassis" pos="0 0 0.28">
      <freejoint name="root"/>
      <inertial pos="-0.02 0 -0.02" mass="5.6" diaginertia="0.16 0.24 0.28"/>
      <site name="imu_site" pos="0 0 0" size="0.015"/>
      <geom name="chassis_visual" type="mesh" mesh="chassis_vis" material="mat_carbon" contype="0" conaffinity="0" group="1"/>
{chr(10).join(chassis_col_geoms)}
{''.join(leg_bodies_xml)}
{arm_xml}
    </body>

    <!-- AI-Generated SAR-04 Rescue Beacon Payload -->
    <body name="rescue_beacon" pos="1.48 0.0 {bz*0.5 + 0.005:.4f}">
      <freejoint name="beacon_free"/>
      <inertial pos="0 0 0" mass="0.35" diaginertia="0.002 0.002 0.002"/>
      <site name="beacon_handle" pos="0 0 {bz*0.48:.4f}" size="0.015" rgba="0 0.9 1 0.8"/>
      <geom name="beacon_visual" type="mesh" mesh="beacon_vis" material="mat_orange" contype="0" conaffinity="0" group="1"/>
{chr(10).join(beacon_col_geoms)}
    </body>
  </worldbody>

  <actuator>
{chr(10).join(actuators_xml)}
  </actuator>

  <sensor>
    <framequat name="chassis_quat" objtype="site" objname="imu_site"/>
    <gyro name="chassis_gyro" site="imu_site"/>
    <accelerometer name="chassis_acc" site="imu_site"/>
{chr(10).join(sensors_xml)}
  </sensor>
</mujoco>
"""
    xml_path = out_dir / "kinetic_weaver.xml"
    xml_path.write_text(xml, encoding="utf-8")
    return xml_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chassis-glb", type=Path, required=True)
    ap.add_argument("--beacon-glb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chassis-len", type=float, default=0.56, help="Chassis X length in meters")
    ap.add_argument("--beacon-size", type=float, default=0.14, help="Beacon X width in meters")
    ap.add_argument("--chassis-rot-z", type=float, default=0.0)
    ap.add_argument("--chassis-rot-x", type=float, default=-90.0)
    args = ap.parse_args()

    out = args.out
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    (out / "hulls").mkdir(parents=True, exist_ok=True)

    print("[ai_mesh_to_mujoco] Processing AI chassis GLB...", flush=True)
    ch_mesh, ch_scene, ch_meta = load_and_normalize_glb(
        args.chassis_glb, args.chassis_len, True, args.chassis_rot_z, args.chassis_rot_x
    )
    ch_mesh.export(str(out / "meshes" / "chassis_visual.obj"))
    ch_scene.export(str(out / "meshes" / "chassis_aligned.glb"))
    ch_hulls, ch_hull_glb = decompose_coacd(ch_mesh, out / "hulls", "chassis", threshold=0.06, max_hulls=10)

    print("[ai_mesh_to_mujoco] Processing AI rescue beacon GLB...", flush=True)
    bc_mesh, bc_scene, bc_meta = load_and_normalize_glb(args.beacon_glb, args.beacon_size, False, 0.0)
    bc_mesh.export(str(out / "meshes" / "beacon_visual.obj"))
    bc_scene.export(str(out / "meshes" / "beacon_aligned.glb"))
    bc_hulls, bc_hull_glb = decompose_coacd(bc_mesh, out / "hulls", "beacon", threshold=0.08, max_hulls=8)

    xml_path = generate_mjcf_xml(out, ch_meta["extents_m"], ch_hulls, bc_meta["extents_m"], bc_hulls)

    manifest = {
        "chassis": {**ch_meta, "num_convex_hulls": len(ch_hulls), "hull_glb": str(ch_hull_glb)},
        "beacon": {**bc_meta, "num_convex_hulls": len(bc_hulls), "hull_glb": str(bc_hull_glb)},
        "mjcf_xml": str(xml_path),
    }
    (out / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[ai_mesh_to_mujoco] Generated MJCF: {xml_path}", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
