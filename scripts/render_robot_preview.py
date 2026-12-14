#!/usr/bin/env python3
"""AAA Industrial Headless Blender 5.3 Cycles GPU Renderer for KINETIC-WEAVER.
Renders AI-generated PBR chassis + SAR-04 beacon + beveled armored 23-DOF legs/arm +
procedural weathered concrete rubble directly driven by MuJoCo 4.1 physics trajectories.
Supports still hero inspection (--mode beauty|wireframe|hulls|all) AND multi-frame animation (--start/--end).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--chassis-glb", type=str, required=True)
    p.add_argument("--beacon-glb", type=str, required=True)
    p.add_argument("--hulls-glb", type=str, default="")
    p.add_argument("--traj", type=str, required=True)
    p.add_argument("--frame-idx", type=int, default=18)
    p.add_argument("--start-frame", type=int, default=-1, help="If >=0, render animation frame range")
    p.add_argument("--end-frame", type=int, default=-1)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--mode", choices=["beauty", "wireframe", "hulls", "all"], default="all")
    return p.parse_args(argv)


def setup_cycles(scene: bpy.types.Scene, samples: int, width: int, height: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("CUDA", "OPTIX"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                print(f"[render_robot] Cycles GPU: {backend} ({gpus[0].name})", flush=True)
                break
        except Exception:
            continue


def make_mat(name: str, color, metallic=0.2, roughness=0.4, emission=None, em_strength=0.0):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None and em_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_strength
    return m


def make_concrete_mat(name: str, base_col=(0.14, 0.145, 0.155), scale=12.0, bump_str=0.35):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (base_col[0] * 0.65, base_col[1] * 0.65, base_col[2] * 0.65, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (base_col[0] * 1.35, base_col[1] * 1.35, base_col[2] * 1.35, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_str
    bump.inputs["Distance"].default_value = 0.015

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.84
    bsdf.inputs["Metallic"].default_value = 0.04
    return m


def add_bevel(obj: bpy.types.Object, width: float = 0.004, segs: int = 2) -> None:
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segs


def add_box(parent, name, pos, size, mat, rot=(0, 0, 0), bevel=0.003):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=pos, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0:
        add_bevel(o, bevel, 2)
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    o.parent = parent
    return o


def add_cyl(parent, name, pos, radius, depth, mat, rot=(0, 0, 0), verts=24):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=pos, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    add_bevel(o, min(0.0025, radius * 0.12), 2)
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    o.parent = parent
    return o


def add_strut(parent, name, p1, p2, radius, mat):
    v1, v2 = Vector(p1), Vector(p2)
    diff = v2 - v1
    mid = 0.5 * (v1 + v2)
    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=radius, depth=max(diff.length, 1e-4), location=mid)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = diff.to_track_quat("Z", "Y")
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    o.parent = parent
    return o


def import_glb_parented(filepath: str, parent_name: str) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=filepath)
    added = [o for o in bpy.data.objects if o not in before]
    empty = bpy.data.objects.new(parent_name, None)
    bpy.context.scene.collection.objects.link(empty)
    for o in added:
        if o.parent is None:
            o.parent = empty
    return empty, added


def apply_mj_pose(obj: bpy.types.Object, pose: dict) -> None:
    obj.location = Vector(pose["pos"])
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Quaternion(pose["quat"])


def make_wireframe_override():
    mat = bpy.data.materials.new("TechWireframe")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    wire = nt.nodes.new("ShaderNodeWireframe")
    wire.inputs["Size"].default_value = 0.00075
    dark = nt.nodes.new("ShaderNodeBsdfPrincipled")
    dark.inputs["Base Color"].default_value = (0.02, 0.025, 0.036, 1.0)
    dark.inputs["Roughness"].default_value = 0.55
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.45, 0.04, 1.0)
    em.inputs["Strength"].default_value = 2.8
    nt.links.new(wire.outputs["Fac"], mix.inputs["Fac"])
    nt.links.new(dark.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_armored_robot_rig(
    scene: bpy.types.Scene,
    chassis_glb: str,
    beacon_glb: str,
    hulls_glb: str,
    mats: dict,
) -> tuple[dict[str, bpy.types.Object], list[bpy.types.Object], list[bpy.types.Object]]:
    """Construct AAA hard-surface armored hexapod + dorsal 4-DOF arm attached to MuJoCo body frames."""
    rig: dict[str, bpy.types.Object] = {}
    chassis_root, chassis_objs = import_glb_parented(chassis_glb, "AI_Chassis")
    rig["chassis"] = chassis_root

    hull_objs: list[bpy.types.Object] = []
    if hulls_glb and Path(hulls_glb).exists():
        hull_root, hull_objs = import_glb_parented(hulls_glb, "CoACD_Hulls")
        hull_root.parent = chassis_root
        for ho in hull_objs:
            ho.hide_render = True

    beacon_root, _ = import_glb_parented(beacon_glb, "AI_Beacon")
    rig["rescue_beacon"] = beacon_root

    L_coxa, L_femur, L_tibia = 0.068, 0.175, 0.245
    for lname in ("FL", "ML", "RL", "FR", "MR", "RR"):
        side = 1.0 if lname.endswith("L") else -1.0

        # COXA: Bolted harmonic-drive flange + armored yoke
        b_coxa = f"leg_{lname}_coxa"
        em_c = bpy.data.objects.new(b_coxa, None)
        scene.collection.objects.link(em_c)
        rig[b_coxa] = em_c
        add_cyl(em_c, f"{b_coxa}_flange", (0, 0, 0), 0.038, 0.036, mats["titan"], rot=(math.pi / 2, 0, 0))
        add_cyl(em_c, f"{b_coxa}_ring", (0, side * 0.015, 0), 0.032, 0.018, mats["orange"], rot=(math.pi / 2, 0, 0))
        add_box(em_c, f"{b_coxa}_yoke", (0, side * L_coxa * 0.55, 0), (0.044, L_coxa * 0.85, 0.046), mats["carbon"], bevel=0.005)

        # FEMUR: Chamfered carbon-fiber armor shroud + dual titanium side rails + hydraulic damper
        b_fem = f"leg_{lname}_femur"
        em_f = bpy.data.objects.new(b_fem, None)
        scene.collection.objects.link(em_f)
        rig[b_fem] = em_f
        add_cyl(em_f, f"{b_fem}_drum", (0, 0, 0), 0.030, 0.056, mats["orange"], rot=(0, math.pi / 2, 0))
        add_cyl(em_f, f"{b_fem}_cap", (0, 0, 0), 0.020, 0.062, mats["titan"], rot=(0, math.pi / 2, 0))
        # Main beveled armor casing along femur vector
        fem_ang = math.atan2(0.030, L_femur) * side
        add_box(em_f, f"{b_fem}_armor", (0, side * L_femur * 0.50, 0.022), (0.042, L_femur * 0.86, 0.038), mats["carbon"], rot=(fem_ang, 0, 0), bevel=0.005)
        add_box(em_f, f"{b_fem}_stripe", (0, side * L_femur * 0.48, 0.043), (0.026, L_femur * 0.52, 0.008), mats["orange"], rot=(fem_ang, 0, 0), bevel=0.002)
        # Dual structural rails + exposed chrome piston
        add_strut(em_f, f"{b_fem}_railL", (0.024, side * 0.01, -0.006), (0.022, side * (L_femur - 0.01), 0.022), 0.006, mats["titan"])
        add_strut(em_f, f"{b_fem}_railR", (-0.024, side * 0.01, -0.006), (-0.022, side * (L_femur - 0.01), 0.022), 0.006, mats["titan"])
        add_strut(em_f, f"{b_fem}_piston", (0, side * 0.02, 0.038), (0, side * (L_femur - 0.02), 0.058), 0.007, mats["chrome"])

        # TIBIA: Heavy mechanical knee drum + tapered armor shin + shock piston + industrial rubber foot pad
        b_tib = f"leg_{lname}_tibia"
        em_t = bpy.data.objects.new(b_tib, None)
        scene.collection.objects.link(em_t)
        rig[b_tib] = em_t
        add_cyl(em_t, f"{b_tib}_knee", (0, 0, 0), 0.027, 0.052, mats["orange"], rot=(0, math.pi / 2, 0))
        add_cyl(em_t, f"{b_tib}_bolt", (0, 0, 0), 0.016, 0.058, mats["carbon"], rot=(0, math.pi / 2, 0))
        add_box(em_t, f"{b_tib}_shin_upper", (0, side * 0.016, -0.085), (0.032, 0.036, 0.135), mats["carbon"], rot=(side * -0.10, 0, 0), bevel=0.004)
        add_strut(em_t, f"{b_tib}_rod", (0, side * 0.024, -0.02), (0, side * 0.030, -L_tibia + 0.012), 0.011, mats["titan"])
        add_strut(em_t, f"{b_tib}_damper", (0, side * -0.014, -0.02), (0, side * 0.010, -0.14), 0.006, mats["chrome"])
        # Wide industrial rubber foot pad + ankle collar
        add_cyl(em_t, f"{b_tib}_ankle", (0, side * 0.030, -L_tibia + 0.022), 0.018, 0.020, mats["orange"])
        add_cyl(em_t, f"{b_tib}_foot", (0, side * 0.030, -L_tibia + 0.006), 0.028, 0.016, mats["rubber"])

    # DORSAL TURRET + LIDAR + 4-DOF ARM
    em_tur = bpy.data.objects.new("arm_turret", None)
    scene.collection.objects.link(em_tur)
    rig["arm_turret"] = em_tur
    add_cyl(em_tur, "turret_base", (0, 0, 0), 0.072, 0.036, mats["titan"], verts=32)
    add_cyl(em_tur, "turret_collar", (0, 0, 0.020), 0.060, 0.012, mats["orange"], verts=32)
    add_cyl(em_tur, "lidar_body", (-0.032, 0, 0.044), 0.034, 0.040, mats["carbon"], verts=28)
    add_cyl(em_tur, "lidar_ring", (-0.032, 0, 0.046), 0.0355, 0.011, mats["cyan"], verts=28)

    em_au = bpy.data.objects.new("arm_upper", None)
    scene.collection.objects.link(em_au)
    rig["arm_upper"] = em_au
    add_cyl(em_au, "sh_drum", (0, 0, 0), 0.028, 0.052, mats["orange"], rot=(math.pi / 2, 0, 0))
    add_box(em_au, "au_casing", (0.095, 0, 0.040), (0.185, 0.038, 0.034), mats["carbon"], rot=(0, -0.40, 0), bevel=0.004)
    add_strut(em_au, "au_piston", (0.01, 0, 0.034), (0.17, 0, 0.098), 0.007, mats["chrome"])

    em_af = bpy.data.objects.new("arm_forearm", None)
    scene.collection.objects.link(em_af)
    rig["arm_forearm"] = em_af
    add_cyl(em_af, "el_drum", (0, 0, 0), 0.024, 0.046, mats["orange"], rot=(math.pi / 2, 0, 0))
    add_box(em_af, "af_casing", (0.090, 0, -0.020), (0.175, 0.030, 0.028), mats["titan"], rot=(0, 0.22, 0), bevel=0.003)
    add_box(em_af, "af_stripe", (0.090, 0, -0.004), (0.110, 0.016, 0.006), mats["orange"], rot=(0, 0.22, 0), bevel=0.001)

    em_aw = bpy.data.objects.new("arm_wrist", None)
    scene.collection.objects.link(em_aw)
    rig["arm_wrist"] = em_aw
    add_box(em_aw, "wrist_hub", (0.015, 0, 0), (0.044, 0.062, 0.034), mats["carbon"], bevel=0.004)
    add_cyl(em_aw, "wrist_cam", (0.038, 0, 0), 0.009, 0.008, mats["cyan"], rot=(0, math.pi / 2, 0))
    # Serrated mechanical rescue jaws
    add_box(em_aw, "claw_L", (0.056, 0.026, 0), (0.064, 0.012, 0.022), mats["orange"], rot=(0, 0, -0.10), bevel=0.002)
    add_box(em_aw, "claw_R", (0.056, -0.026, 0), (0.064, 0.012, 0.022), mats["orange"], rot=(0, 0, 0.10), bevel=0.002)

    return rig, chassis_objs, hull_objs


def build_disaster_arena(mats: dict) -> None:
    """Build weathered concrete disaster arena with rubble slabs and scattered debris."""
    bpy.ops.mesh.primitive_plane_add(size=22.0, location=(0.6, 0, 0))
    bpy.context.active_object.data.materials.append(mats["concrete_floor"])

    # Glowing green extraction helipad ring at (-0.65, 0)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.38, minor_radius=0.014, location=(-0.65, 0, 0.006))
    bpy.context.active_object.data.materials.append(mats["helipad"])
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.36, depth=0.004, location=(-0.65, 0, 0.002))
    bpy.context.active_object.data.materials.append(mats["helipad_dark"])

    # 3 concrete rubble slabs matching MuJoCo XML exact geometry
    slabs = [
        ((0.48, 0.06, 0.020), (0, 0.05, 0.22), (0.44, 0.76, 0.040)),
        ((0.78, -0.10, 0.028), (0.04, -0.06, -0.30), (0.44, 0.68, 0.056)),
        ((1.08, 0.08, 0.020), (-0.03, 0.04, 0.16), (0.40, 0.68, 0.040)),
    ]
    for i, (loc, rot, dim) in enumerate(slabs):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
        sb = bpy.context.active_object
        sb.name = f"ConcreteSlab_{i}"
        sb.scale = dim
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(sb, 0.008, 2)
        sb.data.materials.append(mats["rubble"])

    # Scatter decorative background concrete boulders & steel rebar rods outside robot path
    rng = random.Random(42)
    for i in range(28):
        angle = rng.uniform(0, math.tau)
        rad = rng.uniform(1.15, 2.8)
        rx = 0.65 + math.cos(angle) * rad
        ry = math.sin(angle) * rad
        if abs(ry) < 0.55 and -0.4 < rx < 1.8:
            continue
        sz = rng.uniform(0.04, 0.16)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=sz, location=(rx, ry, sz * 0.45))
        rk = bpy.context.active_object
        rk.scale = (rng.uniform(0.7, 1.5), rng.uniform(0.7, 1.4), rng.uniform(0.35, 0.8))
        rk.rotation_euler = (rng.uniform(0, 3), rng.uniform(0, 3), rng.uniform(0, 3))
        rk.data.materials.append(mats["rubble"])


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj = json.loads(Path(args.traj).read_text())
    frames = traj["frames"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_cycles(scene, args.samples, args.width, args.height)

    world = bpy.data.worlds.new("DisasterWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.012, 0.016, 0.026, 1.0)
    bg.inputs[1].default_value = 0.70

    mats = {
        "concrete_floor": make_concrete_mat("ConcreteFloor", (0.09, 0.095, 0.105), scale=16.0, bump_str=0.32),
        "rubble": make_concrete_mat("RubbleConcrete", (0.20, 0.195, 0.19), scale=22.0, bump_str=0.55),
        "carbon": make_mat("CarbonBlack", (0.045, 0.050, 0.060), metallic=0.28, roughness=0.34),
        "orange": make_mat("SafetyOrange", (0.95, 0.28, 0.015), metallic=0.18, roughness=0.28),
        "titan": make_mat("Titanium", (0.48, 0.51, 0.56), metallic=0.88, roughness=0.24),
        "chrome": make_mat("Chrome", (0.82, 0.84, 0.88), metallic=0.98, roughness=0.10),
        "rubber": make_mat("RubberFoot", (0.025, 0.026, 0.030), metallic=0.0, roughness=0.85),
        "cyan": make_mat("CyanLiDAR", (0.05, 0.90, 1.0), metallic=0.0, roughness=0.1, emission=(0.05, 0.90, 1.0), em_strength=14.0),
        "helipad": make_mat("HelipadRing", (0.05, 0.85, 0.55), metallic=0.1, roughness=0.3, emission=(0.05, 0.85, 0.55), em_strength=4.0),
        "helipad_dark": make_mat("HelipadDark", (0.03, 0.14, 0.10), metallic=0.15, roughness=0.65),
    }

    build_disaster_arena(mats)
    rig, chassis_objs, hull_objs = build_armored_robot_rig(
        scene, args.chassis_glb, args.beacon_glb, args.hulls_glb, mats
    )

    # Lights + Camera
    key_ld = bpy.data.lights.new("KeySun", type="AREA")
    key_ld.energy = 320.0; key_ld.color = (1.0, 0.88, 0.72); key_ld.size = 1.6
    key_lo = bpy.data.objects.new("KeySun", key_ld); scene.collection.objects.link(key_lo)

    rim_ld = bpy.data.lights.new("CyanRim", type="AREA")
    rim_ld.energy = 240.0; rim_ld.color = (0.22, 0.78, 1.0); rim_ld.size = 1.4
    rim_lo = bpy.data.objects.new("CyanRim", rim_ld); scene.collection.objects.link(rim_lo)

    acc_ld = bpy.data.lights.new("OrangeKick", type="AREA")
    acc_ld.energy = 110.0; acc_ld.color = (1.0, 0.44, 0.10); acc_ld.size = 1.0
    acc_lo = bpy.data.objects.new("OrangeKick", acc_ld); scene.collection.objects.link(acc_lo)

    cam_d = bpy.data.cameras.new("HeroCam")
    cam_d.lens = 42
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 5.0
    cam_o = bpy.data.objects.new("HeroCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    def pose_frame(fidx: int, cam_offset=Vector((0.95, -0.92, 0.48)), look_bias=Vector((0.18, 0.0, 0.04))):
        fr = frames[min(max(0, fidx), len(frames) - 1)]
        bodies = fr["bodies"]
        for bname, obj in rig.items():
            if bname in bodies:
                apply_mj_pose(obj, bodies[bname])
        cpos = Vector(bodies["chassis"]["pos"])
        key_lo.location = cpos + Vector((1.8, -2.0, 2.4))
        key_lo.rotation_mode = "QUATERNION"; key_lo.rotation_quaternion = (cpos - key_lo.location).to_track_quat("-Z", "Y")
        rim_lo.location = cpos + Vector((-2.0, 1.7, 1.5))
        rim_lo.rotation_mode = "QUATERNION"; rim_lo.rotation_quaternion = (cpos - rim_lo.location).to_track_quat("-Z", "Y")
        acc_lo.location = cpos + Vector((1.0, 1.6, 0.9))
        acc_lo.rotation_mode = "QUATERNION"; acc_lo.rotation_quaternion = (cpos - acc_lo.location).to_track_quat("-Z", "Y")

        cam_o.location = cpos + cam_offset
        look_at = cpos + look_bias
        cam_o.rotation_mode = "QUATERNION"
        cam_o.rotation_quaternion = (look_at - cam_o.location).to_track_quat("-Z", "Y")
        cam_d.dof.focus_distance = (look_at - cam_o.location).length
        return fr

    vl = scene.view_layers[0]
    wire_mat = make_wireframe_override()

    if args.start_frame >= 0 and args.end_frame >= args.start_frame:
        # Render cinematic tracking sequence!
        n_total = max(1, args.end_frame - args.start_frame)
        for fi in range(args.start_frame, min(args.end_frame + 1, len(frames))):
            u = (fi - args.start_frame) / n_total
            # Smooth slow orbital tracking camera arc around robot
            ang = math.radians(-42.0 + 34.0 * u)
            rad = 1.28 - 0.14 * math.sin(math.pi * u)
            cam_off = Vector((math.cos(ang) * rad, math.sin(ang) * rad, 0.44 + 0.12 * math.sin(math.pi * u)))
            pose_frame(fi, cam_offset=cam_off, look_bias=Vector((0.12, 0.0, 0.04)))
            vl.material_override = wire_mat if args.mode == "wireframe" else None
            scene.render.filepath = str(out_dir / f"frame_{fi:04d}.png")
            bpy.ops.render.render(write_still=True)
        print(f"[render_robot] Rendered sequence {args.start_frame}..{args.end_frame}", flush=True)
    else:
        pose_frame(args.frame_idx)
        modes = ["beauty", "wireframe"] if args.mode == "all" else [args.mode]
        for m in modes:
            if m == "hulls":
                vl.material_override = None
                for o in chassis_objs: o.hide_render = True
                for o in hull_objs: o.hide_render = False
            else:
                for o in chassis_objs: o.hide_render = False
                for o in hull_objs: o.hide_render = True
                vl.material_override = wire_mat if m == "wireframe" else None
            out_p = str(out_dir / f"kinetic_weaver_{m}.png")
            scene.render.filepath = out_p
            bpy.ops.render.render(write_still=True)
            print(f"[render_robot] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
