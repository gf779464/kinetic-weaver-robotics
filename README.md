# KINETIC-WEAVER · 23-DOF AI-3D Rescue Hexapod & MuJoCo 4.1 Simulator

**Live Zero-Install Interactive Simulator:** https://gf779464.github.io/kinetic-weaver-robotics/

![KINETIC-WEAVER Cycles PBR Render](./media/preview_cycles.png)

## Overview
**KINETIC-WEAVER** is an open-source, end-to-end **AI-3D-to-Physics Robotics** project built for the **Meshy Z-Axis Awards (Robotics Track)**. Instead of relying on hand-modeled grey boxes or static 3D showcases, KINETIC-WEAVER converts raw AI-generated 2048px PBR meshes into physically simulated, dynamically stabilized 23-DOF search-and-rescue robots running both in **MuJoCo 4.1** and live in any desktop browser (**Three.js WebGL 2.0**).

### Key Technical Highlights
- **AI-Generated Hero 3D Assets (Zero-Cost Local Pipeline):**
  - Armored hexagonal search-and-rescue chassis (`49,968` faces, 2048px UV-baked Albedo/Normal/AO/Roughness/Metallic PBR)
  - Ruggedized `SAR-04` Rescue Telemetry Beacon crate (`49,982` faces, 2048px PBR)
- **Automated AI Mesh → Physics Collision Pipeline (`scripts/ai_mesh_to_mujoco.py`):**
  - Principal-axis orientation alignment (`Z-up` meters) + mass/inertia normalization
  - **CoACD** convex hull decomposition (`10` watertight chassis hulls + `8` beacon hulls)
  - Automated **23-DOF MuJoCo 4.1 MJCF** assembly: 6 × 3-DOF bionic legs (`18 DOF`) + dorsal 4-DOF rescue manipulator arm + 2-finger gripper (`5 DOF`) + 6 foot contact force sensors + IMU (`framequat`, `gyro`, `accelerometer`)
- **Closed-Loop MuJoCo 4.1 Physics & Interactive WebGL 2.0 Sandbox:**
  - Alternating tripod gait with terrain-adaptive foot raycasting over tilted disaster rubble slabs
  - Real lateral impact disturbance (`Lateral Poke`) with closed-loop IMU roll/pitch PD recovery (`7.21°` peak roll in verified MuJoCo 4.1 run)
  - **4-Mode Live Engineering Inspector:** `1. Studio PBR` · `2. AI Wireframe` · `3. CoACD Collision Hulls` · `4. Foot Contact Force & Volumetric GLSL LiDAR`
  - **Dual Mode Toggle:** Switch live between Interactive Sandbox (click terrain to navigate, drop falling rubble, slam robot laterally, run autonomous `SAR-04` arm extraction) and frame-for-frame **Verified MuJoCo 4.1 Trajectory Replay**.

![CoACD Physics Collision Hulls](./media/preview_hulls.png)

## Repository Structure
- `index.html` — Zero-install Three.js WebGL 2.0 interactive robotics simulator & telemetry HUD
- `assets/` — Aligned AI PBR GLBs (`chassis_aligned.glb`, `beacon_aligned.glb`), CoACD convex hulls (`chassis_collision_hulls.glb`), and verified MuJoCo 4.1 simulation telemetry (`sim_trajectory.json`)
- `scripts/ai_mesh_to_mujoco.py` — Automated AI GLB → CoACD → 23-DOF MuJoCo MJCF generator
- `scripts/run_sim.py` — MuJoCo 4.1 closed-loop mission runner & trajectory exporter
- `scripts/render_robot_preview.py` — Headless Blender 5.3 Cycles GPU multi-pass renderer
