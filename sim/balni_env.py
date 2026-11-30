"""Shared scene builder: Balni (AlohaMini2) + table + broom handle, in SAPIEN 3."""
import re, numpy as np, sapien, xml.etree.ElementTree as ET
SRC = "/home/gixadmin/AlohaMini/AlohaMini2/urdf/alohamini2/urdf/alohamini2.urdf"
MESH = "/home/gixadmin/AlohaMini/AlohaMini2/urdf/alohamini2/alohamini2_meshes/"
FIXED_URDF = "/home/gixadmin/balni_sim/broom/alohamini2_fixed.urdf"
# Mass fixes: CAD export gave 10.095 kg to every camera/dummy link and 1.27 kg to wrist cameras.
MASS_FIX = {"Link2_dp": 0.05, "Link3_dp": 0.05, "Link4_dp": 0.05, "back_camera": 0.05,
            "front_camera": 0.05, "chest_camera": 0.05, "left_camera": 0.03, "right_camera": 0.03}
TABLE_TOP = 0.45
# Approximate AM-ARM200 (SO-101-like) joint limits; the exported URDF has +-3.14 placeholders.
LIMITS = {"shoulder_pan": 1.9, "shoulder_lift": 1.9, "elbow_flex": 1.9, "wrist_flex": 1.75, "wrist_yaw_joint": 1.6, "wrist_roll": 2.8}

def write_fixed_urdf():
    txt = re.sub(r'(?:package://)?alohamini2_urdf/(?:[^"]*/)?([^/"]+\.STL)', lambda m: MESH + m.group(1), open(SRC).read())
    root = ET.fromstring(txt)
    for link in root.findall("link"):
        n = link.get("name")
        if n in MASS_FIX:
            ine = link.find("inertial")
            ine.find("mass").set("value", str(MASS_FIX[n]))
            i = 1e-5
            ine.find("inertia").attrib.update(ixx=str(i), iyy=str(i), izz=str(i), ixy="0", ixz="0", iyz="0")
        if n.endswith("_Jaw"):
            col = link.find("collision"); fn = col.find("geometry/mesh").get("filename")
            parts = decompose_jaw(fn)
            origin = col.find("origin")
            link.remove(col)
            for pf in parts:
                c = ET.SubElement(link, "collision")
                if origin is not None: c.append(origin)
                g = ET.SubElement(c, "geometry"); ET.SubElement(g, "mesh", filename=pf)
    for j in root.findall("joint"):
        for k, lim in LIMITS.items():
            if j.get("name", "").endswith(k) and j.find("limit") is not None:
                j.find("limit").set("lower", str(-lim)); j.find("limit").set("upper", str(lim))
        if j.get("name", "").endswith("_gripper"):
            j.find("limit").set("lower", "-0.8"); j.find("limit").set("upper", "1.6")
    ET.ElementTree(root).write(FIXED_URDF)

def decompose_jaw(fn):
    """Convex-decompose a jaw mesh with CoACD once; cache parts as OBJ files."""
    import os, glob, trimesh, coacd
    out = "/home/gixadmin/balni_sim/broom/jaw_parts/" + os.path.basename(fn).replace(".STL", "")
    if not glob.glob(out + "_*.obj"):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        m = trimesh.load(fn, force="mesh")
        parts = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=0.04, max_convex_hull=12)
        for i, (v, f) in enumerate(parts):
            trimesh.Trimesh(v, f).export(f"{out}_{i}.obj")
    return sorted(glob.glob(out + "_*.obj"))

def build(broom_len=0.30, broom_r=0.012, broom_mass=0.08, com_offset=0.0, broom_xy=(-0.20, -0.20), broom_yaw=0.0, lift=0.0,
          friction=1.0, gain_scale=1.0, grip_force=3.0, table_rgb=(0.55, 0.42, 0.3), broom_rgb=(0.85, 0.6, 0.15),
          ambient=0.45, light_dir=(0.3, 0.3, -1), light=0.9):
    scene = sapien.Scene(); scene.set_timestep(1 / 250); scene.add_ground(0)
    scene.set_ambient_light([ambient] * 3); scene.add_directional_light(list(light_dir), [light] * 3, shadow=True)
    ld = scene.create_urdf_loader(); ld.fix_root_link = True
    rob = ld.load(FIXED_URDF)
    # CAD meshes overlap at the joints, so robot-robot contacts would shove the arm around.
    # Same group-2 bit + same group-3 id => PhysX ignores those pairs; table and broom still collide.
    for link in rob.get_links():
        for s in link.get_collision_shapes():
            g = s.get_collision_groups(); s.set_collision_groups([g[0], g[1], g[2] | (1 << 30), 7])
    for j in rob.get_active_joints():
        if j.name.startswith("root") or j.name == "vertical_move":
            j.set_drive_properties(1e6, 1e4, 1e6)
        elif "gripper" in j.name:
            j.set_drive_properties(400 * gain_scale, 20 * gain_scale, grip_force)
        elif any(k in j.name for k in ("shoulder_pan", "shoulder_lift", "elbow_flex")):
            j.set_drive_properties(800 * gain_scale, 60 * gain_scale, 9.3)   # AM-ARM200: STS-3095, 95 kg*cm
        else:
            j.set_drive_properties(300 * gain_scale, 30 * gain_scale, 2.9)   # AM-ARM200: STS-3215, 30 kg*cm
    # table
    tb = scene.create_actor_builder()
    hs = [0.4, 0.2, 0.015]   # thin tabletop slab; the mobile base fits underneath
    tb.add_box_collision(half_size=hs); tb.add_box_visual(half_size=hs, material=list(table_rgb))
    table = tb.build_static(name="table"); table.set_pose(sapien.Pose([0, -0.30, TABLE_TOP - hs[2]]))
    # broom handle: capsule along x; COM shifted by com_offset along the handle
    bb = scene.create_actor_builder()
    mat = scene.create_physical_material(friction, friction * 0.8, 0.0)
    bb.add_capsule_collision(radius=broom_r, half_length=broom_len / 2, material=mat)
    bb.add_capsule_visual(radius=broom_r, half_length=broom_len / 2, material=list(broom_rgb))
    bb.add_box_visual(pose=sapien.Pose([broom_len / 2, 0, 0]), half_size=[0.004, broom_r * 1.1, broom_r * 1.1], material=[0.2, 0.2, 0.8])
    L = broom_len; I_t = broom_mass * L * L / 12
    bb.set_mass_and_inertia(broom_mass, sapien.Pose([com_offset, 0, 0]), [broom_mass * broom_r ** 2 / 2, I_t, I_t])
    broom = bb.build(name="broom")
    q = sapien.Pose(q=[np.cos(broom_yaw / 2), 0, 0, np.sin(broom_yaw / 2)]).q
    broom.set_pose(sapien.Pose([broom_xy[0], broom_xy[1], TABLE_TOP + broom_r + 0.001], q))
    q0 = np.zeros(rob.dof); names = [j.name for j in rob.get_active_joints()]
    q0[names.index("vertical_move")] = lift
    rob.set_qpos(q0); rob.set_drive_target(q0) if hasattr(rob, "set_drive_target") else None
    for j, v in zip(rob.get_active_joints(), q0): j.set_drive_target(v)
    return scene, rob, broom, names
