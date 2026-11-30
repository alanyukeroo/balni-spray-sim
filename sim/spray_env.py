"""Balni + table + trigger spray bottle (approx. 32 oz Lavex-style) in SAPIEN 3.
Bottle local frame: z up from the base, nozzle points along local +x, trigger hangs under the head on the +x side.
The trigger is modelled as a short prismatic slide toward the neck with a pre-loaded spring (a pivoted trigger
pushed by a 2-finger gripper puts a twisting couple on the bottle that a parallel gripper cannot resist);
squeezing it past SPRAY_FRAC of its travel counts as one spray."""
import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, sapien
from balni_env import FIXED_URDF, TABLE_TOP, write_fixed_urdf

TRIG_TRAVEL = 0.009           # m (trigger slides toward the neck)
SPRAY_FRAC = 0.75
QY = sapien.Pose(q=[np.cos(-np.pi / 4), 0, np.sin(-np.pi / 4), 0]).q     # rotate cylinder x-axis -> z
QZ = sapien.Pose(q=[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]).q       # joint x-axis -> local y

def bottle_geom(s=1.0):
    """Dimensions (m) scaled by s. Returns dict used by the builder and the expert."""
    g = dict(body_r=0.045 * s, body_h=0.19 * s, sh_r=0.028 * s, sh_h=0.025 * s, neck_r=0.014 * s, neck_h=0.048 * s,
             head_h=0.045 * s, head_back=-0.02 * s, head_front=0.055 * s, head_w=0.016 * s)
    g["neck_z0"] = g["body_h"] + g["sh_h"]; g["head_z0"] = g["neck_z0"] + g["neck_h"]
    g["pivot"] = np.array([0.032 * s, 0, g["head_z0"] - 0.002])
    g["trig_len"] = 0.05 * s
    g["nozzle"] = np.array([g["head_front"] + 0.006, 0, g["head_z0"] + 0.032 * s])
    # grasp centre: midway between back of neck and front face of the (resting) trigger, ~2/3 down the trigger
    trig_front = g["pivot"][0] + 0.011
    g["grasp"] = np.array([(-g["neck_r"] + trig_front) / 2, 0, g["neck_z0"] + g["neck_h"] / 2])
    g["span"] = trig_front + g["neck_r"]
    return g

def add_bottle(scene, pose, s=1.0, fill=0.25, friction=1.0, trig_k=3.0, rgb=(0.55, 0.8, 0.95), head_rgb=(0.95, 0.95, 0.95), trig_rgb=(0.15, 0.35, 0.9)):
    g = bottle_geom(s)
    mat = scene.create_physical_material(friction, friction * 0.8, 0.0)
    ab = scene.create_articulation_builder()
    b = ab.create_link_builder(); b.set_name("bottle")
    def cyl(z0, h, r, col):
        p = sapien.Pose([0, 0, z0 + h / 2], QY)
        b.add_cylinder_collision(p, radius=r, half_length=h / 2, material=mat)
        b.add_cylinder_visual(p, radius=r, half_length=h / 2, material=list(col))
    cyl(0, g["body_h"], g["body_r"], rgb)
    cyl(g["body_h"], g["sh_h"], g["sh_r"], rgb)
    cyl(g["neck_z0"], g["neck_h"], g["neck_r"], head_rgb)
    hx = (g["head_front"] - g["head_back"]) / 2
    hp = sapien.Pose([(g["head_front"] + g["head_back"]) / 2, 0, g["head_z0"] + g["head_h"] / 2])
    b.add_box_collision(hp, half_size=[hx, g["head_w"], g["head_h"] / 2], material=mat)
    b.add_box_visual(hp, half_size=[hx, g["head_w"], g["head_h"] / 2], material=list(head_rgb))
    b.add_cylinder_visual(sapien.Pose(g["nozzle"] - [0.004, 0, 0]), radius=0.007 * s, half_length=0.006, material=list(trig_rgb))
    empty, liquid = 0.08 * s ** 3, fill * 0.95 * s ** 3
    m = empty + liquid; zc = (empty * 0.13 * s + liquid * fill * g["body_h"] / 2) / m
    I = m * (3 * g["body_r"] ** 2 + g["body_h"] ** 2) / 12
    b.set_mass_and_inertia(m, sapien.Pose([0, 0, zc]), [I, I, m * g["body_r"] ** 2 / 2])
    t = ab.create_link_builder(b); t.set_name("trigger")
    t.set_joint_name("trigger_joint")
    Q180 = [0, 0, 0, 1.0]                                    # joint x-axis -> local -x (toward the neck)
    jc = np.array([g["pivot"][0] + 0.006 * s, 0, g["pivot"][2] - g["trig_len"] / 2])
    t.set_joint_properties("prismatic", limits=[[0.0, TRIG_TRAVEL]], pose_in_parent=sapien.Pose(jc, Q180),
                           pose_in_child=sapien.Pose([0, 0, 0], Q180), friction=0.0, damping=0.0)
    ths = [0.005 * s, 0.011 * s, g["trig_len"] / 2]
    t.add_box_collision(sapien.Pose(), half_size=ths, material=mat); t.add_box_visual(sapien.Pose(), half_size=ths, material=list(trig_rgb))
    t.set_mass_and_inertia(0.03, sapien.Pose(), [2e-5, 2e-5, 5e-6])
    art = ab.build(fix_root_link=False)
    art.set_root_pose(pose)
    j = art.get_active_joints()[0]
    j.set_drive_properties(trig_k, 5.0, 200.0); j.set_drive_target(-0.004)   # pre-loaded return spring (rests on the 0 stop)
    return art, g, m

def build_spray(bottle_xy=(-0.21, -0.38), bottle_yaw=np.pi, scale=1.0, fill=0.25, friction=1.0, trig_k=3.0, gain_scale=1.0, grip_force=3.0,
                table_rgb=(0.55, 0.42, 0.3), bottle_rgb=(0.55, 0.8, 0.95), trig_rgb=(0.15, 0.35, 0.9), target_xy=(-0.30, -0.30),
                target_rgb=(0.9, 0.15, 0.15), ambient=0.45, light_dir=(0.3, 0.3, -1), light=0.9, pad_mu=1.3):
    import os; scene = sapien.Scene(); scene.set_timestep(1 / float(os.environ.get("SPRAY_HZ", "500"))); scene.add_ground(0)
    scene.set_ambient_light([ambient] * 3); scene.add_directional_light(list(light_dir), [light] * 3, shadow=True)
    ld = scene.create_urdf_loader(); ld.fix_root_link = True
    pad = int(os.environ.get("SPRAY_PAD", "0"))                    # finger-pad height in mm (0 = stock jaws)
    rob = ld.load(FIXED_URDF.replace(".urdf", f"_pads{pad}.urdf") if pad else FIXED_URDF)
    if pad:
        pm_ = scene.create_physical_material(pad_mu, pad_mu * 0.9, 0.0)
        for link in rob.get_links():
            if link.name in ("right_Fixed_Jaw", "right_Moving_Jaw"):
                for s in link.get_collision_shapes():
                    if type(s).__name__.endswith("Box"): s.set_physical_material(pm_)
    # Robot self-contacts are ignored (shared group-2 bit + group-3 id). The mobile base/torso intersect the table slab,
    # which shoved the (drive-held) root joints and jammed the whole articulation, so only arm/gripper links collide.
    for link in rob.get_links():
        arm = link.name.startswith("right_") or link.name.startswith("left_")
        for s in link.get_collision_shapes():
            gg = s.get_collision_groups(); s.set_collision_groups([gg[0] if arm else 0, gg[1] if arm else 0, gg[2] | (1 << 30), 7])
    for j in rob.get_active_joints():
        if j.name.startswith("root") or j.name == "vertical_move": j.set_drive_properties(1e6, 1e4, 1e6)
        elif "gripper" in j.name: j.set_drive_properties(400 * gain_scale, 20 * gain_scale, grip_force)
        elif any(k in j.name for k in ("shoulder_pan", "shoulder_lift", "elbow_flex")): j.set_drive_properties(800 * gain_scale, 60 * gain_scale, 9.3)
        else: j.set_drive_properties(300 * gain_scale, 30 * gain_scale, 2.9)
    tb = scene.create_actor_builder(); hs = [0.4, 0.2, 0.015]
    tb.add_box_collision(half_size=hs); tb.add_box_visual(half_size=hs, material=list(table_rgb))
    tb.build_static(name="table").set_pose(sapien.Pose([0, -0.30, TABLE_TOP - hs[2]]))
    # target: flat disc + ring on the table (visual only)
    vb = scene.create_actor_builder()
    vb.add_cylinder_visual(sapien.Pose(q=QY), radius=0.035, half_length=0.0008, material=list(target_rgb))
    vb.add_cylinder_visual(sapien.Pose([0, 0, 0.0004], QY), radius=0.022, half_length=0.0008, material=[1, 1, 1])
    vb.add_cylinder_visual(sapien.Pose([0, 0, 0.0008], QY), radius=0.010, half_length=0.0008, material=list(target_rgb))
    target = vb.build_kinematic(name="target"); target.set_pose(sapien.Pose([target_xy[0], target_xy[1], TABLE_TOP + 0.001]))
    q = [np.cos(bottle_yaw / 2), 0, 0, np.sin(bottle_yaw / 2)]
    bottle, g, mass = add_bottle(scene, sapien.Pose([bottle_xy[0], bottle_xy[1], TABLE_TOP + 0.0005], q), scale, fill, friction, trig_k,
                                 rgb=bottle_rgb, trig_rgb=trig_rgb)
    # spray visuals: a thin cone-ish cylinder for the jet and up to 4 wet spots (moved into place on each spray)
    drops = []
    for i in range(12):
        db = scene.create_actor_builder(); db.add_sphere_visual(radius=0.004 + 0.0015 * i, material=[0.7, 0.88, 1.0])
        dr = db.build_kinematic(name=f"drop{i}"); dr.set_pose(sapien.Pose([0, 0, -3 - 0.1 * i])); drops.append(dr)
    spots = []
    for i in range(4):
        sb = scene.create_actor_builder(); sb.add_cylinder_visual(sapien.Pose(q=QY), radius=0.03, half_length=0.0006, material=[0.2, 0.45, 0.85])
        sp = sb.build_kinematic(name=f"spot{i}"); sp.set_pose(sapien.Pose([0, 0, -5 - i])); spots.append(sp)
    names = [j.name for j in rob.get_active_joints()]
    q0 = np.zeros(rob.dof); rob.set_qpos(q0)
    for j, v in zip(rob.get_active_joints(), q0): j.set_drive_target(v)
    return dict(scene=scene, rob=rob, bottle=bottle, geom=g, mass=mass, target=target, drops=drops, spots=spots, names=names)
