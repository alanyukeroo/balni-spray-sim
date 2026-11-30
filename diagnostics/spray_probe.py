"""Probe: (1) jaw gap vs gripper angle, (2) bottle stands + trigger spring works, (3) side-grasp IK reach over bottle positions."""
import sys, json; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, sapien
from scipy.optimize import least_squares
from spray_env import build_spray, write_fixed_urdf, TABLE_TOP, TRIG_TRAVEL
from balni_env import LIMITS
write_fixed_urdf()
E = build_spray(); scene, rob, bot, g = E["scene"], E["rob"], E["bottle"], E["geom"]
names = E["names"]; links = rob.get_links(); L = {l.name: i for i, l in enumerate(links)}; pm = rob.create_pinocchio_model()
gi = names.index("right_gripper")
ARM = ["right_shoulder_pan", "right_shoulder_lift", "right_elbow_flex", "right_wrist_flex", "right_wrist_yaw_joint", "right_wrist_roll"]
ai = [names.index(n) for n in ARM]
def verts(link):
    out = []
    for s in link.get_collision_shapes():
        v = s.get_vertices() * s.get_scale(); M = s.get_local_pose().to_transformation_matrix(); out.append(v @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(out)
VF, VM = verts(links[L["right_Fixed_Jaw"]]), verts(links[L["right_Moving_Jaw"]])
def world(name, V, q):
    pm.compute_forward_kinematics(q); T = pm.get_link_pose(L[name]).to_transformation_matrix(); return V @ T[:3, :3].T + T[:3, 3]
q = np.zeros(rob.dof); F = world("right_Fixed_Jaw", VF, q)
tip_y = F[:, 1].min(); print("fixed jaw tip y", round(tip_y, 3), "fixed jaw z-range in tip band",
      np.round([F[F[:, 1] < tip_y + 0.03, 2].min(), F[F[:, 1] < tip_y + 0.03, 2].max()], 3))
print("== jaw gap (fingertip band, 0-3 cm from tip) vs gripper q")
gap = {}
for gv in np.arange(-0.8, 1.61, 0.2):
    q[gi] = gv; M = world("right_Moving_Jaw", VM, q)
    for band in (0.01, 0.03):
        fb = F[F[:, 1] < tip_y + band]; mb = M[M[:, 1] < tip_y + band]
        if len(mb) == 0: continue
        gap[(round(gv, 1), band)] = float(fb[:, 0].min() - mb[:, 0].max())
    print(f"g={gv:+.1f}  gap@1cm={gap.get((round(gv,1),0.01),float('nan'))*100:5.1f}cm  gap@3cm={gap.get((round(gv,1),0.03),float('nan'))*100:5.1f}cm")
print("bottle span needed (neck back -> trigger front) =", round(g["span"] * 100, 1), "cm; grasp local", np.round(g["grasp"], 3), "nozzle", np.round(g["nozzle"], 3))
# (2) stability + spring
for _ in range(250): scene.step()
p = bot.get_root_pose(); tj = bot.get_active_joints()[0]
print("bottle after 1 s: pos", np.round(p.p, 3), "quat", np.round(p.q, 3), "trigger q", round(float(bot.get_qpos()[0]), 3), "mass", round(E["mass"], 3))
# (3) side-grasp IK
link = L["right_Fixed_Jaw"]; pm.compute_forward_kinematics(np.zeros(rob.dof)); T0 = pm.get_link_pose(link).to_transformation_matrix(); R0 = T0[:3, :3]
TCP0 = np.array([-0.225, -0.35, 0.735]) + [-0.015, 0, -0.002]    # corrected TCP from the broom work
tcp_local = np.linalg.inv(T0) @ np.r_[TCP0, 1]
fwd_l = R0.T @ np.array([0, -1, 0]); close_l = R0.T @ np.array([1, 0, 0])
lim = np.array([LIMITS[[k for k in LIMITS if n.endswith(k)][0]] for n in ARM])
vi = names.index("vertical_move"); LIFT = [0.0]
def fk(x):
    qq = np.zeros(rob.dof); qq[vi] = LIFT[0]; qq[ai] = x; pm.compute_forward_kinematics(qq); T = pm.get_link_pose(link).to_transformation_matrix()
    return T[:3, :3] @ tcp_local[:3] + T[:3, 3], T[:3, :3]
def ik(tcp, fwd, close, w=0.3, x0=None):
    def res(x):
        pp, R = fk(x); return np.r_[pp - tcp, w * (R @ fwd_l - fwd), w * (R @ close_l - close)]
    rng = np.random.default_rng(0); best = None
    for sd in [np.zeros(6) if x0 is None else x0, np.zeros(6)] + list(rng.uniform(-lim * 0.4, lim * 0.4, (8, 6))):
        s = least_squares(res, np.clip(sd, -lim + 1e-3, lim - 1e-3), bounds=(-lim, lim))
        if best is None or s.cost < best.cost: best = s
    pp, R = fk(best.x)
    return best.x, np.linalg.norm(pp - tcp) * 1000, np.degrees(np.arccos(np.clip(np.dot(R @ fwd_l, fwd), -1, 1))), np.degrees(np.arccos(np.clip(np.dot(R @ close_l, close), -1, 1)))
print("== side grasp IK: bottle xy, yaw offset -> pos err mm, finger-dir err deg, close-axis err deg ; lift +8cm err")
rows = []
LIFT[0] = 0.1; p1, _ = fk(np.zeros(6)); LIFT[0] = 0.0; p0, R00 = fk(np.zeros(6))
print("TCP q0", np.round(p0, 3), "vertical_move +0.1 moves TCP", np.round(p1 - p0, 3), "finger dir q0", np.round(R00 @ fwd_l, 3))
import itertools
for lift, bx, by, dyaw in itertools.product((-0.12, -0.08, -0.04), (-0.26, -0.22, -0.18), (-0.42, -0.38, -0.34), (0.0, 0.3, -0.3)):
            LIFT[0] = lift
            yaw = np.pi + dyaw; Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            base = np.array([bx, by, TABLE_TOP]); tcp = base + Rz @ g["grasp"]
            nz = Rz @ np.array([1.0, 0, 0]); close = -nz
            fwd = np.cross([0, 0, 1.0], nz); fwd = fwd if fwd[1] < 0 else -fwd   # horizontal, pointing away from the robot
            x, e, ef, ec = ik(tcp, fwd, close)
            _, el, efl, _ = ik(tcp + [0, 0, 0.08], fwd, close, x0=x)
            rows.append(dict(lift=lift, bx=bx, by=by, dyaw=dyaw, err=e, ef=ef, ec=ec, lift_err=el))
            print(f"lift={lift:+.2f} bx={bx:+.2f} by={by:+.2f} dyaw={dyaw:+.1f}  err={e:5.1f}mm fdir={ef:5.1f} close={ec:5.1f}  lift_err={el:5.1f}mm fdir={efl:5.1f}", flush=True)
json.dump(rows, open("/home/gixadmin/balni_sim/broom/spray_probe.json", "w"))
print("DONE")
