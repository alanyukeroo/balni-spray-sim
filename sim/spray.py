"""Spray-bottle task: grasp the bottle at the neck (fixed jaw behind the neck, moving jaw on the trigger), lift it,
aim the nozzle at a target on the table and squeeze the trigger. Scripted closed-loop expert + spray-event model."""
import sys, os; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, sapien
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from spray_env import build_spray, write_fixed_urdf, TABLE_TOP, TRIG_TRAVEL, SPRAY_FRAC
from balni_env import LIMITS
ARM = ["right_shoulder_pan", "right_shoulder_lift", "right_elbow_flex", "right_wrist_flex", "right_wrist_yaw_joint", "right_wrist_roll"]
# IK point = inner face of the FIXED jaw, 2 cm back from the fingertip (tip y = -0.381), at arm q=0 (measured from the jaw collision mesh).
# The fixed jaw does not move, so placing this face on the back of the neck makes the moving jaw close onto the trigger.
PAD = int(os.environ.get("SPRAY_PAD", "0"))
# stock jaws: empirical face point (tapered moving jaw pushes the bottle ~2 cm into the fixed jaw); padded jaws: measured pad face
TCP0_WORLD = np.array([float(os.environ.get("SPRAY_FACE_X", "-0.183" if PAD else "-0.202")), float(os.environ.get("SPRAY_DEPTH_Y", "-0.356" if PAD else "-0.361")), 0.7367])
PITCH_MAX = 0.09 if PAD else 0.26          # sin of max finger pitch-down (tall pads must not hit the bottle shoulder)
SUB = int(os.environ.get("SPRAY_HZ", "500")) // 50
WIDE = os.environ.get("BALNI_WIDE") == "1"
LIFT = float(os.environ.get("SPRAY_LIFT", "0.0"))   # torso (vertical_move) height for the episode
BX, BY = float(os.environ.get("SPRAY_BX", "-0.22")), float(os.environ.get("SPRAY_BY", "-0.38"))
HIT_R = 0.045                                        # spray footprint radius counted as "on target"
MAX_TILT = np.radians(80)                            # beyond this the dip tube is out of the liquid: no spray
G_OPEN = -0.1
HOLD_FRAC = float(os.environ.get("SPRAY_HOLD", "0.55"))
# head camera: v1 looked at (-0.22,-0.30) with fovy 1.0 and the red target was out of frame for most seeds
HEAD_EYE = [float(v) for v in os.environ.get("SPRAY_HEAD_EYE", "0.05,-0.10,1.25").split(",")]
HEAD_AT = [float(v) for v in os.environ.get("SPRAY_HEAD_AT", "-0.22,-0.30").split(",")]
HEAD_FOV = float(os.environ.get("SPRAY_HEAD_FOV", "1.0"))
VIS_TARGET = os.environ.get("SPRAY_VIS_TARGET", "1") == "1"   # v2: target must be visible to the head camera at t=0
LOAD = os.environ.get("SPRAY_LOAD", "1") == "1"               # v2: gripper servo load (STS "present load") in the state

class SprayEpisode:
    def __init__(self, seed, render=True):
        rng = np.random.default_rng(seed); self.rng = rng; W = WIDE
        u = lambda a, b: rng.uniform(a, b)
        bxy = (BX + u(-0.02, 0.02) * (2 if W else 1), BY + u(-0.02, 0.02) * (2 if W else 1))
        self.params = dict(bottle_xy=bxy, bottle_yaw=np.pi + u(-0.2, 0.2) * (1.5 if W else 1), scale=u(0.92, 1.05), fill=u(float(os.environ.get("SPRAY_FILL_LO", "0.1")), float(os.environ.get("SPRAY_FILL_HI", "0.4" if W else "0.3"))),
                           friction=u(1.0, 1.5), trig_k=u(float(os.environ.get("SPRAY_KLO", "600")), float(os.environ.get("SPRAY_KHI", "1400"))), gain_scale=u(0.6 if W else 0.75, 1.4 if W else 1.25), grip_force=u(2.8, 3.5),
                           table_rgb=tuple(rng.uniform(0.05 if W else 0.25, 0.95 if W else 0.8, 3)),
                           bottle_rgb=tuple(np.clip(np.array([0.55, 0.8, 0.95]) + rng.uniform(-0.3 if W else -0.1, 0.3 if W else 0.1, 3), 0, 1)),
                           trig_rgb=tuple(np.clip(np.array([0.15, 0.35, 0.9]) + rng.uniform(-0.15, 0.15, 3), 0, 1)),
                           target_xy=self._target(rng, bxy, W), target_rgb=tuple(np.clip(np.array([0.9, 0.15, 0.15]) + rng.uniform(-0.1, 0.1, 3), 0, 1)),
                           ambient=u(0.2 if W else 0.3, 0.75 if W else 0.6), pad_mu=u(1.1, 1.5), light_dir=(u(-0.5, 0.5), u(-0.5, 0.5), -1), light=u(0.6, 1.1))
        self.latency = int(rng.integers(0, 4 if W else 3)); self._queue = []
        k = 2 if W else 1
        self.cam_jitter = (rng.uniform(-0.015 * k, 0.015 * k, 3), rng.uniform(-0.02 * k, 0.02 * k, 3), rng.uniform(-0.05 * k, 0.05 * k))
        E = build_spray(**self.params); self.E = E
        self.scene, self.rob, self.bottle, self.g = E["scene"], E["rob"], E["bottle"], E["geom"]
        self.names = E["names"]; self.links = self.rob.get_links(); self.L = {l.name: i for i, l in enumerate(self.links)}
        self.pm = self.rob.create_pinocchio_model()
        self.ai = [self.names.index(n) for n in ARM]; self.gi = self.names.index("right_gripper"); self.vi = self.names.index("vertical_move")
        q0 = np.zeros(self.rob.dof); q0[self.vi] = LIFT; self.q0 = q0
        self.rob.set_qpos(q0)
        for j, v in zip(self.rob.get_active_joints(), q0): j.set_drive_target(v)
        qz = np.zeros(self.rob.dof); self.pm.compute_forward_kinematics(qz)
        T = self.pm.get_link_pose(self.L["right_Fixed_Jaw"]).to_transformation_matrix()
        self.R0 = T[:3, :3]; self.tcp_local = np.linalg.inv(T) @ np.r_[TCP0_WORLD, 1]
        self.fwd_l = self.R0.T @ np.array([0, -1, 0]); self.close_l = self.R0.T @ np.array([1, 0, 0])
        self.joints = self.rob.get_active_joints(); self.tj = self.bottle.get_active_joints()[0]
        self.sprays, self.armed, self.jet_t = [], True, 0; self._g_cmd = 0.0; self.rng_obs = np.random.default_rng(seed + 5150)
        self.lim = np.array([LIMITS[[k for k in LIMITS if n.endswith(k)][0]] for n in ARM])
        self.cams = {}
        if render: self._cams()
        if render and VIS_TARGET: self._visible_target(seed, bxy, W)
        for _ in range(50): self.scene.step()     # settle

    def _target_px(self):
        """Pixels of the head image that change when the target disc is hidden (= how much of it the camera sees)."""
        tg = self.E["target"]; p = tg.get_pose()
        self.scene.update_render(); c = self.cams["front"]; c.take_picture(); a = c.get_picture("Color")[..., :3]
        tg.set_pose(sapien.Pose([0, 0, -5])); self.scene.update_render(); c.take_picture(); b = c.get_picture("Color")[..., :3]
        tg.set_pose(p); return int((np.abs(a - b).sum(-1) > 0.15).sum())

    def _visible_target(self, seed, bxy, W, need=60, tries=60):
        """v1 bug: the head camera sees the target and the bottle along nearly the same ray, so the bottle and arm hid the
        target in most episodes. Re-sample the target (wider arc) until at least `need` pixels of it are visible."""
        r2 = np.random.default_rng(seed + 424242); self.target_px = self._target_px()
        for _ in range(tries):
            if self.target_px >= need: return
            r = r2.uniform(0.10, 0.22); a = np.pi + r2.uniform(-1.2, 0.9)
            t = np.array(bxy) + r * np.array([np.cos(a), np.sin(a)])
            t = (float(np.clip(t[0], -0.38, 0.38)), float(np.clip(t[1], -0.48, -0.12)))
            self.params["target_xy"] = t; self.E["target"].set_pose(sapien.Pose([t[0], t[1], TABLE_TOP + 0.001]))
            self.target_px = self._target_px()

    @staticmethod
    def _target(rng, bxy, W):
        r = rng.uniform(0.10, 0.20 if W else 0.17); a = np.pi + rng.uniform(-0.5, 0.9 if W else 0.7)    # mostly on the nozzle side, swinging toward the robot
        t = np.array(bxy) + r * np.array([np.cos(a), np.sin(a)])
        return (float(np.clip(t[0], -0.38, 0.38)), float(np.clip(t[1], -0.48, -0.12)))

    def _cams(self):
        from mani_skill.utils.sapien_utils import look_at
        dp, dt, dfov = self.cam_jitter
        def mk(w=320, h=240, fovy=1.0):
            c = sapien.render.RenderCameraComponent(w, h); c.set_fovy(fovy); c.near, c.far = 0.01, 5; return c
        front = mk(fovy=HEAD_FOV + dfov); e = sapien.Entity(); e.add_component(front); self.scene.add_entity(e)
        e.set_pose(look_at(np.array(HEAD_EYE) + dp, np.array([*HEAD_AT, TABLE_TOP]) + dt).sp)
        dbg = mk(); e2 = sapien.Entity(); e2.add_component(dbg); self.scene.add_entity(e2)
        e2.set_pose(look_at([-0.85, -0.85, 0.95], [-0.22, -0.30, 0.55]).sp)
        wrist = mk(fovy=1.4); self.links[self.L["right_camera"]].entity.add_component(wrist)
        R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]); q = Rot.from_matrix(R).as_quat()
        wrist.set_local_pose(sapien.Pose([0, 0, 0.0215], [q[3], q[0], q[1], q[2]])); wrist.near = 0.005
        self.cams = {"front": front, "wrist": wrist, "debug": dbg}

    def images(self):
        self.scene.update_render(); out = {}
        for k, c in self.cams.items():
            c.take_picture(); out[k] = (c.get_picture("Color")[..., :3].clip(0, 1) * 255).astype(np.uint8)
        return out

    # ---------- kinematics helpers
    def link_T(self, x):
        q = self.q0.copy(); q[self.ai] = x; self.pm.compute_forward_kinematics(q)
        return self.pm.get_link_pose(self.L["right_Fixed_Jaw"]).to_transformation_matrix()
    def tcp(self, x):
        T = self.link_T(x); return T[:3, :3] @ self.tcp_local[:3] + T[:3, 3], T[:3, :3]
    def solve(self, res, x0, extra_seeds=8):
        rng = np.random.default_rng(1); best = None
        for sd in [x0, np.zeros(6)] + list(rng.uniform(-self.lim * 0.95, self.lim * 0.95, (extra_seeds, 6))):
            s = least_squares(res, np.clip(sd, -self.lim + 1e-3, self.lim - 1e-3), bounds=(-self.lim, self.lim), diff_step=1e-3)
            sc = s.cost + 1e-4 * np.linalg.norm(s.x - x0)
            if best is None or sc < best[0]: best = (sc, s)
        return best[1].x
    def ik_grasp(self, p, fwd, close, x0, w=0.3):
        """Jaws close along `close` (horizontal, = -nozzle). Fingers may pitch down up to ~60 deg from the horizontal
        direction `fwd` (pointing away from the robot); only pointing up or sideways is penalised."""
        def res(x):
            pp, R = self.tcp(x); f = R @ self.fwd_l
            return np.r_[pp - p, w * (R @ self.close_l - close), w * max(0.0, f[2] - 0.05), w * max(0.0, -f[2] - PITCH_MAX), w * max(0.0, 0.8 - np.dot(f, fwd))]
        x = self.solve(res, x0); return x, float(np.linalg.norm(self.tcp(x)[0] - p))
    def ik_aim(self, T_lb, target, p_hold, x0, w_pos=1.0):
        """Point the nozzle (bottle frame, via the measured link->bottle transform) at the target, staying near p_hold."""
        nz, nd = np.r_[self.g["nozzle"], 1], np.array([1.0, 0, 0])
        def res(x):
            T = self.link_T(x) @ T_lb; pos = (T @ nz)[:3]; d = T[:3, :3] @ nd
            want = target - pos; want /= np.linalg.norm(want)
            tcp, _ = self.tcp(x)
            return np.r_[d - want, w_pos * (tcp - p_hold), 3 * max(0.0, TABLE_TOP + 0.15 - pos[2])]
        x = self.solve(res, x0); T = self.link_T(x) @ T_lb; pos = (T @ nz)[:3]; d = T[:3, :3] @ nd
        return x, float(np.degrees(np.arccos(np.clip(np.dot(d, (target - pos) / np.linalg.norm(target - pos)), -1, 1))))

    # ---------- sim
    def trigger(self): return float(self.bottle.get_qpos()[0])
    def apply(self, action):
        self._queue.append(np.asarray(action)); action = self._queue[max(0, len(self._queue) - 1 - self.latency)]
        if getattr(self, "motor", None) is not None: action = self.motor.command(action)
        tgt = self.q0.copy(); tgt[self.ai] = action[:6]; tgt[self.gi] = action[6]; self._g_cmd = float(action[6])
        for j, v in zip(self.joints, tgt):
            if j.name in ARM or j.name == "right_gripper": j.set_drive_target(v)
        for _ in range(SUB): self.scene.step()
        self._spray_check()
    def _spray_check(self):
        tq = self.trigger()
        if self.jet_t > 0:
            self.jet_t -= 1
            if self.jet_t == 0:
                for i, dr in enumerate(self.E["drops"]): dr.set_pose(sapien.Pose([0, 0, -3 - 0.1 * i]))
        if tq < 0.5 * TRIG_TRAVEL: self.armed = True
        if not (self.armed and tq > SPRAY_FRAC * TRIG_TRAVEL): return
        if self.bottle.get_root_pose().p[2] < TABLE_TOP + 0.03: return     # squeezed while still on the table: not a spray attempt
        self.armed = False
        T = self.bottle.get_root_pose().to_transformation_matrix()
        pos = (T @ np.r_[self.g["nozzle"], 1])[:3]; d = T[:3, :3] @ np.array([1.0, 0, 0])
        tilt = np.arccos(np.clip(T[2, 2], -1, 1))
        ok_flow = tilt < MAX_TILT and pos[2] > TABLE_TOP + 0.05
        hit, dist = None, None
        if ok_flow and d[2] < -0.05:
            s = (TABLE_TOP - pos[2]) / d[2]; hit = pos + s * d
            dist = float(np.linalg.norm(hit[:2] - np.array(self.params["target_xy"])))
        self.sprays.append(dict(t=len(self._queue), tilt_deg=float(np.degrees(tilt)), flow=bool(ok_flow), hit=None if hit is None else hit.round(3).tolist(), dist=dist))
        if hit is not None:
            n = len(self.E["drops"])     # mist: droplets along the jet, growing toward the table
            for i, dr in enumerate(self.E["drops"]): dr.set_pose(sapien.Pose(pos + (hit - pos) * (i + 0.5) / n))
            self.jet_t = 6
            k = min(len([s for s in self.sprays if s["hit"]]) - 1, len(self.E["spots"]) - 1)
            self.E["spots"][k].set_pose(sapien.Pose([hit[0], hit[1], TABLE_TOP + 0.0015 + 0.0003 * k]))
    def grip_load(self):
        """Normalised gripper drive effort, like the servo's present-load register: PD force / force limit."""
        j = self.joints[self.gi]; q = self.rob.get_qpos()[self.gi]; qd = self.rob.get_qvel()[self.gi]
        f = j.stiffness * (self._g_cmd - q) - j.damping * qd
        return float(np.clip(f / max(j.force_limit, 1e-6), -1, 1))
    def state(self):
        q = self.rob.get_qpos(); s = np.r_[q[self.ai], q[self.gi]]
        s = self.motor.read(s) if getattr(self, "motor", None) is not None else s.astype(np.float32)
        if LOAD: s = np.r_[s, self.grip_load() + (self.rng_obs.normal(0, 0.02) if getattr(self, "motor", None) is not None else 0.0)].astype(np.float32)
        return s
    def held(self):
        return self.bottle.get_root_pose().p[2] > TABLE_TOP + 0.03
    def success(self):
        return self.held() and any(s["dist"] is not None and s["dist"] < HIT_R for s in self.sprays)

    # ---------- scripted closed-loop expert: yields actions
    def expert(self):
        g = self.g; P = self.bottle.get_root_pose(); Tb = P.to_transformation_matrix(); Rb = Tb[:3, :3]
        nz = Rb @ np.array([1.0, 0, 0]); nz[2] = 0; nz /= np.linalg.norm(nz)
        close = -nz; fwd = np.cross([0, 0, 1.0], nz); fwd = fwd if fwd[1] < 0 else -fwd
        neck_c = (Tb @ np.r_[0, 0, g["grasp"][2], 1])[:3]
        grasp = neck_c + close * (g["neck_r"] + 0.003)          # fixed-jaw face just behind the neck
        x0 = np.zeros(6)
        xg, eg = self.ik_grasp(grasp, fwd, close, x0)
        xp, ep = self.ik_grasp(grasp - fwd * 0.07, fwd, close, xg)
        print('ik', dict(xg=np.round(xg, 2).tolist(), eg=eg), flush=True)
        xl, el = self.ik_grasp(grasp + [0, 0, 0.06], fwd, close, xg)
        self.plan_err = dict(grasp_mm=eg * 1000, pre_mm=ep * 1000, lift_mm=el * 1000)
        cur = np.zeros(6); gc = 0.0
        def move(xt, gt, n):
            nonlocal cur, gc
            x_s, g_s = cur.copy(), gc
            for i in range(1, n + 1):
                a = i / n; cur = x_s + (xt - x_s) * a; gc = g_s + (gt - g_s) * a; yield np.r_[cur, gc]
        yield from move(xp, G_OPEN, 60)
        yield from move(xg, G_OPEN, 40)
        for k in range(10):
            yield np.r_[cur, gc]
        if os.environ.get("SPRAY_DBG"):
            for k in range(60):
                yield np.r_[cur, gc]
                if k == 0:
                    print("DBG limits", [(j.name.replace("right_", ""), np.round(j.get_limits(), 2).tolist()) for j in self.joints if j.name in ARM], flush=True)
                    print("DBG qf", np.round(self.rob.get_qf()[self.ai], 2) if hasattr(self.rob, "get_qf") else None, flush=True)
                if k % 10 == 0: print("DBG hold", k, "qerr", np.round(self.rob.get_qpos()[self.ai] - xg, 3), "qvel", np.round(self.rob.get_qvel()[self.ai], 2), flush=True)
            Tl = self.links[self.L["right_Fixed_Jaw"]].get_pose().to_transformation_matrix(); act = Tl[:3, :3] @ self.tcp_local[:3] + Tl[:3, 3]
            qa = self.rob.get_qpos()
            print("DBG grasp target", grasp.round(3), "planned tcp", self.tcp(xg)[0].round(3), "sim tcp", act.round(3),
                  "q err", np.round(qa[self.ai] - xg, 3), "vm", round(float(qa[self.vi]), 3), "bottle", self.bottle.get_root_pose().p.round(3),
                  "fwd", (Tl[:3, :3] @ self.fwd_l).round(2), "close", (Tl[:3, :3] @ self.close_l).round(2), "want close", close.round(2), flush=True)
            print("DBG xg", np.round(xg, 3), "q", np.round(qa[self.ai], 3))
            pf = self.rob.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
            print("DBG gravity+coriolis torque arm", np.round(pf[self.ai], 2), "qvel", np.round(self.rob.get_qvel()[self.ai], 3))
            print("DBG masses", {l.name: round(l.mass, 3) for l in self.links if l.name.startswith("right_")})
            print("DBG drive", [(j.name, j.stiffness, j.damping, j.force_limit) for j in self.joints if j.name in ARM][:2])
            seen = {}
            for c in self.scene.get_contacts():
                n0, n1 = c.bodies[0].entity.name, c.bodies[1].entity.name
                imp = sum(np.linalg.norm(p.impulse) for p in c.points)
                if imp > 1e-5: seen[(n0, n1)] = seen.get((n0, n1), 0) + imp
            print("DBG contacts", {f"{a}|{b}": round(v, 4) for (a, b), v in seen.items()}, flush=True)
        # close until the trigger is pre-loaded (holding force) - closed loop on trigger angle
        while gc < 1.2 and self.trigger() < 0.0003:                # fast until the jaw touches the trigger
            gc += 0.015; yield np.r_[cur, gc]
        gc = float(self.rob.get_qpos()[self.gi])                  # drop the lag, settle
        for _ in range(6): yield np.r_[cur, gc]
        while gc < 1.25 and self.trigger() < HOLD_FRAC * TRIG_TRAVEL:  # then slowly squeeze to a holding pre-load
            gc += 0.004; yield np.r_[cur, gc]
        g_hold = gc
        for _ in range(10): yield np.r_[cur, g_hold]
        gc = g_hold
        yield from move(xl, g_hold, 70)
        # aim, closed loop: re-measure the link->bottle transform (the bottle can shift in the grasp) and re-solve twice
        tgt = np.array([*self.params["target_xy"], TABLE_TOP]); xa = xl
        for it, n in enumerate((60, 25, 20)):
            T_lb = np.linalg.inv(self.link_T(self.rob.get_qpos()[self.ai])) @ self.bottle.get_root_pose().to_transformation_matrix()
            xa, aerr = self.ik_aim(T_lb, tgt, self.tcp(xl)[0], xa)
            yield from move(xa, g_hold, n)
            for _ in range(8): yield np.r_[cur, gc]
        self.plan_err["aim_deg"] = aerr
        for rep in range(2):
            while gc < 1.55 and self.trigger() < 0.92 * TRIG_TRAVEL:
                gc += 0.03; yield np.r_[cur, gc]
            for _ in range(8): yield np.r_[cur, gc]
            yield from move(xa, g_hold, 12)
            for _ in range(10): yield np.r_[cur, gc]
        for _ in range(15): yield np.r_[cur, gc]

if __name__ == "__main__":
    import imageio, json
    write_fixed_urdf()
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ep = SprayEpisode(seed); frames = []; tr = []
    if os.environ.get("SPRAY_CLOSEUP"):
        from mani_skill.utils.sapien_utils import look_at
        P0 = ep.bottle.get_root_pose().p; nk = P0 + [0, 0, ep.g["grasp"][2]]; cu = {}
        for nm, eye in (("top", nk + [0.0, 0.0, 0.25]), ("side", nk + [0.0, -0.25, 0.02]), ("back", nk + [0.25, 0.0, 0.02])):
            c = sapien.render.RenderCameraComponent(480, 360); c.set_fovy(0.5); c.near, c.far = 0.01, 3
            en = sapien.Entity(); en.add_component(c); ep.scene.add_entity(en); en.set_pose(look_at(eye, nk).sp); cu[nm] = c
        shots = []
    for t, a in enumerate(ep.expert()):
        ep.apply(a); tr.append(ep.trigger())
        if os.environ.get("SPRAY_CLOSEUP") and t in (100, 130, 160, 200, 240):
            ep.scene.update_render(); row = []
            for nm in ("top", "side", "back"):
                cu[nm].take_picture(); row.append((cu[nm].get_picture("Color")[..., :3].clip(0, 1) * 255).astype(np.uint8))
            shots.append(np.concatenate(row, 1))
            if t == 240: imageio.imwrite(f"/home/gixadmin/balni_sim/broom/closeup_{seed}.png", np.concatenate(shots, 0))
        if os.environ.get("SPRAY_TRACE") and t % 8 == 0:
            P = ep.bottle.get_root_pose(); T = P.to_transformation_matrix()
            print(f"TR t={t:3d} g_cmd={a[6]:+.2f} g={ep.rob.get_qpos()[ep.gi]:+.2f} trig={tr[-1]:.3f} bz={P.p[2]-TABLE_TOP:+.3f} tilt={np.degrees(np.arccos(np.clip(T[2,2],-1,1))):5.1f} "
                  f"bxy={np.round(P.p[:2],3)} ncont={sum(1 for c in ep.scene.get_contacts() if 'bottle' in (c.bodies[0].entity.name + c.bodies[1].entity.name) or 'trigger' in (c.bodies[0].entity.name + c.bodies[1].entity.name))}", flush=True)
        if t % 2 == 0:
            im = ep.images(); frames.append(np.concatenate([im["debug"], im["front"], im["wrist"]], 1))
    print("seed", seed, "plan", {k: round(v, 1) for k, v in ep.plan_err.items()}, "steps", len(tr), "max trig", round(max(tr), 3),
          "held", ep.held(), "sprays", ep.sprays, "SUCCESS", ep.success(), flush=True)
    imageio.mimsave(f"/home/gixadmin/balni_sim/broom/spray_test_{seed}.mp4", frames, fps=25)
