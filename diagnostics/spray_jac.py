"""Why is a horizontal side grasp hard? Jacobian at q=0 and small-displacement IK with fixed orientation."""
import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from scipy.optimize import least_squares
from spray import SprayEpisode, ARM
from spray_env import write_fixed_urdf
write_fixed_urdf()
ep = SprayEpisode(0, render=False)
print("joint axes / link origins at q=0 (world):")
q = ep.q0.copy(); ep.pm.compute_forward_kinematics(q)
for n in ARM:
    j = [jj for jj in ep.rob.get_active_joints() if jj.name == n][0]
    T = j.get_global_pose().to_transformation_matrix() if hasattr(j, "get_global_pose") else None
    cl = j.get_child_link(); Tc = ep.pm.get_link_pose(ep.L[cl.name]).to_transformation_matrix()
    print(f"  {n:24s} child={cl.name:22s} origin={np.round(Tc[:3,3],3)}  axis(world, joint x)={np.round((T[:3,:3] @ [1,0,0]) if T is not None else [0,0,0],3)}")
x0 = np.zeros(6); p0, R0 = ep.tcp(x0)
J = np.zeros((6, 6)); eps = 1e-4
for i in range(6):
    dx = np.zeros(6); dx[i] = eps; p1, R1 = ep.tcp(dx)
    J[:3, i] = (p1 - p0) / eps; J[3:, i] = ((R1 @ ep.fwd_l) - (R0 @ ep.fwd_l))[:3] / eps
print("TCP q0", np.round(p0, 3)); print("J (pos rows, per joint):\n", np.round(J[:3], 3)); print("singular values", np.round(np.linalg.svd(J, compute_uv=False), 4))
for d in ([0.02, 0, 0], [-0.02, 0, 0], [0, 0.02, 0], [0, -0.02, 0], [0, 0, 0.02], [0, 0, -0.02], [0, 0, -0.05], [0, 0.04, -0.05]):
    for w in (0.3, 0.0):
        x, e = ep.ik_grasp(p0 + d, np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), x0, w=w)
        _, R = ep.tcp(x)
        print(f"d={d} w={w}: err={e*1000:5.1f}mm fdir={np.degrees(np.arccos(np.clip((R@ep.fwd_l)[1]*-1,-1,1))):5.1f}deg x={np.round(x,2)}")
