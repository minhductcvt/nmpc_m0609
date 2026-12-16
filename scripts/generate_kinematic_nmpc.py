import os
import numpy as np
import casadi as cs
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel

def rpy_to_rot(rpy):
    r, p, y = rpy[0], rpy[1], rpy[2]
    cr, sr = cs.cos(r), cs.sin(r)
    cp, sp = cs.cos(p), cs.sin(p)
    cy, sy = cs.cos(y), cs.sin(y)
    Rz = cs.vertcat(
        cs.horzcat(cy, -sy, 0),
        cs.horzcat(sy, cy, 0),
        cs.horzcat(0, 0, 1)
    )
    Ry = cs.vertcat(
        cs.horzcat(cp, 0, sp),
        cs.horzcat(0, 1, 0),
        cs.horzcat(-sp, 0, cp)
    )
    Rx = cs.vertcat(
        cs.horzcat(1, 0, 0),
        cs.horzcat(0, cr, -sr),
        cs.horzcat(0, sr, cr)
    )
    return Rz @ Ry @ Rx

def rotz(angle):
    c, s = cs.cos(angle), cs.sin(angle)
    return cs.vertcat(
        cs.horzcat(c, -s, 0),
        cs.horzcat(s, c, 0),
        cs.horzcat(0, 0, 1)
    )

def hom(R, p):
    return cs.vertcat(
        cs.horzcat(R, p),
        cs.horzcat(0, 0, 0, 1)
    )

def forward_kinematics(q):
    origins = [
        ([0, 0, 0.1345], [0, 0, 0]),
        ([0, 0.0062, 0], [0, -1.571, -1.571]),
        ([0.411, 0, 0], [0, 0, 1.571]),
        ([0, -0.368, 0], [1.571, 0, 0]),
        ([0, 0, 0], [-1.571, 0, 0]),
        ([0, -0.121, 0], [1.571, 0, 0]),
    ]
    
    T = cs.SX.eye(4)
    positions = [] # store link positions
    
    for i in range(6):
        p_orig, rpy_orig = origins[i]
        T_joint_orig = hom(rpy_to_rot(rpy_orig), cs.SX(p_orig))
        T_rot = hom(rotz(q[i]), cs.SX.zeros(3, 1))
        T = T @ T_joint_orig @ T_rot
        positions.append(T[0:3, 3])
        
    # TCP frame (0.210m = measured Doosan SVM + Robotiq 2F-85 along Z from link_6)
    T_tcp = T @ hom(cs.SX.eye(3), cs.SX([0, 0, 0.210]))
    p_tcp = T_tcp[0:3, 3]
    R_tcp = T_tcp[0:3, 0:3]
    positions.append(p_tcp)
    
    return p_tcp, R_tcp, positions

def create_kinematic_nmpc_model():
    model_name = 'm0609_kinematic_nmpc'

    # State x = [q (6), dq (6)] in R^12 (Double Integrator)
    q = cs.SX.sym('q', 6)
    dq = cs.SX.sym('dq', 6)
    x = cs.vertcat(q, dq)
    xdot = cs.SX.sym('xdot', 12)

    # Control input u = [a (6), omega (1)] in R^7 (joint acceleration + CBF decay variable)
    a = cs.SX.sym('a', 6)
    omega = cs.SX.sym('omega', 1)
    u = cs.vertcat(a, omega)

    # Online Parameters p (21): Top-3 obstacle slots x 7 [obs_x, obs_y, obs_z_center, obs_radius, obs_z_top, obs_vx, obs_vy]
    p = cs.SX.sym('p', 21)

    # Forward Kinematics
    p_tcp, R_tcp, link_positions = forward_kinematics(q)

    # Tool pointing direction (Z-axis of TCP): pointing straight down [0, 0, -1]
    z_tcp = R_tcp[0:3, 2]
    # Finger opening axis (X-axis of link_6 / Robotiq base in URDF)
    x_tcp = R_tcp[0:3, 0]

    # Explicit 2nd-order double-integrator dynamics: dq/dt = dq, d(dq)/dt = a
    f_expl = cs.vertcat(dq, a)
    f_impl = xdot - f_expl

    model = AcadosModel()
    model.name = model_name
    model.x = x
    model.xdot = xdot
    model.u = u
    model.p = p
    model.f_expl_expr = f_expl
    model.f_impl_expr = f_impl

    # Full-body + Robotiq 2F-85 Gripper Collision Control Points (8 spheres)
    p_elbow    = link_positions[2]
    p_forearm  = (link_positions[2] + link_positions[4]) * 0.5
    p_wrist    = link_positions[4]
    p_flange   = link_positions[5]
    p_palm     = (link_positions[5] + p_tcp) * 0.5
    p_finger_l = p_tcp + 0.046 * x_tcp - 0.015 * z_tcp
    p_finger_r = p_tcp - 0.046 * x_tcp - 0.015 * z_tcp
    p_ee       = p_tcp

    ctrl_pts = [
        (p_elbow,    0.068),
        (p_forearm,  0.065),
        (p_wrist,    0.068),
        (p_flange,   0.048),
        (p_palm,     0.046),
        (p_finger_l, 0.024),
        (p_finger_r, 0.024),
        (p_ee,       0.028),
    ]
    key_pts = [ctrl_pts[0], ctrl_pts[2], ctrl_pts[4], ctrl_pts[7]]  # elbow, wrist, palm, ee

    # Braking-distance barrier h_b and rate-aware CBF constraint
    eps = 1e-3
    beta_bar = 4.0

    def _append_obs_constraints(offset, pts_subset, include_cbf):
        p_o = p[offset:offset + 3]
        r_o = p[offset + 3]
        z_top_o = p[offset + 4]
        v_o = cs.vertcat(p[offset + 5], p[offset + 6], 0.0)
        hb_out = []
        cbf_out = []
        for pt, r_safe in pts_subset:
            z_lo = -0.02
            z_hi = z_top_o
            z_a = 0.5 * (pt[2] + z_lo + cs.sqrt((pt[2] - z_lo)**2 + eps))
            z_clamped = 0.5 * (z_a + z_hi - cs.sqrt((z_a - z_hi)**2 + eps))
            p_closest = cs.vertcat(p_o[0], p_o[1], z_clamped)
            diff = pt - p_closest
            dist_m = cs.sqrt(cs.sumsqr(diff) + eps)
            h_i = dist_m - (r_o + r_safe)
            eta_i = diff / dist_m
            v_pt = cs.jacobian(pt, q) @ dq
            h_dot_i = cs.dot(eta_i, v_pt - v_o)
            neg_hdot = 0.5 * (-h_dot_i + cs.sqrt(h_dot_i * h_dot_i + eps))
            hb_i = h_i - (neg_hdot * neg_hdot) / (2.0 * beta_bar)
            hb_out.append(hb_i)
            if include_cbf:
                cbf_out.append(h_dot_i + 2.5 * omega * h_i)
        return hb_out, cbf_out

    hb_0, cbf_0 = _append_obs_constraints(0, ctrl_pts, include_cbf=True)
    hb_1, _ = _append_obs_constraints(7, key_pts, include_cbf=False)
    hb_2, _ = _append_obs_constraints(14, key_pts, include_cbf=False)

    # Table floor safety clearance (allows real table at z=-0.035m while preventing plunge below table)
    floor_clear_tcp  = p_ee[2] + 0.025
    floor_clear_palm = p_palm[2] - 0.025

    model.con_h_expr = cs.vertcat(*hb_0, *cbf_0, *hb_1, *hb_2, floor_clear_tcp, floor_clear_palm)
    model.con_h_expr_e = cs.vertcat(*hb_0, *hb_1, *hb_2, floor_clear_tcp, floor_clear_palm)

    # Cost terms:
    # 1. p_tcp (3)  2. z_tcp (3)  3. q (6)  4. dq (6)  5. a (6)  6. omega (1) -> ny = 25
    model.cost_y_expr = cs.vertcat(p_tcp, z_tcp, q, dq, a, omega)
    # Terminal: p_tcp (3) + z_tcp (3) + q (6) + dq (6) -> ny_e = 18
    model.cost_y_expr_e = cs.vertcat(p_tcp, z_tcp, q, dq)

    return model


def generate_kinematic_ocp_solver():
    model = create_kinematic_nmpc_model()
    ocp = AcadosOcp()
    ocp.model = model
    ocp.name = 'ocp_m0609_kinematic_nmpc_41c0c9b9'

    # Prediction Horizon: N=20 steps, Tf=1.0s (dt_stage = 0.05s)
    N = 20
    Tf = 1.0
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = Tf

    ocp.cost.cost_type = 'NONLINEAR_LS'
    ocp.cost.cost_type_e = 'NONLINEAR_LS'

    W_pos = 1200.0 * np.eye(3)
    W_ori = 120.0 * np.eye(3)
    W_q   = np.diag([0.1, 0.5, 0.6, 1.5, 0.6, 0.6])
    W_dq  = 1.6 * np.eye(6)
    W_a   = 0.12 * np.eye(6)
    W_om  = 20.0 * np.eye(1)

    W = np.block([
        [W_pos, np.zeros((3, 22))],
        [np.zeros((3, 3)), W_ori, np.zeros((3, 19))],
        [np.zeros((6, 6)), W_q, np.zeros((6, 13))],
        [np.zeros((6, 12)), W_dq, np.zeros((6, 7))],
        [np.zeros((6, 18)), W_a, np.zeros((6, 1))],
        [np.zeros((1, 24)), W_om],
    ])

    W_pos_e = 2400.0 * np.eye(3)
    W_ori_e = 240.0 * np.eye(3)
    W_q_e   = 2.0 * W_q
    W_dq_e  = 3.2 * np.eye(6)

    W_e = np.block([
        [W_pos_e, np.zeros((3, 15))],
        [np.zeros((3, 3)), W_ori_e, np.zeros((3, 12))],
        [np.zeros((6, 6)), W_q_e, np.zeros((6, 6))],
        [np.zeros((6, 12)), W_dq_e],
    ])

    ocp.cost.W = W
    ocp.cost.W_e = W_e

    # yref dimension: 3 + 3 + 6 + 6 + 6 + 1 = 25; yref_e: 3 + 3 + 6 + 6 = 18
    ocp.cost.yref = np.zeros(25)
    ocp.cost.yref[24] = 1.0
    ocp.cost.yref_e = np.zeros(18)

    # State box constraints on x = [q (6), dq (6)] (widened J1/J6 +/-4pi & dq headroom + softened slacks)
    q_min = np.array([-12.56, -0.35, 0.15, -1.50, 0.15, -12.56])
    q_max = np.array([ 12.56,  1.75, 2.65,  1.50, 2.65,  12.56])
    dq_max = np.array([2.6, 2.6, 2.9, 3.4, 3.4, 3.4])
    dq_min = -dq_max

    x_min = np.concatenate([q_min, dq_min])
    x_max = np.concatenate([q_max, dq_max])

    ocp.constraints.lbx = x_min
    ocp.constraints.ubx = x_max
    ocp.constraints.idxbx = np.arange(12)

    ocp.constraints.lbx_e = x_min
    ocp.constraints.ubx_e = x_max
    ocp.constraints.idxbx_e = np.arange(12)

    # Input box constraints on u = [a (6), omega (1)]
    a_max = np.array([4.0, 4.0, 5.0, 6.0, 6.0, 6.0])
    u_min = np.concatenate([-a_max, [0.1]])
    u_max = np.concatenate([a_max, [3.0]])
    ocp.constraints.lbu = u_min
    ocp.constraints.ubu = u_max
    ocp.constraints.idxbu = np.arange(7)

    # Stage h: (8 hb + 8 cbf) slot0 + 4 hb slot1 + 4 hb slot2 + 2 floor = 26; Terminal h_e: 8 + 4 + 4 + 2 = 18
    n_h = 26
    n_h_e = 18
    ocp.constraints.lh = np.zeros(n_h)
    ocp.constraints.uh = 1e9 * np.ones(n_h)
    ocp.constraints.lh_e = np.zeros(n_h_e)
    ocp.constraints.uh_e = 1e9 * np.ones(n_h_e)

    # Slack variables on tight joint position limits q[1..4] (4 slacks) + nonlinear h constraints (n_h=26, n_h_e=18)
    # In acados_template, slack vectors follow order: [sbx, sh]
    ocp.constraints.idxsbx = np.array([1, 2, 3, 4])
    ocp.constraints.idxsbx_e = np.array([1, 2, 3, 4])
    ocp.constraints.idxsh = np.arange(n_h)
    ocp.constraints.idxsh_e = np.arange(n_h_e)

    zl_bx = 1500.0 * np.ones(4)
    Zl_bx = 8000.0 * np.ones(4)
    zu_bx = 1500.0 * np.ones(4)
    Zu_bx = 8000.0 * np.ones(4)

    zl_h = np.concatenate([800.0 * np.ones(8), 400.0 * np.ones(8), 800.0 * np.ones(4), 800.0 * np.ones(4), 1000.0 * np.ones(2)])
    Zl_h = np.concatenate([5000.0 * np.ones(8), 2500.0 * np.ones(8), 5000.0 * np.ones(4), 5000.0 * np.ones(4), 6000.0 * np.ones(2)])
    zu_h = np.zeros(n_h)
    Zu_h = np.zeros(n_h)

    ocp.cost.zl = np.concatenate([zl_bx, zl_h])
    ocp.cost.Zl = np.concatenate([Zl_bx, Zl_h])
    ocp.cost.zu = np.concatenate([zu_bx, zu_h])
    ocp.cost.Zu = np.concatenate([Zu_bx, Zu_h])

    zl_he = np.concatenate([800.0 * np.ones(8), 800.0 * np.ones(4), 800.0 * np.ones(4), 1000.0 * np.ones(2)])
    Zl_he = np.concatenate([5000.0 * np.ones(8), 5000.0 * np.ones(4), 5000.0 * np.ones(4), 6000.0 * np.ones(2)])
    zu_he = np.zeros(n_h_e)
    Zu_he = np.zeros(n_h_e)

    ocp.cost.zl_e = np.concatenate([zl_bx, zl_he])
    ocp.cost.Zl_e = np.concatenate([Zl_bx, Zl_he])
    ocp.cost.zu_e = np.concatenate([zu_bx, zu_he])
    ocp.cost.Zu_e = np.concatenate([Zu_bx, Zu_he])

    # Initial state matching -X Custom Home and Top-3 obstacle parameters (21 params)
    ocp.constraints.x0 = np.array([-3.0634, 0.0897, 1.5841, 0.0070, 1.4519, 4.8405, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ocp.parameter_values = np.array([
        -0.45, 0.0, 0.15, 0.05, 0.25, 0.0, 0.0,
        10.0, 10.0, 0.05, 0.03, 0.10, 0.0, 0.0,
        10.0, -10.0, 0.05, 0.03, 0.10, 0.0, 0.0,
    ])

    # Solver options (regularized SQP-RTI + BALANCE HPIPM: <10ms budget & robust)
    ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
    ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
    ocp.solver_options.integrator_type = 'ERK'
    ocp.solver_options.nlp_solver_type = 'SQP_RTI'
    ocp.solver_options.qp_solver_cond_N = 5
    ocp.solver_options.levenberg_marquardt = 1e-2
    ocp.solver_options.qp_solver_iter_max = 35
    ocp.solver_options.qp_solver_warm_start = 1
    ocp.solver_options.hpipm_mode = 'BALANCE'

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    export_dir = os.path.join(pkg_root, 'c_generated_solver_kinematic')
    ocp.code_export_directory = export_dir

    print(f'Generating 2nd-order CBF C-code OCP solver in: {export_dir} ...')
    json_file = os.path.join(export_dir, 'acados_ocp.json')
    solver = AcadosOcpSolver(ocp, json_file=json_file)
    print('SUCCESS! 2nd-order C-code OCP Solver generated successfully!')
    return solver

if __name__ == '__main__':
    generate_kinematic_ocp_solver()
