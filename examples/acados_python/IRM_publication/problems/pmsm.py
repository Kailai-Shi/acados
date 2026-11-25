"""PMSM, acados pmsm_example/main.py with FORMULATION = 1: economic MPC with the torque line,
the voltage hexagon and the terminal set."""

import numpy as np
import scipy.linalg
import casadi as ca
from acados_template import AcadosOcp, AcadosModel

NAME = "PM synchronous motor"
SOURCE = "acados pmsm_example"
N_LADDER = (2, 3, 4, 6, 8)

PMSM_L_D = 107e-6
PMSM_L_Q = 150e-6
PMSM_R_M = 18.15e-3
PMSM_K_M = 13.8e-3
PMSM_N_P = 5.0
PMSM_U_MAX = 48
PMSM_W_VAL = 2000.0
PMSM_TAU_DES = 10.0


def export_pmsm_model():
    i_d = ca.SX.sym("i_d")
    i_q = ca.SX.sym("i_q")
    x = ca.vertcat(i_d, i_q)

    u_d = ca.SX.sym("u_d")
    u_q = ca.SX.sym("u_q")
    u = ca.vertcat(u_d, u_q)

    i_d_dot = ca.SX.sym("i_d_dot")
    i_q_dot = ca.SX.sym("i_q_dot")
    xdot = ca.vertcat(i_d_dot, i_q_dot)

    omega = ca.SX.sym("omega")
    dist_d = ca.SX.sym("dist_d")
    dist_q = ca.SX.sym("dist_q")
    tau_des = ca.SX.sym("tau_des")
    p = ca.vertcat(omega, dist_d, dist_q, tau_des)

    L_d, L_q, R_m, K_m, N_P = PMSM_L_D, PMSM_L_Q, PMSM_R_M, PMSM_K_M, PMSM_N_P

    fimpl = ca.vertcat(
        -i_d_dot - (R_m / L_d) * i_d + (L_q / L_d) * omega * i_q + u_d / L_d,
        -i_q_dot - (L_d / L_q) * omega * i_d - (R_m / L_q) * i_q + u_q / L_q
        - (omega * K_m) / L_q,
    )

    model = AcadosModel()

    r = ca.SX.sym("r", 3, 1)
    model.con_r_in_phi = r
    model.con_phi_expr = ca.vertcat(r[0], r[1] ** 2 + r[2] ** 2)
    model.con_r_expr = ca.vertcat(
        tau_des - 1.5 * N_P * ((L_d - L_q) * i_d * i_q + K_m * i_q), u_d, u_q)
    model.con_r_in_phi_0 = model.con_r_in_phi
    model.con_phi_expr_0 = model.con_phi_expr
    model.con_r_expr_0 = model.con_r_expr

    alpha = R_m**2 + omega**2 * L_d**2
    beta = R_m**2 + omega**2 * L_q**2
    gamma = 2 * R_m * omega * (L_d - L_q)
    delta = 2 * omega**2 * L_d * K_m
    epsilon = 2 * R_m * omega * K_m
    rho = omega**2 * K_m**2

    r_e = ca.SX.sym("r_e", 3, 1)
    model.con_phi_expr_e = ca.vertcat(
        r_e[0],
        alpha * r_e[1] ** 2 + beta * r_e[2] ** 2 + gamma * r_e[1] * r_e[2]
        + delta * r_e[1] + epsilon * r_e[2] + rho,
    )
    model.con_r_expr_e = ca.vertcat(
        tau_des - 1.5 * N_P * ((L_d - L_q) * i_d * i_q + K_m * i_q), i_d, i_q)
    model.con_r_in_phi_e = r_e

    model.f_impl_expr = fimpl
    model.x = x
    model.xdot = xdot
    model.u = u
    model.z = []
    model.p = p
    model.name = "pmsm"

    return model


def pmsm_constraints_DC():
    s3 = np.sqrt(3)
    D = np.array([[s3, 1.0], [0.0, 1.0], [-s3, 1.0]])
    C = np.zeros((3, 2))
    g1 = 2.0 / s3 * PMSM_U_MAX
    g2 = 1.0 / s3 * PMSM_U_MAX
    lg = np.array([-g1, -g2, -g1])
    ug = np.array([g1, g2, g1])
    return D, C, lg, ug


def pmsm_terminal_constraints_DC():
    D, _, _, _ = pmsm_constraints_DC()
    L_d, L_q, R_m, K_m, w = PMSM_L_D, PMSM_L_Q, PMSM_R_M, PMSM_K_M, PMSM_W_VAL
    A = np.array([[-R_m / L_d, w * L_q / L_d], [-w * L_d / L_q, -R_m / L_q]])
    invB = np.array([[L_d, 0.0], [0.0, L_q]])
    f = np.array([[0.0], [-K_m * w / L_q]])
    Ce = D @ (invB @ A)
    g1 = 2.0 / np.sqrt(3) * PMSM_U_MAX
    g2 = 1.0 / np.sqrt(3) * PMSM_U_MAX
    invBf = invB @ f
    lge = -np.array([[g1], [g2], [g1]]) - D @ invBf
    uge = +np.array([[g1], [g2], [g1]]) - D @ invBf
    return Ce, lge.flatten(), uge.flatten()


def build(integrator_type, N):
    from bench_grid import set_common_options

    Ts = 250e-6
    Tf = 2 * Ts  # main: N = 2, FORMULATION = 1

    weight, weight_e, slack, input_reg = 1e-1, 1e-1, 1e3, 1e-2

    model = export_pmsm_model()
    nx, nu = model.x.rows(), model.u.rows()
    ny, ny_e = nx + nu, nx

    ocp = AcadosOcp()
    ocp.model = model

    Q = weight * np.eye(nx)
    Q_e = weight_e * Tf / N * np.eye(nx)
    R = input_reg * np.eye(nu)

    ocp.cost.W = scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = Q_e

    Vu = np.zeros((ny, nu))
    Vu[2, 0] = 1.0
    Vu[3, 1] = 1.0
    ocp.cost.Vu = Vu
    Vx = np.zeros((ny, nx))
    Vx[0, 0] = 1.0
    Vx[1, 1] = 1.0
    ocp.cost.Vx = Vx
    Vx_e = np.zeros((ny_e, nx))
    Vx_e[0, 0] = 1.0
    Vx_e[1, 1] = 1.0
    ocp.cost.Vx_e = Vx_e

    ocp.cost.yref = np.zeros((ny,))
    ocp.cost.yref_e = np.zeros((ny_e,))

    D, C, lg, ug = pmsm_constraints_DC()
    Ce, lge, uge = pmsm_terminal_constraints_DC()

    ocp.constraints.D = D
    ocp.constraints.C = C
    ocp.constraints.lg = lg
    ocp.constraints.ug = ug
    ocp.constraints.C_e = Ce
    ocp.constraints.lg_e = lge
    ocp.constraints.ug_e = uge

    ocp.cost.zl = slack * np.array([1.0])
    ocp.cost.Zl = np.zeros((1,))
    ocp.cost.zu = slack * np.array([1.0])
    ocp.cost.Zu = np.zeros((1,))
    ocp.cost.zl_e = slack * np.array([1.0])
    ocp.cost.Zl_e = np.zeros((1,))
    ocp.cost.zu_e = slack * np.array([1.0])
    ocp.cost.Zu_e = np.zeros((1,))
    ocp.cost.zl_0 = slack * np.array([1.0])
    ocp.cost.Zl_0 = np.zeros((1,))
    ocp.cost.zu_0 = slack * np.array([1.0])
    ocp.cost.Zu_0 = np.zeros((1,))

    lphi = np.array([0.0, -1e9])
    uphi = np.array([0.0, PMSM_U_MAX**2 / 3])
    ocp.constraints.lphi = lphi
    ocp.constraints.lphi_0 = lphi
    ocp.constraints.lphi_e = lphi
    ocp.constraints.uphi = uphi
    ocp.constraints.uphi_0 = uphi
    ocp.constraints.uphi_e = uphi
    ocp.constraints.idxsphi = np.array([0])
    ocp.constraints.idxsphi_0 = np.array([0])
    ocp.constraints.idxsphi_e = np.array([0])

    ocp.constraints.x0 = np.array([0.0, 0.0])

    ocp.parameter_values = np.array([PMSM_W_VAL, 0.0, 0.0, PMSM_TAU_DES])

    set_common_options(ocp, integrator_type, N, Tf, hessian="GAUSS_NEWTON")
    return ocp
