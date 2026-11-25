"""RSM, acados rsm_example/main.py: DAE with the currents algebraic (nz = 2), under the ellipsoidal
and hexagon input constraints."""

import numpy as np
import scipy.linalg
import casadi as ca
from acados_template import AcadosOcp, AcadosModel

NAME = "reluctance machine"
SOURCE = "acados rsm_example"
N_LADDER = (4, 6, 8, 11, 16)
NS = 3

RSM_RS = 0.4
RSM_UMAX = 2.0 / 3.0 * 580
RSM_W_VAL = 300.0
RSM_ID_REF = -20.0
RSM_IQ_REF = 20.0


def rsm_psi_d(x, y, exp=np.exp, atan=np.arctan):
    return x * (-4.215858085639979e-3) + \
        exp(y**2 * (-8.413493151721978e-5)) * atan(x * 1.416834085282644e-1) * 8.834738694115108e-1


def rsm_psi_q(x, y, exp=np.exp, atan=np.arctan):
    return y * 1.04488335702649e-2 + \
        exp(x**2 * (-1.0 / 7.2e1)) * atan(y) * 6.649036351062812e-2


def export_rsm_model():
    psi_d = ca.SX.sym("psi_d")
    psi_q = ca.SX.sym("psi_q")
    x = ca.vertcat(psi_d, psi_q)

    u_d = ca.SX.sym("u_d")
    u_q = ca.SX.sym("u_q")
    u = ca.vertcat(u_d, u_q)

    i_d = ca.SX.sym("i_d")
    i_q = ca.SX.sym("i_q")
    z = ca.vertcat(i_d, i_q)

    psi_d_dot = ca.SX.sym("psi_d_dot")
    psi_q_dot = ca.SX.sym("psi_q_dot")
    xdot = ca.vertcat(psi_d_dot, psi_q_dot)

    w = ca.SX.sym("w")
    dist_d = ca.SX.sym("dist_d")
    dist_q = ca.SX.sym("dist_q")
    p = ca.vertcat(w, dist_d, dist_q)

    Psi = ca.vertcat(rsm_psi_d(i_d, i_q, ca.exp, ca.atan), rsm_psi_q(i_d, i_q, ca.exp, ca.atan))

    f_impl = ca.vertcat(psi_d_dot - u_d + RSM_RS * i_d - w * psi_q - dist_d,
                        psi_q_dot - u_q + RSM_RS * i_q + w * psi_d - dist_q,
                        psi_d - Psi[0],
                        psi_q - Psi[1])

    model = AcadosModel()
    model.f_impl_expr = f_impl
    model.x = x
    model.xdot = xdot
    model.u = u
    model.z = z
    model.p = p
    model.name = "rsm"

    r = ca.SX.sym("r", 2, 1)
    model.con_phi_expr = r[0]**2 + r[1]**2
    model.con_r_expr = ca.vertcat(u_d, u_q)
    model.con_r_in_phi = r
    model.con_phi_expr_0 = model.con_phi_expr
    model.con_r_expr_0 = model.con_r_expr
    model.con_r_in_phi_0 = model.con_r_in_phi

    return model


def build(integrator_type, N):
    from bench_grid import set_common_options

    Ts = 0.0008
    Tf = 2 * Ts  # main: N = 2

    model = export_rsm_model()
    nx, nu, nz = model.x.rows(), model.u.rows(), model.z.rows()
    ny, ny_e = nx + nu, nx

    ocp = AcadosOcp()
    ocp.model = model

    Q = np.diag([5e2, 5e2])
    R = np.diag([1e-4, 1e-4])
    ocp.cost.W = scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = np.diag([1e-3, 1e-3])

    Vx = np.zeros((ny, nx))
    Vx[:nx, :nx] = np.eye(nx)
    ocp.cost.Vx = Vx
    Vu = np.zeros((ny, nu))
    Vu[2, 0] = 1.0
    Vu[3, 1] = 1.0
    ocp.cost.Vu = Vu
    ocp.cost.Vz = np.zeros((ny, nz))
    Vx_e = np.zeros((ny_e, nx))
    Vx_e[:nx, :nx] = np.eye(nx)
    ocp.cost.Vx_e = Vx_e

    psi_d_ref = rsm_psi_d(RSM_ID_REF, RSM_IQ_REF)
    psi_q_ref = rsm_psi_q(RSM_ID_REF, RSM_IQ_REF)
    u_d_ref = RSM_RS * RSM_ID_REF - RSM_W_VAL * psi_q_ref
    u_q_ref = RSM_RS * RSM_IQ_REF + RSM_W_VAL * psi_d_ref
    y_ref = np.array([psi_d_ref, psi_q_ref, u_d_ref, u_q_ref])
    ocp.cost.yref = y_ref
    ocp.cost.yref_e = y_ref[:ny_e]

    ocp.constraints.x0 = np.array([0.0, 0.0])

    q2 = RSM_UMAX * np.sin(np.pi / 3)
    ocp.constraints.idxbu = np.array([1])
    ocp.constraints.lbu = np.array([-q2])
    ocp.constraints.ubu = np.array([+q2])

    x1, y1 = RSM_UMAX, 0.0
    x2, y2 = RSM_UMAX * np.cos(np.pi / 3), RSM_UMAX * np.sin(np.pi / 3)
    q1 = -(y2 - y1 / x1 * x2) / (1 - x2 / x1)
    m1 = -(y1 + q1) / x1

    eps = 1e-3
    ocp.constraints.lphi = np.array([-1.0e8])
    ocp.constraints.uphi = (1 - eps) * np.array([(RSM_UMAX * np.sqrt(3) / 2) ** 2])
    ocp.constraints.lphi_0 = ocp.constraints.lphi
    ocp.constraints.uphi_0 = ocp.constraints.uphi

    ocp.constraints.D = np.array([[m1, 1], [-m1, 1]])
    ocp.constraints.C = np.zeros((nx, nx))
    ocp.constraints.ug = np.array([-q1, -q1])
    ocp.constraints.lg = np.array([+q1, +q1])

    ocp.parameter_values = np.array([RSM_W_VAL, 0.0, 0.0])

    set_common_options(ocp, integrator_type, N, Tf, hessian="GAUSS_NEWTON")
    return ocp
