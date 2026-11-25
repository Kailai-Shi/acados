"""Pendulum DAE, acados_matlab_octave/pendulum_dae/example_closed_loop.m: index 1, with the
accelerations and beam forces algebraic."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp, AcadosModel

NAME = "pendulum DAE"
SOURCE = "acados pendulum_dae"
N_LADDER = (25, 35, 50, 71, 100)


def build(integrator_type, N):
    from bench_grid import set_common_options

    m, g, I, length, Tf = 2.0, 9.81, 0.1, 5.0, 2.5

    xpos, ypos, alpha = ca.SX.sym("xpos"), ca.SX.sym("ypos"), ca.SX.sym("alpha")
    vx, vy, valpha = ca.SX.sym("vx"), ca.SX.sym("vy"), ca.SX.sym("valpha")
    ax, ay, aalpha = ca.SX.sym("ax"), ca.SX.sym("ay"), ca.SX.sym("aalpha")
    Fx, Fy = ca.SX.sym("Fx"), ca.SX.sym("Fy")
    u = ca.SX.sym("u")
    x = ca.vertcat(xpos, ypos, alpha, vx, vy, valpha)
    z = ca.vertcat(ax, ay, aalpha, Fx, Fy)
    xdot = ca.SX.sym("xdot", 6)

    model = AcadosModel()
    model.x, model.z, model.u, model.xdot = x, z, u, xdot
    model.f_impl_expr = ca.vertcat(
        xdot[0] - vx, xdot[1] - vy, xdot[2] - valpha,
        xdot[3] - ax, xdot[4] - ay, xdot[5] - aalpha,
        m * ax - Fx,
        m * ay + m * g - Fy,
        I * aalpha - u - Fx * ypos + Fy * xpos,
        ax + vy * valpha + ypos * aalpha,
        ay - vx * valpha - xpos * aalpha)
    model.name = "pendulum dae"

    ocp = AcadosOcp()
    ocp.model = model

    xtarget = np.array([0.0, length, np.pi, 0.0, 0.0, 0.0])
    ocp.cost.cost_type = ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.Vx = np.vstack([np.eye(6), np.zeros((1, 6))])
    ocp.cost.Vu = np.zeros((7, 1))
    ocp.cost.Vz = np.zeros((7, 5))
    ocp.cost.Vx_e = np.eye(6)
    ocp.cost.W = np.diag([1e3, 1e3, 1e3, 1.0, 1.0, 1.0, 1e2])
    ocp.cost.W_e = np.diag([1e3, 1e3, 1.0, 1.0, 1.0, 1e2])
    ocp.cost.yref = np.concatenate([xtarget, [0.0]])
    ocp.cost.yref_e = xtarget

    ocp.model.con_h_expr_0 = ax ** 2 + ay ** 2
    ocp.model.con_h_expr = ax ** 2 + ay ** 2
    ocp.constraints.lh_0 = np.array([0.0])
    ocp.constraints.uh_0 = np.array([200.0])
    ocp.constraints.lh = np.array([0.0])
    ocp.constraints.uh = np.array([200.0])

    ocp.constraints.lbu = np.array([-80.0])
    ocp.constraints.ubu = np.array([80.0])
    ocp.constraints.idxbu = np.array([0])
    alpha0 = -0.01
    ocp.constraints.x0 = np.array([length * np.sin(alpha0), -length * np.cos(alpha0),
                                   alpha0, 0.0, 0.0, 0.0])

    set_common_options(ocp, integrator_type, N, Tf)
    return ocp
