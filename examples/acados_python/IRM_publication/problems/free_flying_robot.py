"""Free-flying robot, Betts 3rd ed. Ex. 10.43 ffrb01 (Sakawa 1999): each thrust split into a
nonnegative pair so that the fuel integral is linear, J* = 7.91014874, with the book's
u1 + u2 <= 1 and u3 + u4 <= 1 (not in ffrbin.f)."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp, ACADOS_INFTY

NAME = "free-flying robot"
SOURCE = "Betts Ex. 10.43 ffrb01"
N_LADDER = (20, 28, 40, 57, 80)
TF = 12.0
X0 = np.array([-10.0, -10.0, np.pi / 2, 0.0, 0.0, 0.0])
ALPHA = BETA = 0.2


def build(integrator_type, N):
    from bench_grid import set_common_options, implicit_model

    y = ca.SX.sym("y", 6)
    u = ca.SX.sym("u", 4)
    thrust = u[0] - u[1] + u[2] - u[3]
    f = ca.vertcat(y[3], y[4], y[5], thrust * ca.cos(y[2]), thrust * ca.sin(y[2]),
                   ALPHA * (u[0] - u[1]) - BETA * (u[2] - u[3]))

    ocp = AcadosOcp()
    ocp.model = implicit_model("free_flying_robot", y, u, f)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = ca.sum1(u)
    ocp.model.cost_expr_ext_cost_e = ca.SX.zeros(1)

    ocp.constraints.x0 = X0
    ocp.constraints.idxbx_e = np.arange(6)
    ocp.constraints.lbx_e = np.zeros(6)
    ocp.constraints.ubx_e = np.zeros(6)
    ocp.constraints.idxbu = np.arange(4)
    ocp.constraints.lbu = np.zeros(4)
    ocp.constraints.ubu = np.ones(4)
    ocp.constraints.C = np.zeros((2, 6))
    ocp.constraints.D = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    ocp.constraints.lg = -ACADOS_INFTY * np.ones(2)
    ocp.constraints.ug = np.ones(2)

    set_common_options(ocp, integrator_type, N, TF)
    ocp.solver_options.nlp_solver_type = "SQP_WITH_FEASIBLE_QP"
    return ocp


def init(solver, N):
    from bench_grid import linear_guess

    linear_guess(solver, N, X0, np.zeros(6), np.zeros(4), np.zeros(4))
