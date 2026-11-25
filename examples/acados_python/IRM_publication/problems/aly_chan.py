"""Aly-Chan totally singular problem, ICLOCS2 exampleProblems/Aly Chan (Aly & Chan 1973): x3 carries
the cost integral 0.5*(x2^2 - x1^2), minimised at tf = pi/2."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp

NAME = "Aly-Chan"
SOURCE = "ICLOCS2 AlyChan"
N_LADDER = (10, 14, 20, 28, 40)
TF = np.pi / 2
X0 = np.array([0.0, 1.0, 0.0])


def build(integrator_type, N):
    from bench_grid import set_common_options, implicit_model

    x = ca.SX.sym("x", 3)
    u = ca.SX.sym("u")

    ocp = AcadosOcp()
    ocp.model = implicit_model("aly_chan", x, ca.vertcat(u),
                               ca.vertcat(x[1], u, 0.5 * (x[1]**2 - x[0]**2)))
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = ca.SX.zeros(1)
    ocp.model.cost_expr_ext_cost_e = x[2]

    ocp.constraints.x0 = X0
    ocp.constraints.idxbx = np.arange(3)
    ocp.constraints.lbx = -2.0 * np.ones(3)
    ocp.constraints.ubx = 2.0 * np.ones(3)
    ocp.constraints.idxbx_e = np.arange(3)
    ocp.constraints.lbx_e = -2.0 * np.ones(3)
    ocp.constraints.ubx_e = 2.0 * np.ones(3)
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.lbu = np.array([-1.0])
    ocp.constraints.ubu = np.array([1.0])

    set_common_options(ocp, integrator_type, N, TF)
    return ocp


def init(solver, N):
    from bench_grid import linear_guess

    linear_guess(solver, N, X0, [1.0, 0.0, 0.0], [0.0], [0.0])
