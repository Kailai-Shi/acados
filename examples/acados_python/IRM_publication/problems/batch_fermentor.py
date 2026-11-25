"""Fed-batch fermentor, ICLOCS2 exampleProblems/BatchFermentor (Cuthrell & Biegler 1989): maximise
x2(tf)*x4(tf) at tf = 126 with the file's feed penalty 1e-5*u^2."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp

NAME = "batch fermentor"
SOURCE = "ICLOCS2 BatchFermentor"
N_LADDER = (20, 28, 40, 57, 80)
TF = 126.0
X0 = np.array([1.5, 0.0, 0.0, 7.0])
X_MAX = np.array([40.0, 50.0, 25.0, 10.0])


def build(integrator_type, N):
    from bench_grid import set_common_options, implicit_model

    x = ca.SX.sym("x", 4)
    u = ca.SX.sym("u")
    x1, x2, x3, x4 = x[0], x[1], x[2], x[3]
    h1 = 0.11 * (x3 / (0.006 * x1 + x3))
    h2 = 0.0055 * (x3 / (0.0001 + x3 * (1 + 10 * x3)))
    f = ca.vertcat(h1 * x1 - u * (x1 / 500 / x4),
                   h2 * x1 - 0.01 * x2 - u * (x2 / 500 / x4),
                   -h1 * x1 / 0.47 - h2 * x1 / 1.2 - x1 * (0.029 * x3 / (0.0001 + x3))
                   + u / x4 * (1 - x3 / 500),
                   u / 500)

    ocp = AcadosOcp()
    ocp.model = implicit_model("batch_fermentor", x, ca.vertcat(u), f)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = 0.00001 * u**2
    ocp.model.cost_expr_ext_cost_e = -x2 * x4

    ocp.constraints.x0 = X0
    ocp.constraints.idxbx = np.arange(4)
    ocp.constraints.lbx = np.zeros(4)
    ocp.constraints.ubx = X_MAX
    ocp.constraints.idxbx_e = np.arange(4)
    ocp.constraints.lbx_e = np.zeros(4)
    ocp.constraints.ubx_e = X_MAX
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.lbu = np.array([0.0])
    ocp.constraints.ubu = np.array([50.0])

    set_common_options(ocp, integrator_type, N, TF)
    return ocp


def init(solver, N):
    from bench_grid import linear_guess

    linear_guess(solver, N, X0, [30.0, 8.5, 0.0, 10.0], [2.0], [10.0])
