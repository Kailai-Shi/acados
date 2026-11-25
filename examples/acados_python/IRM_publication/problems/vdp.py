"""Van der Pol, Maurer 2007 as in ICLOCS2's VanderPalOscillator (Neuenhofen's thesis, Sect. 9-3-2)."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp, AcadosModel

NAME = "Van der Pol"
SOURCE = "Maurer 2007, ICLOCS2"
N_LADDER = (20, 28, 40, 57, 80)


def build(integrator_type, N):
    from bench_grid import set_common_options

    Tf = 4.0

    x = ca.SX.sym("x", 2)
    u = ca.SX.sym("u")
    model = AcadosModel()
    model.x, model.u = x, u
    model.xdot = ca.SX.sym("xdot", 2)
    model.f_expl_expr = ca.vertcat(x[1], -x[0] + x[1] * (1.0 - x[0] ** 2) + u)
    model.f_impl_expr = model.xdot - model.f_expl_expr
    model.name = "van der pol"

    ocp = AcadosOcp()
    ocp.model = model

    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.W = np.eye(2)
    ocp.cost.W_e = np.zeros((2, 2))
    ocp.model.cost_y_expr = x
    ocp.model.cost_y_expr_e = x
    ocp.cost.yref = np.zeros(2)
    ocp.cost.yref_e = np.zeros(2)

    ocp.constraints.lbu = np.array([-1.0])
    ocp.constraints.ubu = np.array([1.0])
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.x0 = np.array([0.0, 1.0])

    set_common_options(ocp, integrator_type, N, Tf)
    return ocp
