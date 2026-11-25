"""Pendulum on cart, acados getting_started/minimal_example_ocp.py, with its Gauss-Newton Hessian
and merit backtracking."""

import numpy as np
import scipy.linalg
import casadi as ca
from acados_template import AcadosOcp

NAME = "pendulum on cart"
SOURCE = "acados pendulum_on_cart"
N_LADDER = (15, 21, 30, 42, 60)


def build(integrator_type, N):
    from bench_grid import set_common_options
    from pendulum_model import export_pendulum_ode_model

    model = export_pendulum_ode_model()
    nx, nu = model.x.rows(), model.u.rows()
    Tf = 1.0
    Fmax = 80

    ocp = AcadosOcp()
    ocp.model = model

    Q = 2 * np.diag([1e3, 1e3, 1e-2, 1e-2])
    R = 2 * np.diag([1e-2])

    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.W = scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = Q
    ocp.model.cost_y_expr = ca.vertcat(model.x, model.u)
    ocp.model.cost_y_expr_e = model.x
    ocp.cost.yref = np.zeros(nx + nu)
    ocp.cost.yref_e = np.zeros(nx)

    ocp.constraints.lbu = np.array([-Fmax])
    ocp.constraints.ubu = np.array([+Fmax])
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.x0 = np.array([0.0, np.pi, 0.0, 0.0])

    set_common_options(ocp, integrator_type, N, Tf, hessian="GAUSS_NEWTON",
                       globalization="MERIT_BACKTRACKING")
    return ocp
