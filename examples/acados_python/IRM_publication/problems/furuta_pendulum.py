"""Furuta pendulum, acados furuta_pendulum: the OCP of furuta_common.setup_ocp_solver on a uniform
grid."""

import numpy as np
import scipy.linalg
import casadi as ca
from acados_template import AcadosOcp

NAME = "Furuta pendulum"
SOURCE = "acados furuta_pendulum"
N_LADDER = (11, 16, 23, 32, 45)


def build(integrator_type, N):
    from bench_grid import set_common_options
    from furuta_common import get_furuta_model

    model = get_furuta_model()
    nx, nu = model.x.rows(), model.u.rows()
    Tf = 0.35
    umax = 0.45

    ocp = AcadosOcp()
    ocp.model = model

    Q = np.diag([50.0, 500.0, 1.0, 1.0])
    R = np.diag([1e3])

    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.W = scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = Q
    ocp.model.cost_y_expr = ca.vertcat(model.x, model.u)
    ocp.model.cost_y_expr_e = model.x
    ocp.cost.yref = np.zeros(nx + nu)
    ocp.cost.yref_e = np.zeros(nx)

    ocp.constraints.lbu = np.array([-umax])
    ocp.constraints.ubu = np.array([+umax])
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.x0 = np.array([0.0, np.pi, 0.0, 0.0])

    set_common_options(ocp, integrator_type, N, Tf)
    return ocp
