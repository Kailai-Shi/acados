"""CSTR, acados cstr: the OCP of main.py's NMPC over its 2.5 min horizon, started at
x0 = [0.05, 0.75, 0.5] xs."""

import numpy as np
import scipy.linalg
from acados_template import AcadosOcp

NAME = "stirred-tank reactor"
SOURCE = "acados cstr"
N_LADDER = (11, 16, 23, 32, 45)
NS = 4


def build(integrator_type, N):
    from bench_grid import set_common_options
    from cstr_model import CstrParameters, setup_cstr_model
    from setup_acados_ocp_solver import MpcCstrParameters

    params = CstrParameters()
    Tf = 10 * 0.25  # main: N_horizon = 10, dt_plant = 0.25

    model = setup_cstr_model(params)
    nx, nu = model.x.rows(), model.u.rows()
    xs, us = params.xs, params.us

    ocp = AcadosOcp()
    ocp.model = model
    ocp.parameter_values = np.array([params.F0])

    Q = np.diag(1.0 / xs**2)
    R = np.diag(1.0 / us**2)

    ocp.cost.cost_type = ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.W = scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = MpcCstrParameters(xs, us).P
    ocp.cost.Vx = np.vstack((np.eye(nx), np.zeros((nu, nx))))
    ocp.cost.Vu = np.vstack((np.zeros((nx, nu)), np.eye(nu)))
    ocp.cost.Vx_e = np.eye(nx)
    ocp.cost.yref = np.concatenate((xs, us))
    ocp.cost.yref_e = xs

    ocp.constraints.lbu = np.array([0.95, 0.85]) * us
    ocp.constraints.ubu = np.array([1.05, 1.15]) * us
    ocp.constraints.idxbu = np.arange(nu)
    ocp.constraints.x0 = np.array([0.05, 0.75, 0.5]) * xs

    set_common_options(ocp, integrator_type, N, Tf, max_iter=600)
    return ocp
