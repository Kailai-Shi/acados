"""Chain of masses, acados chain_mass/main.py with get_chain_params' 5 masses (nx = 21). The start
state is an RK4 run (100 substeps per sample) of the example's u_init over 5 samples from rest."""

import numpy as np
import scipy.linalg
import casadi as ca
from acados_template import AcadosOcp

NAME = "chain of masses"
SOURCE = "acados chain_mass, 5 masses"
N_LADDER = (40, 57, 80, 113, 160)


def build(integrator_type, N):
    from bench_grid import set_common_options
    from export_disturbed_chain_mass_model import export_disturbed_chain_mass_model
    from utils import compute_steady_state

    n_mass, m, D_spring, L = 5, 0.033, 1.0, 0.033
    M = n_mass - 2
    Ts = 0.2
    Tf = 40 * Ts  # main: N = 40
    yPosWall = -0.05
    u_init = np.array([-1.0, 1.0, 1.0])

    model = export_disturbed_chain_mass_model(n_mass, m, D_spring, L)
    nx, nu = model.x.rows(), model.u.rows()
    nparam = 3 * M

    xEndRef = np.zeros((3, 1))
    xEndRef[0] = L * (M + 1) * 6
    xrest = compute_steady_state(n_mass, m, D_spring, L, np.zeros((3, 1)), xEndRef)

    f = ca.Function("f", [model.x, model.u, model.p], [model.f_expl_expr])
    x0 = xrest.reshape((nx,))
    p0 = np.zeros(nparam)
    n_sub = 100
    h = Ts / n_sub
    for _ in range(5 * n_sub):
        k1 = f(x0, u_init, p0)
        k2 = f(x0 + h / 2 * k1, u_init, p0)
        k3 = f(x0 + h / 2 * k2, u_init, p0)
        k4 = f(x0 + h * k3, u_init, p0)
        x0 = np.asarray(x0 + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)).flatten()

    ocp = AcadosOcp()
    ocp.model = model

    q_diag = np.ones((nx, 1))
    q_diag[3 * M : 3 * M + 3] = M + 1
    Q = 2 * np.diagflat(q_diag)
    R = 2 * np.diagflat(1e-2 * np.ones((nu, 1)))

    ocp.cost.cost_type = ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.W = scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = Q
    ocp.cost.Vx = np.vstack((np.eye(nx), np.zeros((nu, nx))))
    ocp.cost.Vu = np.vstack((np.zeros((nx, nu)), np.eye(nu)))
    ocp.cost.Vx_e = np.eye(nx)
    ocp.cost.yref = np.vstack((xrest, np.zeros((nu, 1)))).flatten()
    ocp.cost.yref_e = xrest.flatten()

    umax = np.ones((nu,))
    ocp.constraints.lbu = -umax
    ocp.constraints.ubu = umax
    ocp.constraints.idxbu = np.arange(nu)
    ocp.constraints.x0 = x0

    ocp.parameter_values = np.zeros((nparam,))

    nbx = M + 1
    Jbx = np.zeros((nbx, nx))
    for i in range(nbx):
        Jbx[i, 3 * i + 1] = 1.0
    ocp.constraints.Jbx = Jbx
    ocp.constraints.lbx = yPosWall * np.ones((nbx,))
    ocp.constraints.ubx = 1e9 * np.ones((nbx,))
    ocp.constraints.Jsbx = np.eye(nbx)
    ocp.cost.Zl = 1e3 * np.ones((nbx,))
    ocp.cost.Zu = 1e3 * np.ones((nbx,))
    ocp.cost.zl = np.ones((nbx,))
    ocp.cost.zu = np.ones((nbx,))

    set_common_options(ocp, integrator_type, N, Tf)
    return ocp
