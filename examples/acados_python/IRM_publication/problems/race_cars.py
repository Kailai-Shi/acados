"""Race car, acados race_cars/main.py with acados_settings_dev.py, on LMS_Track_smooth.txt instead of
the example's LMS_Track.txt."""

import numpy as np
import scipy.linalg
from acados_template import AcadosOcp, AcadosModel

NAME = "race car"
SOURCE = "acados race_cars"
N_LADDER = (40, 57, 80, 113, 160)


def build(integrator_type, N):
    from bench_grid import set_common_options
    from bicycle_model import bicycle_model

    Tf = 1.0
    model, constraint = bicycle_model("LMS_Track_smooth.txt")

    model_ac = AcadosModel()
    model_ac.f_impl_expr = model.f_impl_expr
    model_ac.f_expl_expr = model.f_expl_expr
    model_ac.x = model.x
    model_ac.xdot = model.xdot
    model_ac.u = model.u
    model_ac.z = model.z
    model_ac.p = model.p
    model_ac.name = model.name
    model_ac.con_h_expr = constraint.expr

    ocp = AcadosOcp()
    ocp.model = model_ac

    nx, nu = model.x.rows(), model.u.rows()
    ny, ny_e = nx + nu, nx
    nsbx = 1
    nsh = constraint.expr.shape[0]
    ns = nsh + nsbx

    Q = np.diag([1e-1, 1e-8, 1e-8, 1e-8, 1e-3, 5e-3])
    R = np.diag([1e-3, 5e-3])
    Qe = np.diag([5e0, 1e1, 1e-8, 1e-8, 5e-3, 2e-3])

    ocp.cost.cost_type = ocp.cost.cost_type_e = "LINEAR_LS"
    unscale = N / Tf
    ocp.cost.W = unscale * scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = Qe / unscale

    Vx = np.zeros((ny, nx))
    Vx[:nx, :nx] = np.eye(nx)
    ocp.cost.Vx = Vx
    Vu = np.zeros((ny, nu))
    Vu[6, 0] = 1.0
    Vu[7, 1] = 1.0
    ocp.cost.Vu = Vu
    Vx_e = np.zeros((ny_e, nx))
    Vx_e[:nx, :nx] = np.eye(nx)
    ocp.cost.Vx_e = Vx_e

    ocp.cost.zl = 100 * np.ones((ns,))
    ocp.cost.Zl = np.ones((ns,))
    ocp.cost.zu = 100 * np.ones((ns,))
    ocp.cost.Zu = np.ones((ns,))

    ocp.cost.yref = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    ocp.cost.yref_e = np.array([0, 0, 0, 0, 0, 0])

    ocp.constraints.lbx = np.array([-12])
    ocp.constraints.ubx = np.array([12])
    ocp.constraints.idxbx = np.array([1])
    ocp.constraints.lbu = np.array([model.dthrottle_min, model.ddelta_min])
    ocp.constraints.ubu = np.array([model.dthrottle_max, model.ddelta_max])
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.lsbx = np.zeros([nsbx])
    ocp.constraints.usbx = np.zeros([nsbx])
    ocp.constraints.idxsbx = np.array(range(nsbx))
    ocp.constraints.lh = np.array([constraint.along_min, constraint.alat_min,
                                   model.n_min, model.throttle_min, model.delta_min])
    ocp.constraints.uh = np.array([constraint.along_max, constraint.alat_max,
                                   model.n_max, model.throttle_max, model.delta_max])
    ocp.constraints.lsh = np.zeros(nsh)
    ocp.constraints.ush = np.zeros(nsh)
    ocp.constraints.idxsh = np.array(range(nsh))

    ocp.constraints.x0 = model.x0

    set_common_options(ocp, integrator_type, N, Tf)
    return ocp


def post(solver, N):
    """First closed-loop iteration of the example's main: progress ramp over the horizon."""
    s0 = -2.0
    sref = s0 + 3.0
    for j in range(N):
        solver.cost_set(j, "yref", np.array([s0 + (sref - s0) * j / N, 0, 0, 0, 0, 0, 0, 0]))
    solver.cost_set(N, "yref", np.array([sref, 0, 0, 0, 0, 0]))
