"""Orbit raising, Bryson & Ho, normalised: maximise r(tf) subject to vr(tf) = 0 and
vt(tf) = 1/sqrt(r(tf)). Coefficients are from memory of the source and have not been checked
against it."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp

NAME = "orbit raising"
SOURCE = "Bryson & Ho"
N_LADDER = (8, 11, 16, 23, 32)


def build(integrator_type, N):
    from bench_grid import set_common_options, implicit_model

    Tf = 3.32
    T, mdot = 0.1405, 0.0749

    r, vr, vt, m = ca.SX.sym("r"), ca.SX.sym("vr"), ca.SX.sym("vt"), ca.SX.sym("m")
    phi = ca.SX.sym("phi")
    x, u = ca.vertcat(r, vr, vt, m), ca.vertcat(phi)

    f = ca.vertcat(vr,
                   vt**2 / r - 1.0 / r**2 + T * ca.sin(phi) / m,
                   -vr * vt / r + T * ca.cos(phi) / m,
                   -mdot)

    ocp = AcadosOcp()
    ocp.model = implicit_model("orbit", x, u, f)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = ca.SX.zeros(1)
    ocp.model.cost_expr_ext_cost_e = -r
    ocp.constraints.x0 = np.array([1.0, 0.0, 1.0, 1.0])
    ocp.constraints.lbx_e = np.array([0.0])
    ocp.constraints.ubx_e = np.array([0.0])
    ocp.constraints.idxbx_e = np.array([1])
    ocp.model.con_h_expr_e = vt - 1.0 / ca.sqrt(r)
    ocp.constraints.lh_e = np.array([0.0])
    ocp.constraints.uh_e = np.array([0.0])

    set_common_options(ocp, integrator_type, N, Tf, globalization="MERIT_BACKTRACKING")
    return ocp
