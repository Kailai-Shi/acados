"""Container crane, Betts 3rd ed. Ex. 10.33 cran01 (Augustin & Maurer 2001): minimum control energy
with rho = 0.01, all states fixed at t = 0 and t = 9."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp

NAME = "container crane"
SOURCE = "Betts Ex. 10.33 cran01"
N_LADDER = (20, 28, 40, 57, 80)
TF = 9.0
X0 = np.array([0.0, 22.0, 0.0, 0.0, -1.0, 0.0])
XF = np.array([10.0, 14.0, 0.0, 2.5, 0.0, 0.0])
RHO = 0.01
C1, C2, C3, C4, C5 = 2.83374, -0.80865, 0.71265, 17.2656, 27.0756


def build(integrator_type, N):
    from bench_grid import set_common_options, implicit_model

    x = ca.SX.sym("x", 6)
    u = ca.SX.sym("u", 2)
    f = ca.vertcat(x[3], x[4], x[5], u[0] + C4 * x[2], u[1],
                   -(u[0] + C5 * x[2] + 2.0 * x[4] * x[5]) / x[1])

    ocp = AcadosOcp()
    ocp.model = implicit_model("container_crane", x, u, f)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = 0.5 * (x[2]**2 + x[5]**2 + RHO * (u[0]**2 + u[1]**2))
    ocp.model.cost_expr_ext_cost_e = ca.SX.zeros(1)

    ocp.constraints.x0 = X0
    ocp.constraints.idxbx = np.array([3, 4])
    ocp.constraints.lbx = np.array([-2.5, -1.0])
    ocp.constraints.ubx = np.array([2.5, 1.0])
    ocp.constraints.idxbx_e = np.arange(6)
    ocp.constraints.lbx_e = XF
    ocp.constraints.ubx_e = XF
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.lbu = np.array([-C1, C2])
    ocp.constraints.ubu = np.array([C1, C3])

    set_common_options(ocp, integrator_type, N, TF)
    return ocp


def init(solver, N):
    from bench_grid import linear_guess

    linear_guess(solver, N, X0, XF, np.zeros(2), np.zeros(2))
