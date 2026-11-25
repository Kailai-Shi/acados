"""Pendulum, Betts 3rd ed. Ex. 10.103 pndl01 (Buskens & Gerdts): the index-3 pendulum reduced to
index 1 with the beam force y5 algebraic, minimising the control energy, J* = 12.8738850. The
bound on y5 at tf goes through its algebraic equation, since acados has no z at the last node."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp, AcadosModel

NAME = "pendulum (index 1)"
SOURCE = "Betts Ex. 10.103 pndl01"
N_LADDER = (20, 28, 40, 57, 80)
TF = 3.0
G = 9.81
X0 = np.array([1.0, 0.0, 0.0, 0.0])


def build(integrator_type, N):
    from bench_grid import set_common_options

    y = ca.SX.sym("y", 4)
    ydot = ca.SX.sym("ydot", 4)
    y5 = ca.SX.sym("y5")
    u = ca.SX.sym("u")

    model = AcadosModel()
    model.x, model.xdot, model.z, model.u = y, ydot, y5, u
    model.f_impl_expr = ca.vertcat(
        ydot[0] - y[2],
        ydot[1] - y[3],
        ydot[2] - (-2.0 * y5 * y[0] + u * y[1]),
        ydot[3] - (-G - 2.0 * y5 * y[1] - u * y[0]),
        y[2]**2 + y[3]**2 - 2.0 * y5 - G * y[1])
    model.name = "pendulum_index1"

    ocp = AcadosOcp()
    ocp.model = model
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = u**2
    ocp.model.cost_expr_ext_cost_e = ca.SX.zeros(1)

    ocp.constraints.x0 = X0
    ocp.constraints.idxbx = np.arange(4)
    ocp.constraints.lbx = -5.0 * np.ones(4)
    ocp.constraints.ubx = 5.0 * np.ones(4)
    ocp.constraints.idxbx_e = np.arange(4)
    ocp.constraints.lbx_e = np.array([0.0, -5.0, 0.0, -5.0])
    ocp.constraints.ubx_e = np.array([0.0, 5.0, 0.0, 5.0])

    ocp.model.con_h_expr_0 = y5
    ocp.model.con_h_expr = y5
    ocp.model.con_h_expr_e = 0.5 * (y[2]**2 + y[3]**2 - G * y[1])
    for s in ("_0", "", "_e"):
        setattr(ocp.constraints, "lh" + s, np.array([-1.0]))
        setattr(ocp.constraints, "uh" + s, np.array([15.0]))

    set_common_options(ocp, integrator_type, N, TF)
    return ocp


def init(solver, N):
    from bench_grid import linear_guess

    linear_guess(solver, N, X0, np.zeros(4), [0.0], [0.0])
