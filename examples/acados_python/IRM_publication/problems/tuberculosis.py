"""Two-strain tuberculosis treatment, Betts 3rd ed. Ex. 10.133 tb2s01 (Jung, Lenhart & Feng 2002),
parameters of Table 10.30, J* = 5152.07310. States (S, L1, I1, L2, I2, T) as in tb2sde.f."""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp

NAME = "tuberculosis treatment"
SOURCE = "Betts Ex. 10.133 tb2s01"
N_LADDER = (10, 14, 20, 28, 40)
TF = 5.0

BETA1, BETA2, MU, D1, D2 = 13.0, 13.0, 0.0143, 0.0, 0.0
K1, K2, R1, R2, P, Q = 0.5, 1.0, 2.0, 1.0, 0.4, 0.1
POP, BSTAR, B1, B2 = 30000.0, 0.029, 50.0, 500.0
LAMBDA = MU * POP
X0 = POP / 120.0 * np.array([76.0, 36.0, 4.0, 2.0, 1.0, 1.0])


def build(integrator_type, N):
    from bench_grid import set_common_options, implicit_model

    x = ca.SX.sym("x", 6)
    u = ca.SX.sym("u", 2)
    S, L1, I1, L2, I2, T = (x[i] for i in range(6))
    u1, u2 = u[0], u[1]
    f = ca.vertcat(
        LAMBDA - BETA1 * S * I1 / POP - BSTAR * S * I2 / POP - MU * S,
        BETA1 * S * I1 / POP - (MU + K1) * L1 - u1 * R1 * L1 + (1 - u2) * P * R2 * I1
        + BETA2 * T * I1 / POP - BSTAR * L1 * I2 / POP,
        K1 * L1 - (MU + D1) * I1 - R2 * I1,
        (1 - u2) * Q * R2 * I1 - (MU + K2) * L2 + BSTAR * (S + L1 + T) * I2 / POP,
        K2 * L2 - (MU + D2) * I2,
        u1 * R1 * L1 - MU * T + (1 - (1 - u2) * (P + Q)) * R2 * I1
        - BETA2 * T * I1 / POP - BSTAR * T * I2 / POP)

    ocp = AcadosOcp()
    ocp.model = implicit_model("tuberculosis", x, u, f)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = L2 + I2 + 0.5 * B1 * u1**2 + 0.5 * B2 * u2**2
    ocp.model.cost_expr_ext_cost_e = ca.SX.zeros(1)

    ocp.constraints.x0 = X0
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.lbu = np.array([0.05, 0.05])
    ocp.constraints.ubu = np.array([0.95, 0.95])

    set_common_options(ocp, integrator_type, N, TF)
    return ocp


def init(solver, N):
    from bench_grid import linear_guess

    linear_guess(solver, N, X0, X0, np.zeros(2), np.zeros(2))
