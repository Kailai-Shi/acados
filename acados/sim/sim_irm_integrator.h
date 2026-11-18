/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */


#ifndef ACADOS_SIM_SIM_IRM_INTEGRATOR_H_
#define ACADOS_SIM_SIM_IRM_INTEGRATOR_H_

#ifdef __cplusplus
extern "C" {
#endif

#include "acados/sim/sim_common.h"
#include "acados/utils/types.h"

#include "blasfeo_common.h"

typedef struct
{
    int nx;
    int nu;
    int nz;
    int np;
    int ny;

} sim_irm_dims;



typedef struct
{
    // implicit ode residual F(xdot, x, z, u); required by jac_reuse and log_residual
    external_function_generic *impl_ode_fun;
    // F & jac_x & jac_xdot & jac_u & jac_z; the assembly's one call per node
    external_function_generic *impl_ode_fun_jac_x_xdot_u_z;
    // hessian of lambda^T F w.r.t. (x, xdot, z, u); required by sens_hess
    external_function_generic *impl_ode_hess;

} irm_model;



typedef struct
{
    /* stage grid and quadrature rule on the reference interval [0,1].
     * Depend only on (ns, nq), so they are built once in memory_assign. */
    int ns_grid;        // ns the grid was built for (staleness check)
    int nq;             // number of quadrature nodes
    double *s_node;     // (ns+1) state nodes, s_node[0] = 0, s_node[ns] = 1
    double *q_node;     // (nq)   quadrature nodes in (0,1)
    double *q_weight;   // (nq)   quadrature weights, sum to 1

    /* Interpolation tableau. The trailing letter is the grid the row is evaluated on:
     * q = quadrature node, s = state node. The x basis L_j spans all ns+1 state nodes,
     * the z basis Lz_j only the ns nodes past the entry, and is never differentiated. */
    double *Eq;         // (nq x (ns+1)) row-major, Eq[q*(ns+1)+j] = L_j(q_node[q])
    double *Dq;         // (nq x (ns+1)) row-major, Dq[q*(ns+1)+j] = L_j'(q_node[q])
    double *Ez;         // (nq x ns)     row-major, Ez[q*ns+j]     = Lz_{j+1}(q_node[q])
    double *D_end;      // (ns+1)        D_end[j]  = L_j'(1),  for the xdot estimate
    double *Ez_0;       // (ns)          Ez_0[j]   = Lz_{j+1}(0), extrapolation for out->zn

    double *xdot;  // nx - guess for the state derivative, seeds the stage values
    double *z;     // nz - guess for the algebraic state, seeds the stage values

    sim_factorization_method factorization_method;  // the workspace layout depends on it (staleness check)

    /* stage export for post-solve evaluation: the converged nodal values on each
     * sub-step, in the field-major layout of Y */
    int export_stages;
    int irm_export_num_steps;
    int irm_export_ns;
    int irm_export_nx;
    int irm_export_nz;
    double *irm_export_xn_traj;  // num_steps * nx           sub-step entry state, node 0
    double *irm_export_Y_traj;   // num_steps * (nx+nz)*ns   converged nodal values

    double time_sim;
    double time_ad;
    double time_la;

    double res_sim;        // 2-norm of the weighted residual rq at the returned Y, max over the sub-steps
    double sim_step_norm;  // inf norm of the last Gauss-Newton step, max over the sub-steps

} sim_irm_memory;



typedef struct
{
    struct blasfeo_dvec *Y;      // (nY) stage unknowns (X_1..X_ns, Z_1..Z_ns), nY = ns*(nx+nz)
    struct blasfeo_dvec *dY;     // (nY) Gauss-Newton step
    struct blasfeo_dvec *xn;     // (nx) state at the start of the current step
    struct blasfeo_dvec *xt;     // (nx) interpolated state at a quadrature or state node
    struct blasfeo_dvec xtdot;   // (nx) interpolated derivative at a quadrature or state node
    struct blasfeo_dvec *zt;     // (nz) interpolated algebraic state at the same node
    struct blasfeo_dvec *rq;     // (nq*(nx+nz)) stacked residuals, block q scaled by sqrt(w_q)
    struct blasfeo_dvec *lambda;   // (nx+nu) adjoint state, seeded from S_adj
    struct blasfeo_dvec *lambdaY;  // (nY) w = L' mu, with H mu = -S' lambda_x

    /* the Gauss-Newton stage system; arrays over sub-steps when the backward sweep runs */
    struct blasfeo_dmat *Hmat;    // (nY, nY)      Cholesky factor of Jq'Jq, or L of Jq' = L Q (LQ)
    struct blasfeo_dmat *Jq;      // (nq*(nx+nz), nY)  stacked dr_q/dY, row block q scaled by sqrt(w_q)
    struct blasfeo_dmat Jqt;      // (nY, nq*(nx+nz))  Jq' of the current sub-step (CHOLESKY)
    struct blasfeo_dmat zero_nY;  // (nY, nY)  zeros, the C operand of dsyrk_dpotrf_ln (CHOLESKY)
    struct blasfeo_dmat Jqt_rq;   // (nY+nx+nu, nq*(nx+nz))  [Jq'; rq'] or [Jq'; drq_dxu'] of the current sub-step, overwritten by dgelqf (LQ)
    struct blasfeo_dmat *Qmat;    // (nY, nq*(nx+nz))  Q of Jq' = L Q, per sub-step only for sens_hess; not formed when nothing reads it (LQ)
    void *lq_work;                // dgelqf and dorglq workspace (LQ)

    struct blasfeo_dmat *df_dx;     // nq x (nx+nz, nx)  one per quadrature node
    struct blasfeo_dmat *df_dxdot;  // nq x (nx+nz, nx)
    struct blasfeo_dmat *df_du;     // nq x (nx+nz, nu)
    struct blasfeo_dmat df_dz;      // (nx+nz, nz)

    struct blasfeo_dmat *drq_dxu;  // (nq*(nx+nz), nx+nu)  d(rq)/d(xn,u) at fixed Y, row block q scaled by sqrt(w_q)
    struct blasfeo_dmat *dG_dxu;   // (nY, nx+nu)  L^-1 Jq' drq_dxu, which LQ gets as Q drq_dxu, w.r.t. this sub-step's own entry
    struct blasfeo_dmat *dY_dxu;   // (nY, nx+nu)  holds -dY/d(x0,u) after the solve, with sens_hess
    struct blasfeo_dmat dYend_dxu; // (nx+ns*nz, nx+nu)  the X_ns and Z rows of dY_dxu, solved alone without sens_hess
    struct blasfeo_dmat Hmat_end;  // (nx+ns*nz, nx+ns*nz)  L' on those rows, in the upper triangle
    struct blasfeo_dmat *S_forw;   // (nx, nx+nu)  one per sub-step boundary, num_steps+1

    /* the sub-step context the backward sweep has to restore */
    struct blasfeo_dvec *xn_traj;  // num_steps x (nx)  sub-step entry states
    struct blasfeo_dvec *Y_traj;   // num_steps x (nY)  converged stage values

    /* Hessian propagation. Hess holds only its upper triangle until the closing dtrtr_u,
     * and dxkzu_dw0 is d(x, xdot, z, u)/d(x0, u) at one quadrature node. */
    struct blasfeo_dmat Hess;           // (nx+nu, nx+nu)
    struct blasfeo_dmat f_hess;         // (2nx+nz+nu, 2nx+nz+nu) impl_ode_hess output
    struct blasfeo_dmat dxkzu_dw0;      // (2nx+nz+nu, nx+nu)
    struct blasfeo_dmat tmp_dxkzu_dw0;  // (2nx+nz+nu, nx+nu)

} sim_irm_workspace;


// dims
acados_size_t sim_irm_dims_calculate_size(void);
void *sim_irm_dims_assign(void *config_, void *raw_memory);
void sim_irm_dims_set(void *config_, void *dims_, const char *field, const int *value);
void sim_irm_dims_get(void *config_, void *dims_, const char *field, int *value);

// model
acados_size_t sim_irm_model_calculate_size(void *config, void *dims);
void *sim_irm_model_assign(void *config, void *dims, void *raw_memory);
int sim_irm_model_set(void *model, const char *field, void *value);

// opts
acados_size_t sim_irm_opts_calculate_size(void *config, void *dims);
void *sim_irm_opts_assign(void *config, void *dims, void *raw_memory);
void sim_irm_opts_initialize_default(void *config, void *dims, void *opts_);
void sim_irm_opts_update(void *config_, void *dims, void *opts_);
void sim_irm_opts_set(void *config_, void *opts_, const char *field, void *value);
void sim_irm_opts_get(void *config_, void *opts_, const char *field, void *value);

// memory
acados_size_t sim_irm_memory_calculate_size(void *config, void *dims, void *opts_);
void *sim_irm_memory_assign(void *config, void *dims, void *opts_, void *raw_memory);
int sim_irm_memory_set(void *config_, void *dims_, void *mem_, const char *field, void *value);
int sim_irm_memory_set_to_zero(void *config_, void *dims_, void *opts_, void *mem_);
void sim_irm_memory_get(void *config_, void *dims_, void *mem_, const char *field, void *value);

// workspace
acados_size_t sim_irm_workspace_calculate_size(void *config, void *dims, void *opts_);

size_t sim_irm_get_external_fun_workspace_requirement(void *config_, void *dims_, void *opts_,
                                                      void *model_);
void sim_irm_set_external_fun_workspaces(void *config_, void *dims_, void *opts_, void *model_,
                                         void *workspace_);

void sim_irm_config_initialize_default(void *config);

// main
int sim_irm(void *config, sim_in *in, sim_out *out, void *opts_, void *mem_, void *work_);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // ACADOS_SIM_SIM_IRM_INTEGRATOR_H_
