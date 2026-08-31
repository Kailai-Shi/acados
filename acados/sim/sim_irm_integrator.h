/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * The 2-Clause BSD License
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.;
 */


/*
 * IRM -- integrated residual minimisation integrator.
 *
 * One step on [0, h] represents the differential state by a degree-ns polynomial
 * through the ns+1 state nodes {0} u {Gauss-Radau IIA nodes}, whose last node is 1,
 * so that x_next is a nodal value and no endpoint extrapolation is needed. The
 * algebraic state takes no pinned value at node 0 -- F carries xdot but no zdot, so
 * nothing requires z to be continuous -- and is a degree-(ns-1) polynomial through
 * the ns remaining nodes. The unknowns of one step are therefore
 *
 *     Y = ( X_1..X_ns , Z_1..Z_ns )  in R^(ns*(nx+nz)) ,   field-major,
 *
 * determined by minimising the quadrature approximation of the integrated squared
 * implicit-DAE residual,
 *
 *     R(Y; xi) = 1/2 sum_q w_q || F( xdot(tau_q), x(tau_q), z(tau_q), u ) ||^2 ,
 *
 * over nq > ns Gauss-Legendre nodes tau_q. Because the residual is over-sampled,
 * r* != 0 at the minimiser, so Y* satisfies neither r = 0 nor collocation.
 *
 * The stage solve above fixes x_next. The linearisation is taken from a different
 * map: the square collocation system F_i = F( xdot_p(d_i), X_i, Z_i, u, t_i ) = 0 at
 * the ns state nodes, differentiated at Y*. It is square because each node carries
 * nx+nz equations and the pair (X_i, Z_i) of nx+nz unknowns. That system is linear
 * in F, so both S_forw and S_hess need only first and second derivatives of F -- see
 * sim_irm_forw() and sim_irm_hess_accumulate(). It is an approximation, since
 * F_i(Y*) != 0, but it costs no second derivatives in the forward pass.
 *
 * Equations are indexed by node, ns blocks of height nx+nz; unknowns are indexed
 * field-major. Both interpolants collapse at a state node -- x(d_i) = X_i and
 * z(d_i) = Z_i -- so only xdot is ever reconstructed there, and it is the sole route
 * by which the entry state x_n reaches the collocation system.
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
    /* external functions -- the standard implicit set, no additional codegen */
    // implicit ode residual F(xdot, x, z, u)
    external_function_generic *impl_ode_fun;
    // F & jac_x & jac_xdot & jac_z
    external_function_generic *impl_ode_fun_jac_x_xdot_z;
    // jac_x & jac_xdot & jac_u & jac_z
    external_function_generic *impl_ode_jac_x_xdot_u_z;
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
    double *Ds;         // (ns x (ns+1)) row-major, Ds[i*(ns+1)+j] = L_j'(s_node[i+1]),
                        //                the differentiation matrix of the collocation system
    double *D_end;      // (ns+1)        D_end[j]  = L_j'(1),  for the xdot estimate
    double *Ez_0;       // (ns)          Ez_0[j]   = Lz_{j+1}(0), extrapolation for out->zn

    /* scratch used only while building the grid */
    double *tab_a;
    double *tab_b;
    void *tab_work;

    double *xdot;  // nx - guess for the state derivative, seeds the stage values
    double *z;     // nz - guess for the algebraic state, seeds the stage values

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

} sim_irm_memory;



typedef struct
{
    struct blasfeo_dvec *Y;      // (nY) stage unknowns (X_1..X_ns, Z_1..Z_ns), nY = ns*(nx+nz)
    struct blasfeo_dvec *dY;     // (nY) gradient, then Newton step
    struct blasfeo_dvec *xn;     // (nx) state at the start of the current step
    struct blasfeo_dvec *xt;     // (nx) interpolated state at a quadrature or state node
    struct blasfeo_dvec xtdot;   // (nx) interpolated derivative at a quadrature or state node
    struct blasfeo_dvec *zt;     // (nz) interpolated algebraic state at the same node
    struct blasfeo_dvec *rq;     // (nq*(nx+nz)) stacked residuals, block q scaled by sqrt(w_q)
    struct blasfeo_dvec *lambda;   // (nx+nu) adjoint state, seeded from S_adj
    struct blasfeo_dvec *lambdaY;  // (nY) adjoint of the collocation system; indexed by
                                   //      node, one (nx+nz) block per state node

    /* the Gauss-Newton stage system; used only inside the Newton loop */
    struct blasfeo_dmat *Hmat;   // (nY, nY)      J'WJ
    struct blasfeo_dmat *Jq;     // (nq*(nx+nz), nY)  stacked dr_q/dY, row block q scaled by sqrt(w_q)

    struct blasfeo_dmat df_dx;     // (nx+nz, nx)
    struct blasfeo_dmat df_dxdot;  // (nx+nz, nx)
    struct blasfeo_dmat df_du;     // (nx+nz, nu)
    struct blasfeo_dmat df_dz;     // (nx+nz, nz)

    /* the collocation system that carries the linearisation. A single reused matrix
     * when there is no backward sweep, an array over sub-steps when there is. */
    struct blasfeo_dmat *dF_dY;   // (nY, nY)     jacobian of F over Y, then its LU
    struct blasfeo_dmat *dF_dxu;  // (nY, nx+nu)  jacobian of F over the entry (xn, u)
    struct blasfeo_dmat *dY_dxu;  // (nY, nx+nu)  holds -dY/d(x0,u) after the solve
    struct blasfeo_dmat *S_forw;  // (nx, nx+nu)  one per sub-step boundary, num_steps+1
    int *ipiv;                    // (nY) pivots, times num_steps under the sweep

    /* the sub-step context the backward sweep has to restore */
    struct blasfeo_dvec *xn_traj;  // num_steps x (nx)  sub-step entry states
    struct blasfeo_dvec *Y_traj;   // num_steps x (nY)  converged stage values

    /* Hessian propagation. Hess holds only its upper triangle until the closing
     * dtrtr_u, and dxkzu_dw0 is d(x, xdot, z, u)/d(x0, u) at one state node. */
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
