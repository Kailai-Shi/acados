/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */


#include "acados/sim/sim_irm_integrator.h"

// standard
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// acados
#include "acados/utils/mem.h"
#include "acados/utils/print.h"
#include "acados/utils/math.h"

#include "acados/sim/sim_common.h"
#include "acados/sim/sim_collocation_utils.h"

#include "blasfeo_d_aux.h"
#include "blasfeo_d_blas.h"
#include "blasfeo_common.h"


/************************************************
 * dims
 ************************************************/

acados_size_t sim_irm_dims_calculate_size(void)
{
    acados_size_t size = sizeof(sim_irm_dims);

    return size;
}



void *sim_irm_dims_assign(void *config_, void *raw_memory)
{
    char *c_ptr = raw_memory;

    sim_irm_dims *dims = (sim_irm_dims *) c_ptr;
    c_ptr += sizeof(sim_irm_dims);

    dims->nx = 0;
    dims->nu = 0;
    dims->nz = 0;
    dims->ny = 0;
    dims->np = 0;

    assert((char *) raw_memory + sim_irm_dims_calculate_size() >= c_ptr);

    return dims;
}



void sim_irm_dims_set(void *config_, void *dims_, const char *field, const int *value)
{
    sim_irm_dims *dims = dims_;

    if (!strcmp(field, "nx"))
    {
        dims->nx = *value;
    }
    else if (!strcmp(field, "nu"))
    {
        dims->nu = *value;
    }
    else if (!strcmp(field, "nz"))
    {
        dims->nz = *value;
    }
    else if (!strcmp(field, "ny"))
    {
        dims->ny = *value;
    }
    else if (!strcmp(field, "np"))
    {
        dims->np = *value;
    }
    else if (!strcmp(field, "np_global"))
    {
        // np_global dimension not needed
    }
    else
    {
        printf("\nerror: sim_irm_dims_set: field not available: %s\n", field);
        exit(1);
    }
}



void sim_irm_dims_get(void *config_, void *dims_, const char *field, int *value)
{
    sim_irm_dims *dims = dims_;

    if (!strcmp(field, "nx"))
    {
        *value = dims->nx;
    }
    else if (!strcmp(field, "nu"))
    {
        *value = dims->nu;
    }
    else if (!strcmp(field, "nz"))
    {
        *value = dims->nz;
    }
    else if (!strcmp(field, "np"))
    {
        *value = dims->np;
    }
    else
    {
        printf("\nerror: sim_irm_dims_get: field not available: %s\n", field);
        exit(1);
    }
}



/************************************************
 * model
 ************************************************/

acados_size_t sim_irm_model_calculate_size(void *config, void *dims)
{
    acados_size_t size = 0;

    size += sizeof(irm_model);

    return size;
}



void *sim_irm_model_assign(void *config, void *dims, void *raw_memory)
{
    char *c_ptr = (char *) raw_memory;

    irm_model *model = (irm_model *) c_ptr;
    c_ptr += sizeof(irm_model);

    model->impl_ode_fun = NULL;
    model->impl_ode_fun_jac_x_xdot_u_z = NULL;
    model->impl_ode_hess = NULL;

    assert((char *) raw_memory + sim_irm_model_calculate_size(config, dims) >= c_ptr);

    return model;
}



int sim_irm_model_set(void *model_, const char *field, void *value)
{
    irm_model *model = model_;

    if (!strcmp(field, "impl_ode_fun") || !strcmp(field, "impl_dae_fun"))
    {
        model->impl_ode_fun = value;
    }
    else if (!strcmp(field, "impl_ode_fun_jac_x_xdot_u_z") || !strcmp(field, "impl_dae_fun_jac_x_xdot_u_z"))
    {
        model->impl_ode_fun_jac_x_xdot_u_z = value;
    }
    else if (!strcmp(field, "impl_dae_jac_p"))
    {
        printf("\nerror: sim_irm_model_set: IRM does not support parameter sensitivities.\n");
        exit(1);
    }
    else if (!strcmp(field, "impl_ode_hes") || !strcmp(field, "impl_ode_hess") || !strcmp(field, "impl_dae_hess"))
    {
        model->impl_ode_hess = value;
    }
    else
    {
        printf("\nerror: sim_irm_model_set: wrong field: %s\n", field);
        exit(1);
    }

    return ACADOS_SUCCESS;
}



/************************************************
 * opts
 ************************************************/

acados_size_t sim_irm_opts_calculate_size(void *config_, void *dims)
{
    int ns_max = NS_MAX;

    acados_size_t size = 0;

    size += sizeof(sim_opts);

    size += ns_max * ns_max * sizeof(double);  // A_mat
    size += ns_max * sizeof(double);           // b_vec
    size += ns_max * sizeof(double);           // c_vec

    size += butcher_tableau_work_calculate_size(ns_max);

    make_int_multiple_of(8, &size);
    size += 1 * 8;

    return size;
}

void *sim_irm_opts_assign(void *config_, void *dims, void *raw_memory)
{
    int ns_max = NS_MAX;

    char *c_ptr = (char *) raw_memory;

    sim_opts *opts = (sim_opts *) c_ptr;
    c_ptr += sizeof(sim_opts);

    align_char_to(8, &c_ptr);

    opts->work = c_ptr;
    c_ptr += butcher_tableau_work_calculate_size(ns_max);

    assign_and_advance_double(ns_max * ns_max, &opts->A_mat, &c_ptr);
    assign_and_advance_double(ns_max, &opts->b_vec, &c_ptr);
    assign_and_advance_double(ns_max, &opts->c_vec, &c_ptr);

    assert((char *) raw_memory + sim_irm_opts_calculate_size(config_, dims) >= c_ptr);

    return (void *) opts;
}



void sim_irm_opts_initialize_default(void *config_, void *dims_, void *opts_)
{
    sim_irm_dims *dims = (sim_irm_dims *) dims_;
    sim_opts *opts = opts_;

    opts->newton_iter = 3;
    opts->num_steps = 1;
    opts->num_forw_sens = dims->nx + dims->nu;
    opts->sens_forw = true;
    opts->sens_forw_p = false;
    opts->sens_adj = false;
    opts->sens_hess = false;
    opts->jac_reuse = false;
    opts->exact_z_output = false;
    opts->ns = 3;
    opts->num_quads = 4;
    opts->factorization_method = CHOLESKY;
    opts->collocation_type = GAUSS_RADAU_IIA;
    opts->newton_tol = 1e-8;
    opts->cost_computation = false;
    opts->export_stages = false;
    opts->log_residual = false;

    if (dims->nz > 0)
    {
        opts->output_z = true;
        opts->sens_algebraic = true;
    }
    else
    {
        opts->output_z = false;
        opts->sens_algebraic = false;
    }

    assert(opts->ns <= NS_MAX && "ns > NS_MAX!");

    return;
}



void sim_irm_opts_update(void *config_, void *dims, void *opts_)
{
    assert(((sim_opts *) opts_)->ns <= NS_MAX && "ns > NS_MAX!");

    return;
}



void sim_irm_opts_set(void *config_, void *opts_, const char *field, void *value)
{
    sim_opts *opts = (sim_opts *) opts_;
    sim_opts_set_(opts, field, value);
}



void sim_irm_opts_get(void *config_, void *opts_, const char *field, void *value)
{
    sim_opts *opts = (sim_opts *) opts_;
    sim_opts_get_(config_, opts, field, value);
}



/************************************************
 * Lagrange basis on the reference interval
 ************************************************/

/* Values and first derivatives of the Lagrange basis of the n nodes d[] at the
 * point t. Never divides by (t - d[m]), so a t coinciding with a node is fine. */
/* Lagrange basis of the n nodes d, evaluated at t. Either output may be NULL when it
 * is not wanted; dL is then not computed at all. */
static void sim_irm_lagrange_eval(int n, const double *d, double t, double *L, double *dL)
{
    for (int j = 0; j < n; j++)
    {
        if (L != NULL)
        {
            double lj = 1.0;
            for (int m = 0; m < n; m++)
            {
                if (m != j)
                    lj *= (t - d[m]) / (d[j] - d[m]);
            }
            L[j] = lj;
        }

        if (dL != NULL)
        {
            double s = 0.0;
            for (int k = 0; k < n; k++)
            {
                if (k == j)
                    continue;
                double p = 1.0 / (d[j] - d[k]);
                for (int m = 0; m < n; m++)
                {
                    if (m != j && m != k)
                        p *= (t - d[m]) / (d[j] - d[m]);
                }
                s += p;
            }
            dL[j] = s;
        }
    }
}



/* Build the state grid, the quadrature rule and the interpolation/differentiation
 * matrices. Everything lives on [0,1] and depends only on (ns, nq). */
static void sim_irm_setup_grid(sim_opts *opts, sim_irm_memory *mem)
{
    int ns = opts->ns;
    int nq = mem->nq;
    int nn = ns + 1;

    // state nodes: 0 together with the ns Gauss-Radau IIA nodes, the last of which is 1
    if (opts->collocation_type != GAUSS_RADAU_IIA)
    {
        printf("sim_irm: collocation_type only supports GAUSS_RADAU_IIA\n");
        exit(1);
    }
    // opts->A_mat, b_vec and work are NS_MAX-sized scratch here: only the nodes and
    // weights are kept, in s_node, q_node and q_weight
    if (nq > NS_MAX)
    {
        printf("sim_irm: num_quads = %d exceeds NS_MAX = %d\n", nq, NS_MAX);
        exit(1);
    }
    calculate_butcher_tableau(ns, opts->collocation_type, &mem->s_node[1], opts->b_vec, opts->A_mat, opts->work);
    mem->s_node[0] = 0.0;

    // quadrature: nq Gauss-Legendre nodes on (0,1); the Butcher b-weights of a
    // Gauss-Legendre tableau are exactly the Gauss-Legendre quadrature weights
    calculate_butcher_tableau(nq, GAUSS_LEGENDRE, mem->q_node, mem->q_weight, opts->A_mat, opts->work);

    for (int q = 0; q < nq; q++)
    {
        // x and xdot at the quadrature node
        sim_irm_lagrange_eval(nn, mem->s_node, mem->q_node[q],
                              mem->Eq + q * nn, mem->Dq + q * nn);
        // z at the quadrature node
        sim_irm_lagrange_eval(ns, mem->s_node + 1, mem->q_node[q],
                              mem->Ez + q * ns, NULL);
    }

    // xdot at the right endpoint, to seed the next step's stage values
    sim_irm_lagrange_eval(nn, mem->s_node, 1.0, NULL, mem->D_end);

    // z at the entry node, which lies outside its own basis
    sim_irm_lagrange_eval(ns, mem->s_node + 1, 0.0, mem->Ez_0, NULL);

    mem->ns_grid = ns;

    return;
}



/************************************************
 * memory
 ************************************************/

acados_size_t sim_irm_memory_calculate_size(void *config, void *dims_, void *opts_)
{
    sim_irm_dims *dims = (sim_irm_dims *) dims_;
    sim_opts *opts = opts_;

    int nx = dims->nx;
    int nz = dims->nz;
    int ns = opts->ns;
    int nq = opts->num_quads;
    int nn = ns + 1;

    acados_size_t size = sizeof(sim_irm_memory);

    size += nx * sizeof(double);  // xdot
    size += nz * sizeof(double);  // z

    if (opts->export_stages)
    {
        size += opts->num_steps * nx * sizeof(double);              // irm_export_xn_traj
        size += opts->num_steps * (nx + nz) * ns * sizeof(double);  // irm_export_Y_traj
    }

    size += nn * sizeof(double);          // s_node
    size += nq * sizeof(double);          // q_node
    size += nq * sizeof(double);          // q_weight
    size += 2 * nq * nn * sizeof(double); // Eq, Dq
    size += nq * ns * sizeof(double);     // Ez
    size += nn * sizeof(double);          // D_end
    size += ns * sizeof(double);          // Ez_0

    size += 2 * 8;
    make_int_multiple_of(8, &size);

    return size;
}



void *sim_irm_memory_assign(void *config, void *dims_, void *opts_, void *raw_memory)
{
    char *c_ptr = (char *) raw_memory;

    sim_irm_dims *dims = (sim_irm_dims *) dims_;
    sim_opts *opts = opts_;

    int nx = dims->nx;
    int nz = dims->nz;
    int ns = opts->ns;
    int nq = opts->num_quads;
    int nn = ns + 1;

    sim_irm_memory *mem = (sim_irm_memory *) c_ptr;
    c_ptr += sizeof(sim_irm_memory);

    align_char_to(8, &c_ptr);

    mem->nq = nq;
    mem->factorization_method = opts->factorization_method;
    mem->ns_grid = -1;

    assign_and_advance_double(nz, &mem->z, &c_ptr);
    assign_and_advance_double(nx, &mem->xdot, &c_ptr);

    mem->export_stages = opts->export_stages;
    mem->irm_export_num_steps = opts->num_steps;
    mem->irm_export_ns = ns;
    mem->irm_export_nx = nx;
    mem->irm_export_nz = nz;
    mem->irm_export_xn_traj = NULL;
    mem->irm_export_Y_traj = NULL;
    if (opts->export_stages)
    {
        assign_and_advance_double(opts->num_steps * nx,
                                  &mem->irm_export_xn_traj, &c_ptr);
        assign_and_advance_double(opts->num_steps * (nx + nz) * ns,
                                  &mem->irm_export_Y_traj, &c_ptr);
    }

    assign_and_advance_double(nn, &mem->s_node, &c_ptr);
    assign_and_advance_double(nq, &mem->q_node, &c_ptr);
    assign_and_advance_double(nq, &mem->q_weight, &c_ptr);
    assign_and_advance_double(nq * nn, &mem->Eq, &c_ptr);
    assign_and_advance_double(nq * nn, &mem->Dq, &c_ptr);
    assign_and_advance_double(nq * ns, &mem->Ez, &c_ptr);
    assign_and_advance_double(nn, &mem->D_end, &c_ptr);
    assign_and_advance_double(ns, &mem->Ez_0, &c_ptr);

    for (int ii = 0; ii < nx; ii++)
        mem->xdot[ii] = 0.0;
    for (int ii = 0; ii < nz; ii++)
        mem->z[ii] = 0.0;
    if (opts->export_stages)
    {
        for (int ii = 0; ii < opts->num_steps * nx; ii++)
            mem->irm_export_xn_traj[ii] = 0.0;
        for (int ii = 0; ii < opts->num_steps * (nx + nz) * ns; ii++)
            mem->irm_export_Y_traj[ii] = 0.0;
    }

    sim_irm_setup_grid(opts, mem);

    assert((char *) raw_memory + sim_irm_memory_calculate_size(config, dims_, opts_) >= c_ptr);

    return mem;
}



int sim_irm_memory_set(void *config_, void *dims_, void *mem_, const char *field, void *value)
{
    sim_config *config = config_;
    sim_irm_memory *mem = (sim_irm_memory *) mem_;

    if (!strcmp(field, "xdot"))
    {
        int nx;
        config->dims_get(config_, dims_, "nx", &nx);
        double *xdot = value;
        for (int ii = 0; ii < nx; ii++)
            mem->xdot[ii] = xdot[ii];
    }
    else if (!strcmp(field, "z"))
    {
        int nz;
        config->dims_get(config_, dims_, "nz", &nz);
        double *z = value;
        for (int ii = 0; ii < nz; ii++)
            mem->z[ii] = z[ii];
    }
    else if (!strcmp(field, "guesses_blasfeo"))
    {
        int nx, nz;
        config->dims_get(config_, dims_, "nx", &nx);
        config->dims_get(config_, dims_, "nz", &nz);

        struct blasfeo_dvec *sim_guess = (struct blasfeo_dvec *) value;
        blasfeo_unpack_dvec(nx, sim_guess, 0, mem->xdot, 1);
        blasfeo_unpack_dvec(nz, sim_guess, nx, mem->z, 1);
    }
    else
    {
        printf("sim_irm_memory_set: field %s is not supported!\n", field);
        exit(1);
    }

    return ACADOS_SUCCESS;
}



int sim_irm_memory_set_to_zero(void *config_, void *dims_, void *opts_, void *mem_)
{
    sim_config *config = config_;
    sim_irm_memory *mem = (sim_irm_memory *) mem_;

    int nx, nz;
    config->dims_get(config_, dims_, "nz", &nz);
    config->dims_get(config_, dims_, "nx", &nx);

    for (int ii = 0; ii < nz; ii++)
        mem->z[ii] = 0.0;
    for (int ii = 0; ii < nx; ii++)
        mem->xdot[ii] = 0.0;

    return ACADOS_SUCCESS;
}



void sim_irm_memory_get(void *config_, void *dims_, void *mem_, const char *field, void *value)
{
    sim_irm_memory *mem = mem_;

    if (!strcmp(field, "time_sim"))
    {
        double *ptr = value;
        *ptr = mem->time_sim;
    }
    else if (!strcmp(field, "time_sim_ad"))
    {
        double *ptr = value;
        *ptr = mem->time_ad;
    }
    else if (!strcmp(field, "time_sim_la"))
    {
        double *ptr = value;
        *ptr = mem->time_la;
    }
    else if (!strcmp(field, "res_sim"))
    {
        double *ptr = value;
        *ptr = mem->res_sim;
    }
    else if (!strcmp(field, "sim_step_norm"))
    {
        double *ptr = value;
        *ptr = mem->sim_step_norm;
    }
    else
    {
        printf("sim_irm_memory_get field %s is not supported!\n", field);
        exit(1);
    }
}



/************************************************
 * workspace
 ************************************************/

static int sim_irm_lq_work_size(int nY, int nxu, int nqy)
{
    int size = blasfeo_dgelqf_worksize(nY + 1, nqy);
    int tmp = blasfeo_dgelqf_worksize(nY + nxu, nqy);
    size = tmp > size ? tmp : size;
    tmp = blasfeo_dorglq_worksize(nY, nqy, nY);
    return tmp > size ? tmp : size;
}



acados_size_t sim_irm_workspace_calculate_size(void *config_, void *dims_, void *opts_)
{
    sim_irm_dims *dims = (sim_irm_dims *) dims_;
    sim_opts *opts = opts_;

    int ns = opts->ns;
    int nx = dims->nx;
    int nu = dims->nu;
    int nz = dims->nz;
    int nq = opts->num_quads;

    int ny = nx + nz;
    int nY = ns * ny;
    int nxu = nx + nu;
    int nh = 2 * nx + nz + nu;
    int nend = nx + ns * nz;

    int with_adj = (opts->sens_adj || opts->sens_hess);
    int num_steps = opts->num_steps;
    int lq = (opts->factorization_method == LQ);

    /* the stage system and its solves are kept per sub-step when the backward sweep runs */
    int num_jac = (with_adj && !opts->jac_reuse) ? num_steps : 1;
    int num_sys = with_adj ? num_steps : 1;
    int num_forw = with_adj ? num_steps + 1 : 1;
    // LQ: only the Hessian spread reads Q after its sub-step
    int num_q = (opts->sens_hess && !opts->jac_reuse) ? num_steps : 1;

    acados_size_t size = sizeof(sim_irm_workspace);

    /* blasfeo structs */
    size += 8 * sizeof(struct blasfeo_dvec);  // Y, dY, xn, xt, zt, rq, lambda, lambdaY
    size += (2 * num_jac + 2 * num_sys + num_forw + 1) * sizeof(struct blasfeo_dmat);  // Hmat, Jq, dG_dxu, dY_dxu, S_forw, drq_dxu
    if (lq)
        size += num_q * sizeof(struct blasfeo_dmat);  // Qmat
    size += 3 * nq * sizeof(struct blasfeo_dmat);  // df_dx, df_dxdot, df_du

    /* blasfeo mem */
    size += 2 * blasfeo_memsize_dvec(nY);   // Y, dY
    size += 3 * blasfeo_memsize_dvec(nx);   // xn, xt, xtdot
    size += blasfeo_memsize_dvec(nz);       // zt
    size += blasfeo_memsize_dvec(nq * ny);  // rq
    size += blasfeo_memsize_dvec(nxu);      // lambda
    size += blasfeo_memsize_dvec(nY);       // lambdaY

    size += num_jac * blasfeo_memsize_dmat(nY, nY);       // Hmat
    size += num_jac * blasfeo_memsize_dmat(nq * ny, nY);  // Jq
    if (lq)
    {
        size += blasfeo_memsize_dmat(nY + nxu, nq * ny);       // Jqt_rq
        size += num_q * blasfeo_memsize_dmat(nY, nq * ny);     // Qmat
        size += sim_irm_lq_work_size(nY, nxu, nq * ny) + 64;   // lq_work, aligned
    }
    else
    {
        size += blasfeo_memsize_dmat(nY, nq * ny);  // Jqt
        size += blasfeo_memsize_dmat(nY, nY);       // zero_nY
    }

    size += 2 * nq * blasfeo_memsize_dmat(ny, nx);  // df_dx, df_dxdot
    size += nq * blasfeo_memsize_dmat(ny, nu);      // df_du
    size += blasfeo_memsize_dmat(ny, nz);           // df_dz

    size += blasfeo_memsize_dmat(nq * ny, nxu);        // drq_dxu
    size += num_sys * blasfeo_memsize_dmat(nY, nxu);   // dG_dxu
    size += num_sys * blasfeo_memsize_dmat(nY, nxu);   // dY_dxu
    size += blasfeo_memsize_dmat(nend, nxu);           // dYend_dxu
    size += blasfeo_memsize_dmat(nend, nend);          // Hmat_end
    size += num_forw * blasfeo_memsize_dmat(nx, nxu);  // S_forw

    if (with_adj)
    {
        size += 2 * num_steps * sizeof(struct blasfeo_dvec);  // xn_traj, Y_traj

        size += num_steps * blasfeo_memsize_dvec(nx);  // xn_traj
        size += num_steps * blasfeo_memsize_dvec(nY);  // Y_traj

        size += blasfeo_memsize_dmat(nxu, nxu);  // Hess
        size += blasfeo_memsize_dmat(nh, nh);    // f_hess
        size += 2 * blasfeo_memsize_dmat(nh, nxu);  // dxkzu_dw0, tmp_dxkzu_dw0
    }

    size += 1 * 8;
    make_int_multiple_of(64, &size);
    size += 1 * 64;

    return size;
}



static void *sim_irm_workspace_cast(void *config_, void *dims_, void *opts_, void *raw_memory)
{
    sim_irm_dims *dims = (sim_irm_dims *) dims_;
    sim_opts *opts = opts_;

    int ns = opts->ns;
    int nx = dims->nx;
    int nu = dims->nu;
    int nz = dims->nz;
    int nq = opts->num_quads;

    int ny = nx + nz;
    int nY = ns * ny;
    int nxu = nx + nu;
    int nh = 2 * nx + nz + nu;
    int nend = nx + ns * nz;

    int with_adj = (opts->sens_adj || opts->sens_hess);
    int num_steps = opts->num_steps;
    int lq = (opts->factorization_method == LQ);

    int num_jac = (with_adj && !opts->jac_reuse) ? num_steps : 1;
    int num_sys = with_adj ? num_steps : 1;
    int num_forw = with_adj ? num_steps + 1 : 1;
    int num_q = (opts->sens_hess && !opts->jac_reuse) ? num_steps : 1;

    char *c_ptr = (char *) raw_memory;

    align_char_to(8, &c_ptr);

    sim_irm_workspace *ws = (sim_irm_workspace *) c_ptr;
    c_ptr += sizeof(sim_irm_workspace);

    assign_and_advance_blasfeo_dvec_structs(1, &ws->Y, &c_ptr);
    assign_and_advance_blasfeo_dvec_structs(1, &ws->dY, &c_ptr);
    assign_and_advance_blasfeo_dvec_structs(1, &ws->xn, &c_ptr);
    assign_and_advance_blasfeo_dvec_structs(1, &ws->xt, &c_ptr);
    assign_and_advance_blasfeo_dvec_structs(1, &ws->zt, &c_ptr);
    assign_and_advance_blasfeo_dvec_structs(1, &ws->rq, &c_ptr);
    assign_and_advance_blasfeo_dvec_structs(1, &ws->lambda, &c_ptr);
    assign_and_advance_blasfeo_dvec_structs(1, &ws->lambdaY, &c_ptr);

    assign_and_advance_blasfeo_dmat_structs(num_jac, &ws->Hmat, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(num_jac, &ws->Jq, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(1, &ws->drq_dxu, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(nq, &ws->df_dx, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(nq, &ws->df_dxdot, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(nq, &ws->df_du, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(num_sys, &ws->dG_dxu, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(num_sys, &ws->dY_dxu, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(num_forw, &ws->S_forw, &c_ptr);
    ws->Qmat = NULL;
    if (lq)
        assign_and_advance_blasfeo_dmat_structs(num_q, &ws->Qmat, &c_ptr);

    if (with_adj)
    {
        assign_and_advance_blasfeo_dvec_structs(num_steps, &ws->xn_traj, &c_ptr);
        assign_and_advance_blasfeo_dvec_structs(num_steps, &ws->Y_traj, &c_ptr);
    }

    align_char_to(64, &c_ptr);

    for (int ss = 0; ss < num_jac; ss++)
    {
        assign_and_advance_blasfeo_dmat_mem(nY, nY, &ws->Hmat[ss], &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nq * ny, nY, &ws->Jq[ss], &c_ptr);
    }
    if (lq)
    {
        assign_and_advance_blasfeo_dmat_mem(nY + nxu, nq * ny, &ws->Jqt_rq, &c_ptr);
        for (int ss = 0; ss < num_q; ss++)
            assign_and_advance_blasfeo_dmat_mem(nY, nq * ny, &ws->Qmat[ss], &c_ptr);
    }
    else
    {
        assign_and_advance_blasfeo_dmat_mem(nY, nq * ny, &ws->Jqt, &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nY, nY, &ws->zero_nY, &c_ptr);
    }

    for (int q = 0; q < nq; q++)
    {
        assign_and_advance_blasfeo_dmat_mem(ny, nx, &ws->df_dx[q], &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(ny, nx, &ws->df_dxdot[q], &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(ny, nu, &ws->df_du[q], &c_ptr);
    }
    assign_and_advance_blasfeo_dmat_mem(ny, nz, &ws->df_dz, &c_ptr);

    assign_and_advance_blasfeo_dmat_mem(nq * ny, nxu, ws->drq_dxu, &c_ptr);
    for (int ss = 0; ss < num_sys; ss++)
    {
        assign_and_advance_blasfeo_dmat_mem(nY, nxu, &ws->dG_dxu[ss], &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nY, nxu, &ws->dY_dxu[ss], &c_ptr);
    }
    assign_and_advance_blasfeo_dmat_mem(nend, nxu, &ws->dYend_dxu, &c_ptr);
    assign_and_advance_blasfeo_dmat_mem(nend, nend, &ws->Hmat_end, &c_ptr);
    for (int ss = 0; ss < num_forw; ss++)
        assign_and_advance_blasfeo_dmat_mem(nx, nxu, &ws->S_forw[ss], &c_ptr);

    if (with_adj)
    {
        assign_and_advance_blasfeo_dmat_mem(nxu, nxu, &ws->Hess, &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nh, nh, &ws->f_hess, &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nh, nxu, &ws->dxkzu_dw0, &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nh, nxu, &ws->tmp_dxkzu_dw0, &c_ptr);
    }

    assign_and_advance_blasfeo_dvec_mem(nY, ws->Y, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nY, ws->dY, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nx, ws->xn, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nx, ws->xt, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nx, &ws->xtdot, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nz, ws->zt, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nq * ny, ws->rq, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nxu, ws->lambda, &c_ptr);
    assign_and_advance_blasfeo_dvec_mem(nY, ws->lambdaY, &c_ptr);

    if (with_adj)
    {
        for (int ss = 0; ss < num_steps; ss++)
            assign_and_advance_blasfeo_dvec_mem(nx, &ws->xn_traj[ss], &c_ptr);
        for (int ss = 0; ss < num_steps; ss++)
            assign_and_advance_blasfeo_dvec_mem(nY, &ws->Y_traj[ss], &c_ptr);
    }

    ws->lq_work = NULL;
    if (lq)
    {
        align_char_to(64, &c_ptr);
        ws->lq_work = c_ptr;
        c_ptr += sim_irm_lq_work_size(nY, nxu, nq * ny);
    }

    assert((char *) raw_memory + sim_irm_workspace_calculate_size(config_, dims_, opts_) >= c_ptr);

    return (void *) ws;
}



size_t sim_irm_get_external_fun_workspace_requirement(void *config_, void *dims_, void *opts_, void *model_)
{
    irm_model *model = model_;

    size_t size = 0;
    size_t tmp_size;

    tmp_size = external_function_get_workspace_requirement_if_defined(model->impl_ode_fun);
    size = size > tmp_size ? size : tmp_size;
    tmp_size = external_function_get_workspace_requirement_if_defined(model->impl_ode_fun_jac_x_xdot_u_z);
    size = size > tmp_size ? size : tmp_size;
    tmp_size = external_function_get_workspace_requirement_if_defined(model->impl_ode_hess);
    size = size > tmp_size ? size : tmp_size;

    return size;
}



void sim_irm_set_external_fun_workspaces(void *config_, void *dims_, void *opts_, void *model_, void *workspace_)
{
    irm_model *model = model_;

    external_function_set_fun_workspace_if_defined(model->impl_ode_fun, workspace_);
    external_function_set_fun_workspace_if_defined(model->impl_ode_fun_jac_x_xdot_u_z, workspace_);
    external_function_set_fun_workspace_if_defined(model->impl_ode_hess, workspace_);
}



int sim_irm_precompute(void *config_, sim_in *in, sim_out *out, void *opts_, void *mem_, void *work_)
{
    return ACADOS_SUCCESS;
}



/************************************************
 * assembly of the stage system
 ************************************************/

typedef struct
{
    sim_irm_dims *dims;
    sim_opts *opts;
    sim_irm_memory *mem;
    sim_irm_workspace *ws;
    irm_model *model;

    double step;
    double t_step_start;
    double t_current;

    int ss;             // current sub-step
    int identity_seed;  // S_forw is [I, 0] in the current step
    int with_adj;       // sens_adj || sens_hess

    /* external function argument scaffolding */
    ext_fun_arg_t type_in[5];
    void *in[5];
    struct blasfeo_dvec_args x_in;
    struct blasfeo_dvec_args z_in;
    struct blasfeo_dvec_args rq_out;

    ext_fun_arg_t fun_type_out[1];
    void *fun_out[1];
    ext_fun_arg_t funjac_type_out[5];
    void *funjac_out[5];

    ext_fun_arg_t hess_type_in[6];
    void *hess_in[6];
    struct blasfeo_dvec_args hess_lam_in;
    ext_fun_arg_t hess_type_out[1];
    void *hess_out[1];

    double timing_ad;
} sim_irm_ctx;



/* Evaluate, at the current stage values Y, the stacked residual and Jacobian of the
 * Gauss-Newton stage system,
 *
 *   rq       block q     = sqrt(w_q) * r_q
 *   Jq       row block q = sqrt(w_q) * dr_q/dY
 *
 * so that H = Jq'Jq and g = Jq'rq need no further weighting. The linear algebra lives
 * in the caller.
 *
 * impl_ode_fun_jac_x_xdot_u_z provides the residual and all four Jacobians in one call;
 * F_x, F_xdot and F_u stay in node q's df_dx[q], df_dxdot[q], df_du[q] for
 * sim_irm_fill_drq_dxu. Without jac_update only rq is updated, through impl_ode_fun,
 * and the Jacobians are left as they were.
 */
static void sim_irm_assemble(sim_irm_ctx *c, int jac_update)
{
    sim_irm_dims *dims = c->dims;
    sim_irm_memory *mem = c->mem;
    sim_irm_workspace *ws = c->ws;
    irm_model *model = c->model;

    int nx = dims->nx;
    int nz = dims->nz;
    int ns = c->opts->ns;
    int nq = mem->nq;
    int nn = ns + 1;
    int ny = nx + nz;
    int nX = ns * nx;

    struct blasfeo_dmat *Jq = &ws->Jq[(c->with_adj && !c->opts->jac_reuse) ? c->ss : 0];

    double step = c->step;
    acados_timer timer_ad;

    c->x_in.x = ws->xt;
    c->x_in.xi = 0;
    c->z_in.x = ws->zt;
    c->z_in.xi = 0;

    for (int q = 0; q < nq; q++)
    {
        const double *Eq = mem->Eq + q * nn;
        const double *Dq = mem->Dq + q * nn;
        const double *Ez = mem->Ez + q * ns;
        double wq = sqrt(mem->q_weight[q]);

        /* interpolate the state and its derivative at the quadrature node.
         * Both are linear in (X_0, ..., X_ns), with X_0 = xn fixed. */
        blasfeo_dveccpsc(nx, Eq[0], ws->xn, 0, ws->xt, 0);
        blasfeo_dveccpsc(nx, Dq[0] / step, ws->xn, 0, &ws->xtdot, 0);
        for (int j = 1; j < nn; j++)
        {
            blasfeo_daxpy(nx, Eq[j], ws->Y, (j - 1) * nx, ws->xt, 0, ws->xt, 0);
            blasfeo_daxpy(nx, Dq[j] / step, ws->Y, (j - 1) * nx, &ws->xtdot, 0, &ws->xtdot, 0);
        }

        // z has no entry value, so its sum starts at the first state node
        if (nz > 0)
        {
            blasfeo_dvecse(nz, 0.0, ws->zt, 0);
            for (int j = 1; j < nn; j++)
                blasfeo_daxpy(nz, Ez[j - 1], ws->Y, nX + (j - 1) * nz, ws->zt, 0, ws->zt, 0);
        }
        c->t_current = c->t_step_start + mem->q_node[q] * step;
        c->rq_out.xi = q * ny;
        c->funjac_out[1] = &ws->df_dx[q];
        c->funjac_out[2] = &ws->df_dxdot[q];
        c->funjac_out[3] = &ws->df_du[q];

        acados_tic(&timer_ad);
        if (jac_update)
            model->impl_ode_fun_jac_x_xdot_u_z->evaluate(model->impl_ode_fun_jac_x_xdot_u_z, c->type_in, c->in,
                                                         c->funjac_type_out, c->funjac_out);
        else
            model->impl_ode_fun->evaluate(model->impl_ode_fun, c->type_in, c->in,
                                          c->fun_type_out, c->fun_out);
        c->timing_ad += acados_toc(&timer_ad);

        blasfeo_dvecsc(ny, wq, ws->rq, q * ny);

        if (!jac_update)
            continue;

        /* J_q = dr_q/dY. X block j: E_qj * F_x + (Dq_qj / h) * F_xdot.
         * Z block j: Ez_qj * F_z. */
        for (int j = 1; j < nn; j++)
        {
            blasfeo_dgecpsc(ny, nx, wq * Eq[j], &ws->df_dx[q], 0, 0, Jq, q * ny, (j - 1) * nx);
            blasfeo_dgead(ny, nx, wq * Dq[j] / step, &ws->df_dxdot[q], 0, 0, Jq, q * ny, (j - 1) * nx);
        }
        if (nz > 0)
        {
            for (int j = 1; j < nn; j++)
                blasfeo_dgecpsc(ny, nz, wq * Ez[j - 1], &ws->df_dz, 0, 0, Jq, q * ny, nX + (j - 1) * nz);
        }
    }  // end q

    return;
}



/* drq_dxu row block q = sqrt(w_q) * dr_q/d(xn,u) at fixed Y, from the per-node Jacobians
 * of the last assembly with jac_update.
 *
 * dr_q/dxn = E_q0 * F_x + (Dq_q0 / h) * F_xdot: off the state nodes L_0(tau_q) != 0,
 * so the entry state reaches r_q through the value as well as the derivative.
 */
static void sim_irm_fill_drq_dxu(sim_irm_ctx *c)
{
    sim_irm_dims *dims = c->dims;
    sim_irm_memory *mem = c->mem;
    sim_irm_workspace *ws = c->ws;

    int nx = dims->nx;
    int nu = dims->nu;
    int ny = nx + dims->nz;
    int nq = mem->nq;
    int nn = c->opts->ns + 1;

    double step = c->step;

    for (int q = 0; q < nq; q++)
    {
        const double *Eq = mem->Eq + q * nn;
        const double *Dq = mem->Dq + q * nn;
        double wq = sqrt(mem->q_weight[q]);

        blasfeo_dgecpsc(ny, nx, wq * Eq[0], &ws->df_dx[q], 0, 0, ws->drq_dxu, q * ny, 0);
        blasfeo_dgead(ny, nx, wq * Dq[0] / step, &ws->df_dxdot[q], 0, 0, ws->drq_dxu, q * ny, 0);
        blasfeo_dgecpsc(ny, nu, wq, &ws->df_du[q], 0, 0, ws->drq_dxu, q * ny, nx);
    }

    return;
}



/* One sub-step of the second-order adjoint. ws->lambdaY holds mu from H mu = -S' lambda_x,
 * and the curvature of this sub-step is accumulated into Hess in the original (x0, u)
 * coordinates.
 *
 * Writing y = (x, xdot, z, u) for the argument list F is differentiated against, the frozen
 * test space makes mu' G = sum_q (w_q J_q mu)' F(y_q) *linear* in F, so the bracket of the
 * congruence is the plain Hessian of sigma_q' F at the spread multiplier sigma_q = w_q J_q mu
 * -- one impl_ode_hess call per quadrature node, and no model Jacobian: the spread v = Jq mu
 * reads the stored Jq. It carries one sqrt(w_q) through Jq's scaling and lands in rq, which
 * is free after the forward pass; the block scaling per node adds the other sqrt(w_q).
 * With LQ, ws->lambdaY holds w = L' mu and the same v is Q' w, since Jq = Q' L'.
 *
 * Only the upper triangle of Hess is built here; the caller closes with dtrtr_u.
 */
static void sim_irm_hess_accumulate(sim_irm_ctx *c, int ss)
{
    sim_irm_dims *dims = c->dims;
    sim_irm_memory *mem = c->mem;
    sim_irm_workspace *ws = c->ws;
    irm_model *model = c->model;

    int nx = dims->nx;
    int nu = dims->nu;
    int nz = dims->nz;
    int ns = c->opts->ns;
    int nq = mem->nq;
    int nn = ns + 1;
    int ny = nx + nz;
    int nX = ns * nx;
    int nY = ns * ny;
    int nxu = nx + nu;
    int nh = 2 * nx + nz + nu;

    struct blasfeo_dmat *Jq = &ws->Jq[c->opts->jac_reuse ? 0 : ss];
    struct blasfeo_dmat *dY_dxu = &ws->dY_dxu[ss];
    struct blasfeo_dmat *S_forw = &ws->S_forw[ss];

    double step = c->step;
    acados_timer timer_ad;

    if (c->opts->factorization_method == LQ)
        blasfeo_dgemv_t(nY, nq * ny, 1.0, &ws->Qmat[c->opts->jac_reuse ? 0 : ss], 0, 0, ws->lambdaY, 0,
                        0.0, ws->rq, 0, ws->rq, 0);
    else
        blasfeo_dgemv_n(nq * ny, nY, 1.0, Jq, 0, 0, ws->lambdaY, 0, 0.0, ws->rq, 0, ws->rq, 0);

    c->x_in.x = ws->xt;
    c->x_in.xi = 0;
    c->z_in.x = ws->zt;
    c->z_in.xi = 0;

    for (int q = 0; q < nq; q++)
    {
        const double *Eq = mem->Eq + q * nn;
        const double *Dq = mem->Dq + q * nn;
        const double *Ez = mem->Ez + q * ns;

        blasfeo_dvecsc(ny, sqrt(mem->q_weight[q]), ws->rq, q * ny);

        // restore the interpolants at the quadrature node from the stored sub-step context
        blasfeo_dveccpsc(nx, Eq[0], &ws->xn_traj[ss], 0, ws->xt, 0);
        blasfeo_dveccpsc(nx, Dq[0] / step, &ws->xn_traj[ss], 0, &ws->xtdot, 0);
        for (int j = 1; j < nn; j++)
        {
            blasfeo_daxpy(nx, Eq[j], &ws->Y_traj[ss], (j - 1) * nx, ws->xt, 0, ws->xt, 0);
            blasfeo_daxpy(nx, Dq[j] / step, &ws->Y_traj[ss], (j - 1) * nx, &ws->xtdot, 0, &ws->xtdot, 0);
        }
        if (nz > 0)
        {
            blasfeo_dvecse(nz, 0.0, ws->zt, 0);
            for (int j = 1; j < nn; j++)
                blasfeo_daxpy(nz, Ez[j - 1], &ws->Y_traj[ss], nX + (j - 1) * nz, ws->zt, 0, ws->zt, 0);
        }
        c->t_current = c->t_step_start + mem->q_node[q] * step;

        /* dxkzu_dw0 = dy_q/d(x0,u). dY_dxu holds -dY/d(x0,u), hence the sign flips. Off the
         * state nodes nothing collapses: the x and z rows are interpolation sums, and the
         * entry state enters the x rows through E_q0 as well as the derivative ones. */
        blasfeo_dgecpsc(nx, nxu, Eq[0], S_forw, 0, 0, &ws->dxkzu_dw0, 0, 0);
        blasfeo_dgecpsc(nx, nxu, Dq[0] / step, S_forw, 0, 0, &ws->dxkzu_dw0, nx, 0);
        for (int j = 1; j < nn; j++)
        {
            blasfeo_dgead(nx, nxu, -Eq[j], dY_dxu, (j - 1) * nx, 0, &ws->dxkzu_dw0, 0, 0);
            blasfeo_dgead(nx, nxu, -Dq[j] / step, dY_dxu, (j - 1) * nx, 0, &ws->dxkzu_dw0, nx, 0);
        }
        if (nz > 0)
        {
            blasfeo_dgese(nz, nxu, 0.0, &ws->dxkzu_dw0, 2 * nx, 0);
            for (int j = 1; j < nn; j++)
                blasfeo_dgead(nz, nxu, -Ez[j - 1], dY_dxu, nX + (j - 1) * nz, 0, &ws->dxkzu_dw0, 2 * nx, 0);
        }
        blasfeo_dgese(nu, nxu, 0.0, &ws->dxkzu_dw0, 2 * nx + nz, 0);
        blasfeo_ddiare(nu, 1.0, &ws->dxkzu_dw0, 2 * nx + nz, nx);

        c->hess_lam_in.xi = q * ny;

        acados_tic(&timer_ad);
        model->impl_ode_hess->evaluate(model->impl_ode_hess, c->hess_type_in, c->hess_in,
                                       c->hess_type_out, c->hess_out);
        c->timing_ad += acados_toc(&timer_ad);

        /* Hess += dxkzu_dw0' * Theta_q * dxkzu_dw0. The u rows of dxkzu_dw0 are
         * [0, I], so they are folded in by hand and only 2nx+nz rows are contracted. */
        blasfeo_dgemm_nn(nh, nxu, 2 * nx + nz, 1.0, &ws->f_hess, 0, 0, &ws->dxkzu_dw0, 0, 0,
                         0.0, &ws->tmp_dxkzu_dw0, 0, 0, &ws->tmp_dxkzu_dw0, 0, 0);
        blasfeo_dgead(nh, nu, 1.0, &ws->f_hess, 0, 2 * nx + nz, &ws->tmp_dxkzu_dw0, 0, nx);
        blasfeo_dsyrk_ut(nxu, 2 * nx + nz, 1.0, &ws->dxkzu_dw0, 0, 0, &ws->tmp_dxkzu_dw0, 0, 0,
                         1.0, &ws->Hess, 0, 0, &ws->Hess, 0, 0);
        blasfeo_dgead(nu, nxu, 1.0, &ws->tmp_dxkzu_dw0, 2 * nx + nz, 0, &ws->Hess, nx, 0);
    }

    return;
}



/************************************************
 * integrator
 ************************************************/

int sim_irm(void *config_, sim_in *in, sim_out *out, void *opts_, void *mem_, void *work_)
{
    acados_timer timer, timer_la;
    acados_tic(&timer);

    out->info->LAtime = 0.0;
    out->info->ADtime = 0.0;
    double timing_la = 0.0;

    sim_config *config = config_;
    sim_opts *opts = opts_;

    if (opts->num_quads <= opts->ns)
    {
        printf("Error in sim_irm: must have num_quads > ns\n");
        exit(1);
    }

    void *dims_ = in->dims;
    sim_irm_dims *dims = (sim_irm_dims *) dims_;
    sim_irm_memory *mem = (sim_irm_memory *) mem_;

    // before the workspace cast: its layout depends on num_quads and factorization_method
    if (mem->nq != opts->num_quads)
    {
        printf("sim_irm: the workspace and grid were built for num_quads = %d but %d is requested.\n"
               "num_quads must be fixed before the integrator memory is allocated.\n",
               mem->nq, opts->num_quads);
        exit(1);
    }
    if (mem->factorization_method != opts->factorization_method)
    {
        printf("sim_irm: the workspace was built for factorization_method = %d but %d is requested.\n"
               "factorization_method must be fixed before the integrator memory is allocated.\n",
               mem->factorization_method, opts->factorization_method);
        exit(1);
    }

    sim_irm_workspace *ws = (sim_irm_workspace *) sim_irm_workspace_cast(config, dims, opts, work_);
    irm_model *model = in->model;

    int nx = dims->nx;
    int nu = dims->nu;
    int nz = dims->nz;
    int ns = opts->ns;
    int nq = mem->nq;
    int nn = ns + 1;
    int ny = nx + nz;
    int nX = ns * nx;
    int nY = ns * ny;
    int nxu = nx + nu;

    /* ---- what IRM does not do ---- */
    if (opts->exact_z_output)
    {
        printf("sim_irm: exact_z_output is not implemented; zn and S_algebraic are the "
               "algebraic interpolant extrapolated to the start of the interval.\n");
        exit(1);
    }
    if ((opts->sens_adj || opts->sens_hess) && !opts->sens_forw)
    {
        printf("sim_irm: sens_adj and sens_hess require sens_forw.\n");
        exit(1);
    }
    if (opts->sens_hess && model->impl_ode_hess == NULL)
    {
        printf("sim_irm: sens_hess requires impl_ode_hess.\n");
        exit(1);
    }
    if (opts->sens_forw_p)
    {
        printf("sim_irm: parameter sensitivities are not implemented.\n");
        exit(1);
    }
    if (opts->cost_computation)
    {
        printf("sim_irm: cost integration is not implemented.\n");
        exit(1);
    }
    if (opts->export_stages && mem->irm_export_Y_traj == NULL)
    {
        printf("sim_irm: export_stages was set after memory allocation.\n");
        exit(1);
    }
    if (model->impl_ode_fun_jac_x_xdot_u_z == NULL)
    {
        printf("sim_irm: impl_ode_fun_jac_x_xdot_u_z must be provided.\n");
        exit(1);
    }
    if ((opts->jac_reuse || opts->log_residual) && model->impl_ode_fun == NULL)
    {
        printf("sim_irm: jac_reuse and log_residual require impl_ode_fun.\n");
        exit(1);
    }

    if (mem->ns_grid != ns)
    {
        printf("sim_irm: the interpolation grid was built for ns = %d but ns = %d is requested.\n"
               "  ns must be fixed before the integrator memory is allocated.\n",
               mem->ns_grid, ns);
        exit(1);
    }

    int with_adj = (opts->sens_adj || opts->sens_hess);
    int lq = (opts->factorization_method == LQ);

    int newton_iter = opts->newton_iter;
    int num_steps = opts->num_steps;
    double step = in->T / num_steps;

    double *u = in->u;

    /* ---- context for the assembly routine ---- */
    sim_irm_ctx ctx;
    sim_irm_ctx *c = &ctx;

    c->dims = dims;
    c->opts = opts;
    c->mem = mem;
    c->ws = ws;
    c->model = model;
    c->step = step;
    c->identity_seed = 0;
    c->with_adj = with_adj;
    c->timing_ad = 0.0;

    // x, z are re-pointed per call site; xdot is always interpolated
    c->type_in[0] = BLASFEO_DVEC_ARGS;  // x
    c->in[0] = &c->x_in;
    c->type_in[1] = BLASFEO_DVEC;       // xdot
    c->in[1] = &ws->xtdot;
    c->type_in[2] = COLMAJ;             // u
    c->in[2] = u;
    c->type_in[3] = BLASFEO_DVEC_ARGS;  // z
    c->in[3] = &c->z_in;
    c->type_in[4] = COLMAJ;             // t
    c->in[4] = &c->t_current;

    // the residual lands in block q of the stacked rq
    c->rq_out.x = ws->rq;
    c->rq_out.xi = 0;
    c->fun_type_out[0] = BLASFEO_DVEC_ARGS;
    c->fun_out[0] = &c->rq_out;

    // impl_ode_fun_jac_x_xdot_u_z; outputs 1..3 are re-pointed per node to df_dx[q], df_dxdot[q], df_du[q]
    c->funjac_type_out[0] = BLASFEO_DVEC_ARGS;
    c->funjac_out[0] = &c->rq_out;
    c->funjac_type_out[1] = BLASFEO_DMAT;
    c->funjac_type_out[2] = BLASFEO_DMAT;
    c->funjac_type_out[3] = BLASFEO_DMAT;
    c->funjac_type_out[4] = BLASFEO_DMAT;
    c->funjac_out[4] = &ws->df_dz;

    // impl_ode_hess; the multiplier is one ny-block of the spread sigma in rq, selected per node by xi
    c->hess_lam_in.x = ws->rq;
    c->hess_lam_in.xi = 0;
    c->hess_type_in[0] = BLASFEO_DVEC_ARGS;
    c->hess_in[0] = &c->x_in;
    c->hess_type_in[1] = BLASFEO_DVEC;
    c->hess_in[1] = &ws->xtdot;
    c->hess_type_in[2] = COLMAJ;
    c->hess_in[2] = u;
    c->hess_type_in[3] = BLASFEO_DVEC_ARGS;
    c->hess_in[3] = &c->z_in;
    c->hess_type_in[4] = BLASFEO_DVEC_ARGS;
    c->hess_in[4] = &c->hess_lam_in;
    c->hess_type_in[5] = COLMAJ;
    c->hess_in[5] = &c->t_current;
    c->hess_type_out[0] = BLASFEO_DMAT;
    c->hess_out[0] = &ws->f_hess;

    /* ---- pack inputs ---- */
    blasfeo_pack_dvec(nx, in->x, 1, ws->xn, 0);
    blasfeo_pack_dmat(nx, nxu, in->S_forw, nx, &ws->S_forw[0], 0, 0);

    // xtdot doubles as the warm-start derivative estimate between steps
    blasfeo_pack_dvec(nx, mem->xdot, 1, &ws->xtdot, 0);

    if (!lq)
        blasfeo_dgese(nY, nY, 0.0, &ws->zero_nY, 0, 0);

    // LQ: Qmat holds the Q of the reflectors currently in Jqt_rq
    int q_formed = 0;

    mem->res_sim = 0.0;
    mem->sim_step_norm = 0.0;

    /* ---- integration ---- */
    for (int ss = 0; ss < num_steps; ss++)
    {
        struct blasfeo_dmat *Hmat_ss = &ws->Hmat[(with_adj && !opts->jac_reuse) ? ss : 0];
        struct blasfeo_dmat *Jq_ss = &ws->Jq[(with_adj && !opts->jac_reuse) ? ss : 0];
        struct blasfeo_dmat *Qmat_ss = lq ? &ws->Qmat[(opts->sens_hess && !opts->jac_reuse) ? ss : 0] : NULL;
        struct blasfeo_dmat *dG_dxu_ss = &ws->dG_dxu[with_adj ? ss : 0];
        struct blasfeo_dmat *dY_dxu_ss = &ws->dY_dxu[with_adj ? ss : 0];
        struct blasfeo_dmat *S_forw_ss = &ws->S_forw[with_adj ? ss : 0];
        struct blasfeo_dmat *S_forw_next = &ws->S_forw[with_adj ? ss + 1 : 0];

        c->ss = ss;
        c->t_step_start = in->t0 + ss * step;
        c->identity_seed = (in->identity_seed && ss == 0);

        if (with_adj)
            blasfeo_dveccp(nx, ws->xn, 0, &ws->xn_traj[ss], 0);

        if (mem->export_stages && opts->sens_forw)
            blasfeo_unpack_dvec(nx, ws->xn, 0, mem->irm_export_xn_traj + ss * nx, 1);

        // seed the stage values along the current derivative estimate:
        // X_j = xn + h * d_j * xdot, Z_j = the incoming algebraic guess
        for (int j = 1; j < nn; j++)
        {
            blasfeo_dveccp(nx, ws->xn, 0, ws->Y, (j - 1) * nx);
            blasfeo_daxpy(nx, step * mem->s_node[j], &ws->xtdot, 0, ws->Y, (j - 1) * nx, ws->Y, (j - 1) * nx);
        }
        if (nz > 0)
        {
            for (int j = 1; j < nn; j++)
                blasfeo_pack_dvec(nz, mem->z, 1, ws->Y, nX + (j - 1) * nz);
        }

        /* Gauss-Newton minimisation of the integrated residual */
        int tol_exit = 0;
        double step_norm = 0.0;
        for (int iter = 0; iter < newton_iter; iter++)
        {
            int jac_update = !opts->jac_reuse || (ss == 0 && iter == 0);

            sim_irm_assemble(c, jac_update);

            acados_tic(&timer_la);
            if (lq)
            {
                // Gauss-Newton step from Jq' = L Q: L' dY = Q rq
                if (jac_update)
                {
                    // the reflections that reduce Jq' to L carry the appended rq' into (Q rq)'
                    blasfeo_dgetr(nq * ny, nY, Jq_ss, 0, 0, &ws->Jqt_rq, 0, 0);
                    blasfeo_drowin(nq * ny, 1.0, ws->rq, 0, &ws->Jqt_rq, nY, 0);
                    blasfeo_dgelqf(nY + 1, nq * ny, &ws->Jqt_rq, 0, 0, &ws->Jqt_rq, 0, 0, ws->lq_work);
                    blasfeo_dtrcp_l(nY, &ws->Jqt_rq, 0, 0, Hmat_ss, 0, 0);
                    blasfeo_drowex(nY, 1.0, &ws->Jqt_rq, nY, 0, ws->dY, 0);
                    q_formed = 0;
                }
                else
                {
                    // the frozen Jacobian's Q, formed on first use
                    if (!q_formed)
                    {
                        blasfeo_dorglq(nY, nq * ny, nY, &ws->Jqt_rq, 0, 0, Qmat_ss, 0, 0, ws->lq_work);
                        q_formed = 1;
                    }
                    blasfeo_dgemv_n(nY, nq * ny, 1.0, Qmat_ss, 0, 0, ws->rq, 0, 0.0, ws->dY, 0, ws->dY, 0);
                }
                blasfeo_dtrsv_ltn(nY, Hmat_ss, 0, 0, ws->dY, 0, ws->dY, 0);
            }
            else
            {
                // Gauss-Newton step: H = Jq'Jq is symmetric positive definite
                if (jac_update)
                {
                    blasfeo_dgetr(nq * ny, nY, Jq_ss, 0, 0, &ws->Jqt, 0, 0);
                    blasfeo_dsyrk_dpotrf_ln(nY, nq * ny, &ws->Jqt, 0, 0, &ws->Jqt, 0, 0,
                                            &ws->zero_nY, 0, 0, Hmat_ss, 0, 0);
                }
                blasfeo_dgemv_n(nY, nq * ny, 1.0, &ws->Jqt, 0, 0, ws->rq, 0, 0.0, ws->dY, 0, ws->dY, 0);
                blasfeo_dtrsv_lnn(nY, Hmat_ss, 0, 0, ws->dY, 0, ws->dY, 0);
                blasfeo_dtrsv_ltn(nY, Hmat_ss, 0, 0, ws->dY, 0, ws->dY, 0);
            }
            timing_la += acados_toc(&timer_la);

            blasfeo_daxpy(nY, -1.0, ws->dY, 0, ws->Y, 0, ws->Y, 0);

            // a tolerance exit keeps Jq and the factor from before this step for the sensitivity
            if (opts->newton_tol > 0 || opts->log_residual)
            {
                blasfeo_dvecnrm_inf(nY, ws->dY, 0, &step_norm);
                if (opts->newton_tol > 0 && step_norm < opts->newton_tol)
                {
                    tol_exit = 1;
                    break;
                }
            }
        }

        if (with_adj)
            blasfeo_dveccp(nY, ws->Y, 0, &ws->Y_traj[ss], 0);

        if (mem->export_stages && opts->sens_forw)
            blasfeo_unpack_dvec(nY, ws->Y, 0, mem->irm_export_Y_traj + ss * nY, 1);

        /* forward sensitivity of the frozen tangent system G = Jq*'rq = 0: G_Y = L L' and G_xu = L dG_dxu, so a single solve with L' remains after the chain.
         * dG_dxu = L^-1 Jq'drq_dxu, which LQ gets directly as Q drq_dxu. */
        if (opts->sens_forw)
        {
            // an iteration-count exit left the assembly a full step behind Y: redo at Y
            int refactor = !tol_exit && !opts->jac_reuse;
            if (lq)
            {
                // the Hessian spread needs Q itself; without it, the factorisation can deliver Q drq_dxu
                int append = refactor && !opts->sens_hess;
                if (refactor)
                    sim_irm_assemble(c, 1);
                sim_irm_fill_drq_dxu(c);
                acados_tic(&timer_la);
                if (append)
                {
                    // drq_dxu' appended below Jq' comes out of the factorisation as (Q drq_dxu)'
                    blasfeo_dgetr(nq * ny, nY, Jq_ss, 0, 0, &ws->Jqt_rq, 0, 0);
                    blasfeo_dgetr(nq * ny, nxu, ws->drq_dxu, 0, 0, &ws->Jqt_rq, nY, 0);
                    blasfeo_dgelqf(nY + nxu, nq * ny, &ws->Jqt_rq, 0, 0, &ws->Jqt_rq, 0, 0, ws->lq_work);
                    blasfeo_dtrcp_l(nY, &ws->Jqt_rq, 0, 0, Hmat_ss, 0, 0);
                    blasfeo_dgetr(nxu, nY, &ws->Jqt_rq, nY, 0, dG_dxu_ss, 0, 0);
                    q_formed = 0;
                }
                else
                {
                    if (refactor)
                    {
                        blasfeo_dgetr(nq * ny, nY, Jq_ss, 0, 0, &ws->Jqt_rq, 0, 0);
                        blasfeo_dgelqf(nY, nq * ny, &ws->Jqt_rq, 0, 0, &ws->Jqt_rq, 0, 0, ws->lq_work);
                        blasfeo_dtrcp_l(nY, &ws->Jqt_rq, 0, 0, Hmat_ss, 0, 0);
                        q_formed = 0;
                    }
                    // the last factorisation had Jq' on top, so its first nY reflectors are those of Jq'
                    if (!q_formed)
                    {
                        blasfeo_dorglq(nY, nq * ny, nY, &ws->Jqt_rq, 0, 0, Qmat_ss, 0, 0, ws->lq_work);
                        q_formed = 1;
                    }
                    blasfeo_dgemm_nn(nY, nxu, nq * ny, 1.0, Qmat_ss, 0, 0, ws->drq_dxu, 0, 0,
                                     0.0, dG_dxu_ss, 0, 0, dG_dxu_ss, 0, 0);
                }
                timing_la += acados_toc(&timer_la);
            }
            else
            {
                if (refactor)
                {
                    sim_irm_assemble(c, 1);
                    acados_tic(&timer_la);
                    blasfeo_dgetr(nq * ny, nY, Jq_ss, 0, 0, &ws->Jqt, 0, 0);
                    blasfeo_dsyrk_dpotrf_ln(nY, nq * ny, &ws->Jqt, 0, 0, &ws->Jqt, 0, 0,
                                            &ws->zero_nY, 0, 0, Hmat_ss, 0, 0);
                    timing_la += acados_toc(&timer_la);
                }

                sim_irm_fill_drq_dxu(c);

                acados_tic(&timer_la);
                blasfeo_dgemm_nn(nY, nxu, nq * ny, 1.0, &ws->Jqt, 0, 0, ws->drq_dxu, 0, 0,
                                 0.0, dG_dxu_ss, 0, 0, dG_dxu_ss, 0, 0);
                timing_la += acados_toc(&timer_la);
            }

            // only the Hessian sweep reads more than the X_ns and Z rows, which back substitution with L' reaches first
            int r0 = opts->sens_hess ? 0 : (ns - 1) * nx;
            struct blasfeo_dmat *dYr_dxu = opts->sens_hess ? dY_dxu_ss : &ws->dYend_dxu;
            struct blasfeo_dmat *Hmat_r = opts->sens_hess ? Hmat_ss : &ws->Hmat_end;

            acados_tic(&timer_la);
            blasfeo_dtrtr_l(nY - r0, Hmat_ss, r0, r0, Hmat_r, 0, 0);
            if (!lq)
                blasfeo_dtrsm_llnn(nY, nxu, 1.0, Hmat_ss, 0, 0, dG_dxu_ss, 0, 0, dG_dxu_ss, 0, 0);
            timing_la += acados_toc(&timer_la);

            // chain the entry-local rhs through the incoming S_forw
            if (c->identity_seed)
            {
                blasfeo_dgecp(nY - r0, nxu, dG_dxu_ss, r0, 0, dYr_dxu, 0, 0);
            }
            else
            {
                blasfeo_dgemm_nn(nY - r0, nxu, nx, 1.0, dG_dxu_ss, r0, 0, S_forw_ss, 0, 0,
                                 0.0, dYr_dxu, 0, 0, dYr_dxu, 0, 0);
                blasfeo_dgead(nY - r0, nu, 1.0, dG_dxu_ss, r0, nx, dYr_dxu, 0, nx);
            }

            acados_tic(&timer_la);
            blasfeo_dtrsm_lunn(nY - r0, nxu, 1.0, Hmat_r, 0, 0, dYr_dxu, 0, 0, dYr_dxu, 0, 0);
            timing_la += acados_toc(&timer_la);

            // dY_dxu holds -dY/d(x0,u): the rhs went in as G_xi, not -G_xi
            blasfeo_dgecpsc(nx, nxu, -1.0, dYr_dxu, (ns - 1) * nx - r0, 0, S_forw_next, 0, 0);

            // z is reported at the start of the interval, outside its own basis, so
            // its sensitivity is the algebraic interpolant extrapolated to tau = 0
            if (ss == 0 && nz > 0 && opts->sens_algebraic)
            {
                for (int jj = 0; jj < nxu; jj++)
                {
                    for (int ii = 0; ii < nz; ii++)
                    {
                        double s = 0.0;
                        for (int j = 1; j < nn; j++)
                            s -= mem->Ez_0[j - 1] * blasfeo_dgeex1(dYr_dxu, nX - r0 + (j - 1) * nz + ii, jj);
                        out->S_algebraic[ii + jj * nz] = s;
                    }
                }
            }
        }

        if (opts->log_residual)
        {
            // rq is a full step behind Y unless the sensitivity redid the assembly at Y
            if (!opts->sens_forw || tol_exit || opts->jac_reuse)
                sim_irm_assemble(c, 0);
            double res_norm = sqrt(blasfeo_ddot(nq * ny, ws->rq, 0, ws->rq, 0));
            if (isnan(res_norm) || res_norm > mem->res_sim)
                mem->res_sim = res_norm;
            if (isnan(step_norm) || step_norm > mem->sim_step_norm)
                mem->sim_step_norm = step_norm;
        }

        // z at the start of the interval, by the same extrapolation
        if (ss == 0 && nz > 0 && opts->output_z)
        {
            for (int ii = 0; ii < nz; ii++)
            {
                double s = 0.0;
                for (int j = 1; j < nn; j++)
                    s += mem->Ez_0[j - 1] * blasfeo_dvecex1(ws->Y, nX + (j - 1) * nz + ii);
                out->zn[ii] = s;
            }
        }

        /* derivative estimate at the right endpoint, for the next step's warm start
         * and for the xdot guess reported back to the NLP */
        blasfeo_dveccpsc(nx, mem->D_end[0] / step, ws->xn, 0, &ws->xtdot, 0);
        for (int j = 1; j < nn; j++)
        {
            blasfeo_daxpy(nx, mem->D_end[j] / step, ws->Y, (j - 1) * nx, &ws->xtdot, 0, &ws->xtdot, 0);
        }

        // x_next is the last nodal value, since the last state node is the right endpoint
        blasfeo_dveccp(nx, ws->Y, (ns - 1) * nx, ws->xn, 0);
    }

    // store the endpoint derivative and the last algebraic nodal value as the guesses for the next call
    blasfeo_unpack_dvec(nx, &ws->xtdot, 0, mem->xdot, 1);
    blasfeo_unpack_dvec(nz, ws->Y, nX + (ns - 1) * nz, mem->z, 1);

    blasfeo_unpack_dvec(nx, ws->xn, 0, out->xn, 1);
    if (opts->sens_forw)
        blasfeo_unpack_dmat(nx, nxu, &ws->S_forw[with_adj ? num_steps : 0], 0, 0, out->S_forw, nx);

    /* ---- second-order adjoint, backward over the sub-steps ---- */
    if (with_adj)
    {
        blasfeo_pack_dvec(nxu, in->S_adj, 1, ws->lambda, 0);
        blasfeo_dgese(nxu, nxu, 0.0, &ws->Hess, 0, 0);

        for (int ss = num_steps - 1; ss >= 0; ss--)
        {
            struct blasfeo_dmat *Hmat_ss = &ws->Hmat[opts->jac_reuse ? 0 : ss];

            c->t_step_start = in->t0 + ss * step;

            // H mu = -S' lambda_x, with S picking the last stage block. The rhs is placed
            // at the *unknown* offset of X_ns. No tableau weights: x_next is the last
            // nodal value, not a quadrature sum.
            blasfeo_dvecse(nY, 0.0, ws->lambdaY, 0);
            blasfeo_dveccpsc(nx, -1.0, ws->lambda, 0, ws->lambdaY, (ns - 1) * nx);

            // H = L L' and dG_dxu = L^-1 G_xu, so the carry below needs only w = L' mu
            acados_tic(&timer_la);
            blasfeo_dtrsv_lnn(nY, Hmat_ss, 0, 0, ws->lambdaY, 0, ws->lambdaY, 0);
            timing_la += acados_toc(&timer_la);

            /* lambda <- [ A' lambda_x ; lambda_u + B' lambda_x ], with [A|B] the local dx_next/d(xn,u).
             * Since [A|B]' lambda_x = dG_dxu' w, the whole carry is one gemv and [A|B] is never formed.
             * The x block is cleared first: x_next = X_ns has no direct x_n term. */
            blasfeo_dvecse(nx, 0.0, ws->lambda, 0);
            blasfeo_dgemv_t(nY, nxu, 1.0, &ws->dG_dxu[ss], 0, 0, ws->lambdaY, 0,
                            1.0, ws->lambda, 0, ws->lambda, 0);

            if (opts->sens_hess)
            {
                // the CHOLESKY spread reads mu = L'^-1 w
                if (!lq)
                {
                    acados_tic(&timer_la);
                    blasfeo_dtrsv_ltn(nY, Hmat_ss, 0, 0, ws->lambdaY, 0, ws->lambdaY, 0);
                    timing_la += acados_toc(&timer_la);
                }
                sim_irm_hess_accumulate(c, ss);
            }
        }
    }

    /* ---- extract output ---- */
    if (opts->sens_adj)
        blasfeo_unpack_dvec(nxu, ws->lambda, 0, out->S_adj, 1);
    if (opts->sens_hess)
    {
        blasfeo_dtrtr_u(nxu, &ws->Hess, 0, 0, &ws->Hess, 0, 0);
        blasfeo_unpack_dmat(nxu, nxu, &ws->Hess, 0, 0, out->S_hess, nxu);
    }

    out->info->CPUtime = acados_toc(&timer);
    out->info->LAtime += timing_la;
    out->info->ADtime += c->timing_ad;

    mem->time_sim = out->info->CPUtime;
    mem->time_ad = out->info->ADtime;
    mem->time_la = out->info->LAtime;

    return ACADOS_SUCCESS;
}



void sim_irm_config_initialize_default(void *config_)
{
    sim_config *config = config_;

    config->evaluate = &sim_irm;
    config->precompute = &sim_irm_precompute;
    config->opts_calculate_size = &sim_irm_opts_calculate_size;
    config->opts_assign = &sim_irm_opts_assign;
    config->opts_initialize_default = &sim_irm_opts_initialize_default;
    config->opts_update = &sim_irm_opts_update;
    config->opts_set = &sim_irm_opts_set;
    config->opts_get = &sim_irm_opts_get;
    config->memory_calculate_size = &sim_irm_memory_calculate_size;
    config->memory_assign = &sim_irm_memory_assign;
    config->memory_set = &sim_irm_memory_set;
    config->memory_set_to_zero = &sim_irm_memory_set_to_zero;
    config->memory_get = &sim_irm_memory_get;
    config->workspace_calculate_size = &sim_irm_workspace_calculate_size;
    config->get_external_fun_workspace_requirement = &sim_irm_get_external_fun_workspace_requirement;
    config->set_external_fun_workspaces = &sim_irm_set_external_fun_workspaces;
    config->model_calculate_size = &sim_irm_model_calculate_size;
    config->model_assign = &sim_irm_model_assign;
    config->model_set = &sim_irm_model_set;
    config->dims_calculate_size = &sim_irm_dims_calculate_size;
    config->dims_assign = &sim_irm_dims_assign;
    config->dims_set = &sim_irm_dims_set;
    config->dims_get = &sim_irm_dims_get;

    return;
}
