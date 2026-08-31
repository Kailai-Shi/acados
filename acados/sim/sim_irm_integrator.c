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
    model->impl_ode_fun_jac_x_xdot_z = NULL;
    model->impl_ode_jac_x_xdot_u_z = NULL;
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
    else if (!strcmp(field, "impl_ode_fun_jac_x_xdot") || !strcmp(field, "impl_dae_fun_jac_x_xdot"))
    {
        model->impl_ode_fun_jac_x_xdot_z = value;
    }
    else if (!strcmp(field, "impl_ode_fun_jac_x_xdot_z") || !strcmp(field, "impl_dae_fun_jac_x_xdot_z"))
    {
        model->impl_ode_fun_jac_x_xdot_z = value;
    }
    else if (!strcmp(field, "impl_ode_jac_x_xdot_u") || !strcmp(field, "impl_dae_jac_x_xdot_u"))
    {
        model->impl_ode_jac_x_xdot_u_z = value;
    }
    else if (!strcmp(field, "impl_ode_jac_x_xdot_u_z") || !strcmp(field, "impl_dae_jac_x_xdot_u_z"))
    {
        model->impl_ode_jac_x_xdot_u_z = value;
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
    opts->num_steps = 2;
    opts->num_forw_sens = dims->nx + dims->nu;
    opts->sens_forw = true;
    opts->sens_forw_p = false;
    opts->sens_adj = false;
    opts->sens_hess = false;
    opts->jac_reuse = false;
    opts->exact_z_output = false;
    opts->ns = 3;
    opts->num_quads = 5;
    opts->collocation_type = GAUSS_RADAU_IIA;
    opts->newton_tol = 0.0;
    opts->cost_computation = false;
    opts->export_stages = false;
    opts->output_z = false;
    opts->sens_algebraic = false;

    assert(opts->ns <= NS_MAX && "ns > NS_MAX!");

    calculate_butcher_tableau(opts->ns, opts->collocation_type, opts->c_vec, opts->b_vec, opts->A_mat, opts->work);

    opts->tableau_size = opts->ns;

    return;
}



void sim_irm_opts_update(void *config_, void *dims, void *opts_)
{
    sim_opts *opts = opts_;

    assert(opts->ns <= NS_MAX && "ns > NS_MAX!");

    calculate_butcher_tableau(opts->ns, opts->collocation_type, opts->c_vec, opts->b_vec, opts->A_mat, opts->work);

    opts->tableau_size = opts->ns;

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
    calculate_butcher_tableau(ns, opts->collocation_type, &mem->s_node[1], mem->tab_b, mem->tab_a, mem->tab_work);
    mem->s_node[0] = 0.0;

    // quadrature: nq Gauss-Legendre nodes on (0,1); the Butcher b-weights of a
    // Gauss-Legendre tableau are exactly the Gauss-Legendre quadrature weights
    calculate_butcher_tableau(nq, GAUSS_LEGENDRE, mem->q_node, mem->q_weight, mem->tab_a, mem->tab_work);

    for (int q = 0; q < nq; q++)
    {
        // x and xdot at the quadrature node
        sim_irm_lagrange_eval(nn, mem->s_node, mem->q_node[q],
                              mem->Eq + q * nn, mem->Dq + q * nn);
        // z at the quadrature node
        sim_irm_lagrange_eval(ns, mem->s_node + 1, mem->q_node[q],
                              mem->Ez + q * ns, NULL);
    }

    // xdot at each state node: the differentiation matrix of the collocation system.
    // Both bases are built on those nodes, so L_j(d_i) = Lz_j(d_i) = delta_ij and the
    // value rows would be the identity.
    for (int i = 1; i < nn; i++)
    {
        sim_irm_lagrange_eval(nn, mem->s_node, mem->s_node[i], NULL, mem->Ds + (i - 1) * nn);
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
    size += ns * nn * sizeof(double);     // Ds
    size += nn * sizeof(double);          // D_end
    size += ns * sizeof(double);          // Ez_0

    size += nq * nq * sizeof(double);  // tab_a
    size += nq * sizeof(double);       // tab_b

    make_int_multiple_of(8, &size);
    size += butcher_tableau_work_calculate_size(nq);  // tab_work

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
    assign_and_advance_double(ns * nn, &mem->Ds, &c_ptr);
    assign_and_advance_double(nn, &mem->D_end, &c_ptr);
    assign_and_advance_double(ns, &mem->Ez_0, &c_ptr);

    assign_and_advance_double(nq * nq, &mem->tab_a, &c_ptr);
    assign_and_advance_double(nq, &mem->tab_b, &c_ptr);

    align_char_to(8, &c_ptr);
    mem->tab_work = c_ptr;
    c_ptr += butcher_tableau_work_calculate_size(nq);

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
    else
    {
        printf("sim_irm_memory_get field %s is not supported!\n", field);
        exit(1);
    }
}



/************************************************
 * workspace
 ************************************************/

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

    int with_adj = (opts->sens_adj || opts->sens_hess);
    int num_steps = opts->num_steps;

    /* the collocation system is kept per sub-step only when the sweep needs it */
    int n_sys = with_adj ? num_steps : 1;
    int n_sf = with_adj ? num_steps + 1 : 1;

    acados_size_t size = sizeof(sim_irm_workspace);

    /* blasfeo structs */
    size += 8 * sizeof(struct blasfeo_dvec);  // Y, dY, xn, xt, zt, rq, lambda, lambdaY
    size += 2 * sizeof(struct blasfeo_dmat);  // Hmat, Jq
    size += (3 * n_sys + n_sf) * sizeof(struct blasfeo_dmat);  // dF_dY, dF_dxu, dY_dxu, S_forw

    /* blasfeo mem */
    size += 2 * blasfeo_memsize_dvec(nY);   // Y, dY
    size += 3 * blasfeo_memsize_dvec(nx);   // xn, xt, xtdot
    size += blasfeo_memsize_dvec(nz);       // zt
    size += blasfeo_memsize_dvec(nq * ny);  // rq
    size += blasfeo_memsize_dvec(nxu);      // lambda
    size += blasfeo_memsize_dvec(nY);       // lambdaY

    size += blasfeo_memsize_dmat(nY, nY);  // Hmat
    size += blasfeo_memsize_dmat(nq * ny, nY);  // Jq

    size += 2 * blasfeo_memsize_dmat(ny, nx);  // df_dx, df_dxdot
    size += blasfeo_memsize_dmat(ny, nu);      // df_du
    size += blasfeo_memsize_dmat(ny, nz);      // df_dz

    size += n_sys * blasfeo_memsize_dmat(nY, nY);   // dF_dY
    size += n_sys * blasfeo_memsize_dmat(nY, nxu);  // dF_dxu
    size += n_sys * blasfeo_memsize_dmat(nY, nxu);  // dY_dxu
    size += n_sf * blasfeo_memsize_dmat(nx, nxu);   // S_forw

    size += n_sys * nY * sizeof(int);  // ipiv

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

    int with_adj = (opts->sens_adj || opts->sens_hess);
    int num_steps = opts->num_steps;

    int n_sys = with_adj ? num_steps : 1;
    int n_sf = with_adj ? num_steps + 1 : 1;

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

    assign_and_advance_blasfeo_dmat_structs(1, &ws->Hmat, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(1, &ws->Jq, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(n_sys, &ws->dF_dY, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(n_sys, &ws->dF_dxu, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(n_sys, &ws->dY_dxu, &c_ptr);
    assign_and_advance_blasfeo_dmat_structs(n_sf, &ws->S_forw, &c_ptr);

    if (with_adj)
    {
        assign_and_advance_blasfeo_dvec_structs(num_steps, &ws->xn_traj, &c_ptr);
        assign_and_advance_blasfeo_dvec_structs(num_steps, &ws->Y_traj, &c_ptr);
    }

    align_char_to(64, &c_ptr);

    assign_and_advance_blasfeo_dmat_mem(nY, nY, ws->Hmat, &c_ptr);
    assign_and_advance_blasfeo_dmat_mem(nq * ny, nY, ws->Jq, &c_ptr);

    assign_and_advance_blasfeo_dmat_mem(ny, nx, &ws->df_dx, &c_ptr);
    assign_and_advance_blasfeo_dmat_mem(ny, nx, &ws->df_dxdot, &c_ptr);
    assign_and_advance_blasfeo_dmat_mem(ny, nu, &ws->df_du, &c_ptr);
    assign_and_advance_blasfeo_dmat_mem(ny, nz, &ws->df_dz, &c_ptr);

    for (int ss = 0; ss < n_sys; ss++)
    {
        assign_and_advance_blasfeo_dmat_mem(nY, nY, &ws->dF_dY[ss], &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nY, nxu, &ws->dF_dxu[ss], &c_ptr);
        assign_and_advance_blasfeo_dmat_mem(nY, nxu, &ws->dY_dxu[ss], &c_ptr);
    }
    for (int ss = 0; ss < n_sf; ss++)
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

    assign_and_advance_int(n_sys * nY, &ws->ipiv, &c_ptr);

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
    tmp_size = external_function_get_workspace_requirement_if_defined(model->impl_ode_fun_jac_x_xdot_z);
    size = size > tmp_size ? size : tmp_size;
    tmp_size = external_function_get_workspace_requirement_if_defined(model->impl_ode_jac_x_xdot_u_z);
    size = size > tmp_size ? size : tmp_size;
    tmp_size = external_function_get_workspace_requirement_if_defined(model->impl_ode_hess);
    size = size > tmp_size ? size : tmp_size;

    return size;
}



void sim_irm_set_external_fun_workspaces(void *config_, void *dims_, void *opts_, void *model_, void *workspace_)
{
    irm_model *model = model_;

    external_function_set_fun_workspace_if_defined(model->impl_ode_fun, workspace_);
    external_function_set_fun_workspace_if_defined(model->impl_ode_fun_jac_x_xdot_z, workspace_);
    external_function_set_fun_workspace_if_defined(model->impl_ode_jac_x_xdot_u_z, workspace_);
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

    int identity_seed;  // S_forw is [I, 0] in the current step
    int with_adj;       // also assemble the identity-seeded rhs, for the backward sweep

    /* external function argument scaffolding */
    ext_fun_arg_t type_in[5];
    void *in[5];
    struct blasfeo_dvec_args x_in;
    struct blasfeo_dvec_args z_in;
    struct blasfeo_dvec_args rq_out;

    ext_fun_arg_t funjac_type_out[4];
    void *funjac_out[4];
    ext_fun_arg_t jac_type_out[4];
    void *jac_out[4];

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
 *   rq  block q     = sqrt(w_q) * r_q
 *   Jq  row block q = sqrt(w_q) * J_q,   J_q = dr_q/dY
 *
 * so that H = Jq'Jq and g = Jq'rq need no further weighting. The linear algebra
 * lives in the caller; the sensitivity uses a different system entirely -- see
 * sim_irm_forw().
 *
 * Without jac_update only rq is updated and Jq is left as it was.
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

        // impl_ode_fun has one output, so only funjac_out[0] is read
        acados_tic(&timer_ad);
        if (jac_update)
            model->impl_ode_fun_jac_x_xdot_z->evaluate(model->impl_ode_fun_jac_x_xdot_z, c->type_in, c->in,
                                                       c->funjac_type_out, c->funjac_out);
        else
            model->impl_ode_fun->evaluate(model->impl_ode_fun, c->type_in, c->in,
                                          c->funjac_type_out, c->funjac_out);
        c->timing_ad += acados_toc(&timer_ad);

        blasfeo_dvecsc(ny, wq, ws->rq, q * ny);

        if (!jac_update)
            continue;

        /* J_q = dr_q/dY. X block j: E_qj * F_x + (Dq_qj / h) * F_xdot.
         * Z block j: Ez_qj * F_z. */
        for (int j = 1; j < nn; j++)
        {
            blasfeo_dgecpsc(ny, nx, wq * Eq[j], &ws->df_dx, 0, 0, ws->Jq, q * ny, (j - 1) * nx);
            blasfeo_dgead(ny, nx, wq * Dq[j] / step, &ws->df_dxdot, 0, 0, ws->Jq, q * ny, (j - 1) * nx);
        }
        if (nz > 0)
        {
            for (int j = 1; j < nn; j++)
                blasfeo_dgecpsc(ny, nz, wq * Ez[j - 1], &ws->df_dz, 0, 0, ws->Jq, q * ny, nX + (j - 1) * nz);
        }
    }  // end q

    return;
}



/* Assemble the square collocation system at the converged stage values,
 *
 *   F_i = F( xdot_p(d_i), X_i, u, t_i ) ,   i = 1..ns
 *
 * and its two Jacobians. Both Lagrange bases are built on the state nodes themselves,
 * so L_j(d_i) = Lz_j(d_i) = delta_ij: the state at node i *is* X_i and the algebraic
 * state *is* Z_i, and only the derivative carries the interpolation, through the
 * differentiation matrix D_ij = L_j'(d_i).
 *
 *   dF_dY   block (i, X_j) = delta_ij F_x^(i) + (D_ij / h) F_xdot^(i)
 *           block (i, Z_j) = delta_ij F_z^(i)
 *   dF_dxu  block i        = [ (D_i0 / h) F_xdot^(i) , F_u^(i) ]
 *
 * The Z columns are block-diagonal: there is no F_zdot to spread them over the row,
 * so the off-diagonal blocks are zero and are cleared by one dgese over the band.
 *
 * Note the x_n term: x_p(d_i) = X_i has no x_n dependence at all, only xdot_p does,
 * so dF_i/dx_n is (D_i0 / h) F_xdot and carries neither F_x nor F_z. z has no entry
 * value, so the Z half adds rows to dF_dxu but no columns.
 *
 * dF_dxu is the derivative w.r.t. this sub-step's own entry (x_n, u). Chaining it
 * through the incoming S_forw happens in the caller, once, on the assembled matrix.
 *
 * Y* minimises the integrated residual, so F_i(Y*) != 0 and this is a linearisation
 * of the collocation solution map evaluated at the IRM point, not of the IRM map.
 * That is the approximation; in exchange nothing here needs a second derivative.
 */
static void sim_irm_forw(sim_irm_ctx *c, struct blasfeo_dmat *dF_dY, struct blasfeo_dmat *dF_dxu)
{
    sim_irm_dims *dims = c->dims;
    sim_irm_memory *mem = c->mem;
    sim_irm_workspace *ws = c->ws;
    irm_model *model = c->model;

    int nx = dims->nx;
    int nu = dims->nu;
    int nz = dims->nz;
    int ns = c->opts->ns;
    int nn = ns + 1;
    int ny = nx + nz;
    int nX = ns * nx;
    int nZ = ns * nz;

    double step = c->step;
    acados_timer timer_ad;

    c->x_in.x = ws->Y;
    c->z_in.x = ws->Y;

    for (int ii = 0; ii < ns; ii++)
    {
        const double *Di = mem->Ds + ii * nn;

        // x_p(d_i) = X_i and z_p(d_i) = Z_i
        // xdot_p(d_i) = (1/h) sum_j D_ij X_j
        c->x_in.xi = ii * nx;
        c->z_in.xi = nX + ii * nz;
        blasfeo_dveccpsc(nx, Di[0] / step, ws->xn, 0, &ws->xtdot, 0);
        for (int j = 1; j < nn; j++)
        {
            blasfeo_daxpy(nx, Di[j] / step, ws->Y, (j - 1) * nx, &ws->xtdot, 0, &ws->xtdot, 0);
        }
        c->t_current = c->t_step_start + mem->s_node[ii + 1] * step;

        acados_tic(&timer_ad);
        model->impl_ode_jac_x_xdot_u_z->evaluate(model->impl_ode_jac_x_xdot_u_z, c->type_in,
                                                 c->in, c->jac_type_out, c->jac_out);
        c->timing_ad += acados_toc(&timer_ad);

        // dF_dY block row i, X columns; every one is written, so no dgese is needed
        for (int j = 1; j < nn; j++)
        {
            blasfeo_dgecpsc(ny, nx, Di[j] / step, &ws->df_dxdot, 0, 0,
                            dF_dY, ii * ny, (j - 1) * nx);
        }
        blasfeo_dgead(ny, nx, 1.0, &ws->df_dx, 0, 0, dF_dY, ii * ny, ii * nx);

        // Z columns, block-diagonal: clear the band, then write the one nonzero block
        if (nz > 0)
        {
            blasfeo_dgese(ny, nZ, 0.0, dF_dY, ii * ny, nX);
            blasfeo_dgecp(ny, nz, &ws->df_dz, 0, 0, dF_dY, ii * ny, nX + ii * nz);
        }

        // dF_dxu block row i
        blasfeo_dgecpsc(ny, nx, Di[0] / step, &ws->df_dxdot, 0, 0, dF_dxu, ii * ny, 0);
        blasfeo_dgecp(ny, nu, &ws->df_du, 0, 0, dF_dxu, ii * ny, nx);
    }  // end ii

    return;
}



/* One sub-step of the second-order adjoint. lambdaY solves dF_dY' lambdaY = -S' lambda_x,
 * and the curvature of this sub-step is accumulated into Hess in the original (x0, u)
 * coordinates, since dY_dxu and S_forw are already chained.
 *
 * Writing y = (x, xdot, z, u) for the argument list F is differentiated against,
 * lambdaY' F = sum_i lambdaY_i' F(y_i) is *linear* in F, so the bracket of the congruence
 * is the plain Hessian of lambdaY_i' F -- one impl_ode_hess call per state node, with the
 * multiplier read straight out of lambdaY at offset i*ny.
 *
 * Only the upper triangle of Hess is built here; the caller closes with dtrtr_u.
 */
static void sim_irm_hess_accumulate(sim_irm_ctx *c, int ss, struct blasfeo_dmat *dY_dxu, struct blasfeo_dmat *S_forw)
{
    sim_irm_dims *dims = c->dims;
    sim_irm_memory *mem = c->mem;
    sim_irm_workspace *ws = c->ws;
    irm_model *model = c->model;

    int nx = dims->nx;
    int nu = dims->nu;
    int nz = dims->nz;
    int ns = c->opts->ns;
    int nn = ns + 1;
    int ny = nx + nz;
    int nX = ns * nx;
    int nxu = nx + nu;
    int nh = 2 * nx + nz + nu;

    double step = c->step;
    acados_timer timer_ad;

    c->x_in.x = &ws->Y_traj[ss];
    c->z_in.x = &ws->Y_traj[ss];

    for (int ii = 0; ii < ns; ii++)
    {
        const double *Di = mem->Ds + ii * nn;

        c->x_in.xi = ii * nx;
        c->z_in.xi = nX + ii * nz;
        blasfeo_dveccpsc(nx, Di[0] / step, &ws->xn_traj[ss], 0, &ws->xtdot, 0);
        for (int j = 1; j < nn; j++)
        {
            blasfeo_daxpy(nx, Di[j] / step, &ws->Y_traj[ss], (j - 1) * nx,
                          &ws->xtdot, 0, &ws->xtdot, 0);
        }
        c->t_current = c->t_step_start + mem->s_node[ii + 1] * step;

        /* dxkzu_dw0 = dy_i/d(x0,u). dY_dxu holds -dY/d(x0,u), hence the sign flips.
         * The x and z rows are plain copies, since x_p(d_i) = X_i and z_p(d_i) = Z_i. */
        blasfeo_dgecpsc(nx, nxu, -1.0, dY_dxu, ii * nx, 0, &ws->dxkzu_dw0, 0, 0);
        blasfeo_dgecpsc(nx, nxu, Di[0] / step, S_forw, 0, 0, &ws->dxkzu_dw0, nx, 0);
        for (int j = 1; j < nn; j++)
        {
            blasfeo_dgead(nx, nxu, -Di[j] / step, dY_dxu, (j - 1) * nx, 0,
                          &ws->dxkzu_dw0, nx, 0);
        }
        if (nz > 0)
            blasfeo_dgecpsc(nz, nxu, -1.0, dY_dxu, nX + ii * nz, 0, &ws->dxkzu_dw0, 2 * nx, 0);
        blasfeo_dgese(nu, nxu, 0.0, &ws->dxkzu_dw0, 2 * nx + nz, 0);
        blasfeo_ddiare(nu, 1.0, &ws->dxkzu_dw0, 2 * nx + nz, nx);

        // Theta_i, with the multiplier taken as block ii of lambdaY, which is
        // indexed by equation and so runs in steps of ny
        c->hess_lam_in.xi = ii * ny;

        acados_tic(&timer_ad);
        model->impl_ode_hess->evaluate(model->impl_ode_hess, c->hess_type_in, c->hess_in,
                                       c->hess_type_out, c->hess_out);
        c->timing_ad += acados_toc(&timer_ad);

        /* Hess += dxkzu_dw0' * Theta_i * dxkzu_dw0. The u rows of dxkzu_dw0 are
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

    if (opts->ns != opts->tableau_size)
    {
        printf("Error in sim_irm: the Butcher tableau size does not match ns");
        exit(1);
    }

    if (opts->num_quads <= opts->ns)
    {
        printf("Error in sim_irm: must have num_quads > ns\n");
        exit(1);
    }

    void *dims_ = in->dims;
    sim_irm_dims *dims = (sim_irm_dims *) dims_;
    sim_irm_memory *mem = (sim_irm_memory *) mem_;

    // before the workspace cast: its layout depends on num_quads
    if (mem->nq != opts->num_quads)
    {
        printf("sim_irm: the workspace and grid were built for num_quads = %d but %d is requested.\n"
               "num_quads must be fixed before the integrator memory is allocated.\n",
               mem->nq, opts->num_quads);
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
    if (model->impl_ode_fun_jac_x_xdot_z == NULL || model->impl_ode_jac_x_xdot_u_z == NULL)
    {
        printf("sim_irm: impl_ode_fun_jac_x_xdot_z / impl_ode_jac_x_xdot_u_z must both be provided.\n");
        exit(1);
    }
    if (opts->jac_reuse && model->impl_ode_fun == NULL)
    {
        printf("sim_irm: jac_reuse requires impl_ode_fun.\n");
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

    // impl_ode_fun_jac_x_xdot_z; the residual lands in block q of the stacked rq
    c->rq_out.x = ws->rq;
    c->rq_out.xi = 0;
    c->funjac_type_out[0] = BLASFEO_DVEC_ARGS;
    c->funjac_out[0] = &c->rq_out;
    c->funjac_type_out[1] = BLASFEO_DMAT;
    c->funjac_out[1] = &ws->df_dx;
    c->funjac_type_out[2] = BLASFEO_DMAT;
    c->funjac_out[2] = &ws->df_dxdot;
    c->funjac_type_out[3] = BLASFEO_DMAT;
    c->funjac_out[3] = &ws->df_dz;

    // impl_ode_jac_x_xdot_u_z
    c->jac_type_out[0] = BLASFEO_DMAT;
    c->jac_out[0] = &ws->df_dx;
    c->jac_type_out[1] = BLASFEO_DMAT;
    c->jac_out[1] = &ws->df_dxdot;
    c->jac_type_out[2] = BLASFEO_DMAT;
    c->jac_out[2] = &ws->df_du;
    c->jac_type_out[3] = BLASFEO_DMAT;
    c->jac_out[3] = &ws->df_dz;

    // impl_ode_hess; the multiplier is one ny-block of lambdaY, selected per node by xi
    c->hess_lam_in.x = ws->lambdaY;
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

    /* ---- integration ---- */
    for (int ss = 0; ss < num_steps; ss++)
    {
        /* the collocation system and the entry sensitivity are kept per sub-step only
         * when the backward sweep will come back for them */
        struct blasfeo_dmat *dF_dY_ss = &ws->dF_dY[with_adj ? ss : 0];
        struct blasfeo_dmat *dF_dxu_ss = &ws->dF_dxu[with_adj ? ss : 0];
        struct blasfeo_dmat *dY_dxu_ss = &ws->dY_dxu[with_adj ? ss : 0];
        struct blasfeo_dmat *S_forw_ss = &ws->S_forw[with_adj ? ss : 0];
        struct blasfeo_dmat *S_forw_next = &ws->S_forw[with_adj ? ss + 1 : 0];
        int *ipiv_ss = ws->ipiv + (with_adj ? ss * nY : 0);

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
        for (int iter = 0; iter < newton_iter; iter++)
        {
            int jac_update = !opts->jac_reuse || (ss == 0 && iter == 0);

            sim_irm_assemble(c, jac_update);

            // Gauss-Newton step: H = Jq'Jq is symmetric positive definite
            acados_tic(&timer_la);
            if (jac_update)
            {
                blasfeo_dsyrk_ut(nY, nq * ny, 1.0, ws->Jq, 0, 0, ws->Jq, 0, 0,
                                 0.0, ws->Hmat, 0, 0, ws->Hmat, 0, 0);
                // only the upper triangle was assembled, mirror it before dpotrf_l
                blasfeo_dtrtr_u(nY, ws->Hmat, 0, 0, ws->Hmat, 0, 0);
                blasfeo_dpotrf_l(nY, ws->Hmat, 0, 0, ws->Hmat, 0, 0);
            }
            blasfeo_dgemv_t(nq * ny, nY, 1.0, ws->Jq, 0, 0, ws->rq, 0, 0.0, ws->dY, 0, ws->dY, 0);
            blasfeo_dtrsv_lnn(nY, ws->Hmat, 0, 0, ws->dY, 0, ws->dY, 0);
            blasfeo_dtrsv_ltn(nY, ws->Hmat, 0, 0, ws->dY, 0, ws->dY, 0);
            timing_la += acados_toc(&timer_la);

            blasfeo_daxpy(nY, -1.0, ws->dY, 0, ws->Y, 0, ws->Y, 0);

            if (opts->newton_tol > 0)
            {
                double nrm;
                blasfeo_dvecnrm_inf(nY, ws->dY, 0, &nrm);
                if (nrm < opts->newton_tol)
                    break;
            }
        }

        if (with_adj)
            blasfeo_dveccp(nY, ws->Y, 0, &ws->Y_traj[ss], 0);

        if (mem->export_stages && opts->sens_forw)
            blasfeo_unpack_dvec(nY, ws->Y, 0, mem->irm_export_Y_traj + ss * nY, 1);

        /* forward sensitivity: differentiate the square collocation system at Y* */
        if (opts->sens_forw)
        {
            sim_irm_forw(c, dF_dY_ss, dF_dxu_ss);

            // dF_dY is nonsymmetric, so this is always an LU with row pivoting
            acados_tic(&timer_la);
            blasfeo_dgetrf_rp(nY, nY, dF_dY_ss, 0, 0, dF_dY_ss, 0, 0, ipiv_ss);
            timing_la += acados_toc(&timer_la);

            // chain the entry-local rhs through the incoming S_forw
            if (c->identity_seed)
            {
                blasfeo_dgecp(nY, nxu, dF_dxu_ss, 0, 0, dY_dxu_ss, 0, 0);
            }
            else
            {
                blasfeo_dgemm_nn(nY, nxu, nx, 1.0, dF_dxu_ss, 0, 0, S_forw_ss, 0, 0,
                                 0.0, dY_dxu_ss, 0, 0, dY_dxu_ss, 0, 0);
                blasfeo_dgead(nY, nu, 1.0, dF_dxu_ss, 0, nx, dY_dxu_ss, 0, nx);
            }

            acados_tic(&timer_la);
            blasfeo_drowpe(nY, ipiv_ss, dY_dxu_ss);
            blasfeo_dtrsm_llnu(nY, nxu, 1.0, dF_dY_ss, 0, 0, dY_dxu_ss, 0, 0, dY_dxu_ss, 0, 0);
            blasfeo_dtrsm_lunn(nY, nxu, 1.0, dF_dY_ss, 0, 0, dY_dxu_ss, 0, 0, dY_dxu_ss, 0, 0);
            timing_la += acados_toc(&timer_la);

            // dY_dxu now holds -dY/d(x0,u), since the rhs went into the solve as F_xi
            // rather than -F_xi; x_next is the last stage, so the outgoing S_forw is
            // minus its last block row
            blasfeo_dgecpsc(nx, nxu, -1.0, dY_dxu_ss, (ns - 1) * nx, 0, S_forw_next, 0, 0);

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
                            s -= mem->Ez_0[j - 1] * blasfeo_dgeex1(dY_dxu_ss, nX + (j - 1) * nz + ii, jj);
                        out->S_algebraic[ii + jj * nz] = s;
                    }
                }
            }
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

    // store the endpoint derivative as the guess for the next call
    blasfeo_unpack_dvec(nx, &ws->xtdot, 0, mem->xdot, 1);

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
            c->t_step_start = in->t0 + ss * step;

            // dF_dY' lambdaY = -S' lambda_x, with S picking the last stage block. The
            // rhs is placed at the *unknown* offset of X_ns. No tableau weights:
            // x_next is the last nodal value, not a quadrature sum.
            blasfeo_dvecse(nY, 0.0, ws->lambdaY, 0);
            blasfeo_dveccpsc(nx, -1.0, ws->lambda, 0, ws->lambdaY, (ns - 1) * nx);

            // the stored LU, transposed
            acados_tic(&timer_la);
            blasfeo_dtrsv_utn(nY, &ws->dF_dY[ss], 0, 0, ws->lambdaY, 0, ws->lambdaY, 0);
            blasfeo_dtrsv_ltu(nY, &ws->dF_dY[ss], 0, 0, ws->lambdaY, 0, ws->lambdaY, 0);
            blasfeo_dvecpei(nY, ws->ipiv + ss * nY, ws->lambdaY, 0);
            timing_la += acados_toc(&timer_la);

            /* lambda <- [ A' lambda_x ; lambda_u + B' lambda_x ], with [A|B] the local
             * dx_next/d(xn,u). Since [A|B]' lambda_x = dF_dxu' lambdaY, the whole carry
             * is one gemv against the assembled rhs, and [A|B] is never formed. The x
             * block is cleared first: x_next = X_ns has no direct x_n term. */
            blasfeo_dvecse(nx, 0.0, ws->lambda, 0);
            blasfeo_dgemv_t(nY, nxu, 1.0, &ws->dF_dxu[ss], 0, 0, ws->lambdaY, 0,
                            1.0, ws->lambda, 0, ws->lambda, 0);

            if (opts->sens_hess)
                sim_irm_hess_accumulate(c, ss, &ws->dY_dxu[ss], &ws->S_forw[ss]);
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
