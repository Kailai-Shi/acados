/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */

// acados
#include "acados/sim/sim_collocation_utils.h"

// mex
#include "mex.h"

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    // Usage:
    //   [A, b, c] = acados_mex_get_butcher_tableau_{{ name }}(num_stages, collocation_type)
    //   collocation_type: 0 GAUSS_LEGENDRE, 1 GAUSS_RADAU_IIA, 2 EXPLICIT_RUNGE_KUTTA

    if (nrhs != 2)
    {
        mexErrMsgTxt("acados_mex_get_butcher_tableau: Expected 2 arguments: (num_stages, collocation_type)");
    }

    int ns = (int) mxGetScalar(prhs[0]);
    sim_collocation_type collocation_type = (sim_collocation_type) (int) mxGetScalar(prhs[1]);

    mxArray *A = mxCreateDoubleMatrix(ns, ns, mxREAL);
    mxArray *b = mxCreateDoubleMatrix(ns, 1, mxREAL);
    mxArray *c = mxCreateDoubleMatrix(ns, 1, mxREAL);

    acados_size_t work_size = butcher_tableau_work_calculate_size(ns);
    void *work = mxCalloc(work_size > 0 ? work_size : 1, 1);
    calculate_butcher_tableau(ns, collocation_type, mxGetPr(c), mxGetPr(b), mxGetPr(A), work);
    mxFree(work);

    plhs[0] = A;
    if (nlhs > 1)
        plhs[1] = b;
    else
        mxDestroyArray(b);
    if (nlhs > 2)
        plhs[2] = c;
    else
        mxDestroyArray(c);
}
