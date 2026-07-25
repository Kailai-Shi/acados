/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */

// acados
#include "acados_solver_{{ name }}.h"

// mex
#include "mex.h"

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    // Usage:
    //   [out, status] = acados_mex_get_irk_stages_{{ name }}(C_ocp, out_len)

    if (nrhs != 2)
    {
        mexErrMsgTxt("acados_mex_get_irk_stages: Expected 2 arguments: (C_ocp, out_len)");
    }

    // capsule
    long long *ptr = (long long *) mxGetData( mxGetField( prhs[0], 0, "capsule" ) );
    {{ name }}_solver_capsule *capsule = ({{ name }}_solver_capsule *) ptr[0];

    int out_len = (int) mxGetScalar(prhs[1]);

    plhs[0] = mxCreateDoubleMatrix(out_len, 1, mxREAL);
    int status = {{ name }}_acados_get_irk_stages(capsule, mxGetPr(plhs[0]), out_len);

    if (nlhs > 1)
    {
        plhs[1] = mxCreateDoubleScalar((double) status);
    }
}
