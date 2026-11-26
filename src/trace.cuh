#pragma once

#include "common.cuh"

void launch_trace(const Params& p, const Masses& m, float2* d_src, uchar4* d_img, int row0, int nrow);
