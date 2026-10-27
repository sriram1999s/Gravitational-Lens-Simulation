#pragma once

#include "common.cuh"

#if LENS_PREVIEW
// preview shader
// RN just colours source plane like a checkerboaard
__device__ inline uchar4 shade_source(float2 s, float checker)
{
    int ix = (int)floorf(s.x / checker);
    int iy = (int)floorf(s.y / checker);
    unsigned char v = ((ix + iy) & 1) ? 230 : 40;
    return make_uchar4(v, v, v, 255);
}

inline void write_ppm(const char* path, const uchar4* img, int w, int h)
{
    FILE* f = fopen(path, "wb");
    if (!f) { perror("fopen"); exit(1); }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; ++i) fwrite(&img[i], 1, 3, f);   // RGB only, drop alpha
    fclose(f);
}
#endif
