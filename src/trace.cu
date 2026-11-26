#include "trace.cuh"
#include "physics.cuh"
#include "preview.cuh"

// One thread per ray. With super-sampling (p.ss = N > 1) every pixel sends N x N rays,
// aimed at the centres of an N x N grid of sub-pixels, so the thread grid covers the
// (width*N) x (height*N) sub-pixel image. Neighbouring threads trace neighbouring rays,
// which keeps warps coherent.
//
// src_map layout (pixel-major): pixel i (row-major from the top-left) owns entries
// i*N*N ... i*N*N + N*N - 1, sub-sample index = sy*N + sx (sy counted from the top).
// For N = 1 this is exactly one entry per pixel.

// modified to calculate for one strip of image rows
__global__ void trace_kernel(Params p, Masses m, float2* src_map, int row0, int nrows)
{
    // mapping cuda thread to the 2d sub-pixel grid
    const int N  = p.ss;
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    // check if within dimensions of observer plane
    if (gx >= p.width * N || gy >= nrows * N)
        return;

    // which pixel, and which sub-pixel inside it
    int px = gx / N, sx = gx - px * N;
    int py = gy / N, sy = gy - py * N;
    int global_py = py + row0;

    // map to flat array (for output buffer)
    int idx = (py * p.width + px) * N * N + sy * N + sx;

    // pixel turned into ray
    float aspect = (float)p.width / (float)p.height; // aspect ratio locks the horizontal fov with vertical fov (I)
    // taking half of the fov, considering the image plane is 1 unit away from the observer, we can compute height of plane's upper half as tan(1*fov_y/2)
    float t = tanf(0.5f * p.fov_y);
    // aspect * t gives us the half of planes width, since (I)
    // u and v are calculated w.r.t the center of image plane using interpolation.
    // The ray aims at the centre of its sub-pixel: px + (sx + 0.5)/N (= px + 0.5 when N = 1)
    float fx = px + (sx + 0.5f) / N;
    float fy = global_py + (sy + 0.5f) / N;
    float u = (2.0f * fx / p.width  - 1.0f) * aspect * t;

    float v = (1.0f - 2.0f * fy / p.height) * t;

    Ray r;
    r.pos = p.obs_pos;
    r.dir = normalize(make_float3(u, v, 1.0f));

    // march loop
    // marks when ray hits source plane
    float2 hit_xy = make_float2(NAN, NAN);

    for (int i = 0; i < p.max_steps; ++i) {
        // dont worry about rays that move in opposite directions, does nothing right now
        if (r.dir.z <= 1e-6f) break;

        float dist_to_plane = (p.z_src - r.pos.z) / r.dir.z;
        // if source plane is within one step distance-wise, do not overshoot
        // equate directly to the distance between ray and plane
        if (dist_to_plane <= p.step) {
            float3 q = r.pos + r.dir * dist_to_plane;
            hit_xy = make_float2(q.x, q.y);
            break;
        }
        // integrate and update ray position based on calculated direction
        integrate_step(r, p, m, p.step);
        r.pos = r.pos + r.dir * p.step;
    }

    // write output (NaN = ray never reached the source plane)
    src_map[idx] = hit_xy;
}

#if LENS_PREVIEW
// Preview image: average the shaded colour of each pixel's N x N rays (lost ray = black).

// modified to compute for a strip of rows
__global__ void resolve_kernel(Params p, const float2* src_map, uchar4* image, int row0, int nrows)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= p.width || py >= nrows)
        return;

    const int nn  = p.ss * p.ss;
    const int pix = py * p.width + px;
    float r = 0.f, g = 0.f, b = 0.f;
    for (int s = 0; s < nn; ++s) {
        float2 h = src_map[pix * nn + s];
        if (h.x != h.x) continue;                  // NaN: miss contributes black
        uchar4 c = shade_source(h, p.src_checker_size);
        r += c.x; g += c.y; b += c.z;
    }
    const float inv = 1.0f / nn;
    image[pix] = make_uchar4((unsigned char)(r * inv + 0.5f),
                             (unsigned char)(g * inv + 0.5f),
                             (unsigned char)(b * inv + 0.5f), 255);
}
#endif

void launch_trace(const Params& p, const Masses& m, float2* d_src, uchar4* d_img, int row0, int nrows)
{
    if (nrows <= 0) return;
    dim3 block(16, 16);
    dim3 grid((p.width  * p.ss + block.x - 1) / block.x,
              (nrows * p.ss + block.y - 1) / block.y);

    trace_kernel<<<grid, block>>>(p, m, d_src, row0, nrows);
    CUDA_CHECK(cudaGetLastError());

#if LENS_PREVIEW
    dim3 pgrid((p.width  + block.x - 1) / block.x,
               (nrows + block.y - 1) / block.y);
    resolve_kernel<<<pgrid, block>>>(p, d_src, d_img, row0, nrows);
    CUDA_CHECK(cudaGetLastError());
#else
    (void)d_img;
#endif
    CUDA_CHECK(cudaDeviceSynchronize());
}
