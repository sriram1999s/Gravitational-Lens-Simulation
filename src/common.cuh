#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#ifndef LENS_PREVIEW
#define LENS_PREVIEW 1
#endif

// CUDA checker
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err__ = (call);                                         \
        if (err__ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                             \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

__host__ __device__ inline float3 operator+(float3 a, float3 b) { return make_float3(a.x+b.x, a.y+b.y, a.z+b.z); }
// added subtraction, used by the impact-vector math in physics.cuh
__host__ __device__ inline float3 operator-(float3 a, float3 b) { return make_float3(a.x-b.x, a.y-b.y, a.z-b.z); }
__host__ __device__ inline float3 operator*(float3 a, float s)  { return make_float3(a.x*s, a.y*s, a.z*s); }
__host__ __device__ inline float  dot(float3 a, float3 b)       { return a.x*b.x + a.y*b.y + a.z*b.z; }
__host__ __device__ inline float3 normalize(float3 a)           { return a * (1.0f / sqrtf(dot(a, a))); }

// Mass points as separate device arrays (structure-of-arrays)
struct Masses {
    const float *x, *y, *z;   // positions
    const float *k;           // [CHANGED] strength of each mass: k = 4GM/c^2 in scene units
                              //           (bend = k / b radians). See k_from_mass() in physics.cuh
    int   n;                  // number of mass points
    float eps2;               // softening term, squared
};

// Most source planes one render can record (multi-plane lensing, --z-src Z1,Z2,...)
#define MAX_SRC_PLANES 4

struct Params {
    int    width, height;      // observer-plane resolution in pixels
    int    ss;                 // super-sampling: ss x ss rays per pixel (1 = one ray through the centre)
    float  fov_y;              // vertical field of view
    float3 obs_pos;            // observer position

    float  z_lens;             // lens center along z
    float  lens_half_extent;   // [CHANGED] comment only: gravity is applied only for |z - z_lens| < this
    float  z_src;              // farthest source plane along z (= z_srcs[n_src - 1])
    int    n_src;              // number of source planes (1 .. MAX_SRC_PLANES)
    float  z_srcs[MAX_SRC_PLANES];   // source planes along z, nearest first (non-decreasing).
                               // A ray records where it crosses each one and keeps going, so
                               // masses behind a nearer plane still bend light from farther ones.

    float  step;               // ray-march step length
    int    max_steps;          // hard cap on steps per ray

    #if LENS_PREVIEW
    // this is a preview parameter for source (checkerboard)
    float  src_checker_size;
    #endif

    //removed `float lens_scale;` -- masses now carry their real strength in k
};

struct Ray {
    float3 pos;
    float3 dir;                // normalized
};
