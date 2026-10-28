#pragma once

#include "common.cuh"

// k = 4GM/c^2 expressed in scene length units. A ray that passes a mass at
// impact parameter b is bent by k / b radians in total.
// This is exactly the coefficient in compute_delta_v (phys/gravity.cpp).
constexpr double G_SI = 6.674e-11;   // m^3 kg^-1 s^-2
constexpr double C_SI = 2.998e8;     // m / s  

// Host helper: physical mass -> k in scene units.
//   mass_kg      : mass of this point
//   unit_length_m: how many metres one scene unit represents
inline float k_from_mass(double mass_kg, double unit_length_m)
{
    return (float)(4.0 * G_SI * mass_kg / (C_SI * C_SI) / unit_length_m);
}

// compute_delta_v gives the TOTAL bend over a ray's whole path:
//     delta = sum_i  k_i * b_i / |b_i|^2
// A ray marcher needs that per unit length instead. The local rate is
//     d(dir)/ds = sum_i  (k_i / 2) * b_i / |r_i|^3
// where r_i = mass_i - x and b_i is the part of r_i perpendicular to the ray.
// Integrating along a straight line from -inf to +inf gives exactly k_i / b_i,
// so summing small steps reproduces compute_delta_v, and also handles rays that
// pass several masses at different depths.
__device__ __forceinline__ float3 bend_rate(float3 x, float3 dir, const Masses& m)
{
    float3 a = make_float3(0.f, 0.f, 0.f);
    for (int i = 0; i < m.n; ++i) {
        // r = m - x   (the w vector in compute_delta_v, from the current point)
        float3 r = make_float3(__ldg(&m.x[i]) - x.x,
                               __ldg(&m.y[i]) - x.y,
                               __ldg(&m.z[i]) - x.z);

        // softened 1/|r|^3, so a ray through a mass doesn't divide by zero
        float d2  = dot(r, r) + m.eps2;
        float inv = rsqrtf(d2);

        // per-mass strength m.k[i] instead of the global constant
        float s   = 0.5f * __ldg(&m.k[i]) * inv * inv * inv;

        // impact vector, dir is unit length
        float3 b = r - dir * dot(dir, r);
        a = a + b * s;
    }
    return a;
}


__device__ __forceinline__ void integrate_step(Ray& r, const Params& p, const Masses& m, float ds)
{
    //evaluate the field at the middle of the step instead of the start: second-order accurate for the same step size
    float3 mid = r.pos + r.dir * (0.5f * ds);

    // outside the lens slab the field is treated as zero the ray goes straight and we skip the O(n) loop over masses.

    if (fabsf(mid.z - p.z_lens) > p.lens_half_extent) return;

    float3 a = bend_rate(mid, r.dir, m);

    // normalized and lens_scale removed
    r.dir = normalize(r.dir + a * ds);
}

