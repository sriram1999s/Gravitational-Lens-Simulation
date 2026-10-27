#pragma once

#include "common.cuh"

// precomputed 4GM/c^2 value
constexpr float CONSTANT_COMPONENT = (float)(4.0 * 6.67e-11 * 1e6 / (2.99 * 2.99e16));

__device__ __forceinline__ void integrate_step(Ray& r, const Params& p, const Masses& m, float ds)
{
    float3 dv = make_float3(0.f, 0.f, 0.f);
    const float dir_norm = dot(r.dir, r.dir);

    for (int i = 0; i < m.n; ++i) {
        // w = m - p
        float3 w = make_float3(m.x[i] - r.pos.x, m.y[i] - r.pos.y, m.z[i] - r.pos.z);

        // b = w - p_c, where p_c = dir * dot(dir, w) / |dir|^2
        float3 b = w + r.dir * (-dot(r.dir, w) / dir_norm);

        float b2 = dot(b, b) + m.eps2;     // softened so b = 0 doesn't divide by zero
        float d2 = dot(w, w) + m.eps2;     // |w|^2 = b^2 + s^2

        // friend's term: CONST * b / |b|^2
        float3 term = b * (CONSTANT_COMPONENT / b2);

        // this step's share of the total: ds * b^2 / (2 d^3)
        float weight = ds * b2 * rsqrtf(d2) / (2.0f * d2);

        dv = dv + term * weight;
    }
    r.dir = normalize(r.dir + dv * p.lens_scale);
}
