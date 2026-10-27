#include "trace.cuh"
#include "physics.cuh"
#include "preview.cuh"

__global__ void trace_kernel(Params p, Masses m, float2* src_map, uchar4* image)
{
    // mapping cuda thread to 2d grid
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    // check if within dimensions of observer plane
    if (px >= p.width || py >= p.height)
        return;

    // map to flat array (for output buffer)
    int idx = py * p.width + px;

    // pixel turned into ray
    float aspect = (float)p.width / (float)p.height; // aspect ratio locks the horizontal fov with vertical fov (I)
    // taking half of the fov, considering the image plane is 1 unit away from the observer, we can compute height of plane's upper half as tan(1*fov_y/2)
    float t = tanf(0.5f * p.fov_y);
    // aspect * t gives us the half of planes width, since (I)
    // u and v are calculated w.r.t the center of image plane using interpolation
    float u = (2.0f * (px + 0.5f) / p.width  - 1.0f) * aspect * t;

    float v = (1.0f - 2.0f * (py + 0.5f) / p.height) * t;

    Ray r;
    r.pos = p.obs_pos;
    r.dir = normalize(make_float3(u, v, 1.0f));

    // march loop
    // marks when ray hits source plane
    bool hit = false;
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
            hit = true;
            break;
        }
        // integrate and update ray position based on calculated direction
        integrate_step(r, p, m, p.step);
        r.pos = r.pos + r.dir * p.step;
    }

    // write output
    src_map[idx] = hit_xy;
    #if LENS_PREVIEW
    image[idx]   = hit ? shade_source(hit_xy, p.src_checker_size)
                       : make_uchar4(0, 0, 0, 255);
    #else
    (void)image; (void)hit;
    #endif
}

void launch_trace(const Params& p, const Masses& m, float2* d_src, uchar4* d_img)
{
    dim3 block(16, 16);
    dim3 grid((p.width  + block.x - 1) / block.x,
              (p.height + block.y - 1) / block.y);

    trace_kernel<<<grid, block>>>(p, m, d_src, d_img);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
