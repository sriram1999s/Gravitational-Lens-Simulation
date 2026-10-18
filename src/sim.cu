#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <vector>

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
__host__ __device__ inline float3 operator*(float3 a, float s)  { return make_float3(a.x*s, a.y*s, a.z*s); }
__host__ __device__ inline float  dot(float3 a, float3 b)       { return a.x*b.x + a.y*b.y + a.z*b.z; }
__host__ __device__ inline float3 normalize(float3 a)           { return a * (1.0f / sqrtf(dot(a, a))); }

// Mass points as separate device arrays (structure-of-arrays)
struct Masses {
    const float *x, *y, *z;   // positions
    const float *k;           // strength of each mass
    int   n;                  // number of mass points
    float eps2;               // softening term, squared
};

struct Params {
    int    width, height;      // observer-plane resolution in pixels
    float  fov_y;              // vertical field of view
    float3 obs_pos;            // observer position

    float  z_lens;             // lens center along z
    float  lens_half_extent;   
    float  z_src;              // source plane position along z

    float  step;               // ray-march step length
    int    max_steps;          // hard cap on steps per ray
    
    #if LENS_PREVIEW
    // this is a preview parameter for source (checkerboard)
    float  src_checker_size;
    #endif
};

struct Ray {
    float3 pos;
    float3 dir;                // normalized
};

__device__ __forceinline__ void integrate_step(Ray& r, const Params& p, float ds)
{
    (void)r; (void)p; (void)ds;
    // NO-OP: ray travels in a straight line
}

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
#endif

__global__ void trace_kernel(Params p, Masses m, float2* src_map, uchar4* image)
{
    (void)m;   // not used yet; integrate_step will consume it later
    // mapping cuda thread to 2d grid
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    // check if within dimensions of observer plane
    if (px >= p.width || py >= p.height) 
        return;
    
    // map to flat array (for output buffer)
    int idx = py * p.width + px;
    

    // pixel turned into ray
    float aspect = (float)p.width / (float)p.height; // aspect ratip locks the horizontal fov with vertical fov (I) 
    // taking half of the fov, considering the image plane is 1 unit away from the obever, we can compute height of plane's upper half as tan(1*fov_y/2) 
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
        // intergrate and update ray position based on caluclated direction
        integrate_step(r, p, p.step);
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

#if LENS_PREVIEW
static void write_ppm(const char* path, const uchar4* img, int w, int h)
{
    FILE* f = fopen(path, "wb");
    if (!f) { perror("fopen"); exit(1); }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; ++i) fwrite(&img[i], 1, 3, f);   // RGB only, drop alpha
    fclose(f);
}
#endif

int main()
{
    Params p;
    p.width            = 1024;
    p.height           = 768;
    p.fov_y            = 0.5f;
    p.obs_pos          = make_float3(0.f, 0.f, 0.f);
    p.z_lens           = 50.f;
    p.lens_half_extent = 10.f;
    p.z_src            = 100.f;
    p.step             = 0.5f;
    p.max_steps        = 1000;
    #if LENS_PREVIEW
    p.src_checker_size = 2.f;
    #endif

    size_t n = (size_t)p.width * p.height;
    
        // ---- masses: host test data (replace with a file loader later) ----
    std::vector<float> hx = { -2.f,  3.f };
    std::vector<float> hy = {  0.f,  1.f };
    std::vector<float> hz = { 50.f, 51.f };
    std::vector<float> hk = {  1.f,  0.5f };
    int    nm = (int)hx.size();
    size_t mb = nm * sizeof(float);

    // ---- masses: device arrays ----
    float *dx = nullptr, *dy = nullptr, *dz = nullptr, *dk = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, mb));
    CUDA_CHECK(cudaMalloc(&dy, mb));
    CUDA_CHECK(cudaMalloc(&dz, mb));
    CUDA_CHECK(cudaMalloc(&dk, mb));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), mb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), mb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dz, hz.data(), mb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), mb, cudaMemcpyHostToDevice));
    Masses m = { dx, dy, dz, dk, nm, 4e-4f };

    // ---- test: copy back and compare with the originals ----
    {
        std::vector<float> cx(nm), cy(nm), cz(nm), ck(nm);
        CUDA_CHECK(cudaMemcpy(cx.data(), dx, mb, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cy.data(), dy, mb, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cz.data(), dz, mb, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.data(), dk, mb, cudaMemcpyDeviceToHost));
        for (int i = 0; i < nm; ++i) {
            if (cx[i] != hx[i] || cy[i] != hy[i] || cz[i] != hz[i] || ck[i] != hk[i]) {
                printf("masses round-trip FAILED at index %d\n", i);
                exit(1);
            }
        }
        printf("masses round-trip OK (%d points)\n", nm);
    }

    float2* d_src = nullptr;
    uchar4* d_img = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, n * sizeof(float2)));
#if LENS_PREVIEW
    CUDA_CHECK(cudaMalloc(&d_img, n * sizeof(uchar4)));
#endif
    dim3 block(16, 16);
    dim3 grid((p.width  + block.x - 1) / block.x,
              (p.height + block.y - 1) / block.y);

    trace_kernel<<<grid, block>>>(p, m, d_src, d_img);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float2* h_src = (float2*)malloc(n * sizeof(float2));
    CUDA_CHECK(cudaMemcpy(h_src, d_src, n * sizeof(float2), cudaMemcpyDeviceToHost));

    float2 c = h_src[(p.height / 2) * p.width + (p.width / 2)];
    printf("center pixel hits source plane at (%f, %f)\n", c.x, c.y);
    
    #if LENS_PREVIEW
    uchar4* h_img = (uchar4*)malloc(n * sizeof(uchar4));
    CUDA_CHECK(cudaMemcpy(h_img, d_img, n * sizeof(uchar4), cudaMemcpyDeviceToHost));
    write_ppm("out.ppm", h_img, p.width, p.height);
    free(h_img);
    CUDA_CHECK(cudaFree(d_img));
#endif

    free(h_src);
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    CUDA_CHECK(cudaFree(dz));
    CUDA_CHECK(cudaFree(dk));
    return 0;
}


