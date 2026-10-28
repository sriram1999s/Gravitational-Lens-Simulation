#include "common.cuh"
#include "masses.cuh"
#include "trace.cuh"
#include "preview.cuh"
#include "physics.cuh"   

int main()
{
    Params p;
    p.width            = 1024;
    p.height           = 768;
    p.fov_y            = 0.5f;
    p.obs_pos          = make_float3(0.f, 0.f, 0.f);
    p.z_lens           = 50.f;
    p.lens_half_extent = 40.f;   
                                 
    p.z_src            = 100.f;
    p.step             = 0.25f;  
    p.max_steps        = 1000;
    #if LENS_PREVIEW
    p.src_checker_size = 2.f;
    #endif
   

    size_t n = (size_t)p.width * p.height;

    // ---- masses: host test data (replace with a file loader later) ----
    HostMasses hm;
    hm.x = { -2.f,  3.f };
    hm.y = {  0.f,  1.f };
    hm.z = { 50.f, 51.f };
    hm.k = {  1.f,  0.5f };

    Masses m = upload_masses(hm, 4e-4f);
    if (!verify_masses(m, hm)) return 1;

    float2* d_src = nullptr;
    uchar4* d_img = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, n * sizeof(float2)));
#if LENS_PREVIEW
    CUDA_CHECK(cudaMalloc(&d_img, n * sizeof(uchar4)));
#endif

    launch_trace(p, m, d_src, d_img);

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
    free_masses(m);
    return 0;
}
