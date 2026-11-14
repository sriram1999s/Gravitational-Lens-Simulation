#include <chrono>
#include <cstring>
#include <string>
#include <omp.h>

#include "common.cuh"
#include "masses.cuh"
#include "trace.cuh"
#include "preview.cuh"
#include "physics.cuh"
#include "ply_loader.hpp"

// ---------------------------------------------------------------------------
// Usage:
//   ./lens                                   built-in two-mass demo (as before)
//   ./lens --ply scene.ply [options]          masses from a point cloud
//
// PLY coordinates are relative to the lens centre: a point at (0,0,0) in the
// file sits at (0, 0, z_lens) in the scene. Use --absolute to disable the shift.
// Every point has equal mass; the total strength k_total = 4GM_total/c^2 (scene
// units) is split evenly, so the physics does not change with point count.
//
// The last stdout line is a JSON object with run statistics (read by server/app.py).
// ---------------------------------------------------------------------------

static void usage()
{
    printf(
        "usage: lens [--ply FILE] [options]\n"
        "  --ply FILE        point-cloud masses (ascii or binary_little_endian PLY)\n"
        "  --absolute        do not shift PLY z by z_lens\n"
        "  --k-total K       total lens strength 4GM/c^2 in scene units (default 1.0)\n"
        "  --k-point K       per-point strength (overrides --k-total)\n"
        "  --width W         image width  (default 1024)\n"
        "  --height H        image height (default 768)\n"
        "  --ss N            super-sampling: N x N rays per pixel, colours averaged (default 1, max 8)\n"
        "  --fov F           vertical field of view, radians (default 0.5)\n"
        "  --z-lens Z        lens centre along z (default 50)\n"
        "  --z-src Z         source plane along z (default 100)\n"
        "  --step S          ray-march step (default 0.25)\n"
        "  --slab H          gravity slab half-extent around z_lens (default: max(40, mass extent + 2))\n"
        "  --eps E           softening length (default 0.02)\n"
        "  --checker C       source checkerboard size (default 2)\n"
        "  --out FILE        output image (default out.ppm)\n"
        "  --src-map FILE    also write where each pixel's ray hits the source plane:\n"
        "                    width*height*N*N pairs of little-endian float32 (x, y). Pixel-major,\n"
        "                    row-major from the top-left pixel; each pixel holds its N*N sub-samples\n"
        "                    in sub-pixel row-major order. NaN = ray never reached the plane\n");
}

int main(int argc, char** argv)
{
    Params p;
    p.width            = 1024;
    p.height           = 768;
    p.ss               = 1;
    p.fov_y            = 0.5f;
    p.obs_pos          = make_float3(0.f, 0.f, 0.f);
    p.z_lens           = 50.f;
    p.lens_half_extent = -1.f;   // auto
    p.z_src            = 100.f;
    p.step             = 0.25f;
    p.max_steps        = 0;      // auto
    #if LENS_PREVIEW
    p.src_checker_size = 2.f;
    #endif

    std::string ply_path, out_path = "out.ppm", src_map_path;
    bool  absolute = false;
    float k_total = 1.0f, k_point = -1.f, eps = 0.02f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](void) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if      (a == "--ply")      ply_path = next();
        else if (a == "--absolute") absolute = true;
        else if (a == "--k-total")  k_total  = (float)atof(next());
        else if (a == "--k-point")  k_point  = (float)atof(next());
        else if (a == "--width")    p.width  = atoi(next());
        else if (a == "--height")   p.height = atoi(next());
        else if (a == "--ss")       p.ss     = atoi(next());
        else if (a == "--fov")      p.fov_y  = (float)atof(next());
        else if (a == "--z-lens")   p.z_lens = (float)atof(next());
        else if (a == "--z-src")    p.z_src  = (float)atof(next());
        else if (a == "--step")     p.step   = (float)atof(next());
        else if (a == "--slab")     p.lens_half_extent = (float)atof(next());
        else if (a == "--eps")      eps      = (float)atof(next());
        else if (a == "--out")      out_path = next();
        else if (a == "--src-map")  src_map_path = next();
        #if LENS_PREVIEW
        else if (a == "--checker")  p.src_checker_size = (float)atof(next());
        #endif
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
    }
    if (p.width <= 0 || p.height <= 0 || p.step <= 0.f || p.z_src <= p.obs_pos.z) {
        fprintf(stderr, "invalid width/height/step/z-src\n");
        return 2;
    }
    if (p.ss < 1 || p.ss > 8) {
        fprintf(stderr, "--ss must be between 1 and 8\n");
        return 2;
    }

    // ---- masses ----
    HostMasses hm;
    if (ply_path.empty()) {
        // built-in demo (unchanged from the original test data)
        hm.x = { -2.f,  3.f };
        hm.y = {  0.f,  1.f };
        hm.z = { 50.f, 51.f };
        hm.k = {  1.f,  0.5f };
        k_total = 1.5f;
    } else {
        PlyPoints pts;
        std::string err;
        if (!load_ply(ply_path, pts, err)) { fprintf(stderr, "PLY error: %s\n", err.c_str()); return 1; }
        if (pts.size() == 0) { fprintf(stderr, "PLY has no vertices\n"); return 1; }

        const float shift = absolute ? 0.f : p.z_lens;
        const float kp    = (k_point > 0.f) ? k_point : k_total / (float)pts.size();
        if (k_point > 0.f) k_total = k_point * (float)pts.size();

        hm.x = pts.x; hm.y = pts.y; hm.z = pts.z;
        for (float& z : hm.z) z += shift;
        hm.k.assign(pts.size(), kp);
    }

    // ---- derived params ----
    // mass-weighted centroid, used for the predicted Einstein radius
    double sk = 0, cx = 0, cy = 0, cz = 0, zext = 0;
    for (int i = 0; i < hm.size(); ++i) {
        sk += hm.k[i]; cx += hm.k[i] * hm.x[i]; cy += hm.k[i] * hm.y[i]; cz += hm.k[i] * hm.z[i];
        zext = fmax(zext, fabs(hm.z[i] - p.z_lens));
    }
    cx /= sk; cy /= sk; cz /= sk;

    if (p.lens_half_extent < 0.f) p.lens_half_extent = (float)fmax(40.0, zext + 2.0);
    if (p.max_steps <= 0) p.max_steps = (int)ceil(2.0 * (p.z_src - p.obs_pos.z) / p.step) + 16;

    // Point-lens Einstein angle for the whole mass at its centroid:
    //   theta_E^2 = k * D_ls / (D_l * D_s)
    double D_l = cz - p.obs_pos.z, D_s = p.z_src - p.obs_pos.z, D_ls = p.z_src - cz;
    double theta_E = (D_l > 0 && D_ls > 0) ? sqrt(k_total * D_ls / (D_l * D_s)) : 0.0;

    size_t n  = (size_t)p.width * p.height;          // pixels
    size_t nn = (size_t)p.ss * p.ss;                 // rays per pixel
    size_t ns = n * nn;                              // rays (= src-map entries)

    // get number of GPUs
    int ndev; CUDA_CHECK(cudaGetDeviceCount(&ndev));
    
    float2* h_src = (float2*)malloc(ns * sizeof(float2));
    if (!h_src) { fprintf(stderr, "out of host memory for %zu rays\n", ns); return 1; }
#if LENS_PREVIEW
    uchar4* h_img = (uchar4*)malloc(n * sizeof(uchar4));
#endif
    // auto t0 = std::chrono::high_resolution_clock::now();
    double kernel_ms = 0.0;
    #pragma omp parallel num_threads(ndev) reduction(max:kernel_ms) 
    {
        int tid = omp_get_thread_num();
        CUDA_CHECK(cudaSetDevice(tid));
        int row0  = (long)p.height * tid       / ndev;
        int nrows = (long)p.height * (tid + 1) / ndev - row0;

        size_t strip_rays = (size_t)nrows * p.width * nn;
        size_t strip_pix  = (size_t)nrows * p.width;
        float2* d_src = nullptr;  uchar4* d_img = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, strip_rays * sizeof(float2)));
#if LENS_PREVIEW
        CUDA_CHECK(cudaMalloc(&d_img, strip_pix * sizeof(uchar4)));
#endif
        Masses m = upload_masses(hm, eps * eps);
        if (tid == 0 && !verify_masses(m, hm)) exit(1);
        
        double k0 = omp_get_wtime();
        launch_trace(p, m, d_src, d_img, row0, nrows);          // synchronises before returning
        kernel_ms = (omp_get_wtime() - k0) * 1000.0;
        CUDA_CHECK(cudaMemcpy(h_src + (size_t)row0 * p.width * nn, d_src, strip_rays * sizeof(float2), cudaMemcpyDeviceToHost));
#if LENS_PREVIEW
        CUDA_CHECK(cudaMemcpy(h_img + (size_t)row0 * p.width, d_img, strip_pix * sizeof(uchar4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_img));
#endif
        CUDA_CHECK(cudaFree(d_src));
        free_masses(m);
    }
    // auto t1 = std::chrono::high_resolution_clock::now();
    // double kernel_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    size_t hits = 0;   // rays that reached the source plane
    for (size_t i = 0; i < ns; ++i) if (h_src[i].x == h_src[i].x) ++hits;   // NaN = miss

    if (!src_map_path.empty()) {
        FILE* f = fopen(src_map_path.c_str(), "wb");
        if (!f) { perror("src-map"); return 1; }
        fwrite(h_src, sizeof(float2), ns, f);   // float2 = {x, y}, packed, little-endian on x86
        fclose(f);
    }

    float2 c = h_src[((size_t)(p.height / 2) * p.width + (p.width / 2)) * nn];   // its first sub-sample
    printf("center pixel hits source plane at (%f, %f)\n", c.x, c.y);

#if LENS_PREVIEW
    write_ppm(out_path.c_str(), h_img, p.width, p.height);
    free(h_img);
#endif

    // machine-readable summary (last line)
    printf("{\"n_masses\": %d, \"k_total\": %g, \"k_point\": %g, \"width\": %d, \"height\": %d, "
           "\"fov_y\": %g, \"z_lens\": %g, \"z_src\": %g, \"slab\": %g, \"step\": %g, \"eps\": %g, "
           "\"centroid\": [%g, %g, %g], \"theta_E\": %g, \"ss\": %d, \"hits\": %zu, \"rays\": %zu, \"pixels\": %zu, "
           "\"kernel_ms\": %.3f}\n",
           hm.size(), k_total, hm.k[0], p.width, p.height, p.fov_y, p.z_lens, p.z_src,
           p.lens_half_extent, p.step, eps, cx, cy, cz, theta_E, p.ss, hits, ns, n, kernel_ms);

    free(h_src);
    return 0;
}
