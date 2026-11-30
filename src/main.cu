#include <algorithm>
#include <climits>
#include <cstring>
#include <string>
#include <vector>
#include <omp.h>
#include <unistd.h>   // gethostname
#ifdef USE_MPI
#include <mpi.h>
#endif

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
// If the PLY has a per-vertex `k` property, each point keeps its own strength
// (so lenses at different depths can have different masses). Otherwise every
// point has equal mass and k_total = 4GM_total/c^2 (scene units) is split evenly,
// so the physics does not change with point count.
//
// Multi-plane lensing: masses may sit at any depth between observer and source,
// and --z-src takes up to MAX_SRC_PLANES comma-separated planes (e.g. 70,100).
// Each ray records where it crosses every plane; the src-map then holds one
// block per plane, nearest first.
//
// The last stdout line is a JSON object with run statistics (read by server/app.py).
// ---------------------------------------------------------------------------

static void usage()
{
    printf(
        "usage: lens [--ply FILE] [options]\n"
        "  --ply FILE        point-cloud masses (ascii or binary_little_endian PLY)\n"
        "  --absolute        do not shift PLY z by z_lens\n"
        "  --k-total K       total lens strength 4GM/c^2 in scene units (default 1.0);\n"
        "                    ignored if the PLY has a per-vertex `k` property\n"
        "  --k-point K       per-point strength (overrides --k-total and PLY `k`)\n"
        "  --width W         image width  (default 1024)\n"
        "  --height H        image height (default 768)\n"
        "  --ss N            super-sampling: N x N rays per pixel, colours averaged (default 1, max 8)\n"
        "  --fov F           vertical field of view, radians (default 0.5)\n"
        "  --z-lens Z        lens centre along z (default 50)\n"
        "  --z-src Z[,Z2..]  source plane(s) along z, nearest first, up to 4 (default 100)\n"
        "  --step S          ray-march step (default 0.25)\n"
        "  --slab H          gravity slab half-extent around z_lens (default: max(40, mass extent + 2))\n"
        "  --eps E           softening length (default 0.02)\n"
        "  --checker C       source checkerboard size (default 2)\n"
        "  --out FILE        output image (default out.ppm)\n"
        "  --src-map FILE    also write where each pixel's ray hits the source plane:\n"
        "                    width*height*N*N pairs of little-endian float32 (x, y). Pixel-major,\n"
        "                    row-major from the top-left pixel; each pixel holds its N*N sub-samples\n"
        "                    in sub-pixel row-major order. NaN = ray never reached the plane.\n"
        "                    With several source planes, one such block per plane, nearest first\n");
}

// "70,100" -> {70, 100}. Returns false on a malformed list.
static bool parse_planes(const char* s, std::vector<float>& out)
{
    out.clear();
    std::string str(s), tok;
    size_t start = 0;
    while (start <= str.size()) {
        size_t comma = str.find(',', start);
        tok = str.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        char* end = nullptr;
        double v = strtod(tok.c_str(), &end);
        if (tok.empty() || end == tok.c_str() || *end != '\0' || !std::isfinite(v)) return false;
        out.push_back((float)v);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

// Even split of `total` items into `parts` contiguous pieces: piece i starts at split(total, i, parts).
// Used at both levels of the decomposition (MPI rank -> rows, OpenMP thread/GPU -> rows of that rank).
static int split(int total, int i, int parts) { return (int)((long)total * i / parts); }

static int run(int argc, char** argv, int rank, int nproc);

// Hybrid MPI + OpenMP + CUDA (cf. as06 pi3.cu):
//   MPI rank        -> a contiguous block of image rows        (one rank per node)
//   OpenMP thread   -> a strip of that block on its own GPU    (one thread per GPU)
//   CUDA thread     -> one ray
// Strips are gathered to rank 0, which writes all output. Build with `make MPI=1`;
// a plain `make` builds the single-process OpenMP + CUDA version (rank 0 of 1).
int main(int argc, char** argv)
{
    int rank = 0, nproc = 1;
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
#endif
    int rc = run(argc, argv, rank, nproc);
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return rc;
}

static int run(int argc, char** argv, int rank, int nproc)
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
    p.n_src            = 1;
    p.z_srcs[0]        = 100.f;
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
        else if (a == "--z-src") {
            const char* v = next();
            std::vector<float> zs;
            if (!parse_planes(v, zs)) { fprintf(stderr, "bad --z-src '%s'\n", v); return 2; }
            if ((int)zs.size() > MAX_SRC_PLANES) {
                fprintf(stderr, "--z-src: at most %d source planes\n", MAX_SRC_PLANES);
                return 2;
            }
            p.n_src = (int)zs.size();
            for (int j = 0; j < p.n_src; ++j) p.z_srcs[j] = zs[j];
            p.z_src = zs.back();
        }
        else if (a == "--step")     p.step   = (float)atof(next());
        else if (a == "--slab")     p.lens_half_extent = (float)atof(next());
        else if (a == "--eps")      eps      = (float)atof(next());
        else if (a == "--out")      out_path = next();
        else if (a == "--src-map")  src_map_path = next();
        #if LENS_PREVIEW
        else if (a == "--checker")  p.src_checker_size = (float)atof(next());
        #endif
        else if (a == "-h" || a == "--help") { if (rank == 0) usage(); return 0; }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
    }
    if (p.width <= 0 || p.height <= 0 || p.step <= 0.f || p.z_srcs[0] <= p.obs_pos.z) {
        fprintf(stderr, "invalid width/height/step/z-src\n");
        return 2;
    }
    for (int j = 1; j < p.n_src; ++j)
        if (p.z_srcs[j] < p.z_srcs[j - 1]) {
            fprintf(stderr, "--z-src planes must be listed nearest first\n");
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

        hm.x = pts.x; hm.y = pts.y; hm.z = pts.z;
        for (float& z : hm.z) z += shift;

        if (k_point > 0.f) {                       // explicit per-point strength wins
            hm.k.assign(pts.size(), k_point);
            k_total = k_point * (float)pts.size();
        } else if (!pts.k.empty()) {               // per-vertex k from the PLY (multi-lens scenes)
            double sum = 0;
            for (float k : pts.k) {
                if (!(k >= 0.f) || !std::isfinite(k)) { fprintf(stderr, "PLY: vertex k must be >= 0\n"); return 1; }
                sum += k;
            }
            if (!(sum > 0)) { fprintf(stderr, "PLY: vertex k values sum to zero\n"); return 1; }
            hm.k = pts.k;
            k_total = (float)sum;
        } else {                                   // equal mass per point
            hm.k.assign(pts.size(), k_total / (float)pts.size());
        }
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

    // Point-lens Einstein angle for the whole mass at its centroid, for each source plane:
    //   theta_E^2 = k * D_ls / (D_l * D_s)
    // (an estimate only when the masses are spread in depth; the tracer itself is exact)
    const int nsrc = p.n_src;
    std::vector<double> theta_E_pl(nsrc);
    for (int j = 0; j < nsrc; ++j) {
        double D_l = cz - p.obs_pos.z, D_s = p.z_srcs[j] - p.obs_pos.z, D_ls = p.z_srcs[j] - cz;
        theta_E_pl[j] = (D_l > 0 && D_ls > 0) ? sqrt(k_total * D_ls / (D_l * D_s)) : 0.0;
    }
    const double theta_E = theta_E_pl[nsrc - 1];   // farthest plane

    size_t n  = (size_t)p.width * p.height;          // pixels
    size_t nn = (size_t)p.ss * p.ss;                 // rays per pixel
    size_t ns = n * nn;                              // rays (= src-map entries per plane)

#ifdef USE_MPI
    // MPI_Gatherv counts/displacements are ints (src-map: 2 floats per ray, image: 4 bytes per pixel)
    if (std::max(ns * 2, n * 4) > (size_t)INT_MAX) {
        if (rank == 0) fprintf(stderr, "image too large for MPI gather (%zu rays)\n", ns);
        return 1;
    }
#endif

    // ---- level 1: this MPI rank's block of rows [rrow0, rrow0 + rnrows) ----
    const int    rrow0  = split(p.height, rank,     nproc);
    const int    rnrows = split(p.height, rank + 1, nproc) - rrow0;
    const size_t rn     = (size_t)rnrows * p.width;   // pixels owned by this rank
    const size_t rns    = rn * nn;                    // rays owned by this rank

    int ndev; CUDA_CHECK(cudaGetDeviceCount(&ndev));   // GPUs visible to this rank

    // host buffers for this rank's rows only (row 0 of the buffer = global row rrow0).
    // src-map: one block of rns rays per source plane, nearest plane first.
    float2* l_src = (float2*)malloc(std::max(rns * nsrc, (size_t)1) * sizeof(float2));
    uchar4* l_img = nullptr;
    if (!l_src) { fprintf(stderr, "rank %d: out of host memory for %zu rays\n", rank, rns); return 1; }
#if LENS_PREVIEW
    l_img = (uchar4*)malloc(std::max(rn, (size_t)1) * sizeof(uchar4));
    if (!l_img) { fprintf(stderr, "rank %d: out of host memory for %zu pixels\n", rank, rn); return 1; }
#endif

    // ---- level 2: one OpenMP thread per GPU, each traces a strip of the rank's block ----
    double kernel_ms = 0.0;
    #pragma omp parallel num_threads(ndev) reduction(max:kernel_ms)
    {
        int tid = omp_get_thread_num();
        CUDA_CHECK(cudaSetDevice(tid));
        int row0  = rrow0 + split(rnrows, tid,     ndev);   // global row (the kernel aims rays with it)
        int nrows = rrow0 + split(rnrows, tid + 1, ndev) - row0;
        size_t off = (size_t)(row0 - rrow0) * p.width;      // pixel offset inside this rank's buffer

        size_t strip_rays = (size_t)nrows * p.width * nn;
        size_t strip_pix  = (size_t)nrows * p.width;
        float2* d_src = nullptr;  uchar4* d_img = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, std::max(strip_rays * nsrc, (size_t)1) * sizeof(float2)));
#if LENS_PREVIEW
        CUDA_CHECK(cudaMalloc(&d_img, strip_pix * sizeof(uchar4)));
#endif
        Masses m = upload_masses(hm, eps * eps);            // device pointers are per GPU
        if (rank == 0 && tid == 0 && !verify_masses(m, hm)) exit(1);

        double k0 = omp_get_wtime();
        launch_trace(p, m, d_src, d_img, row0, nrows);      // synchronises before returning
        kernel_ms = (omp_get_wtime() - k0) * 1000.0;

        // which GPU did what (stderr, so stdout's last line stays the JSON summary)
        int dev_used = -1;
        CUDA_CHECK(cudaGetDevice(&dev_used));
        char host[64] = "?";
        gethostname(host, sizeof(host));
        fprintf(stderr, "rank %d/%d (%s) thread %d: device %d, rows [%d, %d), %.3f ms\n",
                rank, nproc, host, tid, dev_used, row0, row0 + nrows, kernel_ms);

        for (int j = 0; j < nsrc; ++j)   // plane j: strip block j -> rank block j
            CUDA_CHECK(cudaMemcpy(l_src + j * rns + off * nn, d_src + j * strip_rays,
                                  strip_rays * sizeof(float2), cudaMemcpyDeviceToHost));
#if LENS_PREVIEW
        CUDA_CHECK(cudaMemcpy(l_img + off, d_img, strip_pix * sizeof(uchar4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_img));
#endif
        CUDA_CHECK(cudaFree(d_src));
        free_masses(m);
    }

    // ---- gather every rank's rows to rank 0 ----
    float2* h_src = l_src;   // single process: this rank already holds the whole image
    uchar4* h_img = l_img;
#ifdef USE_MPI
    {
        // every rank derives all ranks' row blocks from the same split() formula
        std::vector<int> cnt_src(nproc), dsp_src(nproc), cnt_img(nproc), dsp_img(nproc);
        for (int r = 0; r < nproc; ++r) {
            int r0 = split(p.height, r, nproc), nr = split(p.height, r + 1, nproc) - r0;
            cnt_src[r] = (int)((size_t)nr * p.width * nn * 2);   // floats (x, y per ray)
            dsp_src[r] = (int)((size_t)r0 * p.width * nn * 2);
            cnt_img[r] = nr * p.width * 4;                         // bytes (RGBA per pixel)
            dsp_img[r] = r0 * p.width * 4;
        }
        if (rank == 0) {
            h_src = (float2*)malloc(ns * nsrc * sizeof(float2));
            if (!h_src) { fprintf(stderr, "out of host memory for %zu rays\n", ns); MPI_Abort(MPI_COMM_WORLD, 1); }
#if LENS_PREVIEW
            h_img = (uchar4*)malloc(n * sizeof(uchar4));
            if (!h_img) { fprintf(stderr, "out of host memory for %zu pixels\n", n); MPI_Abort(MPI_COMM_WORLD, 1); }
#endif
        }
        for (int j = 0; j < nsrc; ++j)   // one gather per source plane (displacements are per plane)
            MPI_Gatherv(l_src + j * rns, cnt_src[rank], MPI_FLOAT,
                        rank == 0 ? h_src + j * ns : nullptr, cnt_src.data(), dsp_src.data(),
                        MPI_FLOAT, 0, MPI_COMM_WORLD);
#if LENS_PREVIEW
        MPI_Gatherv(l_img, cnt_img[rank], MPI_UNSIGNED_CHAR, h_img, cnt_img.data(), dsp_img.data(),
                    MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
#endif
        // slowest GPU across all ranks
        double kmax = 0.0;
        MPI_Reduce(&kernel_ms, &kmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        kernel_ms = kmax;

        free(l_src);
        free(l_img);
        if (rank != 0) return 0;   // only rank 0 writes files / prints the summary
    }
#endif

    std::vector<size_t> hits_pl(nsrc, 0);   // rays that reached each source plane
    for (int j = 0; j < nsrc; ++j)
        for (size_t i = 0; i < ns; ++i) if (h_src[j * ns + i].x == h_src[j * ns + i].x) ++hits_pl[j];   // NaN = miss
    const size_t hits = hits_pl[nsrc - 1];   // farthest plane

    if (!src_map_path.empty()) {
        FILE* f = fopen(src_map_path.c_str(), "wb");
        if (!f) { perror("src-map"); return 1; }
        fwrite(h_src, sizeof(float2), ns * nsrc, f);   // float2 = {x, y}, packed, little-endian on x86
        fclose(f);
    }

    // centre pixel's first sub-sample, on the farthest plane
    float2 c = h_src[(size_t)(nsrc - 1) * ns + ((size_t)(p.height / 2) * p.width + (p.width / 2)) * nn];
    printf("center pixel hits source plane at (%f, %f)\n", c.x, c.y);

#if LENS_PREVIEW
    write_ppm(out_path.c_str(), h_img, p.width, p.height);
    free(h_img);
#endif

    // per-plane lists for the summary
    std::string zs_json, th_json, hits_json;
    for (int j = 0; j < nsrc; ++j) {
        char b[64];
        const char* sep = j ? ", " : "";
        snprintf(b, sizeof b, "%s%g", sep, p.z_srcs[j]);     zs_json   += b;
        snprintf(b, sizeof b, "%s%g", sep, theta_E_pl[j]);   th_json   += b;
        snprintf(b, sizeof b, "%s%zu", sep, hits_pl[j]);     hits_json += b;
    }

    // machine-readable summary (last line). z_src, theta_E and hits refer to the farthest plane.
    printf("{\"n_masses\": %d, \"k_total\": %g, \"k_point\": %g, \"width\": %d, \"height\": %d, "
           "\"fov_y\": %g, \"z_lens\": %g, \"z_src\": %g, \"slab\": %g, \"step\": %g, \"eps\": %g, "
           "\"centroid\": [%g, %g, %g], \"theta_E\": %g, \"ss\": %d, \"hits\": %zu, \"rays\": %zu, \"pixels\": %zu, "
           "\"n_src\": %d, \"z_srcs\": [%s], \"theta_E_planes\": [%s], \"hits_planes\": [%s], "
           "\"kernel_ms\": %.3f}\n",
           hm.size(), k_total, hm.k[0], p.width, p.height, p.fov_y, p.z_lens, p.z_src,
           p.lens_half_extent, p.step, eps, cx, cy, cz, theta_E, p.ss, hits, ns, n,
           nsrc, zs_json.c_str(), th_json.c_str(), hits_json.c_str(), kernel_ms);

    free(h_src);
    return 0;
}
