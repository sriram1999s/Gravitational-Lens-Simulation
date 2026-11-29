# Gravitational-Lens-Simulation

A GPU ray tracer that simulates **gravitational lensing** through arbitrary 3D mass distributions. You build a lens out of point-cloud components (galaxies, dark-matter halos, gas clouds, filaments, …) in a browser, and a CUDA engine traces millions of light rays through it to show how a background source would look from Earth. The engine supports super-sampling and scales from one GPU to several GPUs per node (OpenMP) and several nodes (MPI).

![Mass Distribution Builder: a 3,000-point gas cloud lensing a background galaxy into an Einstein ring](docs/ui.png)

*Left: build the lens from mass components. Centre: the 3D scene (observer, lens, source plane). Right: the GPU-traced lensed image, with the predicted Einstein ring.*

### Highlights

- **Full 3D ray marching** through arbitrary mass distributions, not the thin-lens shortcut.
- **CUDA + OpenMP + MPI.** Tested on USC CARC with 2 nodes × 2 GPUs. Output is byte-identical to a single-GPU run.
- **Physically validated.** The measured Einstein angle is within 0.3–1 % of theory.
- **Interactive builder.** Compose galaxies, dark-matter halos and gas clouds in the browser, then view the lensed image, source plane and magnification map.

| Scene (1024×767, 3×3 super-sampling) | 1 GPU | 4 GPUs across 2 nodes |
|---|---|---|
| GPU kernel time | 23.1 ms | 8.6 ms (**2.7× faster**) |

### Architecture

```mermaid
flowchart LR
    UI["Browser builder<br/>(web/, Three.js)"] -- "PLY + params" --> API["Render server<br/>(server/app.py, FastAPI)"]
    API -- "runs" --> ENG
    subgraph ENG["Lens engine (src/lens)"]
        direction TB
        MPI["MPI ranks<br/>one per node · row blocks"] --> OMP["OpenMP threads<br/>one per GPU · row strips"]
        OMP --> CUDA["CUDA threads<br/>one per light ray"]
    end
    ENG -- "image + source map" --> API
    API -- "PNG + stats" --> UI
```

## Contents

- [What is gravitational lensing?](#what-is-gravitational-lensing)
- [How the simulation works](#how-the-simulation-works)
- [Features](#features)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [The engine (`src/lens`)](#the-engine-srclens)
- [The builder and render server](#the-builder-and-render-server)
- [Parallel execution: MPI + OpenMP + CUDA](#parallel-execution-mpi--openmp--cuda)
- [Validation](#validation)
- [Accuracy and limitations](#accuracy-and-limitations)

## What is gravitational lensing?

General relativity says mass curves spacetime, and light follows that curvature. When light from a distant galaxy or quasar passes a massive object on its way to us, such as another galaxy or a galaxy cluster, its path bends. The foreground mass acts like a lens, so we see a distorted, magnified and sometimes multiplied image of the background source.

A light ray passing a point mass *M* at closest distance (impact parameter) *b* is deflected by

```
α = 4GM / (c² b)
```

This is twice what Newtonian gravity predicts. Eddington's measurement of this bending during the 1919 solar eclipse was one of the first confirmations of general relativity.

What you see depends on how the observer, lens and source line up:

- **Einstein ring.** If the source sits exactly behind a symmetric lens, its light reaches us from every direction around the lens and forms a ring. For a point mass the ring's angular radius is the **Einstein angle**

  ```
  θ_E = √( (4GM / c²) · D_ls / (D_l · D_s) )
  ```

  where *D_l*, *D_s* and *D_ls* are the distances observer→lens, observer→source and lens→source.
- **Arcs and multiple images.** Slightly off-axis sources become bright arcs, or two, four or more separate images of the same object (e.g. "Einstein crosses").
- **Magnification.** Lensing conserves surface brightness but changes apparent area, so lensed sources can look much brighter. Curves on the source plane where magnification formally diverges are called **caustics**.
- **Weak lensing.** Far from the lens, shapes are only slightly stretched. Statistically, this maps mass you cannot see, such as dark matter.

Astronomers use lensing to weigh galaxies and clusters, map dark matter, magnify very distant galaxies, find exoplanets (microlensing) and measure the expansion rate of the universe (time delays between multiple images).

## How the simulation works

The textbook *thin-lens* approximation squashes the lens into a plane and applies one deflection there. This project instead **marches rays through a full 3D mass distribution**, so it handles extended, elongated, tilted and multi-component lenses at different depths.

1. **Scene.** The observer is at the origin looking along +z. The lens (a cloud of point masses) is centred at `z_lens` and a flat source plane sits at `z_src`. Every point has equal mass. `--k-total` (= 4GM/c² in scene units) is split evenly across points, so the physics doesn't change with point count.
2. **Backward ray tracing.** One ray per pixel (or N×N per pixel with super-sampling) leaves the observer through the image plane. Tracing from the observer means every pixel is computed independently, which suits a GPU: one CUDA thread per ray.
3. **Bending.** Each step bends the ray by the local deflection rate summed over all masses (`src/physics.cuh`):

   ```
   d(dir)/ds = Σᵢ (kᵢ / 2) · bᵢ / |rᵢ|³
   ```

   Here *rᵢ* is the vector to mass *i* and *bᵢ* its component perpendicular to the ray. Integrated along a straight line this gives exactly kᵢ/bᵢ, the deflection formula above, so many small steps reproduce the correct total bend, including for rays passing masses at different depths.
4. **Numerics.** The field is evaluated at the midpoint of each step (second-order accurate). A softening length ε avoids division by zero when a ray passes through a mass. Outside a slab around the lens the field is treated as zero and the O(n) mass loop is skipped.
5. **Output.** Where each ray lands on the source plane is recorded. Colouring those hit points with a source pattern gives the lensed image. Counting how many rays land in each source-plane cell gives the magnification map.

## Features

- **CUDA ray marcher** through an arbitrary point-cloud mass distribution (ASCII or binary PLY).
- **Super-sampling** (`--ss N`): N×N rays per pixel for smooth ring and arc edges and a less noisy magnification view.
- **Hybrid MPI + OpenMP + CUDA** parallelism: rows are split across nodes and GPUs, and the output is identical to a single-GPU run.
- **Browser-based Mass Distribution Builder** (Three.js):
  - Component types: Gas Cloud (Gaussian/Plummer-like), Dark Matter Halo (NFW), Galaxy (exponential disk + Hernquist bulge), Filament, Spherical Cloud, Binary Pair and Procedural (noise-based, with cube/sphere/ellipsoid/torus/cylinder bounds). Each has *Physical* or *Uniform* density modes.
  - Per-component position, rotation and point count. The view direction can be set by azimuth/elevation or from the current 3D camera.
  - Source patterns: Gaussian galaxy, radial gradient, concentric rings, angle wheel, checkerboard, or **your own uploaded image**.
  - Result views: **lensed image**, **source plane** and **magnification map** (log scale, caustics show up as bright curves), with selectable colormaps. Patterns and colormaps change instantly without re-tracing.
  - Predicted Einstein-ring overlay, plus warnings when step size or softening are too coarse for accurate results.
  - Export the scene as PLY + JSON config.

## Repository layout

| Path | What |
|---|---|
| `src/main.cu` | CLI, scene setup, MPI/OpenMP decomposition, output |
| `src/trace.cu` | Per-ray march kernel and super-sampled preview resolve kernel |
| `src/physics.cuh` | Deflection rate and midpoint integration step |
| `src/masses.cu`, `src/ply_loader.cpp` | Mass upload to the GPU and PLY input |
| `src/Makefile` | Builds `src/lens` (`MPI=1` for the hybrid build, `PREVIEW=0` to skip the preview image) |
| `src/lens.sl` | Slurm script: multi-node MPI + OpenMP + CUDA test that checks the output matches a single-GPU reference |
| `src/phys/` | Original CPU prototype of the deflection physics |
| `server/` | FastAPI wrapper: serves `web/` and runs `src/lens` on `POST /api/render` |
| `web/` | Browser builder (Three.js): compose mass distributions, render and inspect the lensed image |
| `test_inputs/point_mass.ply` | Single point mass, for Einstein-ring validation |

## Requirements

- An NVIDIA GPU and the CUDA toolkit (`nvcc`)
- A C++ compiler with OpenMP (GCC on Linux, MSVC on Windows)
- For multi-node runs: an MPI implementation providing `mpicxx`/`mpirun` (e.g. Open MPI)
- For the builder: Python 3.9+ and the packages in `server/requirements.txt` (FastAPI, Uvicorn, Pillow), plus a modern browser

## Quick start

```bash
git clone <repo-url>
cd Gravitational-Lens-Simulation

# 1. Build the engine and render an Einstein ring
make -C src
./src/lens --ply test_inputs/point_mass.ply --k-total 0.01 --fov 0.1 --ss 2 --out ring.ppm

# 2. Start the builder
pip install -r server/requirements.txt
uvicorn server.app:app --port 8000      # from the repo root
# open http://localhost:8000
```

## The engine (`src/lens`)

### Building

```bash
make -C src                    # OpenMP + CUDA (single process, all visible GPUs)
make -C src MPI=1              # hybrid MPI + OpenMP + CUDA (host code compiled through mpicxx)
make -C src PREVIEW=0          # source map only, no preview image
```

Windows without `make` (from the "x64 Native Tools Command Prompt for VS 2022", in `src/`):
`nvcc -O2 -std=c++17 -arch=sm_120 -Xcompiler /openmp main.cu trace.cu masses.cu ply_loader.cpp -o lens.exe`
(set `-arch` to your GPU's compute capability).

### Options

| Option | Default | Meaning |
|---|---|---|
| `--ply FILE` | built-in demo | Point-cloud masses (ASCII or binary little-endian PLY) |
| `--absolute` | off | Don't shift PLY z by `z_lens` |
| `--k-total K` | 1.0 | Total lens strength 4GM/c² in scene units, split evenly over points |
| `--k-point K` | — | Per-point strength (overrides `--k-total`) |
| `--width W`, `--height H` | 1024, 768 | Image size |
| `--ss N` | 1 | Super-sampling: N×N rays per pixel (max 8) |
| `--fov F` | 0.5 | Vertical field of view, radians |
| `--z-lens Z` | 50 | Lens centre along z |
| `--z-src Z` | 100 | Source plane along z |
| `--step S` | 0.25 | Ray-march step |
| `--slab H` | max(40, mass extent + 2) | Half-thickness of the region around `z_lens` where gravity is evaluated |
| `--eps E` | 0.02 | Softening length |
| `--checker C` | 2 | Checkerboard size for the preview image |
| `--out FILE` | `out.ppm` | Preview image (PPM) |
| `--src-map FILE` | — | Also write source-plane hit positions (see below) |

PLY coordinates are **relative to the lens centre**: `(0,0,0)` in the file sits at `(0,0,z_lens)` in the scene (`--absolute` disables the shift).

### Outputs

- **Preview image** (`--out`): the source plane's checkerboard seen through the lens. Lost rays are black.
- **Source map** (`--src-map`): for every ray, where it landed on the source plane, as pairs of little-endian float32 (x, y). NaN means the ray never reached the plane. The builder colours this map in the browser, so source patterns and colormaps change without re-tracing.
- **JSON summary**: the last stdout line, with the predicted θ_E, hit count, ray count and kernel time. Per-GPU progress goes to stderr so this line stays last.

### Super-sampling

`--ss N` sends N×N rays per pixel, aimed at the centres of an N×N grid of sub-pixels, and averages their colours. This smooths jagged ring and arc edges and makes the magnification view less noisy. The physics is unchanged; only the rays' starting directions differ. N = 1 (the default) gives exactly the old one-ray-per-pixel output.

The source map then holds W·H·N² pairs, **pixel-major**: pixel *i* (row-major from the top-left) owns entries *i*·N² … *i*·N² + N² − 1, in sub-pixel row-major order. Cost grows with N², so the engine accepts N ≤ 8 and the server allows N ≤ 4 and at most 2²⁴ ≈ 16.8 M rays per render (for example, 1920×1080 up to 2×2, 1024×768 up to 4×4).

## The builder and render server

```bash
pip install -r server/requirements.txt
make -C src
uvicorn server.app:app --port 8000      # from the repo root
# open http://localhost:8000
```

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Reports whether the `lens` binary was found |
| `POST /api/render` | Body `{ "ply": "<ascii PLY>", "params": {...} }`. Returns the PNG preview, the base64 source map and the JSON stats |

| Environment variable | Default | Meaning |
|---|---|---|
| `LENS_BIN` | `src/lens` or `src/lens.exe` | Path to the engine binary |
| `LENS_TIMEOUT` | 600 | Seconds before a render is killed |

On a cluster, run the server on a GPU node and tunnel the port from your machine: `ssh -L 8000:<node>:8000 <user>@<login-host>`.

**Orientation.** The engine always looks along +z. The builder handles orientation before sending points: each component has its own X/Y/Z rotation about its centre, and the *view direction* (azimuth/elevation, or "Use current 3D view direction") rotates the whole scene into the observer's frame. That frame is mirrored to match `trace_kernel`'s pixel→ray mapping (+x to the right while looking along +z), so the lensed image matches the 3D viewport. A reflection doesn't change the gravity, so the physics is unaffected. Exported configs include `rotation` per component (the Python generator doesn't apply it yet).

## Parallel execution: MPI + OpenMP + CUDA

The image is split by rows at two levels, and each ray is still traced by one CUDA thread:

| Level | Unit | Gets |
|---|---|---|
| MPI rank | one per node | a contiguous block of image rows |
| OpenMP thread | one per visible GPU (`cudaGetDeviceCount`) | a strip of that rank's rows, traced on its own GPU |
| CUDA thread | one per ray | one sub-pixel ray (N² per pixel with `--ss N`) |

Both levels use the same even split, so uneven heights (e.g. 767 rows on 2 × 2 GPUs) are handled. Each GPU gets its own copy of the masses, traces its strip (`launch_trace(..., row0, nrows)`, which aims rays using the global row), and copies the result back into the rank's buffer. Rank 0 collects all blocks with `MPI_Gatherv` (source map and preview image) and is the only rank that writes files and prints the JSON summary. The reported `kernel_ms` is the slowest GPU across all ranks (`MPI_Reduce` with `MPI_MAX`). Each thread logs its host, rank, device and row range to stderr.

A plain `make` gives the same OpenMP + CUDA code running as rank 0 of 1, so the server and single-machine use are unchanged. The output should be byte-identical whatever the number of ranks and GPUs; `src/lens.sl` checks this.

```bash
# 2 nodes, one rank per node, 2 GPUs per rank
mpirun -bind-to none -n 2 -x CUDA_VISIBLE_DEVICES=0,1 ./src/lens --ss 2 --out out.ppm --src-map out.bin
```

**Cluster test.** `src/lens.sl` (submit with `sbatch lens.sl` from `src/`) requests 2 nodes × 1 rank × 2 GPUs and builds with `MPI=1`. It renders three scenes (built-in demo with `--ss 2`, an uneven 767-row image with `--ss 3`, and `point_mass.ply` with `--ss 2`) once on 1 rank / 1 GPU and once on 2 ranks / 4 GPUs, then byte-compares the images and source maps. It prints `ALL IDENTICAL` on success; results go to `src/carc_test/` and the log to `src/lens.out`. Set `--account` and `--partition` (and the `module load` line) to match your own allocation before submitting.

MPI gather counts are `int`s, so an MPI build rejects renders with more than about 2³⁰ rays or 2²⁹ pixels (2 floats per ray in the source map, 4 bytes per pixel in the image).

## Validation

For a single point mass, the thin-lens Einstein angle is θ_E = √(k · D_ls / (D_l · D_s)). Rendering `point_mass.ply` and locating where the traced rays cross the optical axis on the source plane gives:

| k | step | ε | measured vs predicted θ_E |
|---|---|---|---|
| 0.01 | 0.25 | 0.02 | +0.9 % |
| 0.001 | 0.25 | 0.02 | −6.9 % |
| 0.001 | 0.05 | 0.002 | +0.3 % |

These numbers came from a CPU build of the same `physics.cuh`. The CUDA build (RTX 5060 Laptop, CUDA 13.4, `-arch=sm_120`) produces a pixel-identical `point_mass.ply` image at k = 0.01, fov 0.1, 1024×768, in 4.5 ms.

## Accuracy and limitations

- Accuracy needs **step ≲ b_E / 3** and **ε ≪ b_E**, where b_E = D_l · θ_E is the Einstein radius at the lens. The builder warns when settings break this (the −6.9 % row above is an example of too coarse a step).
- At large θ_E (≳ 0.05 rad) the thin-lens formula used for the prediction is itself only approximate, so a mismatch there doesn't mean the ray tracer is wrong.
- The deflection formula is the weak-field result. Strong-field effects near compact objects (e.g. photon spheres around black holes) are not modelled.
- Space is flat apart from the lens: there is no cosmological expansion, so distances are plain Euclidean scene units rather than angular-diameter distances.
- The source is a flat plane with no time dependence, so time delays between images are not computed.
- Gravity costs O(number of masses) per step per ray, so render time grows linearly with point count.
