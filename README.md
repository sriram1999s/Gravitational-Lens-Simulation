# Gravitational-Lens-Simulation

3D gravitational lensing ray tracer in CUDA. Each thread marches one ray from the observer through a point-cloud mass distribution, bending it with the impact-vector deflection summed over all masses, until it hits the source plane.

```
web/  (Mass Distribution Builder) ──PLY──▶ server/app.py ──▶ src/lens (CUDA) ──▶ PNG back to the browser
```

## Layout

| Path | What |
|---|---|
| `src/` | CUDA engine: `trace.cu` (per-ray march), `physics.cuh` (bend rate), `ply_loader.cpp` (PLY input), `main.cu` (CLI) |
| `server/` | FastAPI wrapper: serves `web/` and runs `src/lens` on `POST /api/render` |
| `web/` | Browser builder (Three.js): compose mass distributions, render the lensed image |
| `test_inputs/point_mass.ply` | Single point mass, for Einstein-ring validation |

## Build the engine

```bash
make -C src                    # needs nvcc + NVIDIA GPU; produces src/lens
./src/lens --help
./src/lens --ply test_inputs/point_mass.ply --k-total 0.01 --fov 0.1 --out ring.ppm
```

PLY coordinates are **relative to the lens centre**: `(0,0,0)` in the file sits at `(0,0,z_lens)` in the scene (`--absolute` disables the shift). The observer is at the origin looking along +z. Every point has equal mass; `--k-total` (= 4GM/c² in scene units) is split evenly, so the physics doesn't change with point count. The last stdout line is a JSON summary (θ_E prediction, hit count, kernel time).

`--src-map FILE` also writes, for every ray, where it landed on the source plane (pairs of float32 x, y, NaN = lost). The builder colours this map in the browser, so source patterns (Gaussian galaxy, radial gradient, rings, angle wheel, checkerboard) and colormaps change instantly without re-tracing.

**Super-sampling.** `--ss N` sends N×N rays per pixel, aimed at the centres of an N×N grid of sub-pixels, and averages their colours. This smooths jagged ring and arc edges and makes the magnification view less noisy. The physics is unchanged; only the rays' starting directions differ. The source map then holds W·H·N² pairs, **pixel-major**: pixel *i* (row-major from the top-left) owns entries *i*·N² … *i*·N² + N² − 1, in sub-pixel row-major order. N = 1 (the default) gives exactly the old one-ray-per-pixel output. Cost grows with N², so the server allows N ≤ 4 and at most 2²⁴ ≈ 16.8 M rays per render (for example, 1920×1080 up to 2×2, 1024×768 up to 4×4).

**Orientation.** The engine always looks along +z. The builder handles orientation before sending points: each component has its own X/Y/Z rotation about its centre, and the *view direction* (azimuth/elevation, or "Use current 3D view direction") rotates the whole scene into the observer's frame. That frame is mirrored to match `trace_kernel`'s pixel→ray mapping (+x to the right while looking along +z), so the lensed image matches the 3D viewport; a reflection doesn't change the gravity, so the physics is unaffected. Exported configs include `rotation` per component (the Python generator doesn't apply it yet).

## Run the builder + renderer

```bash
pip install -r server/requirements.txt
make -C src
uvicorn server.app:app --port 8000      # from the repo root
# open http://localhost:8000
```

Set `LENS_BIN` if the binary lives elsewhere. On CARC, run the server on a GPU node and tunnel the port: `ssh -L 8000:<node>:8000 oghag@discovery.usc.edu`.

## Validation (Checkpoint 3)

For a single point mass, the thin-lens Einstein angle is θ_E = √(k · D_ls / (D_l · D_s)). Rendering `point_mass.ply` and locating where the traced rays cross the optical axis on the source plane gives:

| k | step | ε | measured vs predicted θ_E |
|---|---|---|---|
| 0.01 | 0.25 | 0.02 | +0.9 % |
| 0.001 | 0.25 | 0.02 | −6.9 % |
| 0.001 | 0.05 | 0.002 | +0.3 % |

These numbers came from a CPU build of the same `physics.cuh`. The CUDA build (RTX 5060 Laptop, CUDA 13.4, `-arch=sm_120`) produces a pixel-identical `point_mass.ply` image at k = 0.01, fov 0.1, 1024×768, in 4.5 ms.

Windows build without `make` (from the "x64 Native Tools Command Prompt for VS 2022"):
`nvcc -O2 -std=c++17 -arch=sm_120 main.cu trace.cu masses.cu ply_loader.cpp -o lens.exe`

Accuracy needs **step ≲ b_E / 3** and **ε ≪ b_E**, where b_E = D_l · θ_E is the Einstein radius at the lens. The builder warns when settings break this. At large θ_E (≳ 0.05 rad) the thin-lens formula itself is only approximate.
