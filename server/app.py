"""
Render server for the Gravitational Lens Simulator.

Serves the Mass Distribution Builder (../web) and exposes:
  GET  /api/health   -> is the lens binary present?
  POST /api/render   -> run the CUDA ray tracer on a PLY point cloud, return a PNG

Run (from repo root):
  pip install -r server/requirements.txt
  make -C src                       # builds src/lens (needs nvcc + an NVIDIA GPU)
  uvicorn server.app:app --port 8000
  open http://localhost:8000

Env vars:
  LENS_BIN      path to the lens executable (default: src/lens or src/lens.exe)
  LENS_TIMEOUT  seconds before a render is killed (default 600)
"""

import base64
import io
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"


def _default_bin() -> Path:
    for name in ("lens.exe", "lens"):
        p = ROOT / "src" / name
        if p.exists():
            return p
    return ROOT / "src" / ("lens.exe" if os.name == "nt" else "lens")


LENS_BIN = Path(os.environ.get("LENS_BIN", _default_bin()))
TIMEOUT = float(os.environ.get("LENS_TIMEOUT", "600"))
# Source-map entries per render (width * height * ss^2 * source planes). Every entry goes
# back to the browser as 8 bytes (~11 bytes base64), so this caps the response at roughly 180 MB.
MAX_RAYS = 1 << 24
MAX_SRC_PLANES = 4   # must match src/common.cuh

app = FastAPI(title="Lens render server")


class RenderParams(BaseModel):
    k_total: float = Field(0.5, gt=0, le=100, description="total 4GM/c^2 in scene units "
                                                         "(ignored if the PLY has a per-vertex k)")
    width: int = Field(512, ge=16, le=4096)
    height: int = Field(384, ge=16, le=4096)
    ss: int = Field(1, ge=1, le=4, description="super-sampling: ss x ss rays per pixel")
    fov: float = Field(0.4, gt=0.001, lt=3.0, description="vertical FOV, radians")
    z_lens: float = Field(50, gt=0)
    z_src: float = Field(100, gt=0)
    z_srcs: Optional[List[float]] = Field(None, description="multi-plane lensing: source planes, "
                                                            "nearest first (overrides z_src)")
    step: float = Field(0.25, gt=0.001, le=10)
    eps: float = Field(0.02, gt=0, le=10, description="softening length")
    checker: float = Field(2.0, gt=0, le=100)


class RenderRequest(BaseModel):
    ply: str = Field(..., description="PLY file contents (ascii)")
    params: RenderParams = RenderParams()


@app.get("/api/health")
def health():
    return {"lens_bin": str(LENS_BIN), "found": LENS_BIN.exists()}


@app.post("/api/render")
def render(req: RenderRequest):
    p = req.params
    planes = list(p.z_srcs) if p.z_srcs else [p.z_src]
    if not 1 <= len(planes) <= MAX_SRC_PLANES:
        raise HTTPException(400, f"between 1 and {MAX_SRC_PLANES} source planes are supported")
    if any(not (0 < z <= 10000) for z in planes):
        raise HTTPException(400, "source planes must lie in front of the observer (0 < z <= 10000)")
    if any(b < a for a, b in zip(planes, planes[1:])):
        raise HTTPException(400, "source planes must be listed nearest first")
    if planes[-1] <= p.z_lens:
        raise HTTPException(400, "the farthest source plane must be behind the lens (z_src > z_lens)")
    rays = p.width * p.height * p.ss * p.ss
    if rays * len(planes) > MAX_RAYS:
        raise HTTPException(400, f"{p.width}x{p.height} at {p.ss}x{p.ss} super-sampling with {len(planes)} "
                                 f"source plane(s) is {rays * len(planes):,} ray hits, over the {MAX_RAYS:,} "
                                 f"limit. Lower the resolution, the super-sampling or the number of planes.")
    if not LENS_BIN.exists():
        raise HTTPException(503, f"lens binary not found at {LENS_BIN}. Build it with `make -C src` "
                                 f"or set LENS_BIN.")
    if not req.ply.startswith("ply"):
        raise HTTPException(400, "body.ply is not a PLY file")

    with tempfile.TemporaryDirectory(prefix="lens_") as tmp:
        ply_path = Path(tmp) / "scene.ply"
        out_path = Path(tmp) / "out.ppm"
        map_path = Path(tmp) / "src_map.bin"
        ply_path.write_text(req.ply)

        cmd = [
            str(LENS_BIN), "--ply", str(ply_path), "--out", str(out_path),
            "--src-map", str(map_path),
            "--k-total", repr(p.k_total),
            "--width", str(p.width), "--height", str(p.height), "--ss", str(p.ss),
            "--fov", repr(p.fov),
            "--z-lens", repr(p.z_lens), "--z-src", ",".join(repr(z) for z in planes),
            "--step", repr(p.step), "--eps", repr(p.eps),
            "--checker", repr(p.checker),
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            raise HTTPException(504, f"render exceeded {TIMEOUT:.0f}s, lower resolution or point count")
        wall_ms = (time.perf_counter() - t0) * 1000

        if proc.returncode != 0:
            raise HTTPException(500, {"error": "lens exited with code %d" % proc.returncode,
                                      "stderr": proc.stderr[-4000:], "stdout": proc.stdout[-2000:]})

        stats = {}
        for line in reversed(proc.stdout.strip().splitlines()):
            if line.startswith("{"):
                try:
                    stats = json.loads(line)
                except json.JSONDecodeError:
                    pass
                break
        stats["wall_ms"] = round(wall_ms, 1)

        if not out_path.exists():
            raise HTTPException(500, {"error": "lens produced no image (built with PREVIEW=0?)",
                                      "stdout": proc.stdout[-2000:]})
        buf = io.BytesIO()
        Image.open(out_path).save(buf, format="PNG")

        # Source-plane hit positions: float32 (x, y) per ray, NaN = miss. Pixel-major:
        # each pixel's ss*ss sub-samples are consecutive (sub-pixel row-major).
        # One such block per source plane, nearest first.
        # The browser colours these, so patterns/colormaps change without re-tracing.
        src_map = map_path.read_bytes() if map_path.exists() else b""
        if src_map and len(src_map) != rays * 8 * len(planes):
            raise HTTPException(500, f"src-map has {len(src_map)} bytes, expected {rays * 8 * len(planes)} "
                                     f"({len(planes)} source plane(s)). Rebuild the engine with `make -C src`.")

    return {
        "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        "src_map": base64.b64encode(src_map).decode(),   # empty if the engine predates --src-map
        "stats": stats,
        "log": proc.stdout[-2000:],
    }


# Static builder UI. Mounted last so /api/* wins.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
