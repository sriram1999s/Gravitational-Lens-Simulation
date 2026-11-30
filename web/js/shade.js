/**
 * shade.js — Colour the lensed image in the browser.
 *
 * The engine returns, for every pixel, where its ray landed on the source plane
 * (x, y in scene units; NaN if it never got there). A "source pattern" maps each
 * landing point to t ∈ [0, 1] and a colormap turns t into RGB. Because only this
 * step runs here, switching pattern or colormap is instant — no re-trace.
 */
window.MB = window.MB || {};

MB.PATTERNS = {
  galaxy:  { label: 'Gaussian galaxy',   sizeLabel: 'Galaxy radius σ' },
  radial:  { label: 'Radial gradient',   sizeLabel: 'Gradient radius' },
  rings:   { label: 'Concentric rings',  sizeLabel: 'Ring spacing' },
  angle:   { label: 'Angle wheel',       sizeLabel: 'Band spacing' },
  checker: { label: 'Checkerboard',      sizeLabel: 'Square size' },
  image:   { label: 'Uploaded image',    sizeLabel: 'Image width' },
};

/**
 * Source planes (multi-plane lensing). Each plane is a flat source at distance z
 * from the observer with its own pattern settings:
 *   { id, z, visible, pattern, cmap, reverse, size, sx, sy, grid, image }
 * The engine records where each ray crosses every plane; the lensed image adds
 * the light of all visible planes (sources are treated as optically thin).
 */
MB.MAX_SOURCES = 4;                                  // must match MAX_SRC_PLANES in src/common.cuh
MB.SOURCE_CMAPS = ['magma', 'viridis', 'plasma', 'cividis'];   // default colormap per new plane
let nextSourceId = 1;

MB.makeSource = function (z, cmap = 'magma') {
  return {
    id: nextSourceId++,
    z,
    visible: true,     // included in the lensed image
    pattern: 'galaxy',
    cmap,
    reverse: false,
    size: null,        // null = automatic from the render's geometry
    sx: 0, sy: 0,      // pattern centre on the source plane
    grid: false,
    image: null,       // uploaded source picture: { w, h, data (RGBA), name }
  };
};

MB.sources = [MB.makeSource(100)];
MB.activeSource = 0;   // index into MB.sources of the plane being edited

/** The source plane being edited (pattern controls, source/magnification views). */
Object.defineProperty(MB, 'shade', {
  get() { return MB.sources[Math.min(MB.activeSource, MB.sources.length - 1)]; },
  configurable: true,
});

/** Longest side an uploaded image is kept at (bounds memory and shading time). */
MB.SOURCE_IMAGE_MAX = 2048;

/**
 * Decode an image file into RGBA pixels and make it the source picture.
 * Large images are scaled down so the longer side is at most SOURCE_IMAGE_MAX.
 */
MB.loadSourceImage = async function (file) {
  const bmp = await createImageBitmap(file);
  const k = Math.min(1, MB.SOURCE_IMAGE_MAX / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  g.drawImage(bmp, 0, 0, w, h);
  if (bmp.close) bmp.close();
  MB.shade.image = { w, h, data: g.getImageData(0, 0, w, h).data, name: file.name || 'image' };
  return MB.shade.image;
};

/** Half-height of the field of view, measured on the source plane. */
function viewRadius(st) {
  return (st.z_src || 100) * Math.tan(0.5 * (st.fov_y || 0.4));
}

/** Default size for a pattern, from the render's geometry. */
MB.autoShadeSize = function (pattern, st) {
  const R = viewRadius(st);
  const ringAtSource = (st.theta_E || 0) * (st.z_src || 100);   // Einstein radius projected to source plane
  switch (pattern) {
    case 'galaxy':  return +(ringAtSource > 0 ? Math.max(0.15 * ringAtSource, R / 60) : R / 20).toPrecision(2);
    case 'radial':  return +R.toPrecision(2);
    case 'rings':   return +(R / 8).toPrecision(2);
    case 'angle':   return +(R / 6).toPrecision(2);
    // fill the unlensed field of view: image width = footprint width
    case 'image':   return +(2 * R * ((st.width || 4) / (st.height || 3))).toPrecision(3);
    default:        return st.checker || 2;
  }
};

/**
 * Render stats as seen from one source plane: z_src and theta_E refer to that plane,
 * so every function written for a single plane works per plane unchanged.
 * Before the first render (or for a plane added since) it falls back to the plane's own z.
 */
MB.planeStats = function (S = MB.shade) {
  const res = MB.lens && MB.lens.last, st = (res && res.stats) || {};
  const i = res && res.planes ? res.planes.indexOf(S) : -1;
  if (i < 0) return Object.assign({}, st, { z_src: S.z, theta_E: null });
  return Object.assign({}, st, {
    z_src: (st.z_srcs && st.z_srcs[i]) ?? st.z_src,
    theta_E: (st.theta_E_planes && st.theta_E_planes[i]) ?? st.theta_E,
  });
};

MB.shadeSize = function (S = MB.shade) {
  return S.size != null ? S.size : MB.autoShadeSize(S.pattern, MB.planeStats(S));
};

/** Decode the base64 float32 map once per render. */
MB.decodeSrcMap = function (b64) {
  if (!b64) return null;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
};

/**
 * Shader for one source plane's pattern settings (default: the plane being edited):
 * f(x, y, out) writes r, g, b (0..255) for source-plane point (x, y) into out[0..2].
 * NaN (ray lost) gives black.
 * Shared by the lensed image and the source-plane view, so both always agree.
 */
MB.makeShader = function (S = MB.shade) {
  const lut = MB.COLORMAPS[S.cmap] || MB.COLORMAPS.viridis;
  const size = Math.max(1e-6, MB.shadeSize(S));
  const sx = S.sx, sy = S.sy;
  const inv2s2 = 1 / (2 * size * size);
  const TWO_PI = 2 * Math.PI;
  const gridW = 0.06;   // grid line width as a fraction of the cell

  if (S.pattern === 'image') return makeImageShader(S, size, gridW);

  return function (x, y, out) {
    if (x !== x) { out[0] = out[1] = out[2] = 0; return; }   // NaN: ray lost

    const dx = x - sx, dy = y - sy;
    let t;
    switch (S.pattern) {
      case 'galaxy':  t = Math.exp(-(dx * dx + dy * dy) * inv2s2); break;
      case 'radial':  t = Math.min(1, Math.sqrt(dx * dx + dy * dy) / size); break;
      case 'rings': { const r = Math.sqrt(dx * dx + dy * dy) / size; t = r - Math.floor(r); break; }
      case 'angle': {
        // hue from angle, light/dark radial bands so distortion along r is visible too
        const a = (Math.atan2(dy, dx) + Math.PI) / TWO_PI;
        const band = Math.floor(Math.sqrt(dx * dx + dy * dy) / size) & 1;
        t = band ? a : (a + 0.5) % 1;
        break;
      }
      default: {
        const ix = Math.floor(x / size), iy = Math.floor(y / size);
        t = ((ix + iy) & 1) ? 0.85 : 0.15;
      }
    }
    if (S.reverse) t = 1 - t;
    const k = 3 * Math.max(0, Math.min(255, Math.round(t * 255)));
    let r = lut[k], gg = lut[k + 1], b = lut[k + 2];

    if (S.grid) {
      const fx = x / size - Math.floor(x / size), fy = y / size - Math.floor(y / size);
      if (fx < gridW || fy < gridW) { r = (r + 255) >> 1; gg = (gg + 255) >> 1; b = (b + 255) >> 1; }
    }
    out[0] = r; out[1] = gg; out[2] = b;
  };
};

/**
 * Shader for an uploaded picture. The image is centred at (sx, sy) and is
 * `size` scene units wide (height keeps its aspect). Row 0 of the image is its
 * top edge (+y), so it appears upright, matching the engine's +y-up frame.
 * Bilinear sampling; outside the image is black (empty sky).
 *
 * Physics: lensing is achromatic and conserves surface brightness, so the
 * lensed pixel simply takes the colour of the source point its ray hit.
 */
function makeImageShader(S, size, gridW) {
  const img = S.image;
  if (!img) return (x, y, out) => { out[0] = out[1] = out[2] = 0; };   // nothing uploaded yet
  const { w, h, data } = img;
  const halfW = size / 2, halfH = size * h / w / 2;
  const sx = S.sx, sy = S.sy;
  const cell = size / 10;                          // grid: 10 cells across the image

  return function (x, y, out) {
    if (x !== x) { out[0] = out[1] = out[2] = 0; return; }        // NaN: ray lost
    const dx = x - sx, dy = y - sy;
    if (dx < -halfW || dx > halfW || dy < -halfH || dy > halfH) { out[0] = out[1] = out[2] = 0; return; }

    // image-pixel coordinates (centre of pixel i is at i + 0.5)
    const u = (dx / halfW + 1) * 0.5 * w - 0.5;
    const v = (1 - dy / halfH) * 0.5 * h - 0.5;
    const i0 = Math.max(0, Math.min(w - 1, Math.floor(u))), j0 = Math.max(0, Math.min(h - 1, Math.floor(v)));
    const i1 = Math.min(w - 1, i0 + 1), j1 = Math.min(h - 1, j0 + 1);
    const fu = Math.max(0, Math.min(1, u - i0)), fv = Math.max(0, Math.min(1, v - j0));
    const a = 4 * (j0 * w + i0), b = 4 * (j0 * w + i1), c = 4 * (j1 * w + i0), d = 4 * (j1 * w + i1);
    for (let ch = 0; ch < 3; ch++) {
      const top = data[a + ch] + (data[b + ch] - data[a + ch]) * fu;
      const bot = data[c + ch] + (data[d + ch] - data[c + ch]) * fu;
      let val = top + (bot - top) * fv;
      if (S.reverse) val = 255 - val;
      out[ch] = val;
    }
    if (S.grid) {
      const fx = dx / cell - Math.floor(dx / cell), fy = dy / cell - Math.floor(dy / cell);
      if (fx < gridW || fy < gridW) for (let ch = 0; ch < 3; ch++) out[ch] = (out[ch] + 255) / 2;
    }
  };
}

/**
 * Paint the lensed image into `canvas` (sized to the render resolution).
 * layers: [{ map, shade }], one per visible source plane. Each map is a
 * Float32Array of 2·W·H·ss² values (x, y per ray). Pixel-major, row-major
 * from the top-left; each pixel's ss × ss sub-samples are consecutive. With
 * super-sampling (ss > 1) a pixel's colour is the average of its rays' colours.
 * Multi-plane: the planes' light is added (optically thin sources), clamped to 255.
 */
MB.paintLensed = function (canvas, layers, W, H, ss = 1) {
  const rgb = [0, 0, 0];
  const nn = ss * ss, inv = 1 / nn;
  canvas.width = W; canvas.height = H;
  const g = canvas.getContext('2d');
  const img = g.createImageData(W, H);
  const px = img.data;   // Uint8ClampedArray: sums above 255 clamp
  for (const { map, shade } of layers) {
    for (let i = 0, n = W * H; i < n; i++) {
      let r = 0, gg = 0, b = 0;
      for (let s = i * nn, e = s + nn; s < e; s++) {
        shade(map[2 * s], map[2 * s + 1], rgb);
        r += rgb[0]; gg += rgb[1]; b += rgb[2];
      }
      const o = 4 * i;
      px[o] += r * inv; px[o + 1] += gg * inv; px[o + 2] += b * inv;
    }
  }
  for (let o = 3; o < px.length; o += 4) px[o] = 255;
  g.putImageData(img, 0, 0);
};

/* ── Source-plane views ─────────────────────────────────────── */

/**
 * Source-plane window in scene units. (fx, fy) is the half-size of the
 * unlensed field of view at z_src (the "footprint"); (hx, hy) adds a margin
 * so rays bent outward still show. Orientation matches trace_kernel and the
 * lensed image: +x to the right, +y up.
 */
MB.sourceExtent = function (st, margin = 1.25) {
  const fy = (st.z_src || 100) * Math.tan(0.5 * (st.fov_y || 0.4));
  const fx = fy * ((st.width || 4) / (st.height || 3));
  return { hx: fx * margin, hy: fy * margin, fx, fy };
};

/** Canvas pixel (i, j) centre → source-plane (x, y), and back. */
MB.srcToPx = (E, Wc, Hc, x, y) => [(x / E.hx + 1) * 0.5 * Wc, (1 - y / E.hy) * 0.5 * Hc];

/**
 * The unlensed source pattern, sampled on a Wc × Hc grid over the source window.
 * margin = 1 paints exactly the footprint (used for the 3D source-plane frame).
 * S: the source plane to paint (default: the one being edited).
 */
MB.paintSource = function (canvas, st, Wc, Hc, margin = 1.25, S = MB.shade) {
  const E = MB.sourceExtent(st, margin), shade = MB.makeShader(S), rgb = [0, 0, 0];
  canvas.width = Wc; canvas.height = Hc;
  const g = canvas.getContext('2d');
  const img = g.createImageData(Wc, Hc);
  const px = img.data;
  for (let j = 0; j < Hc; j++) {
    const y = (1 - 2 * (j + 0.5) / Hc) * E.hy;
    for (let i = 0; i < Wc; i++) {
      const x = (2 * (i + 0.5) / Wc - 1) * E.hx;
      shade(x, y, rgb);
      const o = 4 * (j * Wc + i);
      px[o] = rgb[0]; px[o + 1] = rgb[1]; px[o + 2] = rgb[2]; px[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
};

/**
 * Magnification map. Every traced ray is dropped into the source cell it hit.
 * With no lens the rays would spread evenly over the footprint, so
 *   μ(cell) = count / expected,   expected = nRays / cellsInFootprint.
 * Painted as log10 μ clamped to [-1, 1] (0.1× … 10×) through the colormap;
 * cells no ray reached are black. Bright curves are caustics.
 */
MB.paintMagnification = function (canvas, map, st, Wc, Hc) {
  const E = MB.sourceExtent(st);
  const counts = new Float32Array(Wc * Hc);
  const nRays = map.length / 2;
  for (let s = 0; s < nRays; s++) {
    const x = map[2 * s], y = map[2 * s + 1];
    if (x !== x) continue;
    const i = Math.floor((x / E.hx + 1) * 0.5 * Wc);
    const j = Math.floor((1 - y / E.hy) * 0.5 * Hc);
    if (i >= 0 && i < Wc && j >= 0 && j < Hc) counts[j * Wc + i]++;
  }
  const expected = nRays / (Wc * Hc * (E.fx / E.hx) * (E.fy / E.hy));

  const S = MB.shade;
  const lut = MB.COLORMAPS[S.cmap] || MB.COLORMAPS.viridis;
  canvas.width = Wc; canvas.height = Hc;
  const g = canvas.getContext('2d');
  const img = g.createImageData(Wc, Hc);
  const px = img.data;
  for (let c = 0; c < Wc * Hc; c++) {
    const o = 4 * c;
    px[o + 3] = 255;
    if (!counts[c]) { px[o] = px[o + 1] = px[o + 2] = 0; continue; }
    let t = Math.max(0, Math.min(1, (Math.log10(counts[c] / expected) + 1) / 2));
    if (S.reverse) t = 1 - t;
    const k = 3 * Math.round(t * 255);
    px[o] = lut[k]; px[o + 1] = lut[k + 1]; px[o + 2] = lut[k + 2];
  }
  g.putImageData(img, 0, 0);
};

/** Small CSS gradient preview of a colormap. */
MB.cmapGradient = function (name) {
  const lut = MB.COLORMAPS[name];
  const stops = [];
  for (let i = 0; i <= 8; i++) {
    const k = 3 * Math.round(i * 255 / 8);
    stops.push(`rgb(${lut[k]},${lut[k + 1]},${lut[k + 2]}) ${i * 12.5}%`);
  }
  return `linear-gradient(90deg, ${stops.join(',')})`;
};
