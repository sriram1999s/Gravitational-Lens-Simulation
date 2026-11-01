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
};

MB.shade = {
  pattern: 'galaxy',
  cmap: 'magma',
  reverse: false,
  size: null,        // null = automatic from the render's geometry
  sx: 0, sy: 0,      // pattern centre on the source plane
  grid: false,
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
    default:        return st.checker || 2;
  }
};

MB.shadeSize = function () {
  const st = (MB.lens.last && MB.lens.last.stats) || {};
  return MB.shade.size != null ? MB.shade.size : MB.autoShadeSize(MB.shade.pattern, st);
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
 * Paint the lensed image into `canvas` (sized to the render resolution).
 * map: Float32Array of 2·W·H values (x, y per pixel, row-major from top-left).
 */
MB.paintLensed = function (canvas, map, W, H) {
  const S = MB.shade;
  const lut = MB.COLORMAPS[S.cmap] || MB.COLORMAPS.viridis;
  const size = Math.max(1e-6, MB.shadeSize());
  const sx = S.sx, sy = S.sy;
  const inv2s2 = 1 / (2 * size * size);
  const TWO_PI = 2 * Math.PI;
  const gridW = 0.06;   // grid line width as a fraction of the cell

  canvas.width = W; canvas.height = H;
  const g = canvas.getContext('2d');
  const img = g.createImageData(W, H);
  const px = img.data;

  for (let i = 0, n = W * H; i < n; i++) {
    const x = map[2 * i], y = map[2 * i + 1];
    const o = 4 * i;
    if (x !== x) { px[o] = px[o + 1] = px[o + 2] = 0; px[o + 3] = 255; continue; }   // NaN: ray lost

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
    px[o] = r; px[o + 1] = gg; px[o + 2] = b; px[o + 3] = 255;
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
