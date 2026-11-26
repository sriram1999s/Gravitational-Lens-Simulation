/**
 * render.js — Talks to the lens render server (server/app.py) and shows results.
 *
 * Coordinate convention (shared with src/main.cu):
 *   Builder coordinates are relative to the lens centre. The engine always puts
 *   the observer on its own -z axis looking along +z. To look at the masses from
 *   another direction we rotate the points into that "camera frame" before
 *   sending them, which is the same as moving the observer around the lens.
 *
 *   View direction v (the way the observer looks):
 *     v = (cos el · sin az, sin el, cos el · cos az)       az = el = 0  →  +z
 *   Camera basis: right r = normalize(v × ŷ), up u = r × v, forward f = v.
 *   A builder point p goes to the engine as (p·r, p·u, p·f).
 *
 *   trace_kernel maps +x to the right of the image while looking along +z, which
 *   is a mirror of a right-handed camera. Using the physical "right" r above makes
 *   (r, u, f) left-handed, which undoes that mirror, so the lensed image matches
 *   the 3D viewport. Gravity is unchanged by a reflection, so the physics is too.
 */
window.MB = window.MB || {};

MB.RESOLUTIONS = {
  '256×192':  [256, 192],
  '512×384':  [512, 384],
  '1024×768': [1024, 768],
  '1920×1080':[1920, 1080],
};

/** Super-sampling choices: label → rays per pixel side (N gives N×N rays per pixel). */
MB.SUPERSAMPLING = { '1× (off)': 1, '2×2': 2, '3×3': 3, '4×4': 4 };

/** Most rays (width · height · ss²) the server accepts in one render (server/app.py MAX_RAYS). */
MB.MAX_RAYS = 1 << 24;

MB.lens = {
  kTotal: 0.25,
  zLens: 50,
  zSrc: 100,
  fov: 0.4,
  viewAz: 0,            // degrees, rotation of the line of sight about the vertical (y) axis
  viewEl: 0,            // degrees, elevation of the line of sight
  res: '512×384',
  ss: 1,                // super-sampling: ss × ss rays per pixel, colours averaged
  step: 0.25,
  eps: 0.02,
  checker: 2,
  showRing: true,
  resView: 'lensed',    // result-panel view: 'lensed' | 'source' | 'mag'
  showSrc3D: true,      // paint the source pattern inside the 3D source-plane frame
  backend: 'unknown',   // 'ok' | 'nobin' | 'offline' | 'unknown'
  backendMsg: '',
  busy: false,
  last: null,           // server response { image, src_map, stats }
  lastMap: null         // decoded Float32Array of the source-plane hits
};

/* ── View direction ─────────────────────────────────────────── */

MB.viewBasis = function () {
  const D = Math.PI / 180;
  const az = MB.lens.viewAz * D;
  const el = Math.max(-89, Math.min(89, MB.lens.viewEl)) * D;   // avoid the pole where "up" is undefined
  const f = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
  // r = f × ŷ = (-f.z, 0, f.x), normalised
  const rl = Math.hypot(f[2], f[0]);
  const r = [-f[2] / rl, 0, f[0] / rl];
  // u = r × f
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  return { r, u, f };
};

/** Builder coords → engine (camera-frame) coords. */
MB.toCamera = function (x, y, z, B = MB.viewBasis()) {
  return [
    x * B.r[0] + y * B.r[1] + z * B.r[2],
    x * B.u[0] + y * B.u[1] + z * B.u[2],
    x * B.f[0] + y * B.f[1] + z * B.f[2],
  ];
};

/** Set the view direction to match the 3D viewport camera. */
MB.useCameraView = function () {
  const cam = MB.camera.position, T = MB.orbit.target;
  let dx = T[0] - cam.x, dy = T[1] - cam.y, dz = T[2] - cam.z;
  const len = Math.hypot(dx, dy, dz) || 1;
  dx /= len; dy /= len; dz /= len;
  MB.lens.viewAz = Math.round(Math.atan2(dx, dz) * 180 / Math.PI);
  MB.lens.viewEl = Math.round(Math.asin(dy) * 180 / Math.PI);
  MB.renderUI();
};

/* ── Predictions ────────────────────────────────────────────── */

/** Mass centroid (equal mass per point), in builder coords and camera frame. */
MB.massCentroid = function () {
  let n = 0, x = 0, y = 0, z = 0;
  for (const c of MB.state.components) {
    if (!c.visible) continue;
    n += c.numPoints; x += c.cx * c.numPoints; y += c.cy * c.numPoints; z += c.cz * c.numPoints;
  }
  if (!n) return { n: 0, x: 0, y: 0, z: 0, cam: [0, 0, 0] };
  x /= n; y /= n; z /= n;
  return { n, x, y, z, cam: MB.toCamera(x, y, z) };
};

/**
 * Point-lens prediction for the whole mass at its centroid.
 *   θ_E² = k · D_ls / (D_l · D_s),   b_E = D_l · θ_E
 */
MB.lensPrediction = function () {
  const L = MB.lens, c = MB.massCentroid();
  const Dl = L.zLens + c.cam[2], Ds = L.zSrc, Dls = L.zSrc - Dl;
  if (Dl <= 0 || Dls <= 0) return null;
  const thetaE = Math.sqrt(L.kTotal * Dls / (Dl * Ds));
  const [W, H] = MB.RESOLUTIONS[L.res];
  // rays × masses × steps inside the default ±40 gravity slab
  const rays = W * H * L.ss * L.ss;
  const pairs = c.n * rays * Math.ceil(80 / L.step);
  return { thetaE, bE: Dl * thetaE, Dl, Ds, Dls, n: c.n, rays, pairs };
};

/** Warnings that predict inaccurate or slow renders. */
MB.lensWarnings = function () {
  const L = MB.lens, pr = MB.lensPrediction(), w = [];
  if (L.zSrc <= L.zLens) w.push('Source plane must be behind the lens.');
  const [W, H] = MB.RESOLUTIONS[L.res];
  if (W * H * L.ss * L.ss > MB.MAX_RAYS)
    w.push(`${L.res} at ${L.ss}×${L.ss} super-sampling is over the ${(MB.MAX_RAYS / 1e6).toFixed(1)} M ray limit. Lower the resolution or the super-sampling.`);
  if (!pr) { w.push('Mass centroid is not between observer and source.'); return w; }
  if (L.step > pr.bE / 3)
    w.push(`Step ${L.step} is coarse for an Einstein radius of ${pr.bE.toFixed(2)} units — use ≤ ${(pr.bE / 3).toPrecision(2)} for accurate rings.`);
  if (L.eps > pr.bE / 5)
    w.push(`Softening ${L.eps} is large relative to the Einstein radius (${pr.bE.toFixed(2)}).`);
  if (pr.thetaE > 0.1)
    w.push(`Strong bending (θ_E = ${pr.thetaE.toFixed(3)} rad): thin-lens predictions are only approximate here.`);
  if (pr.pairs > 2e12)
    w.push(`~${(pr.pairs / 1e12).toFixed(1)}×10¹² ray–mass interactions: expect a long render. Lower resolution or point count.`);
  return w;
};

/* ── Server calls ───────────────────────────────────────────── */

/** Ping the server. Works only when the page is served by server/app.py. */
MB.checkBackend = async function () {
  const L = MB.lens;
  if (location.protocol === 'file:') {
    L.backend = 'offline';
    L.backendMsg = 'Opened as a file. Run the server and open http://localhost:8000';
  } else {
    try {
      const r = await fetch('api/health', { cache: 'no-store' });
      if (!r.ok) throw new Error(r.status);
      const j = await r.json();
      L.backend = j.found ? 'ok' : 'nobin';
      L.backendMsg = j.found ? 'Engine ready' : `Engine binary missing: ${j.lens_bin}`;
    } catch (e) {
      L.backend = 'offline';
      L.backendMsg = 'Render server not reachable. Start it with: python -m uvicorn server.app:app';
    }
  }
  MB.renderUI();
};

/** Build PLY at full resolution in the camera frame, POST it, show the image. */
MB.renderLens = async function () {
  const L = MB.lens;
  if (L.busy) return;
  const [W, H] = MB.RESOLUTIONS[L.res];
  const B = MB.viewBasis();
  const ply = MB.buildPLY(MB.state.components, MB.state.seed, (x, y, z) => MB.toCamera(x, y, z, B));
  if (!/element vertex [1-9]/.test(ply)) { MB.toast('Add a visible component first'); return; }

  L.busy = true; MB.renderUI();
  MB.showResultPanel({ loading: true });
  try {
    const r = await fetch('api/render', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ply,
        params: { k_total: L.kTotal, width: W, height: H, ss: L.ss, fov: L.fov, z_lens: L.zLens,
                  z_src: L.zSrc, step: L.step, eps: L.eps, checker: L.checker }
      })
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      const d = j.detail;
      const msg = typeof d === 'string' ? d : d ? (d.error + (d.stderr ? '\n' + d.stderr : '')) : `HTTP ${r.status}`;
      throw new Error(msg);
    }
    j.stats = j.stats || {};
    j.stats.view = { az: L.viewAz, el: L.viewEl };
    L.last = j;
    L.lastMap = MB.decodeSrcMap(j.src_map);
    MB.showResultPanel({ result: j });
  } catch (e) {
    MB.showResultPanel({ error: String(e.message || e) });
  } finally {
    L.busy = false; MB.renderUI();
  }
};

/* ── Result panel ───────────────────────────────────────────── */

function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

MB.showResultPanel = function (state) {
  let panel = document.getElementById('mb-result');
  if (!panel) {
    panel = document.createElement('div');
    panel.id = 'mb-result';
    panel.className = 'mb-result';
    document.getElementById('mb-viewport').appendChild(panel);
  }
  panel.hidden = false;

  const head = `<div class="mb-result-head">
      <span>Lensed image</span>
      <span class="mb-result-actions">
        <button class="mb-icon-btn" id="mb-res-size" title="Enlarge">⤢</button>
        <button class="mb-icon-btn" id="mb-res-close" title="Close">✕</button>
      </span></div>`;

  if (state.loading) {
    panel.innerHTML = head + `<div class="mb-result-body mb-result-msg"><span class="mb-spinner"></span>Ray tracing…</div>`;
  } else if (state.error) {
    panel.innerHTML = head + `<div class="mb-result-body mb-result-msg mb-result-err"></div>`;
    panel.querySelector('.mb-result-err').textContent = state.error;
  } else {
    const hasMap = !!MB.lens.lastMap;
    panel.innerHTML = head + `
      <div class="mb-result-body">
        ${hasMap ? `<div class="mb-seg" id="mb-res-view">
            <button data-view="lensed">Lensed</button>
            <button data-view="source">Source plane</button>
            <button data-view="mag">Magnification</button>
          </div>` : ''}
        <div class="mb-result-imgwrap">
          ${hasMap ? '<canvas id="mb-res-img" class="mb-res-main"></canvas>'
                   : '<img id="mb-res-img" class="mb-res-main" alt="Lensed checkerboard source">'}
          ${hasMap ? '<canvas id="mb-res-src" class="mb-res-main" hidden title="Click to move the source here"></canvas>' : ''}
          <canvas id="mb-res-overlay" class="mb-res-overlay"></canvas>
        </div>
        ${hasMap ? '<p class="mb-hint" id="mb-res-caption"></p>' : ''}
        ${hasMap ? shadeControls() : '<p class="mb-hint">Rebuild the engine to enable colour patterns (needs --src-map).</p>'}
        <dl class="mb-stats" id="mb-res-stats"></dl>
      </div>`;

    // The overlay is sized to the displayed image when drawn; redraw it whenever
    // that size changes (enlarge, window resize, late layout) so it never goes stale.
    if (window.ResizeObserver) {
      if (panel._ro) panel._ro.disconnect();
      panel._ro = new ResizeObserver(() => MB.drawOverlay());
      panel._ro.observe(panel.querySelector('.mb-result-imgwrap'));
    }

    if (hasMap) {
      bindShadeControls(panel);
      MB.repaintLensed();
    } else {
      const img = panel.querySelector('#mb-res-img');
      img.onload = () => MB.drawRingOverlay();
      img.src = state.result.image;
    }
    fillStats(panel, state.result.stats || {});
  }

  panel.querySelector('#mb-res-close').onclick = () => { panel.hidden = true; };
  panel.querySelector('#mb-res-size').onclick = () => {
    panel.classList.toggle('large');
    MB.drawOverlay();
  };
};

function shadeControls() {
  const S = MB.shade;
  const pat = Object.entries(MB.PATTERNS)
    .map(([k, p]) => `<option value="${k}"${k === S.pattern ? ' selected' : ''}>${p.label}</option>`).join('');
  const maps = Object.keys(MB.COLORMAPS)
    .map(k => `<option value="${k}"${k === S.cmap ? ' selected' : ''}>${k}</option>`).join('');
  return `
    <div class="mb-shade">
      <label class="mb-shade-row"><span>Source</span><select class="mb-select" id="mb-sh-pattern">${pat}</select></label>
      <div class="mb-shade-row" id="mb-sh-file-row">
        <span>Image</span>
        <span class="mb-file">
          <label class="mb-btn mb-btn-sm">Choose…<input type="file" accept="image/*" id="mb-sh-file" hidden></label>
          <span class="mb-file-name" id="mb-sh-file-name">${S.image ? esc(S.image.name) : 'none (or drop one on the image)'}</span>
        </span></div>
      <div id="mb-sh-cmap-row" class="mb-shade">
        <label class="mb-shade-row"><span>Colormap</span><select class="mb-select" id="mb-sh-cmap">${maps}</select></label>
        <div class="mb-cmap-swatch" id="mb-sh-swatch" style="background:${MB.cmapGradient(S.cmap)}"></div>
      </div>
      <label class="mb-shade-row"><span id="mb-sh-size-label">${MB.PATTERNS[S.pattern].sizeLabel}</span>
        <input type="number" class="mb-num" id="mb-sh-size" min="0.001" step="0.1" value="${MB.shadeSize()}"></label>
      <label class="mb-shade-row"><span>Source centre x, y</span>
        <span class="mb-pair">
          <input type="number" class="mb-num mb-num-sm" id="mb-sh-sx" step="0.5" value="${S.sx}">
          <input type="number" class="mb-num mb-num-sm" id="mb-sh-sy" step="0.5" value="${S.sy}">
        </span></label>
      <div class="mb-shade-checks">
        <label class="mb-check"><input type="checkbox" id="mb-sh-reverse" ${S.reverse ? 'checked' : ''}>Reverse</label>
        <label class="mb-check"><input type="checkbox" id="mb-sh-grid" ${S.grid ? 'checked' : ''}>Grid</label>
        <label class="mb-check"><input type="checkbox" id="mb-res-ring" ${MB.lens.showRing ? 'checked' : ''}>Einstein ring</label>
        <button class="mb-btn mb-btn-sm" id="mb-sh-save">Save PNG</button>
      </div>
    </div>`;
}

function bindShadeControls(panel) {
  const S = MB.shade, $ = id => panel.querySelector('#' + id);

  // Image pattern: show the file picker; a photo has its own colours, so the
  // colormap is only shown when the magnification view (which uses it) is open.
  const syncRows = () => {
    const img = S.pattern === 'image';
    $('mb-sh-file-row').hidden = !img;
    $('mb-sh-cmap-row').hidden = img && MB.lens.resView !== 'mag';
  };
  syncRows();
  const useImage = async file => {
    if (!file || !/^image\//.test(file.type)) { MB.toast && MB.toast('Not an image file'); return; }
    try { await MB.loadSourceImage(file); }
    catch (err) { MB.toast && MB.toast('Could not read that image'); return; }
    S.pattern = 'image'; S.size = null;                     // auto-fit to the field of view
    $('mb-sh-pattern').value = 'image';
    $('mb-sh-size-label').textContent = MB.PATTERNS.image.sizeLabel;
    $('mb-sh-size').value = MB.shadeSize();
    $('mb-sh-file-name').textContent = S.image.name;
    syncRows();
    MB.repaintLensed();
  };
  $('mb-sh-file').onchange = e => useImage(e.target.files[0]);
  const wrap = panel.querySelector('.mb-result-imgwrap');
  wrap.addEventListener('dragover', e => { e.preventDefault(); wrap.classList.add('mb-drop'); });
  wrap.addEventListener('dragleave', () => wrap.classList.remove('mb-drop'));
  wrap.addEventListener('drop', e => {
    e.preventDefault(); wrap.classList.remove('mb-drop');
    useImage(e.dataTransfer.files && e.dataTransfer.files[0]);
  });

  $('mb-sh-pattern').onchange = e => {
    S.pattern = e.target.value; S.size = null;            // back to the automatic size
    $('mb-sh-size-label').textContent = MB.PATTERNS[S.pattern].sizeLabel;
    $('mb-sh-size').value = MB.shadeSize();
    if (S.pattern === 'rings' || S.pattern === 'angle') { S.cmap = 'twilight'; $('mb-sh-cmap').value = 'twilight'; }
    $('mb-sh-swatch').style.background = MB.cmapGradient(S.cmap);
    syncRows();
    MB.repaintLensed();
  };
  $('mb-sh-cmap').onchange = e => {
    S.cmap = e.target.value;
    $('mb-sh-swatch').style.background = MB.cmapGradient(S.cmap);
    MB.repaintLensed();
  };
  $('mb-sh-size').onchange = e => { const v = parseFloat(e.target.value); if (v > 0) { S.size = v; MB.repaintLensed(); } };
  $('mb-sh-sx').onchange = e => { S.sx = parseFloat(e.target.value) || 0; MB.repaintLensed(); };
  $('mb-sh-sy').onchange = e => { S.sy = parseFloat(e.target.value) || 0; MB.repaintLensed(); };
  $('mb-sh-reverse').onchange = e => { S.reverse = e.target.checked; MB.repaintLensed(); };
  $('mb-sh-grid').onchange = e => { S.grid = e.target.checked; MB.repaintLensed(); };
  $('mb-res-ring').onchange = e => { MB.lens.showRing = e.target.checked; MB.drawOverlay(); };

  // View switch: lensed image / source plane / magnification
  const segs = panel.querySelectorAll('#mb-res-view button');
  segs.forEach(b => {
    b.classList.toggle('active', b.dataset.view === MB.lens.resView);
    b.onclick = () => {
      MB.lens.resView = b.dataset.view;
      segs.forEach(x => x.classList.toggle('active', x === b));
      syncRows();
      MB.repaintLensed();
    };
  });

  // Click on a source-plane view → move the source pattern there
  $('mb-res-src').onclick = e => {
    const E = MB.sourceExtent(MB.lens.last.stats), rc = e.currentTarget.getBoundingClientRect();
    S.sx = +((2 * (e.clientX - rc.left) / rc.width - 1) * E.hx).toPrecision(3);
    S.sy = +((1 - 2 * (e.clientY - rc.top) / rc.height) * E.hy).toPrecision(3);
    $('mb-sh-sx').value = S.sx; $('mb-sh-sy').value = S.sy;
    MB.repaintLensed();
  };

  $('mb-sh-save').onclick = () => {
    const view = MB.lens.resView;
    const cv = $(view === 'lensed' ? 'mb-res-img' : 'mb-res-src');
    cv.toBlob(b => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(b);
      a.download = view === 'mag' ? `magnification_${S.cmap}.png`
                 : `${view === 'source' ? 'source' : 'lensed'}_` +
                   (S.pattern === 'image' && S.image ? `image_${S.image.name.replace(/\.[^.]*$/, '')}` : `${S.pattern}_${S.cmap}`) + '.png';
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
  };
}

const VIEW_CAPTIONS = {
  lensed: '',
  source: 'Unlensed source plane. Orange: field of view without lensing. ' +
          'White +: source centre. Blue +: lens centre seen on the source plane. Click to move the source.',
  mag:    'Magnification μ (rays per area vs. no lens), log scale 0.1× (low end of colormap) to 10× (high end). ' +
          'Black: no rays. Bright curves are caustics; a source placed on one gives arcs or rings. Click to move the source.',
};

/** Repaint whichever result view is selected. */
MB.repaintLensed = function () {
  const cv = document.getElementById('mb-res-img');
  const sv = document.getElementById('mb-res-src');
  const res = MB.lens.last;
  if (!cv || !res || !MB.lens.lastMap || cv.tagName !== 'CANVAS') return;
  const st = res.stats, view = sv ? MB.lens.resView : 'lensed';

  cv.hidden = view !== 'lensed';
  if (sv) sv.hidden = view === 'lensed';
  const cap = document.getElementById('mb-res-caption');
  if (cap) { cap.textContent = VIEW_CAPTIONS[view]; cap.hidden = !VIEW_CAPTIONS[view]; }

  if (view === 'lensed') MB.paintLensed(cv, MB.lens.lastMap, st.width, st.height, st.ss || 1);
  else if (view === 'source') MB.paintSource(sv, st, st.width, st.height);
  // half resolution: ~6 rays per footprint cell, enough to see caustics without much noise
  else MB.paintMagnification(sv, MB.lens.lastMap, st, Math.max(32, st.width >> 1), Math.max(24, st.height >> 1));
  MB.drawOverlay();  if (MB.updateSourceTexture) MB.updateSourceTexture();   // keep the 3D frame in step with the pattern
};

/** Overlay for the current view. */
MB.drawOverlay = function () {
  if (MB.lens.resView === 'lensed' || !document.getElementById('mb-res-src')) MB.drawRingOverlay();
  else MB.drawSourceOverlay();
};

/**
 * Overlay for the source-plane views: the unlensed footprint, the source centre,
 * and the lens centre projected onto the source plane (straight line from the observer).
 */
MB.drawSourceOverlay = function () {
  const sv = document.getElementById('mb-res-src');
  const ov = document.getElementById('mb-res-overlay');
  const res = MB.lens.last;
  if (!sv || !ov || !res) return;
  const s = res.stats || {}, E = MB.sourceExtent(s);
  const W = sv.clientWidth, H = sv.clientHeight, dpr = window.devicePixelRatio || 1;
  ov.width = W * dpr; ov.height = H * dpr;
  ov.style.width = W + 'px'; ov.style.height = H + 'px';
  const g = ov.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const P = (x, y) => MB.srcToPx(E, W, H, x, y);

  // footprint of the unlensed field of view
  const [x0, y0] = P(-E.fx, E.fy), [x1, y1] = P(E.fx, -E.fy);
  g.globalAlpha = 0.8; g.lineWidth = 1.5;
  g.strokeStyle = '#ffb347'; g.setLineDash([6, 5]);
  g.strokeRect(x0, y0, x1 - x0, y1 - y0);
  g.setLineDash([]);

  const cross = (x, y, color, r = 6) => {
    const [px, py] = P(x, y);
    g.strokeStyle = color; g.beginPath();
    g.moveTo(px - r, py); g.lineTo(px + r, py); g.moveTo(px, py - r); g.lineTo(px, py + r);
    g.stroke();
  };
  if (s.centroid && s.centroid[2] > 0) {
    const [cx, cy, cz] = s.centroid;            // engine coords (camera frame, z shifted)
    cross(cx * s.z_src / cz, cy * s.z_src / cz, '#6ec1e4', 8);
  }
  cross(MB.shade.sx, MB.shade.sy, '#ffffff');
};

function fillStats(panel, s) {
  const fmt = (v, d = 3) => (typeof v === 'number' ? (Math.abs(v) >= 1e4 ? v.toExponential(2) : +v.toFixed(d)) : '–');
  const ms = v => (typeof v !== 'number' ? '–' : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${v.toFixed(1)} ms`);
  const rows = [
    ['Masses', s.n_masses?.toLocaleString()],
    ['k total', fmt(s.k_total, 4)],
    ['View az / el', s.view ? `${s.view.az}° / ${s.view.el}°` : '–'],
    ['θ_E (pred.)', s.theta_E != null ? `${fmt(s.theta_E, 5)} rad` : '–'],
    ['Rays / pixel', s.ss ? `${s.ss * s.ss} (${s.ss}×${s.ss})` : '1'],
    ['Rays hit source', s.hits != null ? `${(100 * s.hits / (s.rays || s.pixels)).toFixed(1)}%` : '–'],
    ['GPU kernel', ms(s.kernel_ms)],
    ['Total (incl. upload, I/O)', ms(s.wall_ms)],
  ];
  panel.querySelector('#mb-res-stats').innerHTML =
    rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v ?? '–'}</dd>`).join('');
}

/**
 * Dashed circle at the predicted Einstein radius, centred on the mass centroid's
 * image position. Uses the same pixel→ray mapping as trace_kernel.
 */
MB.drawRingOverlay = function () {
  const img = document.getElementById('mb-res-img');
  const cv = document.getElementById('mb-res-overlay');
  const res = MB.lens.last;
  if (!img || !cv || !res) return;
  const s = res.stats || {};
  const W = img.clientWidth, H = img.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = H * dpr;
  cv.style.width = W + 'px'; cv.style.height = H + 'px';
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  if (!MB.lens.showRing || !s.theta_E || !s.centroid) return;

  const t = Math.tan(0.5 * s.fov_y), aspect = s.width / s.height;
  const [cx, cy, cz] = s.centroid;            // engine coords (camera frame, z shifted)
  const px = (cx / cz / (aspect * t) + 1) * 0.5 * W;
  const py = (1 - cy / cz / t) * 0.5 * H;
  const r = Math.tan(s.theta_E) / t * 0.5 * H;

  g.strokeStyle = '#ffffff';
  g.globalAlpha = 0.8;
  g.lineWidth = 1.5;
  g.setLineDash([6, 5]);
  g.beginPath(); g.arc(px, py, r, 0, Math.PI * 2); g.stroke();
  g.setLineDash([]);
  g.beginPath(); g.moveTo(px - 5, py); g.lineTo(px + 5, py); g.moveTo(px, py - 5); g.lineTo(px, py + 5); g.stroke();
};
