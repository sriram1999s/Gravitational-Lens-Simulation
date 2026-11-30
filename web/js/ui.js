/**
 * ui.js — Sidebar rendering: component cards, sliders, palette, distribution mode
 */
window.MB = window.MB || {};

MB.PREVIEW_MAX = 3000;

/**
 * Render the full sidebar contents.
 */
MB.renderUI = function () {
  const sidebar = document.getElementById('mb-sidebar');
  if (!sidebar) return;

  let html = '<div class="mb-header"><h1>Mass Builder</h1></div>';

  // Global controls
  html += '<div class="mb-section">';
  html += '<label class="mb-label">Global Seed</label>';
  html += `<input type="number" class="mb-input" id="mb-seed" value="${MB.state.seed}">`;
  html += '</div>';

  // Add component dropdown
  html += '<div class="mb-section">';
  html += '<label class="mb-label">Add Component</label>';
  html += '<select class="mb-select" id="mb-add-type">';
  for (const key of Object.keys(MB.TYPES)) {
    html += `<option value="${key}">${MB.TYPES[key].name}</option>`;
  }
  html += '</select>';
  html += '<button class="mb-btn mb-btn-add" id="mb-add-btn">+ Add</button>';
  html += '</div>';

  // Component cards
  for (let i = 0; i < MB.state.components.length; i++) {
    html += renderCard(MB.state.components[i], i);
  }

  // Lensing render
  html += renderLensSection();

  // Export
  html += '<div class="mb-section">';
  html += '<button class="mb-btn mb-btn-export" id="mb-export-btn">Export PLY + Config</button>';
  html += '</div>';

  // Preserve sidebar scroll across re-renders
  const scroll = sidebar.scrollTop;
  sidebar.innerHTML = html;
  sidebar.scrollTop = scroll;
  bindEvents();
  bindLensEvents();
  if (MB.updateGeometry) MB.updateGeometry();
};

/* ── Lensing section ───────────────────────────────────────── */

const LENS_FIELDS = [
  { key: 'zLens',  label: 'Lens centre distance D<sub>l</sub>', min: 5, max: 200, step: 1 },
  { key: 'fov',    label: 'Field of view (rad)',  min: 0.02,  max: 1.5, step: 0.01 },
  { key: 'viewAz', label: 'View azimuth (°)',     min: -180,  max: 180, step: 1 },
  { key: 'viewEl', label: 'View elevation (°)',   min: -89,   max: 89,  step: 1 },
  { key: 'step',   label: 'Ray step',             min: 0.01,  max: 2,   step: 0.01 },
  { key: 'eps',    label: 'Softening ε',          min: 0.001, max: 1,   step: 0.001 },
];

function renderLensSection() {
  const L = MB.lens;
  const pr = MB.lensPrediction();
  const status = { ok: 'ok', nobin: 'warn', offline: 'err', unknown: 'warn' }[L.backend];

  let h = '<div class="mb-card mb-lens">';
  h += '<div class="mb-card-head"><span class="mb-card-title mb-lens-title">Lensing render</span></div>';
  h += `<div class="mb-status mb-status-${status}"><span class="mb-dot"></span>${
        L.backend === 'unknown' ? 'Checking render server…' : escapeText(L.backendMsg)}</div>`;

  for (const f of LENS_FIELDS) {
    h += `<div class="mb-param">
      <label class="mb-label mb-label-plain"><span>${f.label}</span>
        <input type="number" class="mb-num" data-lens="${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${L[f.key]}">
      </label></div>`;
  }

  // Source planes (multi-plane lensing): listed nearest first
  h += '<div class="mb-param"><label class="mb-label" title="Each plane is a background source at its own distance. ' +
       'Light from a far plane is bent by every mass in front of it, including masses behind nearer planes.">Source planes D<sub>s</sub></label>';
  for (const S of MB.sortedSources()) {
    const i = MB.sources.indexOf(S), active = i === MB.activeSource;
    const vis = S.visible !== false;
    h += `<div class="mb-src-row${active ? ' active' : ''}">
      <button class="mb-src-pick" data-src-pick="${i}" title="Edit this plane's pattern">${active ? '●' : '○'}</button>
      <input type="number" class="mb-num" data-src-z="${i}" min="1" max="10000" step="1" value="${S.z}">
      <button class="mb-icon-btn" data-src-vis="${i}" title="${vis ? 'Hide in' : 'Show in'} lensed image">${vis ? '👁' : '👁‍🗨'}</button>
      ${MB.sources.length > 1 ? `<button class="mb-icon-btn" data-src-del="${i}" title="Remove plane">✕</button>` : ''}
    </div>`;
  }
  if (MB.sources.length < MB.MAX_SOURCES)
    h += '<button class="mb-btn mb-btn-sm" id="mb-src-add">+ Add source plane</button>';
  h += '</div>';

  h += '<button class="mb-btn mb-btn-sm" id="mb-lens-camview" title="Look at the masses from where the 3D camera is">Use current 3D view direction</button>';
  h += `<label class="mb-check"><input type="checkbox" id="mb-lens-src3d" ${L.showSrc3D !== false ? 'checked' : ''}>Show source pattern on the 3D source plane</label>`;

  h += '<div class="mb-param"><label class="mb-label">Resolution</label>';
  h += '<select class="mb-select" id="mb-lens-res">';
  for (const k of Object.keys(MB.RESOLUTIONS)) h += `<option${k === L.res ? ' selected' : ''}>${k}</option>`;
  h += '</select></div>';

  h += '<div class="mb-param"><label class="mb-label" title="Rays per pixel; their colours are averaged for smoother edges. Cost grows with the square.">Super-sampling</label>';
  h += '<select class="mb-select" id="mb-lens-ss">';
  for (const [k, v] of Object.entries(MB.SUPERSAMPLING)) h += `<option value="${v}"${v === L.ss ? ' selected' : ''}>${k}</option>`;
  h += '</select></div>';

  if (pr.lenses.length) {
    h += '<div class="mb-pred">';
    if (pr.thetaE) {
      h += `<span>Predicted θ<sub>E</sub>${pr.lenses.length > 1 ? ' (all mass)' : ''}</span><b>${pr.thetaE.toFixed(4)} rad</b>
            <span>Einstein radius at lens</span><b>${pr.bE.toFixed(2)} units</b>`;
    }
    if (pr.lenses.length > 1) {
      // each lens on its own, against the farthest source plane
      for (const l of pr.lenses) {
        h += `<span style="color:${l.color}">${escapeText(l.name)} · D ${+l.Dl.toFixed(1)}</span>` +
             `<b>${l.thetaE ? l.thetaE.toFixed(4) + ' rad' : '–'}</b>`;
      }
    }
    h += `<span>Points rendered</span><b>${pr.n.toLocaleString()}</b></div>`;
  }
  for (const w of MB.lensWarnings()) h += `<div class="mb-warn">${escapeText(w)}</div>`;

  const disabled = L.busy || L.backend === 'offline' || L.backend === 'nobin';
  h += `<button class="mb-btn mb-btn-render" id="mb-render-btn" ${disabled ? 'disabled' : ''}>${
        L.busy ? 'Rendering…' : 'Render lensed image'}</button>`;
  h += '<p class="mb-hint">Each component\'s mass k is split evenly across its points. ' +
       'Place components at different depths (Center Z) and add source planes for multi-plane lensing. ' +
       'The observer (blue dot in 3D) looks at the lens centre from the view direction; ' +
       'the coloured frames are the source planes. Predicted θ<sub>E</sub> values are for the farthest plane.</p>';
  h += '</div>';
  return h;
}

function escapeText(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function bindLensEvents() {
  document.querySelectorAll('[data-lens]').forEach(inp => {
    inp.addEventListener('change', e => {
      const v = parseFloat(e.target.value);
      if (!isFinite(v)) return;
      MB.lens[e.target.dataset.lens] = Math.min(+e.target.max, Math.max(+e.target.min, v));
      MB.renderUI();
    });
  });
  const res = document.getElementById('mb-lens-res');
  if (res) res.addEventListener('change', e => { MB.lens.res = e.target.value; MB.renderUI(); });
  const ss = document.getElementById('mb-lens-ss');
  if (ss) ss.addEventListener('change', e => { MB.lens.ss = parseInt(e.target.value, 10) || 1; MB.renderUI(); });
  const btn = document.getElementById('mb-render-btn');
  if (btn) btn.addEventListener('click', () => MB.renderLens());
  const cam = document.getElementById('mb-lens-camview');
  if (cam) cam.addEventListener('click', () => MB.useCameraView());
  const s3 = document.getElementById('mb-lens-src3d');
  if (s3) s3.addEventListener('change', e => { MB.lens.showSrc3D = e.target.checked; MB.renderUI(); });

  // Source planes
  const srcChanged = () => { MB.renderUI(); MB.refreshResultPanel(); };
  const add = document.getElementById('mb-src-add');
  if (add) add.addEventListener('click', () => { MB.addSource(); srcChanged(); });
  document.querySelectorAll('[data-src-pick]').forEach(b => b.addEventListener('click', () => {
    MB.activeSource = +b.dataset.srcPick; srcChanged();
  }));
  document.querySelectorAll('[data-src-del]').forEach(b => b.addEventListener('click', () => {
    MB.removeSource(+b.dataset.srcDel); srcChanged();
  }));
  document.querySelectorAll('[data-src-vis]').forEach(b => b.addEventListener('click', () => {
    const S = MB.sources[+b.dataset.srcVis];
    S.visible = S.visible === false;
    MB.renderUI(); MB.refreshResultPanel();
  }));
  document.querySelectorAll('[data-src-z]').forEach(inp => inp.addEventListener('change', e => {
    const v = parseFloat(e.target.value);
    if (!isFinite(v)) return;
    const S = MB.sources[+e.target.dataset.srcZ];
    S.z = Math.min(+e.target.max, Math.max(+e.target.min, v));
    MB.renderUI();
  }));
}

function renderCard(comp, idx) {
  const typeDef = MB.TYPES[comp.type];
  const color = MB.COLORS[idx % MB.COLORS.length];
  const vis = comp.visible !== false;

  let h = `<div class="mb-card" style="border-left:3px solid ${color}">`;
  h += `<div class="mb-card-head">`;
  h += `<span class="mb-card-title" style="color:${color}">${typeDef.name}</span>`;
  h += `<span class="mb-card-actions">`;
  h += `<button class="mb-icon-btn" data-action="toggle" data-idx="${idx}" title="${vis?'Hide':'Show'}">${vis?'👁':'👁‍🗨'}</button>`;
  h += `<button class="mb-icon-btn" data-action="remove" data-idx="${idx}" title="Remove">✕</button>`;
  h += `</span></div>`;

  // Points
  h += slider('numPoints', 'Points', comp.numPoints, 100, 50000, 100, idx);

  // Mass of this component: k = 4GM/c², split evenly across its points
  h += `<div class="mb-param">
    <label class="mb-label mb-label-plain"><span title="Lens strength 4GM/c² of this component, in scene units">Mass k = 4GM/c²</span>
      <input type="number" class="mb-num mb-comp-k" data-idx="${idx}" min="0" max="10" step="0.01" value="${comp.k ?? MB.DEFAULT_K}">
    </label></div>`;

  // Position. Center Z moves the component along the line of sight: its distance
  // from the observer is (lens centre distance + its depth in the view direction).
  h += slider('cx', 'Center X', comp.cx, -20, 20, 0.5, idx);
  h += slider('cy', 'Center Y', comp.cy, -20, 20, 0.5, idx);
  h += slider('cz', 'Center Z', comp.cz, -45, 45, 0.5, idx);
  const D = MB.lens.zLens + MB.toCamera(comp.cx, comp.cy, comp.cz)[2];
  h += `<p class="mb-hint mb-dist" id="mb-dist-${idx}">Distance from observer: ${D.toFixed(1)}</p>`;

  // Orientation (degrees, about the component centre)
  h += slider('rotX', 'Rotate X°', comp.rotX || 0, -180, 180, 1, idx);
  h += slider('rotY', 'Rotate Y°', comp.rotY || 0, -180, 180, 1, idx);
  h += slider('rotZ', 'Rotate Z°', comp.rotZ || 0, -180, 180, 1, idx);

  // Distribution mode (skip for procedural which has no uniform variant)
  if (typeDef.genUniform) {
    const mode = comp.distMode || 'physical';
    h += `<div class="mb-param">`;
    h += `<label class="mb-label">Distribution</label>`;
    h += `<select class="mb-select mb-dist-select" data-idx="${idx}">`;
    h += `<option value="physical"${mode==='physical'?' selected':''}>Physical</option>`;
    h += `<option value="uniform"${mode==='uniform'?' selected':''}>Uniform</option>`;
    h += `</select></div>`;
  }

  // Type-specific params
  for (const p of typeDef.params) {
    // Conditional visibility for procedural shape-specific params
    if (p.showWhen) {
      const currentShape = comp.boundShape || 'cube';
      if (currentShape !== p.showWhen) continue;
    }

    if (p.options) {
      // Dropdown param (e.g. boundShape)
      const val = comp[p.key] || p.def;
      h += `<div class="mb-param">`;
      h += `<label class="mb-label">${p.label}</label>`;
      h += `<select class="mb-select mb-param-select" data-idx="${idx}" data-key="${p.key}">`;
      for (const opt of p.options) {
        h += `<option value="${opt}"${val===opt?' selected':''}>${opt}</option>`;
      }
      h += `</select></div>`;
    } else {
      h += slider(p.key, p.label, comp[p.key] ?? p.def, p.min, p.max, p.step, idx);
    }
  }

  h += '</div>';
  return h;
}

function slider(key, label, value, min, max, step, idx) {
  return `<div class="mb-param">
    <label class="mb-label">${label} <span class="mb-val" id="mb-val-${idx}-${key}">${value}</span></label>
    <input type="range" class="mb-slider" min="${min}" max="${max}" step="${step}" value="${value}"
           data-idx="${idx}" data-key="${key}">
  </div>`;
}

function bindEvents() {
  // Seed
  const seedEl = document.getElementById('mb-seed');
  if (seedEl) seedEl.addEventListener('change', e => {
    MB.state.seed = parseInt(e.target.value) || 42;
    MB.rebuildAll();
  });

  // Add component
  const addBtn = document.getElementById('mb-add-btn');
  if (addBtn) addBtn.addEventListener('click', () => {
    const sel = document.getElementById('mb-add-type');
    MB.addComponent(sel.value);
  });

  // Export
  const expBtn = document.getElementById('mb-export-btn');
  if (expBtn) expBtn.addEventListener('click', () => {
    MB.showExportModal(MB.state.components, MB.state.seed);
  });

  // Sliders
  document.querySelectorAll('.mb-slider').forEach(sl => {
    sl.addEventListener('input', e => {
      const idx = parseInt(e.target.dataset.idx);
      const key = e.target.dataset.key;
      const val = parseFloat(e.target.value);
      const comp = MB.state.components[idx];
      if (!comp) return;
      comp[key] = val;
      const valSpan = document.getElementById(`mb-val-${idx}-${key}`);
      if (valSpan) valSpan.textContent = val;
      const dist = document.getElementById(`mb-dist-${idx}`);
      if (dist && (key === 'cx' || key === 'cy' || key === 'cz'))
        dist.textContent = `Distance from observer: ${(MB.lens.zLens + MB.toCamera(comp.cx, comp.cy, comp.cz)[2]).toFixed(1)}`;
      MB.rebuildComponent(idx);
    });
    // On release, refresh derived values (centroid, θ_E, warnings)
    sl.addEventListener('change', () => MB.renderUI());
  });

  // Component mass k (does not change the point cloud, only predictions and the render)
  document.querySelectorAll('.mb-comp-k').forEach(inp => {
    inp.addEventListener('change', e => {
      const comp = MB.state.components[parseInt(e.target.dataset.idx)];
      const v = parseFloat(e.target.value);
      if (!comp || !isFinite(v)) return;
      comp.k = Math.min(+e.target.max, Math.max(+e.target.min, v));
      MB.renderUI();
    });
  });

  // Distribution mode selects
  document.querySelectorAll('.mb-dist-select').forEach(sel => {
    sel.addEventListener('change', e => {
      const idx = parseInt(e.target.dataset.idx);
      MB.state.components[idx].distMode = e.target.value;
      MB.rebuildComponent(idx);
    });
  });

  // Param selects (dropdown params like boundShape)
  document.querySelectorAll('.mb-param-select').forEach(sel => {
    sel.addEventListener('change', e => {
      const idx = parseInt(e.target.dataset.idx);
      const key = e.target.dataset.key;
      MB.state.components[idx][key] = e.target.value;
      MB.renderUI(); // Re-render to show/hide conditional params
      MB.rebuildComponent(idx);
    });
  });

  // Toggle / remove buttons
  document.querySelectorAll('.mb-icon-btn').forEach(btn => {
    btn.addEventListener('click', e => {
      const idx = parseInt(e.currentTarget.dataset.idx);
      const action = e.currentTarget.dataset.action;
      if (action === 'remove') {
        MB.removeComponent(idx);
      } else if (action === 'toggle') {
        MB.toggleComponent(idx);
      }
    });
  });
}
