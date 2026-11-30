/**
 * export.js — PLY file builder, config JSON builder, modal + toast UI
 */
window.MB = window.MB || {};

/**
 * Build full-resolution PLY string from all components.
 */
MB.buildPLY = function (components, seed, xform) {
  // xform (optional): (x, y, z) => [x', y', z'], e.g. into the observer's frame
  // Each vertex carries its own strength k = (component k) / (component point count),
  // so components at different depths can have different masses (multi-plane lensing).
  const arrays = [];
  let total = 0;
  for (const comp of components) {
    if (!comp.visible) continue;
    const pts = MB.generatePoints(comp, comp.numPoints, seed);
    const n = pts.length / 3;
    if (!n) continue;
    arrays.push({ pts, k: (comp.k ?? MB.DEFAULT_K) / n });
    total += n;
  }
  const lines = [
    'ply', 'format ascii 1.0', 'element vertex ' + total,
    'property float x', 'property float y', 'property float z', 'property float k', 'end_header'
  ];
  for (const { pts: arr, k } of arrays) {
    const ks = k.toExponential(6);
    for (let i = 0; i < arr.length; i += 3) {
      let x = arr[i], y = arr[i + 1], z = arr[i + 2];
      if (xform) [x, y, z] = xform(x, y, z);
      lines.push(x.toFixed(6) + ' ' + y.toFixed(6) + ' ' + z.toFixed(6) + ' ' + ks);
    }
  }
  return lines.join('\n') + '\n';
};

/**
 * Build config JSON matching generate_mass_distribution.py format.
 */
MB.buildConfig = function (components, seed) {
  const cfg = { seed, components: [] };
  if (MB.sortedSources) cfg.sourcePlanes = MB.sortedSources().map(s => s.z);   // distances from the observer
  for (const comp of components) {
    if (!comp.visible) continue;
    const entry = {
      type: comp.type,
      k: comp.k ?? MB.DEFAULT_K,                                       // 4GM/c² of the whole component
      center: [comp.cx, comp.cy, comp.cz],
      rotation: [comp.rotX || 0, comp.rotY || 0, comp.rotZ || 0],   // degrees, applied X then Y then Z about center
      numPoints: comp.numPoints,
      distMode: comp.distMode || 'physical',
      params: {}
    };
    const typeDef = MB.TYPES[comp.type];
    for (const p of typeDef.params) {
      if (p.options) { entry.params[p.key] = comp[p.key] || p.def; }
      else { entry.params[p.key] = comp[p.key] ?? p.def; }
    }
    cfg.components.push(entry);
  }
  return JSON.stringify(cfg, null, 2);
};

/**
 * Show export modal with PLY + config content.
 */
MB.showExportModal = function (components, seed) {
  // Remove any existing
  const old = document.getElementById('mb-export-modal');
  if (old) old.remove();

  const ply = MB.buildPLY(components, seed);
  const cfg = MB.buildConfig(components, seed);
  const total = components.reduce((s, c) => s + (c.visible ? c.numPoints : 0), 0);

  const overlay = document.createElement('div');
  overlay.id = 'mb-export-modal';
  overlay.className = 'mb-modal-overlay';
  overlay.innerHTML = `
    <div class="mb-modal">
      <div class="mb-modal-header">
        <span>Export · ${total.toLocaleString()} points</span>
        <button class="mb-modal-close" id="mb-modal-close">✕</button>
      </div>
      <div class="mb-modal-tabs">
        <button class="mb-tab active" data-tab="ply">PLY File</button>
        <button class="mb-tab" data-tab="cfg">Config JSON</button>
      </div>
      <pre class="mb-modal-pre" id="mb-modal-pre">${escapeHTML(ply)}</pre>
      <div class="mb-modal-actions">
        <button class="mb-btn" id="mb-copy-btn">Copy to clipboard</button>
      </div>
    </div>
  `;
  document.body.appendChild(overlay);

  let currentContent = ply;
  const pre = document.getElementById('mb-modal-pre');
  const tabs = overlay.querySelectorAll('.mb-tab');
  tabs.forEach(t => t.addEventListener('click', () => {
    tabs.forEach(tt => tt.classList.remove('active'));
    t.classList.add('active');
    currentContent = t.dataset.tab === 'ply' ? ply : cfg;
    pre.textContent = currentContent;
  }));

  document.getElementById('mb-modal-close').onclick = () => overlay.remove();
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });

  document.getElementById('mb-copy-btn').onclick = () => {
    navigator.clipboard.writeText(currentContent).then(() => {
      MB.toast('Copied!');
    }).catch(() => {
      // Fallback: select text
      const range = document.createRange();
      range.selectNodeContents(pre);
      const sel = window.getSelection();
      sel.removeAllRanges(); sel.addRange(range);
      MB.toast('Selected — press Ctrl+C');
    });
  };

  function escapeHTML(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }
};

/**
 * Brief toast notification.
 */
MB.toast = function (msg) {
  const el = document.createElement('div');
  el.className = 'mb-toast';
  el.textContent = msg;
  document.body.appendChild(el);
  requestAnimationFrame(() => el.classList.add('show'));
  setTimeout(() => { el.classList.remove('show'); setTimeout(() => el.remove(), 400); }, 2000);
};
