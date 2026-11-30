/**
 * app.js — State management, initialization, event binding
 */
window.MB = window.MB || {};

MB.state = {
  seed: 42,
  components: [],
  nextId: 1,
  meshes: []   // Three.js Points objects, one per component
};

/**
 * Initialize the app once the DOM is ready.
 */
MB.init = function () {
  const canvas = document.getElementById('mb-canvas');
  if (!canvas) return;
  MB.initScene(canvas);

  // Start with a default gas cloud
  MB.addComponent('blob');

  // Is the render server up?
  if (MB.checkBackend) MB.checkBackend();
};

/**
 * Add a new component of the given type.
 */
MB.addComponent = function (type) {
  const typeDef = MB.TYPES[type];
  if (!typeDef) return;

  const comp = {
    id: MB.state.nextId++,
    type,
    numPoints: typeDef.defaultPts,
    k: MB.DEFAULT_K,      // lens strength 4GM/c² of this component, split across its points
    cx: 0, cy: 0, cz: 0,
    rotX: 0, rotY: 0, rotZ: 0,
    visible: true,
    distMode: 'physical'
  };
  // Set default param values
  for (const p of typeDef.params) {
    comp[p.key] = p.def;
  }
  MB.state.components.push(comp);
  MB.state.meshes.push(null);

  const idx = MB.state.components.length - 1;
  MB.rebuildComponent(idx);
  MB.renderUI();
};

/**
 * Remove component at index.
 */
MB.removeComponent = function (idx) {
  if (MB.state.meshes[idx]) {
    MB.scene.remove(MB.state.meshes[idx]);
    MB.state.meshes[idx].geometry.dispose();
    MB.state.meshes[idx].material.dispose();
  }
  MB.state.components.splice(idx, 1);
  MB.state.meshes.splice(idx, 1);
  MB.renderUI();
};

/**
 * Toggle component visibility.
 */
MB.toggleComponent = function (idx) {
  const comp = MB.state.components[idx];
  comp.visible = !comp.visible;
  if (MB.state.meshes[idx]) MB.state.meshes[idx].visible = comp.visible;
  MB.renderUI();
};

/**
 * Rebuild the point cloud for one component.
 */
MB.rebuildComponent = function (idx) {
  const comp = MB.state.components[idx];
  if (!comp) return;

  // Remove old mesh
  if (MB.state.meshes[idx]) {
    MB.scene.remove(MB.state.meshes[idx]);
    MB.state.meshes[idx].geometry.dispose();
    MB.state.meshes[idx].material.dispose();
  }

  const pts = MB.generatePoints(comp, MB.PREVIEW_MAX, MB.state.seed);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));

  const color = MB.COLORS[idx % MB.COLORS.length];
  const mat = new THREE.PointsMaterial({
    color: new THREE.Color(color),
    size: 0.06,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.8
  });

  const mesh = new THREE.Points(geom, mat);
  mesh.visible = comp.visible !== false;
  MB.scene.add(mesh);
  MB.state.meshes[idx] = mesh;
};

/**
 * Rebuild all component point clouds (e.g. after seed change).
 */
MB.rebuildAll = function () {
  for (let i = 0; i < MB.state.components.length; i++) {
    MB.rebuildComponent(i);
  }
};

// Boot
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', MB.init);
} else {
  MB.init();
}
