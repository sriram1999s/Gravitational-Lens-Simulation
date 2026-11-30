/**
 * scene.js — Three.js scene, camera, orbit controls, render loop
 */
window.MB = window.MB || {};

MB.initScene = function (canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x0a0e17);

  const scene = new THREE.Scene();

  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 500);
  camera.position.set(12, 8, 12);
  camera.lookAt(0, 0, 0);

  // ── Grid + axes ──
  const grid = new THREE.GridHelper(20, 20, 0x1a2a3a, 0x111b27);
  scene.add(grid);

  const axLen = 6;
  function addAxis(color, dx, dy, dz) {
    const g = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0,0,0), new THREE.Vector3(dx,dy,dz)
    ]);
    scene.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color })));
  }
  addAxis(0xff4444, axLen, 0, 0);
  addAxis(0x44ff44, 0, axLen, 0);
  addAxis(0x4444ff, 0, 0, axLen);

  // ── Lensing geometry: observer, view frustum, lens + source planes ──
  // Builder origin = lens centre; engine places the observer at z = -zLens.
  const geo = new THREE.Group();
  scene.add(geo);
  const lineMat = (color, opacity) =>
    new THREE.LineBasicMaterial({ color, transparent: true, opacity });

  // One canvas + texture per source plane (keyed by plane id), reused across geometry
  // rebuilds (the rebuild disposes materials, not these textures).
  const srcTex = new Map();   // id -> { canvas, tex }
  function sourceTexture(S) {
    let t = srcTex.get(S.id);
    if (!t) {
      const canvas = document.createElement('canvas');
      t = { canvas, tex: new THREE.CanvasTexture(canvas) };
      srcTex.set(S.id, t);
    }
    return t.tex;
  }

  /** Repaint the 3D source-plane textures from each plane's pattern settings. */
  MB.updateSourceTexture = function () {
    if (!MB.paintSource || MB.lens.showSrc3D === false) return;
    const L = MB.lens, [W, H] = MB.RESOLUTIONS[L.res];
    for (const S of MB.sources) {
      const t = srcTex.get(S.id);
      if (!t) continue;
      const st = { z_src: S.z, fov_y: L.fov, width: W, height: H };
      MB.paintSource(t.canvas, st, 512, Math.round(512 * H / W), 1, S);
      t.tex.needsUpdate = true;
    }
    // drop textures of removed planes
    for (const [id, t] of srcTex) if (!MB.sources.some(S => S.id === id)) { t.tex.dispose(); srcTex.delete(id); }
  };

  MB.updateGeometry = function () {
    if (!MB.lens) return;
    while (geo.children.length) {
      const c = geo.children.pop();
      c.geometry && c.geometry.dispose();
      c.material && c.material.dispose();
    }
    const L = MB.lens;
    const [W, H] = MB.RESOLUTIONS[L.res];
    const t = Math.tan(L.fov / 2), aspect = W / H;
    const zFar = MB.farthestSourceZ();
    const zObs = -L.zLens, zSrc = zFar - L.zLens;
    const V = (x, y, z) => new THREE.Vector3(x, y, z);

    function rect(z, dist, color, opacity) {
      const hy = t * dist, hx = aspect * hy;
      const g = new THREE.BufferGeometry().setFromPoints([
        V(-hx, -hy, z), V(hx, -hy, z), V(hx, hy, z), V(-hx, hy, z), V(-hx, -hy, z)]);
      geo.add(new THREE.Line(g, lineMat(color, opacity)));
      return [hx, hy];
    }

    // frustum edges from the observer to the farthest source plane
    const [fx, fy] = [aspect * t * zFar, t * zFar];
    const corners = [V(-fx, -fy, zSrc), V(fx, -fy, zSrc), V(fx, fy, zSrc), V(-fx, fy, zSrc)];
    const fr = [];
    for (const c of corners) fr.push(V(0, 0, zObs), c);
    geo.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(fr), lineMat(0x6ec1e4, 0.18)));

    // Each source plane: footprint frame (the edited one brighter) and its pattern.
    // `geo` is rotated with -r as its x axis (see below), so a point at engine
    // x lands at local -x. Flip the plane in x to put the image the right way
    // round: seen from behind the observer it matches the "Source plane" view.
    // Several planes: add their light (as the lensed image does) so a near plane doesn't hide a far one.
    const SRC_FRAME = [0xffb347, 0x7fd67f, 0xc58cff, 0x5fd3e0];
    const blending = MB.sources.length > 1 ? THREE.AdditiveBlending : THREE.NormalBlending;
    MB.sortedSources().forEach((S, i) => {
      const zl = S.z - L.zLens;
      const active = S === MB.shade;
      const [sx, sy] = rect(zl, S.z, SRC_FRAME[i % SRC_FRAME.length], active ? 0.75 : 0.4);
      if (L.showSrc3D !== false && MB.paintSource && S.visible !== false) {
        const plane = new THREE.Mesh(
          new THREE.PlaneGeometry(2 * sx, 2 * sy),
          new THREE.MeshBasicMaterial({ map: sourceTexture(S), side: THREE.DoubleSide,
                                        transparent: true, opacity: 0.9, depthWrite: false, blending }));
        plane.position.set(0, 0, zl);
        plane.scale.x = -1;
        geo.add(plane);
      }
    });
    MB.updateSourceTexture();

    // lens plane footprint (where the builder's z = 0 sits)
    rect(0, L.zLens, 0x6ec1e4, 0.35);

    // optical axis
    geo.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([V(0, 0, zObs), V(0, 0, zSrc)]),
                           lineMat(0x8899aa, 0.35)));

    // observer marker
    const obs = new THREE.Mesh(new THREE.SphereGeometry(0.6, 16, 12),
                               new THREE.MeshBasicMaterial({ color: 0x6ec1e4 }));
    obs.position.set(0, 0, zObs);
    geo.add(obs);

    // Everything above was built in the observer's frame; rotate it into the
    // builder frame so the frustum points along the chosen view direction.
    const B = MB.viewBasis();
    // (r, u, f) is left-handed (see render.js); the drawn geometry is symmetric
    // in x, so use -r to get a proper rotation.
    geo.setRotationFromMatrix(new THREE.Matrix4().makeBasis(
      new THREE.Vector3(-B.r[0], -B.r[1], -B.r[2]), new THREE.Vector3(...B.u), new THREE.Vector3(...B.f)));
  };

  // ── Orbit controls (manual, no import) ──
  const orbit = { phi: 1.1, theta: 0.5, dist: 30, target: [0,0,0], dragging: false };
  let lastX = 0, lastY = 0;

  canvas.addEventListener('pointerdown', e => {
    orbit.dragging = true; lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', e => {
    if (!orbit.dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (e.shiftKey || e.buttons === 4) {
      // Pan
      const panSpeed = orbit.dist * 0.002;
      const right = new THREE.Vector3();
      const up = new THREE.Vector3();
      camera.matrix.extractBasis(right, up, new THREE.Vector3());
      orbit.target[0] -= (right.x * dx - up.x * dy) * panSpeed;
      orbit.target[1] -= (right.y * dx - up.y * dy) * panSpeed;
      orbit.target[2] -= (right.z * dx - up.z * dy) * panSpeed;
    } else {
      orbit.theta -= dx * 0.005;
      orbit.phi = Math.max(0.05, Math.min(Math.PI - 0.05, orbit.phi - dy * 0.005));
    }
  });
  canvas.addEventListener('pointerup', () => { orbit.dragging = false; });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    orbit.dist = Math.max(2, Math.min(400, orbit.dist * (1 + e.deltaY * 0.001)));
  }, { passive: false });

  function updateCamera() {
    const sp = Math.sin(orbit.phi), cp = Math.cos(orbit.phi);
    const st = Math.sin(orbit.theta), ct = Math.cos(orbit.theta);
    camera.position.set(
      orbit.target[0] + orbit.dist * sp * ct,
      orbit.target[1] + orbit.dist * cp,
      orbit.target[2] + orbit.dist * sp * st
    );
    camera.lookAt(orbit.target[0], orbit.target[1], orbit.target[2]);
  }

  // ── Resize ──
  function resize() {
    const w = canvas.parentElement.clientWidth, h = canvas.parentElement.clientHeight;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  // ── Render loop ──
  let running = true;
  (function loop() {
    if (!running) return;
    requestAnimationFrame(loop);
    updateCamera();
    renderer.render(scene, camera);
  })();

  MB.scene = scene;
  MB.camera = camera;
  MB.renderer = renderer;
  MB.orbit = orbit;
  MB.resize = resize;
  MB.stopLoop = () => { running = false; };
};
