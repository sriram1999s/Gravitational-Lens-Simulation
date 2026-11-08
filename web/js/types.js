/**
 * types.js — Component type definitions
 *
 * Each type has TWO generators:
 *   gen()        — "Physical" mode: astrophysically motivated density profile
 *   genUniform() — "Uniform" mode:  constant density within the shape volume
 *
 * The component's `distMode` field ('physical' | 'uniform') selects which runs.
 */
window.MB = window.MB || {};

MB.COLORS = [
  '#6ec1e4','#f0a050','#50c878','#e066a0',
  '#b8a0ff','#ffd700','#ff7070','#4ecdc4'
];

MB.TYPES = {

  // ─── Gas Cloud ───────────────────────────────────────
  blob: {
    name: 'Gas Cloud', defaultPts: 3000,
    params: [
      { key:'sx', label:'Spread X', min:.1, max:6, step:.1, def:1 },
      { key:'sy', label:'Spread Y', min:.1, max:6, step:.1, def:1 },
      { key:'sz', label:'Spread Z', min:.1, max:6, step:.1, def:1 },
    ],
    /** Physical: Gaussian (dense core, thins outward — Plummer-like). */
    gen(c, rng, n) {
      const p = [];
      for (let i = 0; i < n; i++) {
        p.push(
          c.cx + MB.boxMuller(rng) * c.sx,
          c.cy + MB.boxMuller(rng) * c.sy,
          c.cz + MB.boxMuller(rng) * c.sz
        );
      }
      return new Float32Array(p);
    },
    /** Uniform: constant density inside a 3σ ellipsoid. */
    genUniform(c, rng, n) {
      const p = []; let ct = 0;
      const rx = c.sx * 3, ry = c.sy * 3, rz = c.sz * 3;
      while (ct < n) {
        const x = (2*rng()-1)*rx, y = (2*rng()-1)*ry, z = (2*rng()-1)*rz;
        if ((x*x)/(rx*rx) + (y*y)/(ry*ry) + (z*z)/(rz*rz) <= 1) {
          p.push(c.cx+x, c.cy+y, c.cz+z);
          ct++;
        }
      }
      return new Float32Array(p);
    }
  },

  // ─── Dark Matter Halo ────────────────────────────────
  nfw: {
    name: 'Dark Matter Halo', defaultPts: 4000,
    params: [
      { key:'rs',     label:'Scale Radius', min:.1, max:5,  step:.1, def:1 },
      { key:'extent', label:'Extent (×rₛ)', min:2,  max:20, step:1,  def:10 },
    ],
    /** Physical: NFW profile ρ ∝ 1 / [(r/rₛ)(1+r/rₛ)²]. */
    gen(c, rng, n) {
      const rs = c.rs, rMax = c.extent * rs, soft = 0.05 * rs;
      const den = r => { const x = (r+soft)/rs; return 1 / (x * (1+x)*(1+x)); };
      const pk = den(0), p = [];
      let ct = 0;
      while (ct < n) {
        const r = rMax * Math.cbrt(rng());
        if (rng() < den(r) / pk) {
          const [dx,dy,dz] = MB.randSphereDir(rng);
          p.push(c.cx + r*dx, c.cy + r*dy, c.cz + r*dz);
          ct++;
        }
      }
      return new Float32Array(p);
    },
    /** Uniform: constant density sphere. */
    genUniform(c, rng, n) {
      const p = []; let ct = 0;
      const R = c.extent * c.rs;
      while (ct < n) {
        const x = (2*rng()-1)*R, y = (2*rng()-1)*R, z = (2*rng()-1)*R;
        if (x*x+y*y+z*z <= R*R) { p.push(c.cx+x, c.cy+y, c.cz+z); ct++; }
      }
      return new Float32Array(p);
    }
  },

  // ─── Galaxy ──────────────────────────────────────────
  galaxy: {
    name: 'Galaxy', defaultPts: 5000,
    params: [
      { key:'diskR',     label:'Disk Radius',     min:.5, max:8,  step:.1,  def:3 },
      { key:'diskH',     label:'Disk Thickness',   min:.02,max:1.5,step:.02, def:.2 },
      { key:'bulgeR',    label:'Bulge Size',        min:.1, max:3,  step:.1,  def:.5 },
      { key:'bulgeFrac', label:'Bulge Fraction',    min:0,  max:1,  step:.05, def:.3 },
    ],
    /** Physical: exponential disk ρ ∝ exp(-R/Rd)·sech²(z/zd) + Hernquist bulge. */
    gen(c, rng, n) {
      const nB = Math.round(n * c.bulgeFrac), nD = n - nB;
      const p = [];
      // Disk: exponential radial + sech² vertical via rejection
      const Rd = c.diskR / 2, zd = c.diskH;
      for (let i = 0; i < nD; i++) {
        // Inverse CDF for exponential: r = -Rd * ln(1 - u)
        const r = -Rd * Math.log(1 - rng() * (1 - Math.exp(-c.diskR / Rd)));
        const theta = rng() * 6.2832;
        // sech² vertical: inverse CDF = zd * atanh(2u - 1)
        let u = rng() * 0.998 + 0.001; // avoid atanh(±1)
        const zVal = zd * Math.atanh(2 * u - 1);
        p.push(c.cx + r * Math.cos(theta), c.cy + r * Math.sin(theta), c.cz + zVal);
      }
      // Bulge: Hernquist ρ ∝ 1/[r/a·(1+r/a)³] via rejection
      const a = c.bulgeR;
      let ct = 0;
      while (ct < nB) {
        const r = a * rng() * 5; // sample up to 5a
        const den = 1 / ((r/a + 0.01) * Math.pow(1 + r/a, 3));
        const pk = 1 / (0.01 * 1); // peak at r≈0
        if (rng() < den / pk) {
          const [dx,dy,dz] = MB.randSphereDir(rng);
          p.push(c.cx + r*dx, c.cy + r*dy, c.cz + r*dz);
          ct++;
        }
      }
      return new Float32Array(p);
    },
    /** Uniform: constant density in disk cylinder + bulge sphere. */
    genUniform(c, rng, n) {
      const nB = Math.round(n * c.bulgeFrac), nD = n - nB;
      const p = [];
      // Disk: uniform in cylinder
      for (let i = 0; i < nD; i++) {
        const r = c.diskR * Math.sqrt(rng());
        const theta = rng() * 6.2832;
        const z = (2 * rng() - 1) * c.diskH * 3;
        p.push(c.cx + r*Math.cos(theta), c.cy + r*Math.sin(theta), c.cz + z);
      }
      // Bulge: uniform in sphere
      let ct = 0;
      while (ct < nB) {
        const x = (2*rng()-1)*c.bulgeR, y = (2*rng()-1)*c.bulgeR, z = (2*rng()-1)*c.bulgeR;
        if (x*x+y*y+z*z <= c.bulgeR*c.bulgeR) {
          p.push(c.cx+x, c.cy+y, c.cz+z); ct++;
        }
      }
      return new Float32Array(p);
    }
  },

  // ─── Filament ────────────────────────────────────────
  filament: {
    name: 'Filament', defaultPts: 3000,
    params: [
      { key:'width',  label:'Width',  min:.1, max:3,  step:.1, def:.5 },
      { key:'length', label:'Length', min:1,  max:15, step:.5, def:5 },
    ],
    /** Physical: Plummer-like radial profile, Gaussian along spine. */
    gen(c, rng, n) {
      const p = [], a = c.width;
      for (let i = 0; i < n; i++) {
        // Plummer radial CDF inversion: r = a / sqrt(u^{-2/3} - 1)
        const u = rng() * 0.95 + 0.001;
        const r = a / Math.sqrt(Math.pow(u, -2/3) - 1);
        const rClamped = Math.min(r, c.width * 4);
        const theta = rng() * 6.2832;
        const zVal = MB.boxMuller(rng) * c.length;
        p.push(c.cx + rClamped*Math.cos(theta), c.cy + rClamped*Math.sin(theta), c.cz + zVal);
      }
      return new Float32Array(p);
    },
    /** Uniform: constant density in cylinder. */
    genUniform(c, rng, n) {
      const p = [];
      for (let i = 0; i < n; i++) {
        const r = c.width * Math.sqrt(rng());
        const theta = rng() * 6.2832;
        const z = (2 * rng() - 1) * c.length * 2;
        p.push(c.cx + r*Math.cos(theta), c.cy + r*Math.sin(theta), c.cz + z);
      }
      return new Float32Array(p);
    }
  },

  // ─── Uniform Cloud ───────────────────────────────────
  sphere: {
    name: 'Spherical Cloud', defaultPts: 3000,
    params: [
      { key:'radius', label:'Radius', min:.5, max:8, step:.1, def:3 },
    ],
    /** Physical: isothermal sphere ρ ∝ 1/(r²+ε²) — dense core, 1/r² envelope. */
    gen(c, rng, n) {
      const R = c.radius, soft = R * 0.05;
      const den = r => 1 / (r*r + soft*soft);
      const pk = den(0);
      const p = []; let ct = 0;
      while (ct < n) {
        const r = R * Math.cbrt(rng());
        if (rng() < den(r) / pk) {
          const [dx,dy,dz] = MB.randSphereDir(rng);
          p.push(c.cx + r*dx, c.cy + r*dy, c.cz + r*dz);
          ct++;
        }
      }
      return new Float32Array(p);
    },
    /** Uniform: constant density inside sphere (original behavior). */
    genUniform(c, rng, n) {
      const p = []; let ct = 0;
      while (ct < n) {
        const x = (2*rng()-1)*c.radius, y = (2*rng()-1)*c.radius, z = (2*rng()-1)*c.radius;
        if (x*x+y*y+z*z <= c.radius*c.radius) {
          p.push(c.cx+x, c.cy+y, c.cz+z); ct++;
        }
      }
      return new Float32Array(p);
    }
  },

  // ─── Binary Pair ─────────────────────────────────────
  binary: {
    name: 'Binary Pair', defaultPts: 4000,
    params: [
      { key:'sep',   label:'Separation', min:.5, max:10, step:.5, def:6 },
      { key:'sigma', label:'Blob Size',  min:.1, max:3,  step:.1, def:.5 },
    ],
    /** Physical: two Gaussian blobs (dense cores). */
    gen(c, rng, n) {
      const n1 = Math.floor(n/2), n2 = n - n1, half = c.sep / 2, p = [];
      for (let i = 0; i < n1; i++) p.push(c.cx+MB.boxMuller(rng)*c.sigma, c.cy+MB.boxMuller(rng)*c.sigma, c.cz+half+MB.boxMuller(rng)*c.sigma);
      for (let i = 0; i < n2; i++) p.push(c.cx+MB.boxMuller(rng)*c.sigma, c.cy+MB.boxMuller(rng)*c.sigma, c.cz-half+MB.boxMuller(rng)*c.sigma);
      return new Float32Array(p);
    },
    /** Uniform: two uniform spheres. */
    genUniform(c, rng, n) {
      const n1 = Math.floor(n/2), n2 = n - n1, half = c.sep / 2, p = [];
      const R = c.sigma * 3;
      function uniSphere(cx,cy,cz,count) {
        let ct = 0;
        while (ct < count) {
          const x=(2*rng()-1)*R, y=(2*rng()-1)*R, z=(2*rng()-1)*R;
          if (x*x+y*y+z*z <= R*R) { p.push(cx+x,cy+y,cz+z); ct++; }
        }
      }
      uniSphere(c.cx, c.cy, c.cz + half, n1);
      uniSphere(c.cx, c.cy, c.cz - half, n2);
      return new Float32Array(p);
    }
  },

  // ─── Procedural (noise-based) ────────────────────────
  procedural: {
    name: 'Procedural', defaultPts: 4000,
    params: [
      { key:'scale',     label:'Feature Scale',  min:.2,  max:5,  step:.1,  def:1.5 },
      { key:'threshold', label:'Density Cutoff',  min:-.5, max:.8, step:.02, def:.15 },
      { key:'octaves',   label:'Detail Layers',   min:1,   max:6,  step:1,   def:3 },
      { key:'region',    label:'Region Size',      min:1,   max:12, step:.5,  def:5 },
      { key:'boundShape',label:'Bounding Shape',   options:['cube','sphere','ellipsoid','torus','cylinder'], def:'cube' },
      // Extra params shown conditionally for specific shapes
      { key:'regionY',   label:'Region Y',         min:1, max:12, step:.5, def:5, showWhen:'ellipsoid' },
      { key:'regionZ',   label:'Region Z',         min:1, max:12, step:.5, def:5, showWhen:'ellipsoid' },
      { key:'ringRadius',label:'Ring Radius',       min:1, max:10, step:.5, def:4, showWhen:'torus' },
      { key:'tubeRadius',label:'Tube Radius',       min:.5,max:4,  step:.25,def:1.5,showWhen:'torus' },
      { key:'cylHeight', label:'Cylinder Height',   min:1, max:15, step:.5, def:6, showWhen:'cylinder' },
    ],
    /**
     * Procedural uses the same generator for both modes — the noise IS the
     * density function. The bounding shape clips the sampling region.
     */
    gen(c, rng, n) {
      return MB._genProcedural(c, rng, n);
    },
    genUniform: null, // procedural has no separate uniform mode
  }
};

/**
 * Procedural generator — shared by both modes.
 * Rejection sampling: candidate point inside bounding shape, accepted when
 * fbm noise value exceeds the threshold.
 */
MB._genProcedural = function (c, rng, n) {
  const p = [], sc = 1 / c.scale, thr = c.threshold, oct = c.octaves;
  const offX = (rng()-.5)*100, offY = (rng()-.5)*100, offZ = (rng()-.5)*100;
  const shape = c.boundShape || 'cube';
  let ct = 0, attempts = 0, maxAttempts = n * 80;

  while (ct < n && attempts < maxAttempts) {
    attempts++;
    let x, y, z;

    switch (shape) {
      case 'sphere': {
        const R = c.region;
        // uniform in sphere
        do { x=(2*rng()-1)*R; y=(2*rng()-1)*R; z=(2*rng()-1)*R; }
        while (x*x+y*y+z*z > R*R);
        break;
      }
      case 'ellipsoid': {
        const rx = c.region, ry = c.regionY || c.region, rz = c.regionZ || c.region;
        do {
          x=(2*rng()-1)*rx; y=(2*rng()-1)*ry; z=(2*rng()-1)*rz;
        } while ((x*x)/(rx*rx)+(y*y)/(ry*ry)+(z*z)/(rz*rz) > 1);
        break;
      }
      case 'torus': {
        const bigR = c.ringRadius || 4, littleR = c.tubeRadius || 1.5;
        // rejection sample inside torus bounding box
        const bx = bigR + littleR, by = littleR, bz = bigR + littleR;
        x=(2*rng()-1)*bx; y=(2*rng()-1)*by; z=(2*rng()-1)*bz;
        const q = Math.sqrt(x*x + z*z) - bigR;
        if (q*q + y*y > littleR*littleR) continue;
        break;
      }
      case 'cylinder': {
        const R = c.region, H = (c.cylHeight || 6) / 2;
        // uniform in cylinder
        const r = R * Math.sqrt(rng());
        const theta = rng() * 6.2832;
        x = r * Math.cos(theta);
        z = r * Math.sin(theta);
        y = (2 * rng() - 1) * H;
        break;
      }
      default: { // cube
        const R = c.region;
        x=(rng()*2-1)*R; y=(rng()*2-1)*R; z=(rng()*2-1)*R;
      }
    }

    const val = MB.fbm3D((x*sc)+offX, (y*sc)+offY, (z*sc)+offZ, oct);
    if (val > thr) {
      p.push(c.cx + x, c.cy + y, c.cz + z);
      ct++;
    }
  }
  return new Float32Array(p);
};

/**
 * Generate points for a component, respecting its distMode.
 */
MB.generatePoints = function (comp, maxPts, seed) {
  const type = MB.TYPES[comp.type];
  const n = Math.min(comp.numPoints, maxPts);
  const rng = MB.mulberry32(seed + comp.id * 997);

  const pts = (comp.distMode === 'uniform' && type.genUniform)
    ? type.genUniform(comp, rng, n)
    : type.gen(comp, rng, n);
  return MB.rotateAbout(pts, comp);
};

/**
 * Rotate points in place about the component centre by rotX, rotY, rotZ (degrees),
 * applied in that order: p' = c + Rz·Ry·Rx·(p − c).
 */
MB.rotateAbout = function (pts, comp) {
  const D = Math.PI / 180;
  const ax = (comp.rotX || 0) * D, ay = (comp.rotY || 0) * D, az = (comp.rotZ || 0) * D;
  if (!ax && !ay && !az) return pts;
  const cx = Math.cos(ax), sx = Math.sin(ax);
  const cy = Math.cos(ay), sy = Math.sin(ay);
  const cz = Math.cos(az), sz = Math.sin(az);
  // M = Rz · Ry · Rx
  const m00 = cz * cy, m01 = cz * sy * sx - sz * cx, m02 = cz * sy * cx + sz * sx;
  const m10 = sz * cy, m11 = sz * sy * sx + cz * cx, m12 = sz * sy * cx - cz * sx;
  const m20 = -sy,     m21 = cy * sx,                m22 = cy * cx;
  for (let i = 0; i < pts.length; i += 3) {
    const x = pts[i] - comp.cx, y = pts[i + 1] - comp.cy, z = pts[i + 2] - comp.cz;
    pts[i]     = comp.cx + m00 * x + m01 * y + m02 * z;
    pts[i + 1] = comp.cy + m10 * x + m11 * y + m12 * z;
    pts[i + 2] = comp.cz + m20 * x + m21 * y + m22 * z;
  }
  return pts;
};
