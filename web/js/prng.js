/**
 * prng.js — Seeded PRNG and statistical sampling utilities
 */
window.MB = window.MB || {};

/** Mulberry32: seeded 32-bit PRNG. Returns () => [0, 1). */
MB.mulberry32 = function (s) {
  return function () {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

/** Box-Muller: standard normal variate from a uniform RNG. */
MB.boxMuller = function (rng) {
  return (
    Math.sqrt(-2 * Math.log(rng() + 1e-15)) *
    Math.cos(6.283185307 * rng())
  );
};

/** Random point on a unit sphere surface (uniform). */
MB.randSphereDir = function (rng) {
  const phi = rng() * 6.2832;
  const cosTheta = 2 * rng() - 1;
  const sinTheta = Math.sqrt(1 - cosTheta * cosTheta);
  return [sinTheta * Math.cos(phi), sinTheta * Math.sin(phi), cosTheta];
};
