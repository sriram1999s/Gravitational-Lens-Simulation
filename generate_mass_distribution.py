"""
Gravitational Lensing - Point Cloud Mass Distribution Generator
================================================================
Generates 3D point clouds representing arbitrary mass distributions
and exports them as .ply files for the CUDA ray tracer.

Each point in the cloud represents a point mass at (x, y, z).
All points have equal mass M (set in the simulator, not here).

Output: Standard ASCII .ply files readable by tinyply / happly / Open3D.

Usage:
    python generate_mass_distribution.py
    python generate_mass_distribution.py --preset two_blobs --num_points 50000
    python generate_mass_distribution.py --preset galaxy_disk --num_points 100000
"""

import numpy as np
import argparse
import os


def write_ply(filepath: str, points: np.ndarray):
    """Write an Nx3 float array to ASCII PLY format."""
    n = points.shape[0]
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(filepath, 'w') as f:
        f.write(header)
        for p in points:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
    print(f"Wrote {n} points to {filepath}")


def gaussian_blob(center, sigma, n_points, rng):
    """
    Sample points from a 3D Gaussian distribution.
    
    Args:
        center: (x, y, z) center of the blob
        sigma: standard deviation (scalar or 3-tuple for anisotropic)
        n_points: number of points to generate
        rng: numpy random generator
    """
    center = np.array(center, dtype=np.float32)
    sigma = np.atleast_1d(np.array(sigma, dtype=np.float32))
    if sigma.size == 1:
        sigma = np.repeat(sigma, 3)
    points = rng.normal(loc=center, scale=sigma, size=(n_points, 3))
    return points.astype(np.float32)


def uniform_sphere(center, radius, n_points, rng):
    """
    Sample points uniformly inside a sphere.
    Uses rejection sampling for true uniformity.
    """
    center = np.array(center, dtype=np.float32)
    # oversample to account for rejection
    points = []
    while len(points) < n_points:
        batch = rng.uniform(-radius, radius, size=(n_points * 2, 3))
        distances = np.linalg.norm(batch, axis=1)
        inside = batch[distances <= radius]
        points.append(inside)
    points = np.vstack(points)[:n_points] + center
    return points.astype(np.float32)


def nfw_profile(center, r_s, n_points, r_max_factor=10.0, rng=None):
    """
    Sample points following an NFW-like density profile:
        rho(r) ~ 1 / (r/r_s * (1 + r/r_s)^2)
    
    Uses rejection sampling against the peak density (at r -> 0, capped).
    
    Args:
        center: (x, y, z) center
        r_s: scale radius
        n_points: number of points
        r_max_factor: sample out to r_max = r_max_factor * r_s
    """
    center = np.array(center, dtype=np.float32)
    r_max = r_max_factor * r_s
    
    # NFW density (unnormalized), with a softening to avoid singularity at r=0
    softening = 0.05 * r_s
    def nfw_density(r):
        x = (r + softening) / r_s
        return 1.0 / (x * (1 + x)**2)
    
    # peak density is at r ~ 0
    rho_max = nfw_density(0.0)
    
    points = []
    while len(points) < n_points:
        # sample candidate radii uniformly in volume: P(r) ~ r^2
        u = rng.uniform(0, 1, size=n_points * 3)
        r_candidates = r_max * u**(1.0/3.0)
        
        # acceptance probability
        accept_prob = nfw_density(r_candidates) / rho_max
        mask = rng.uniform(0, 1, size=len(r_candidates)) < accept_prob
        r_accepted = r_candidates[mask]
        
        # convert to 3D: random directions on unit sphere
        n_acc = len(r_accepted)
        phi = rng.uniform(0, 2*np.pi, n_acc)
        cos_theta = rng.uniform(-1, 1, n_acc)
        sin_theta = np.sqrt(1 - cos_theta**2)
        
        x = r_accepted * sin_theta * np.cos(phi)
        y = r_accepted * sin_theta * np.sin(phi)
        z = r_accepted * cos_theta
        
        batch = np.stack([x, y, z], axis=1)
        points.append(batch)
    
    points = np.vstack(points)[:n_points] + center
    return points.astype(np.float32)


# ──────────────────────────────────────────────
# Preset distributions
# ──────────────────────────────────────────────

def preset_single_blob(n_points, rng):
    """Single Gaussian mass concentration at the origin."""
    return gaussian_blob(center=(0, 0, 0), sigma=1.0, n_points=n_points, rng=rng)


def preset_two_blobs(n_points, rng):
    """Two offset Gaussian blobs — the 'colliding clusters' setup."""
    n1 = n_points // 2
    n2 = n_points - n1
    blob1 = gaussian_blob(center=(2.0, 0.5, 0.0), sigma=1.0, n_points=n1, rng=rng)
    blob2 = gaussian_blob(center=(-2.0, -0.5, 0.0), sigma=0.8, n_points=n2, rng=rng)
    return np.vstack([blob1, blob2])


def preset_sphere(n_points, rng):
    """Uniform sphere — good for testing symmetry of the ray tracer."""
    return uniform_sphere(center=(0, 0, 0), radius=3.0, n_points=n_points, rng=rng)


def preset_nfw_halo(n_points, rng):
    """NFW dark matter halo — realistic density profile, dense core + diffuse envelope."""
    return nfw_profile(center=(0, 0, 0), r_s=1.0, n_points=n_points, rng=rng)


def preset_galaxy_disk(n_points, rng):
    """
    Thin disk + central bulge — galaxy-like mass distribution.
    Disk is in the x-y plane, thin along z.
    """
    # 70% disk, 30% bulge
    n_disk = int(0.7 * n_points)
    n_bulge = n_points - n_disk
    
    # disk: Gaussian in r (radial), very thin in z
    disk = gaussian_blob(center=(0, 0, 0), sigma=(3.0, 3.0, 0.2), n_points=n_disk, rng=rng)
    
    # bulge: compact isotropic Gaussian at center
    bulge = gaussian_blob(center=(0, 0, 0), sigma=0.5, n_points=n_bulge, rng=rng)
    
    return np.vstack([disk, bulge])


def preset_filament(n_points, rng):
    """
    Elongated filament along z-axis — tests the 3D nature of the ray tracer.
    A single-plane projection would collapse this into a blob, 
    but 3D ray tracing should show different lensing depending on viewing angle.
    """
    # elongated Gaussian: thin in x,y, stretched in z
    return gaussian_blob(center=(0, 0, 0), sigma=(0.5, 0.5, 5.0), n_points=n_points, rng=rng)


def preset_binary(n_points, rng):
    """
    Two compact masses separated along the z-axis.
    This is the key test case: a 2D projection would merge them into one blob,
    but the 3D ray tracer should handle them as separate deflectors.
    """
    n1 = n_points // 2
    n2 = n_points - n1
    blob1 = gaussian_blob(center=(0, 0, 3.0), sigma=0.5, n_points=n1, rng=rng)
    blob2 = gaussian_blob(center=(0, 0, -3.0), sigma=0.5, n_points=n2, rng=rng)
    return np.vstack([blob1, blob2])


PRESETS = {
    'single_blob': preset_single_blob,
    'two_blobs':   preset_two_blobs,
    'sphere':      preset_sphere,
    'nfw_halo':    preset_nfw_halo,
    'galaxy_disk': preset_galaxy_disk,
    'filament':    preset_filament,
    'binary':      preset_binary,
}


def main():
    parser = argparse.ArgumentParser(
        description='Generate 3D point cloud mass distributions for gravitational lensing'
    )
    parser.add_argument('--preset', type=str, default='two_blobs',
                        choices=list(PRESETS.keys()),
                        help='Which distribution to generate')
    parser.add_argument('--num_points', '-n', type=int, default=10000,
                        help='Number of point masses to generate')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output .ply file path (default: <preset>.ply)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--all', action='store_true',
                        help='Generate all presets at once')
    
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    
    if args.all:
        for name, gen_fn in PRESETS.items():
            points = gen_fn(args.num_points, rng)
            out_path = f"{name}.ply"
            write_ply(out_path, points)
            print(f"  Bounds: x[{points[:,0].min():.2f}, {points[:,0].max():.2f}] "
                  f"y[{points[:,1].min():.2f}, {points[:,1].max():.2f}] "
                  f"z[{points[:,2].min():.2f}, {points[:,2].max():.2f}]")
    else:
        gen_fn = PRESETS[args.preset]
        points = gen_fn(args.num_points, rng)
        out_path = args.output or f"{args.preset}.ply"
        write_ply(out_path, points)
        print(f"  Bounds: x[{points[:,0].min():.2f}, {points[:,0].max():.2f}] "
              f"y[{points[:,1].min():.2f}, {points[:,1].max():.2f}] "
              f"z[{points[:,2].min():.2f}, {points[:,2].max():.2f}]")


if __name__ == '__main__':
    main()
