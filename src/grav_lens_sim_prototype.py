import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

# 1. Define the Observer Grid
N = 400
limit = 5.0
# maps numpy arrays to a physical cartesian space
x = np.linspace(-limit, limit, N)
y = np.linspace(-limit, limit, N)
# to account for every combination of x and y coordinates but without a loop (using matrices)
X_obs, Y_obs = np.meshgrid(x, y)

# 2. Generate an Arbitrary Mass Distribution (kappa map)
# Let's create two offset Gaussian mass blobs representing colliding clusters
# general gaussian curve => e ^ (-(x^2)), x here is the squared distance in a 2d plane
mass_blob_1 = np.exp(-((X_obs - 1.0)**2 + (Y_obs - 0.5)**2) / 1.5) # centered at (1.0, 0.5)
mass_blob_2 = np.exp(-((X_obs + 1.0)**2 + (Y_obs + 0.5)**2) / 1.0) # centered at (-1.0, -0.5)
kappa_map = mass_blob_1 + mass_blob_2

# 3. Create the Gravitational Deflection Kernels
# The force of gravity scales as 1/r^2.
# when interhrated along an infinite path it becomes proportional to 1/r
# so accumulated deflection angle scales as 1/r
# Vectorized: (x / r^2) for the x-component, (y / r^2) for the y-component
r_squared = X_obs**2 + Y_obs**2
r_squared[N//2, N//2] = 1.0  # Prevent divide-by-zero exactly at the origin

kernel_x = X_obs / r_squared
kernel_y = Y_obs / r_squared

kernel_x[N//2, N//2] = 0.0
kernel_y[N//2, N//2] = 0.0

# Calculate the physical area of one pixel
dx = (2 * limit) / (N - 1)
dy = (2 * limit) / (N - 1)
pixel_area = dx * dy

# 4. Compute Deflection Matrices via FFT Convolution
lens_strength = 1.0
shift_x = lens_strength * fftconvolve(kappa_map, kernel_x, mode='same') * pixel_area
shift_y = lens_strength * fftconvolve(kappa_map, kernel_y, mode='same') * pixel_area

# 5. Backward Ray-Tracing (The Lens Equation)
X_src = X_obs - shift_x
Y_src = Y_obs - shift_y

# 6. Define the Source Image
# A single large background galaxy centered at (0,0)
# source is also a gaussian
src_x, src_y, sigma = 0.0, 0.0, 0.5
source_image = np.exp(-((X_obs - src_x)**2 + (Y_obs - src_y)**2) / (2 * sigma**2))

# 7. Map Coordinates and Interpolate
idx_x = (X_src + limit) / (2 * limit) * (N - 1)
idx_y = (Y_src + limit) / (2 * limit) * (N - 1)
lensed_image = map_coordinates(source_image, [idx_y, idx_x], order=1, cval=0.0)

# 8. Render the results
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
ax1.imshow(kappa_map, origin='lower', cmap='cividis')
ax1.set_title("Arbitrary Lens Mass Distribution")
ax2.imshow(source_image, origin='lower', cmap='magma')
ax2.set_title("Unlensed Background Source")
ax3.imshow(lensed_image, origin='lower', cmap='magma')
ax3.set_title("Lensed Observer Plane")
plt.savefig("grav_lens_output.png", dpi=300, bbox_inches='tight')
