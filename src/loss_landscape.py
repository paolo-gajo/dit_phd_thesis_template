"""
3D visualization of a non-convex loss landscape with SGD trajectories.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

os.makedirs('figs', exist_ok=True)

# Grid
n = 200
x = np.linspace(-3, 3, n)
y = np.linspace(-3, 3, n)
X, Y = np.meshgrid(x, y)

# Loss components (defined once so loss + grad stay consistent)
# Each tuple: (amplitude, cx, cy, sigma2)
gaussians = [
    (-0.4, 1.5, 1.5, 1.5),
    (-0.2, -1.8, 0.5, 0.6),
    (0.5, 0.1, -0.3, 0.1),
    (-0.5, -1.0, -1.5, 0.4),
    (0.6, 0.0, 0.0, 0.8),
]
bowl_coef = 0.05

def loss(x, y):
    val = bowl_coef * (x**2 + y**2)
    for a, cx, cy, s in gaussians:
        val = val + a * np.exp(-((x - cx)**2 + (y - cy)**2) / s)
    return val

def grad(x, y):
    """Analytical gradient of `loss`."""
    gx = 2 * bowl_coef * x
    gy = 2 * bowl_coef * y
    for a, cx, cy, s in gaussians:
        e = np.exp(-((x - cx)**2 + (y - cy)**2) / s)
        gx += a * e * (-2 * (x - cx) / s)
        gy += a * e * (-2 * (y - cy) / s)
    return gx, gy

Z = loss(X, Y)

# --- SGD trajectories ---
def run_sgd(start, lr=0.15, steps=120, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    pts = [np.array(start, dtype=float)]
    for _ in range(steps):
        gx, gy = grad(pts[-1][0], pts[-1][1])
        # SGD = GD + Gaussian noise on the gradient (mimics minibatch noise)
        gx += rng.normal(0, noise)
        gy += rng.normal(0, noise)
        new = pts[-1] - lr * np.array([gx, gy])
        # Keep within plotting bounds
        new = np.clip(new, -3, 3)
        pts.append(new)
    return np.array(pts)

# Three trajectories from different starts → end up in different basins
trajectories = [
    {'start': (-2.5, 2.5), 'color': '#E24B4A', 'seed': 1, 'label': 'Run 1'},
    {'start': (-2.75, -2.0),  'color': '#EF9F27', 'seed': 2, 'label': 'Run 2'},
    {'start': (1.75, 2.5), 'color': '#378ADD', 'seed': 3, 'label': 'Run 3'},
]
for t in trajectories:
    t['path'] = run_sgd(t['start'], seed=t['seed'])
    t['z'] = loss(t['path'][:, 0], t['path'][:, 1])

# --- Plot ---
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
plt.subplots_adjust(left=0.05, right=1.8, top=0.95, bottom=0.05)

surf = ax.plot_surface(
    X, Y, Z,
    cmap=cm.viridis,
    linewidth=0,
    antialiased=True,
    alpha=0.5,            # more transparent so trajectories read clearly
    rstride=2, cstride=2,
)

# Contour projection on the floor
z_floor = Z.min() - 0.3
ax.contour(X, Y, Z, zdir='z', offset=z_floor, cmap=cm.viridis, levels=15, alpha=1)

# Draw trajectories on the surface and project shadows on the floor
zlift = 0.0  # lift slightly above surface so the line isn't hidden
for t in trajectories:
    px, py = t['path'][:, 0], t['path'][:, 1]
    pz = t['z'] + zlift
    # Trajectory on the surface
    ax.plot(px, py, pz, color=t['color'], linewidth=2, alpha=1, label=t['label'])
    # Start marker
    ax.scatter(px[0], py[0], pz[0],      
            color=t['color'], 
            s=50,
            #    edgecolor='white', 
            linewidth=2,
            zorder=5
            )
    # End marker
    ax.scatter(px[-1], py[-1], pz[-1],
            color=t['color'], 
            s=50,
            #    edgecolor='white', 
            linewidth=2,
            zorder=5
               )
    # Shadow on the floor
    ax.plot(px, py, np.full_like(px, z_floor), color=t['color'],
            linewidth=2, alpha=1, linestyle='--')

ax.tick_params(axis='both', labelsize=16)  # x and y
ax.tick_params(axis='z', labelsize=16, pad=8)
ax.set_zlabel(r'$\mathcal{L}(\theta)$', fontsize=16, labelpad=16)
ax.set_xlabel(r'$\theta_1$', fontsize=16, labelpad=10)
ax.set_ylabel(r'$\theta_2$', fontsize=16, labelpad=10)
ax.set_zlabel(r'$\mathcal{L}(\theta)$', fontsize=16)
ax.view_init(elev=28, azim=-55)
ax.legend(bbox_to_anchor=(1.25, 0, -0.0, 0.2), fontsize=14, framealpha=1)

cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=14)
cbar.ax.tick_params(labelsize=16)

plt.tight_layout()
plt.savefig('figs/loss_landscape_sgd.pdf', format = 'pdf')
plt.close()
print("Wrote figs/loss_landscape_sgd.pdf")