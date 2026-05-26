import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, shift
from pathlib import Path

OUT = Path("results/forward_gr_null")
OUT.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

N = 160
y, x = np.mgrid[0:N, 0:N]
cx, cy = N/2, N/2

# -----------------------------
# synthetic achromatic Einstein ring
# -----------------------------
r = np.sqrt((x-cx)**2 + (y-cy)**2)
theta = np.arctan2(y-cy, x-cx)

rE = 38.0
ring_width = 4.5

# achromatic arc/ring structure
ring = np.exp(-0.5*((r-rE)/ring_width)**2)

# angular source structure, same for all bands
arc_mod = (
    1.0
    + 0.45*np.cos(theta-0.7)
    + 0.30*np.cos(2*(theta+0.4))
)

true_arc = ring * arc_mod
true_arc[true_arc < 0] = 0

# smooth lens galaxy
lens = 4.0*np.exp(-0.5*(r/18.0)**2)

# same astrophysical scene in both bands
scene = lens + true_arc

# -----------------------------
# filter-dependent PSF/noise only
# -----------------------------
bands = {
    "F390W": {"psf": 1.45, "noise": 0.035, "shift": (0.12, -0.08)},
    "F814W": {"psf": 2.20, "noise": 0.030, "shift": (-0.10, 0.06)},
}

def cdir_stat(img, rmin=28, rmax=50):
    rr = np.sqrt((x-cx)**2 + (y-cy)**2)
    th = np.arctan2(y-cy, x-cx)

    mask = (rr > rmin) & (rr < rmax)

    vals = img[mask]
    vals = vals - np.percentile(vals, 20)
    vals[vals < 0] = 0

    if vals.sum() <= 0:
        return np.nan

    z = np.sum(vals * np.exp(1j * th[mask])) / np.sum(vals)
    return np.abs(z)

results = []

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))

axes[0].imshow(true_arc, origin="lower", cmap="inferno")
axes[0].set_title("Achromatic true arc")
axes[0].axis("off")

for i, (band, pars) in enumerate(bands.items(), start=1):
    img = gaussian_filter(scene, pars["psf"])
    img = shift(img, pars["shift"], order=1, mode="nearest")
    img += np.random.normal(0, pars["noise"], img.shape)

    # simple smooth lens subtraction
    smooth = gaussian_filter(img, 12)
    resid = img - smooth

    C = cdir_stat(resid)
    results.append((band, C))

    axes[i].imshow(resid, origin="lower", cmap="RdBu_r")
    axes[i].set_title(f"{band}: Cdir={C:.4f}")
    axes[i].axis("off")

plt.tight_layout()
plt.savefig(OUT / "forward_gr_null_example.png", dpi=300)

# save one-run results
with open(OUT / "forward_gr_null_single.csv", "w") as f:
    f.write("band,Cdir\n")
    for band, C in results:
        f.write(f"{band},{C:.8f}\n")

print("Single forward-GR null simulation")
for band, C in results:
    print(f"{band}: Cdir = {C:.6f}")

C390 = dict(results)["F390W"]
C814 = dict(results)["F814W"]

print()
print(f"C814 > C390 ? {C814 > C390}")
print(f"ratio C814/C390 = {C814/C390:.4f}")
print(f"Saved: {OUT/'forward_gr_null_example.png'}")
print(f"Saved: {OUT/'forward_gr_null_single.csv'}")
