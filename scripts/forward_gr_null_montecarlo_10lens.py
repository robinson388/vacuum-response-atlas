import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, shift
from pathlib import Path

OUT = Path("results/forward_gr_null")
OUT.mkdir(parents=True, exist_ok=True)

Nsim = 10000
N = 160

y, x = np.mgrid[0:N, 0:N]
cx, cy = N/2, N/2

r = np.sqrt((x-cx)**2 + (y-cy)**2)
theta = np.arctan2(y-cy, x-cx)

rE = 38.0
ring_width = 4.5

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

rows = []

for k in range(Nsim):
    # random achromatic source morphology
    phase1 = np.random.uniform(0, 2*np.pi)
    phase2 = np.random.uniform(0, 2*np.pi)
    phase3 = np.random.uniform(0, 2*np.pi)

    amp1 = np.random.uniform(0.2, 0.7)
    amp2 = np.random.uniform(0.1, 0.5)
    amp3 = np.random.uniform(0.0, 0.3)

    rE_k = np.random.normal(rE, 2.0)
    width_k = np.random.uniform(3.5, 6.5)

    ring = np.exp(-0.5*((r-rE_k)/width_k)**2)

    arc_mod = (
        1.0
        + amp1*np.cos(theta-phase1)
        + amp2*np.cos(2*(theta-phase2))
        + amp3*np.cos(3*(theta-phase3))
    )

    true_arc = ring * arc_mod
    true_arc[true_arc < 0] = 0

    lens = 4.0*np.exp(-0.5*(r/18.0)**2)
    scene = lens + true_arc

    # random PSF/noise/registration differences
    psf390 = np.random.uniform(1.1, 1.8)
    psf814 = np.random.uniform(1.8, 2.8)

    noise390 = np.random.uniform(0.025, 0.055)
    noise814 = np.random.uniform(0.020, 0.050)

    sh390 = np.random.normal(0, 0.15, size=2)
    sh814 = np.random.normal(0, 0.15, size=2)

    img390 = gaussian_filter(scene, psf390)
    img814 = gaussian_filter(scene, psf814)

    img390 = shift(img390, sh390, order=1, mode="nearest")
    img814 = shift(img814, sh814, order=1, mode="nearest")

    img390 += np.random.normal(0, noise390, img390.shape)
    img814 += np.random.normal(0, noise814, img814.shape)

    # same simple subtraction pipeline
    res390 = img390 - gaussian_filter(img390, 12)
    res814 = img814 - gaussian_filter(img814, 12)

    C390 = cdir_stat(res390)
    C814 = cdir_stat(res814)

    ratio = C814 / C390 if C390 > 0 else np.nan

    rows.append({
        "sim": k,
        "C390": C390,
        "C814": C814,
        "ratio": ratio,
        "C814_gt_C390": C814 > C390
    })

df = pd.DataFrame(rows)
df.to_csv(OUT / "forward_gr_null_montecarlo.csv", index=False)

valid = df.dropna()

print("Forward GR achromatic null Monte Carlo")
print("N valid =", len(valid))
print("fraction C814 > C390 =", valid["C814_gt_C390"].mean())
print("median ratio =", valid["ratio"].median())
print("95% ratio =", valid["ratio"].quantile(0.95))
print("99% ratio =", valid["ratio"].quantile(0.99))
print("99.9% ratio =", valid["ratio"].quantile(0.999))

# observed thresholds
obs_ratios = {
    "J1627": 23.3,
    "J0737": 6.34,
    "J0912": 6.62,
    "J1630": 12.35,
    "J0252": 2.04,
    "J0903": 12.286704,
    "J0956": 1.410144,
    "J0959": 59.677987,
    "J1430": 1.696802,
    "J2341": 19.888017,
}

print()
print("Observed-ratio exceedance under achromatic GR null:")
for name, R in obs_ratios.items():
    p = np.mean(valid["ratio"] >= R)
    print(f"{name}: R_obs={R:.2f}, p_null={p:.6g}")

p_all_positive = valid["C814_gt_C390"].mean() ** 10
print()
print("approx p(all 10 positive under this null) =", p_all_positive)

print("Saved:", OUT / "forward_gr_null_montecarlo.csv")
