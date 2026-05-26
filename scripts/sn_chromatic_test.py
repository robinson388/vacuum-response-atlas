import pandas as pd
import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt

path = "/home/robin/SLACS_RFC/external_data/PantheonPlusSH0ES_DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"

df = pd.read_csv(path, sep=r"\s+", comment="#", engine="python")

# columnas correctas
z = df["zHD"]
mu = df["MU_SH0ES"]
c = df["c"]

# limpiar
mask = (~np.isnan(z)) & (~np.isnan(mu)) & (~np.isnan(c))
z = z[mask]
mu = mu[mask]
c = c[mask]

# residual centrado
mu_res = mu - np.mean(mu)

# correlación color–residual
slope, intercept, r, p, _ = linregress(c, mu_res)

print("=== SN CHROMATIC TEST ===")
print("N =", len(z))
print("slope =", slope)
print("r =", r)
print("p =", p)

# modelo B(z)
def B_model(z, Bcmb=0.077, zstar=0.05):
    return Bcmb*(1 - np.exp(-z/zstar))

zgrid = np.linspace(0.001, max(z), 300)
B = B_model(zgrid)

# plot
plt.figure(figsize=(6,4))
plt.scatter(z, mu_res, s=3, alpha=0.3, label="SN residuals")
plt.plot(zgrid, B, color="red", linewidth=2, label="B(z) model")
plt.xlabel("z")
plt.ylabel("Residual (centered)")
plt.legend()
plt.tight_layout()
plt.savefig("sn_chromatic_test.png")

print("Saved plot: sn_chromatic_test.png")
