"""SI Figure: sensitivity of the mean VHT profiles to the reference temperature.

(a) <VHT> = <rho0 cp w CT'>, CT' the anomaly from the mean profile of each
    ~550 km inversion segment (as in the main text, Fig. 5d);
(b) <rho0 cp w (CT - CT_f)>, CT_f the local freezing temperature (air-free
    sea water, gsw.CT_freezing);
(c) (b) - (a) = rho0 cp <w (CT_seg - CT_f)>;
(d) <w>, whose non-zero value over each period accounts for (c).
Lines: mean over the thick ice-front, thin-ice and full-trajectory periods;
shading: +-1 standard error. Sampled points only (maskprof > 0).

Inputs : config.OMEGA_NC (scripts/06_omega_vht.py)
Output : FIG_DIR/<SEAL_ID>_VHT_tfreeze.png

Usage: python scripts/figS_vht_tfreeze.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import gsw  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from sealfronts import config, io, omega  # noqa: E402
from sealfronts.plotting import PERIOD_COLORS_CB, panel_label, savefig, use_font_size  # noqa: E402

DEP_MAX = 500                      # m, depth axis
SECONDS_PER_DAY = 86400
LABELS = {"thick": "Thick ice front", "thin": "Thin ice", "full": "Full trajectory"}


def add_vht_freeze(ds):
    """VHT referenced to the local freezing temperature [W m-2]."""
    p = gsw.p_from_z(-ds["depth"], ds["lat"])
    ct_f = xr.apply_ufunc(gsw.CT_freezing, ds["salinity"], p, 0.0)
    ds["VHF_f"] = omega.RHO0 * omega.CP * ds["w"] * (ds["temperature"] - ct_f)
    ds["VHF_diff"] = ds["VHF_f"] - ds["VHF"]
    return ds


def mean_profile(sub, var, scale=1.0):
    da = io.masked(sub, var) * scale
    mean = da.mean("distance")
    sem = da.std("distance") / np.sqrt(da.count("distance"))
    return sub.depth.values, mean.values, sem.values


def main():
    use_font_size(10)
    ds = add_vht_freeze(io.load_omega())

    fig, axes = plt.subplots(1, 4, figsize=(15, 5.5), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    panels = [
        ("VHF", 1.0, r"$\langle\rho_0 c_p\, w\, CT'\rangle$ [W m$^{-2}$]"),
        ("VHF_f", 1.0, r"$\langle\rho_0 c_p\, w\,(CT-CT_f)\rangle$ [W m$^{-2}$]"),
        ("VHF_diff", 1.0, r"(b) $-$ (a) [W m$^{-2}$]"),
        ("w", SECONDS_PER_DAY, r"$\langle w\rangle$ [m day$^{-1}$]"),
    ]
    for ax, (var, scale, xlabel), letter in zip(axes, panels, "abcd"):
        for reg in io.regimes():
            sub = io.subset_time(ds, reg["start"], reg["end"]).sel(
                depth=slice(0, reg["dep_max"]))
            z, mean, sem = mean_profile(sub, var, scale)
            color = PERIOD_COLORS_CB[reg["key"]]
            ax.plot(mean, z, lw=2.5, color=color, label=LABELS[reg["key"]])
            ax.fill_betweenx(z, mean - sem, mean + sem, color=color, alpha=0.20)
        ax.axvline(0, color="k", lw=1.0)
        ax.grid(True, lw=0.5)
        ax.set_xlabel(xlabel)
        panel_label(ax, letter, fontsize=12)

    # same x range in (a)-(c) so the two definitions and their difference compare directly
    lo = min(ax.get_xlim()[0] for ax in axes[:3])
    hi = max(ax.get_xlim()[1] for ax in axes[:3])
    for ax in axes[:3]:
        ax.set_xlim(lo, hi)
    axes[0].set_ylim(DEP_MAX, 0)
    axes[0].set_ylabel("Depth [m]")
    axes[0].legend(loc="lower left", fontsize=9, framealpha=0.9)

    savefig(fig, f"{config.SEAL_ID}_VHT_tfreeze.png")


if __name__ == "__main__":
    main()
