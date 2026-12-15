"""Revision analysis (co-author comments, Dec 2026).

1. VHT referenced to the freezing point instead of the along-track mean:
       VHT_f = rho0 cp w (CT - CT_freeze(SA, p))
   compared with the paper's VHT = rho0 cp w CT' (CT' = anomaly from the
   550-km inversion-chunk mean profile). w is unchanged, so the omega
   equation is not re-solved.
   Decomposition per chunk: VHT_f = VHT + rho0 cp w (<CT>_chunk - CT_f),
   i.e. the difference is the advection of the mean heat content by w.

2. On-shelf vs off-shelf split (bottom depth from RTopo-2, 1000 m isobath),
   to test whether the thick/thin contrast is geographic rather than seasonal.

Outputs (FIG_DIR/revision): rev_vht_profiles.png, rev_vht_sections.png,
rev_shelf_profiles.png, rev_numbers.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gsw  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from sealfronts import config, io, omega  # noqa: E402
from sealfronts.plotting import PERIOD_COLORS_CB  # noqa: E402

OUT = config.FIG_DIR / "revision"
OUT.mkdir(parents=True, exist_ok=True)
SHELF_DEPTH = 1000.0       # m, isobath separating shelf from slope/offshore
LABELS = {"thick": "Thick ice front", "thin": "Thin ice", "full": "Full trajectory"}
rows = []


def add_vht_freeze(ds):
    """Add CT_freeze, VHF_f and the mean-advection term to ``ds``."""
    p = gsw.p_from_z(-ds["depth"], ds["lat"])
    # same convention as the paper (PSAL/TEMP used as SA/CT; air-free water)
    ctf = xr.apply_ufunc(gsw.CT_freezing, ds["salinity"], p, 0.0)
    ds["CT_freeze"] = ctf
    ds["VHF_f"] = omega.RHO0 * omega.CP * ds["w"] * (ds["temperature"] - ctf)
    return ds


def bottom_depth(ds):
    """Bottom depth [m, positive] along track from RTopo-2 (nearest point)."""
    lon, lat = ds["lon"].values, ds["lat"].values
    rtopo = Path(config.RTOPO_FILE)
    if not rtopo.exists():
        rtopo = config.REPO_ROOT.parent / "RTopo-2" / rtopo.name
    bathy = io_bathy(rtopo, (np.nanmin(lon) - .1, np.nanmax(lon) + .1),
                     (np.nanmin(lat) - .1, np.nanmax(lat) + .1))
    z = bathy.interp(lon=xr.DataArray(lon, dims="distance"),
                     lat=xr.DataArray(lat, dims="distance"), method="nearest")
    return xr.DataArray(-z.values, dims="distance", coords={"distance": ds.distance})


def io_bathy(path, lon_range, lat_range):
    with xr.open_dataset(path) as b:
        lon, lat = b["lon"].values, b["lat"].values
        ilon = np.where((lon >= lon_range[0]) & (lon <= lon_range[1]))[0]
        ilat = np.where((lat >= lat_range[0]) & (lat <= lat_range[1]))[0]
        da = b["bedrock_topography"].isel(londim=slice(ilon[0], ilon[-1] + 1),
                                          latdim=slice(ilat[0], ilat[-1] + 1)).load()
    da = da.drop_vars(["lon", "lat"], errors="ignore")
    return da.assign_coords(londim=lon[ilon[0]:ilon[-1] + 1],
                            latdim=lat[ilat[0]:ilat[-1] + 1]).rename(londim="lon", latdim="lat")


def mean_sem(da):
    m = da.mean("distance")
    s = da.std("distance") / np.sqrt(da.count("distance"))
    return m.values, s.values


def profiles_figure(ds):
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
    for ax, var, title in zip(axes[:2], ("VHF", "VHF_f"),
                              (r"(a) paper: $\rho c_p\,w\,CT'$",
                               r"(b) $\rho c_p\,w\,(CT-CT_f)$")):
        for reg in io.regimes():
            sub = io.subset_time(ds, reg["start"], reg["end"]).sel(depth=slice(0, reg["dep_max"]))
            m, s = mean_sem(io.masked(sub, var))
            z = sub.depth.values
            c = PERIOD_COLORS_CB[reg["key"]]
            ax.plot(m, z, lw=2.5, color=c, label=LABELS[reg["key"]])
            ax.fill_betweenx(z, m - s, m + s, color=c, alpha=.2)
            if var == "VHF_f":
                i = int(np.nanargmax(m)), int(np.nanargmin(m))
                rows.append(("mean profile", reg["key"], "VHT_f max @ z", f"{m[i[0]]:.1f} @ {z[i[0]]} m"))
                rows.append(("mean profile", reg["key"], "VHT_f min @ z", f"{m[i[1]]:.1f} @ {z[i[1]]} m"))
            else:
                i = int(np.nanargmax(m)), int(np.nanargmin(m))
                rows.append(("mean profile", reg["key"], "VHT (paper) max @ z", f"{m[i[0]]:.1f} @ {z[i[0]]} m"))
                rows.append(("mean profile", reg["key"], "VHT (paper) min @ z", f"{m[i[1]]:.1f} @ {z[i[1]]} m"))
        ax.axvline(0, color="k", lw=.8)
        ax.set_title(title)
        ax.set_xlabel(r"$\langle$VHT$\rangle$ [W m$^{-2}$]")
    # (c) mean w profile: the source of the difference
    for reg in io.regimes():
        sub = io.subset_time(ds, reg["start"], reg["end"]).sel(depth=slice(0, reg["dep_max"]))
        m, s = mean_sem(io.masked(sub, "w") * 86400)
        axes[2].plot(m, sub.depth.values, lw=2.5, color=PERIOD_COLORS_CB[reg["key"]])
        axes[2].fill_betweenx(sub.depth.values, m - s, m + s,
                              color=PERIOD_COLORS_CB[reg["key"]], alpha=.2)
    axes[2].axvline(0, color="k", lw=.8)
    axes[2].set_title(r"(c) $\langle w\rangle$")
    axes[2].set_xlabel(r"$\langle w\rangle$ [m day$^{-1}$]")
    axes[0].set_ylim(500, 0)
    axes[0].set_ylabel("Depth [m]")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "rev_vht_profiles.png", dpi=200)
    plt.close(fig)


def sections_figure(ds):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    for j, key in enumerate(("thick", "thin")):
        reg = next(r for r in io.regimes() if r["key"] == key)
        sub = io.subset_time(ds, reg["start"], reg["end"]).sel(depth=slice(0, 500))
        x = (sub.distance.values - sub.distance.values[0]) / 1e3
        for i, (var, name) in enumerate((("VHF", r"$\rho c_p w CT'$"),
                                         ("VHF_f", r"$\rho c_p w (CT-CT_f)$"))):
            ax = axes[i, j]
            pc = ax.pcolormesh(x, sub.depth, io.masked(sub, var), cmap="RdBu_r",
                               vmin=-500, vmax=500, shading="auto")
            ax.plot(x, io.mld(sub), "k", lw=1.5)
            ax.set_title(f"{LABELS[key]}: {name}")
            fig.colorbar(pc, ax=ax, label=r"W m$^{-2}$", extend="both")
        axes[1, j].set_xlabel("Along-track distance [km]")
    axes[0, 0].set_ylim(500, 0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth [m]")
    fig.tight_layout()
    fig.savefig(OUT / "rev_vht_sections.png", dpi=200)
    plt.close(fig)


def shelf_figure(ds, hb):
    on = hb < SHELF_DEPTH
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
    styles = {"on": dict(ls="-"), "off": dict(ls="--")}
    for reg in io.regimes():
        sub = io.subset_time(ds, reg["start"], reg["end"]).sel(depth=slice(0, 500))
        on_sub = on.sel(distance=sub.distance)
        frac = float(on_sub.mean())
        rows.append(("shelf", reg["key"], "fraction of profiles on shelf (H<1000 m)", f"{100 * frac:.0f}%"))
        rows.append(("shelf", reg["key"], "median bottom depth [m]",
                     f"{float(hb.sel(distance=sub.distance).median()):.0f}"))
    for ax, var, title in zip(axes, ("VHF", "VHF_f", "bx_abs"),
                              ("(a) VHT (paper)", r"(b) VHT, $CT-CT_f$", r"(c) $|b_x|$")):
        for key in ("thick", "thin", "full"):
            reg = next(r for r in io.regimes() if r["key"] == key)
            sub = io.subset_time(ds, reg["start"], reg["end"]).sel(depth=slice(0, 500))
            for side, sel in (("on", on), ("off", ~on)):
                keep = sel.sel(distance=sub.distance).values
                if keep.sum() < 20:
                    continue
                s2 = sub.isel(distance=np.where(keep)[0])
                da = np.abs(io.masked(s2, "bx")) if var == "bx_abs" else io.masked(s2, var)
                m, _ = mean_sem(da)
                ax.plot(m, s2.depth.values, color=PERIOD_COLORS_CB[key], lw=2,
                        label=f"{LABELS[key]}, {side}-shelf (n={keep.sum()})", **styles[side])
                if var != "bx_abs":
                    rows.append(("shelf", f"{key}/{side}", f"{var} max / min 0-500 m",
                                 f"{np.nanmax(m):.1f} / {np.nanmin(m):.1f}"))
                else:
                    rows.append(("shelf", f"{key}/{side}", "mean |bx| 0-500 m",
                                 f"{np.nanmean(m):.2e}"))
        ax.axvline(0, color="k", lw=.8)
        ax.set_title(title)
    axes[0].set_ylim(500, 0)
    axes[0].set_ylabel("Depth [m]")
    axes[2].set_xscale("log")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "rev_shelf_profiles.png", dpi=200)
    plt.close(fig)


def headline_numbers(ds):
    for reg in io.regimes():
        sub = io.subset_time(ds, reg["start"], reg["end"])
        for var in ("VHF", "VHF_f"):
            v = io.masked(sub, var).values
            v = v[np.isfinite(v)]
            rows.append(("stats", reg["key"], f"{var} 1-99th pct", f"{np.percentile(v, 1):.0f} / {np.percentile(v, 99):.0f}"))
            rows.append(("stats", reg["key"], f"{var} frac |.|>1000", f"{100 * np.mean(np.abs(v) > 1000):.2f}%"))
        # fraction of sampled points with sign disagreement
        a, b = io.masked(sub, "VHF").values, io.masked(sub, "VHF_f").values
        ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1)
        rows.append(("stats", reg["key"], "sign(VHT) != sign(VHT_f), |VHT|>1",
                     f"{100 * np.mean(np.sign(a[ok]) != np.sign(b[ok])):.0f}%"))


def main():
    ds = io.load_omega()
    ds["bx_abs"] = np.abs(ds["bx"])
    ds = add_vht_freeze(ds)
    hb = bottom_depth(ds)
    profiles_figure(ds)
    sections_figure(ds)
    shelf_figure(ds, hb)
    headline_numbers(ds)
    df = pd.DataFrame(rows, columns=["block", "subset", "quantity", "value"])
    df.to_csv(OUT / "rev_numbers.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 60)
    print(df.to_string(index=False))
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
