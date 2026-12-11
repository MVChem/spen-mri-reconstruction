"""Run every reconstruction through the frozen Fig. 7 protocol (functional.measure) and compare.

Groups:  classical  = supplied conventional + polynomial-PhaseMap baselines (no learned component)
         ablation   = ours without the diffusion prior (neural odd/even phase + InvA / Tikhonov)
         proposed   = ours (fixed seed 73) and the per-frame-seed control
"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build"
sys.path.insert(0, str(BUILD))
os.environ.setdefault("OB_ANALYSIS_OUT", str(HERE / "out"))
os.environ.setdefault("OB_ANALYSIS_ARRAYS", os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/classical/analysis"))
from functional import FRAMES, geometry, measure, REL  # noqa: E402
from analyze_build import product, archive  # noqa: E402

CLASSICAL = Path(os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/classical"))
ARR = Path(os.environ["OB_ANALYSIS_ARRAYS"]); ARR.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ["OB_ANALYSIS_OUT"]); OUT.mkdir(parents=True, exist_ok=True)
POLY = ["poly_inva", "poly_inva_gain", "poly_inva_run", "poly_common_inva", "poly_tikhonov", "poly_tikhonov_nc"]
GROUP = dict(conventional="classical", **{p: "classical" for p in POLY}, inva="ablation", tikhonov="ablation",
             diffusion="proposed", diffusion_seed="proposed_control")


def poly_series(run, variant):
    with np.load(CLASSICAL / run / "series.npz") as z:
        frames = list(z["frames"]); data = z[variant]
    first, last = FRAMES[run]
    i = frames.index(first)
    assert frames[i:i + last - first + 1] == list(range(first, last + 1))
    s = data[i:i + last - first + 1]
    if run == "Neutral39":  # same fixed one-column shift onto the conventional grid as every other method
        s = np.pad(s[:, :, 1:], ((0, 0), (0, 0), (0, 1)))
    return s


def smoothness(series, tissue, run, events_fit):
    """Residual FWHM (px) along PE and RO from lag-1 spatial autocorrelation of unsmoothed residuals."""
    from functional import timing
    from analyze import odor_regressor
    start, end = FRAMES[run]
    t = np.arange(start - 1, end, dtype=float) * 2
    x = np.linspace(-1, 1, len(t))
    X = np.column_stack([odor_regressor(t, timing(run)), np.ones(len(x)), x, x ** 2])
    Y = series.reshape(len(t), -1).astype(np.float64)
    R = (Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]).reshape(series.shape)
    R = R / np.maximum(R.std(0, ddof=1), 1e-12)
    out = {}
    for axis, name in ((1, "pe"), (2, "ro")):
        a = np.take(R, range(R.shape[axis] - 1), axis=axis); b = np.take(R, range(1, R.shape[axis]), axis=axis)
        ma = np.take(tissue, range(tissue.shape[axis - 1] - 1), axis=axis - 1)
        mb = np.take(tissue, range(1, tissue.shape[axis - 1]), axis=axis - 1)
        pair = ma & mb
        r = float(np.mean((a[:, pair] * b[:, pair])))
        out[f"fwhm_{name}_px"] = float(2.3548 * np.sqrt(-1 / (4 * np.log(r)))) if 0 < r < 1 else None
        out[f"lag1_{name}"] = r
    return out


def evaluate(run):
    con, tissue, event = geometry(run)
    series = {"conventional": (f"supplied conventional", con)}
    for v in POLY:
        series[v] = (str(CLASSICAL / run / "series.npz") + ":" + v, poly_series(run, v))
    for m in ("inva", "tikhonov", "diffusion"):
        series[m] = archive(run, m) if run == "Neutral39" else product(run, "fixed", m)
    if run in ("Neutral39", "TMT_E9"):
        series["diffusion_seed"] = product(run, "per_frame_seed", "diffusion")
    rec, maps, events = {}, {}, {}
    for name, (src, s) in series.items():
        m, mp, curves, fit = measure(run, name, np.asarray(s, np.float32), tissue, event, src, details=False)
        np.savez_compressed(ARR / f"{run}_{name}.npz", **mp)
        amp = curves[:, (REL >= 0) & (REL <= 24)].mean(1)
        m.update(group=GROUP[name], event_amplitudes_pct=amp.tolist(),
                 event_cnr=float(amp.mean() / amp.std(ddof=1)), **smoothness(np.asarray(s, np.float64), tissue, run, fit))
        m.pop("curve_raw", None)
        rec[name], maps[name] = m, mp
        print(f"{run:9s} {name:17s} tSNR {m['tsnr_median']:6.2f}  t {m['t_median']:5.2f}  active {m['active_voxels']:4d}"
              f"  resp {m['response_pct']:5.2f}%  CNR {m['event_cnr']:5.2f}  FWHM pe/ro {m['fwhm_pe_px'] or float('nan'):4.2f}/{m['fwhm_ro_px'] or float('nan'):4.2f}", flush=True)
    paired = []
    for a in ("diffusion", "diffusion_seed", "inva", "tikhonov"):
        if a not in maps: continue
        for b in ["conventional"] + POLY + ["inva", "tikhonov"]:
            if a == b: continue
            ta, tb = maps[a]["t"][tissue], maps[b]["t"][tissue]
            sa, sb = maps[a]["tsnr"][tissue], maps[b]["tsnr"][tissue]
            paired.append(dict(run=run, method=a, reference=b, t_median_ratio=float(np.median(ta) / np.median(tb)),
                               t_voxel_wins=float(np.mean(ta > tb)), t_median_paired_diff=float(np.median(ta - tb)),
                               tsnr_median_ratio=float(np.median(sa) / np.median(sb)), tsnr_voxel_wins=float(np.mean(sa > sb)),
                               active_diff=int(maps[a]["active"].sum() - maps[b]["active"].sum()),
                               tmap_r=float(np.corrcoef(ta, tb)[0, 1])))
    return rec, paired


if __name__ == "__main__":
    runs = sys.argv[1:] or list(FRAMES)
    allrec, allpaired = {}, []
    for run in runs:
        rec, paired = evaluate(run)
        allrec[run] = rec; allpaired += paired
    (OUT / "classical_results.json").write_text(json.dumps(dict(runs=allrec, paired=allpaired), indent=1, default=float) + "\n")
    print("wrote", OUT / "classical_results.json")
