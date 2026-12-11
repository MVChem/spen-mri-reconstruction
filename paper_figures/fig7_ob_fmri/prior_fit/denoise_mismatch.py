"""How well does the frozen rodent prior fit olfactory-bulb fMRI images? Single-step EDM denoising of
known images at fixed noise levels, compared with an oracle Gaussian filter (best width per image and
level, chosen with the clean image). OB test images = temporal means of classical PhaseMap + InvA (no
prior involved). In-distribution reference = the 30 simulation reference images (same OpenNeuro sources
and 96x96 preparation as the prior's training views, held-out mice)."""
import os
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scout/scripts/recon"))
import runner as r
torch.set_num_threads(12); torch.manual_seed(0)
prior = r.load_prior(torch.device("cpu"))
SIG = [0.05, 0.1, 0.2, 0.4]; DRAWS = 6


def pad8(x):
    h, w = x.shape; dh, dw = (-h) % 8, (-w) % 8
    return np.pad(x, ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2)), mode="reflect"), (dh // 2, dw // 2, h, w)


@torch.no_grad()
def test(img, fg):
    """img in [0,1]; returns per sigma: prior RMSE/sigma and oracle-Gaussian RMSE/sigma inside fg."""
    x0 = 2 * img - 1
    xp, (t, l, h, w) = pad8(x0)
    out = {}
    for s in SIG:
        pr, ga = [], []
        for k in range(DRAWS):
            n = np.random.default_rng(100 * k + int(s * 1000)).standard_normal(xp.shape)
            noisy = torch.as_tensor(xp + s * n, dtype=torch.float32)[None, None]
            d = prior(noisy, s)[0, 0].numpy()[t:t + h, l:l + w]
            nz = (xp + s * n)[t:t + h, l:l + w]
            best = min(np.sqrt(np.mean((ndimage.gaussian_filter(nz, g) - x0)[fg] ** 2)) for g in (0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0))
            pr.append(np.sqrt(np.mean((d - x0)[fg] ** 2))); ga.append(best)
        out[s] = dict(prior=float(np.mean(pr) / s), gauss=float(np.mean(ga) / s))
    return out


sets = {}
ref = np.load(os.path.join(os.environ.get("SPEN_CODE", "."), "results/reconstructions.npz"))["simulation_reference"]
sets["in-distribution (30 sim refs, 96x96, 0.167 mm)"] = [(im, im > 0.1) for im in ref]
for run in ("Neutral39", "TMT_E9", "TMT_E8"):
    with np.load(os.path.join(os.environ.get("SPEN_DATA", "spen_data"), f"ob_fmri/classical/{run}/series.npz")) as z:
        m = z["poly_inva"].mean(0)
    m = np.clip(m / np.quantile(m, .995), 0, 1)
    sets[f"OB {run} mean {m.shape[0]}x{m.shape[1]}"] = [(m, m > 0.1)]
res = {}
for name, items in sets.items():
    rows = [test(im, fg) for im, fg in items]
    res[name] = {s: dict(prior=float(np.mean([q[s]["prior"] for q in rows])), gauss=float(np.mean([q[s]["gauss"] for q in rows]))) for s in SIG}
    print(name)
    for s in SIG:
        v = res[name][s]
        print(f"   sigma {s:4.2f}: prior RMSE/sigma {v['prior']:.3f}   oracle Gaussian {v['gauss']:.3f}   prior/Gaussian {v['prior']/v['gauss']:.2f}", flush=True)
(HERE / "denoise_mismatch.json").write_text(json.dumps(res, indent=1) + "\n")
