"""Compare complete Neutral39 outputs against the matching one-based archived frames."""
import argparse
import json
import sys

sys.dont_write_bytecode = True
import runner as r
import nibabel as nib
import numpy as np

NAMES = {"inva":"matched_phase_InvA", "tikhonov":"matched_phase_Tikhonov", "diffusion":"DL_default"}


def compare(device, frames):
    model = r.WORK/"Neutral39/echo1_coils12"/r.backend_directory(device, 8 if device=="cpu" else 2)
    out = model/"inva_tikhonov_diffusion"
    refs = {k:nib.load(r.REFERENCE/"exports"/f"{v}_original_scale_700.nii") for k,v in NAMES.items()}
    result = []
    for frame in frames:
        p = out/f"{frame:04d}"
        with np.load(p.with_suffix(".npz")) as a:
            perf = json.loads(p.with_suffix(".json").read_text())
            for k in NAMES:
                saved = np.array(refs[k].dataobj[:,:,0,frame-1], dtype="float64")
                difference = a[k].astype("float64") - saved
                result.append(dict(frame=frame, method=k, max_abs=float(np.max(abs(difference))),
                             relative_l2=float(np.linalg.norm(difference)/np.linalg.norm(saved)),
                             max_abs_relative_to_max=float(np.max(abs(difference))/np.max(abs(saved))),
                             shared_phase_s=perf["seconds_shared_phase"], incremental_s=perf["seconds_incremental"][k],
                             peak_process_mib=perf["peak_process_rss_mib"]))
    meta = dict(comparisons=result, conventional_comparators_pass=all(
        q["relative_l2"] <= .001 for q in result if q["method"] in ("inva","tikhonov")))
    r.write(model/"regression_comparison.json", meta)
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    parser.add_argument("--frames", default="350,600")
    parser.add_argument("--require-baselines", action="store_true")
    args = parser.parse_args()
    outcome = compare(args.device, r.parse_frames(args.frames, 700))
    if args.require_baselines and not outcome["conventional_comparators_pass"]:
        sys.exit("Matched-phase InvA/Tikhonov exceed 0.001 relative L2")
