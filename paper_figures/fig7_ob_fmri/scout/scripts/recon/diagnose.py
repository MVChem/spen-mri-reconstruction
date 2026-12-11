"""Replay archived Neutral39 ADC code verbatim, auditing the stream-based port."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import runner as r
import scipy
import calibrate_readout as archived
import numpy as np
import torch
from raw_frame_core import read_bruker_kspace_pv360_fid_multichannel, _normalize_legacy


def main():
    torch.set_num_threads(2)
    dest = r.WORK/"archive_readout_replay"
    dest.mkdir(exist_ok=True)
    raw = _normalize_legacy(read_bruker_kspace_pv360_fid_multichannel(str(r.NEUTRAL)), 2, 2, 1)
    np.save(dest/"raw_sorted.npy", raw.astype(np.complex64))
    del raw
    archived.RUN = dest
    archived.SCAN = r.NEUTRAL
    archived.main()
    direct = np.load(dest/"observation_echo1.npy", mmap_mode="r")
    port = np.load(r.WORK/"Neutral39/echo1_coils12/observation.npy", mmap_mode="r")
    maximum = 0.
    err, norm = 0., 0.
    for a, b in zip(direct, port):
        delta = a.astype("complex128") - b
        maximum = max(maximum, abs(delta).max().item())
        err += np.vdot(delta,delta).real
        norm += np.vdot(a,a).real
    meta = json.loads((r.REFERENCE/"run_manifest.json").read_text())
    report = dict(local_archive_code_observation_sha256=r.sha(dest/"observation_echo1.npy"),
                  original_observation_sha256=meta["observation_sha256"],
                  port_observation_sha256=r.sha(r.WORK/"Neutral39/echo1_coils12/observation.npy"),
                  port_vs_verbatim_max_abs=float(maximum), port_vs_verbatim_relative_l2=float(np.sqrt(err/norm)),
                  raw_hashes_match={k:r.sha(r.NEUTRAL/k)==v for k,v in
                    json.loads((r.REFERENCE/"readout_calibration.json").read_text())["input_hashes"].items()},
                  archive_source_hashes_match={f:r.sha(r.ARCH/f)==v for f,v in meta["source_sha256"].items()},
                  local_versions=dict(torch=str(torch.__version__),numpy=np.__version__, scipy=scipy.__version__),
                  archive_environment=json.loads((r.REFERENCE/"environment.json").read_text()))
    r.write(dest/"audit.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
