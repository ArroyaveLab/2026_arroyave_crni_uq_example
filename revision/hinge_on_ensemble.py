#!/usr/bin/env python3
"""Penalty on unreported phases, evaluated on the retained joint ensemble (reviewer comment on Section 7.1).

The fit (stages 2 and 3) included the PhaseForge+ hinge penalty on the phases that the sources do not
report at 290 observed states; the sampling (stage 4) did not. This script evaluates that penalty P_i
at each of the 2,000 retained parameter vectors, so that the ensemble can be reweighted with
w_i proportional to exp(-P_i), which is the sample of the posterior that includes the penalty.

Environment: fit (see env/README.md), with PhaseForge+ on the import path.
usage: hinge_on_ensemble.py <nproc>  -> revision/data/hinge_on_ensemble.npz
"""
import json
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "scripts"))
SET = "setE_orchid_sigmas"
_T = {}


def penalty(theta):
    warnings.filterwarnings("ignore")
    import crni
    if "t" not in _T:
        _T["t"] = crni.GradTarget(SET, only=())  # the hinge alone; no residual objects are evaluated
        assert _T["t"].hinge is not None
    h = _T["t"].hinge
    try:
        p = float(h(np.asarray(theta, float))[0])
        nv = len(h.violations(np.asarray(theta, float)))
    except Exception as e:  # noqa
        return np.nan, -1, repr(e)[:200]
    return p, nv, ""


def main():
    nproc = int(sys.argv[1])
    import crni
    ens = np.load(RUN / "chapter/data/ensembles.npz", allow_pickle=True)
    theta = ens["joint_theta"]
    fits = {}
    for name, f in (("first", "setE_orchid_sigmas_best.json"), ("second", "setE_orchid_sigmas_gapmode.json")):
        d = json.loads((RUN / "results" / f).read_text())
        fits[name] = np.array([d["theta"][k] for k in crni.LABELS])
    check = {k: penalty(v)[:2] for k, v in fits.items()}
    print("penalty at the two fitted points (expected 0.06 and 0.34):", check, flush=True)
    with get_context("spawn").Pool(nproc) as pool:
        res = pool.map(penalty, list(theta), chunksize=10)
    out = RUN / "revision/data"
    out.mkdir(exist_ok=True)
    np.savez(out / "hinge_on_ensemble.npz", theta=theta, penalty=np.array([r[0] for r in res]),
             n_violations=np.array([r[1] for r in res]), errors=np.array([r[2] for r in res]),
             fit_penalty=np.array([check["first"][0], check["second"][0]]))
    print("done; failures:", sum(1 for r in res if r[2]), flush=True)


if __name__ == "__main__":
    main()
