#!/usr/bin/env python3
"""Results of the retained joint ensemble with and without the penalty on unreported phases.

Reads the penalty P_i of each retained vector (revision/data/hinge_on_ensemble.npz, written by
hinge_on_ensemble.py) and the stored ensemble (chapter/data/ensembles.npz), assigns the weights
w_i proportional to exp(-P_i), and reports the FCC frequency at the decision state and the fractions
of the three phase-field classes, unweighted and weighted, for the pooled sample and for each run.

Environment: any Python with numpy.
usage: python revision/reweight_results.py  -> revision/data/reweight_results.json
"""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
CLASSES = ["first_fit_sequence", "bcc_bcc_field", "other"]


def summary(w, fcc, cls):
    w = w / w.sum()
    return {"n": int(len(w)), "effective_sample_size": float(1 / np.sum(w ** 2)), "largest_weight": float(w.max()),
            "p_fcc": float(np.sum(w * fcc)), **{f"p_{c}": float(w[cls == k].sum()) for k, c in enumerate(CLASSES)}}


def main():
    h = np.load(RUN / "revision/data/hinge_on_ensemble.npz")
    e = np.load(RUN / "chapter/data/ensembles.npz")
    assert np.array_equal(h["theta"], e["joint_theta"])
    P, cls, run = h["penalty"], e["joint_cls"], e["joint_meta"][:, 0]
    assert np.all(np.isfinite(P))
    fcc = (e["joint_region"] == "FCC_A1").astype(float)
    w = np.exp(-(P - P.min()))
    one = np.ones_like(w)
    out = {"weights": "w_i proportional to exp(-P_i), P_i = hinge penalty in negative log-likelihood units",
           "penalty_at_fitted_points": {"first": float(h["fit_penalty"][0]), "second": float(h["fit_penalty"][1])},
           "penalty": {"min": float(P.min()), "median": float(np.median(P)), "mean": float(P.mean()),
                       "max": float(P.max()),
                       "median_by_class": {c: float(np.median(P[cls == k])) for k, c in enumerate(CLASSES)}},
           "pooled": {"unweighted": summary(one, fcc, cls), "weighted": summary(w, fcc, cls)}}
    for r in np.unique(run):
        m = run == r
        out[f"run{int(r) + 1}"] = {"unweighted": summary(one[m], fcc[m], cls[m]),
                                   "weighted": summary(w[m], fcc[m], cls[m])}
    (RUN / "revision/data/reweight_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
