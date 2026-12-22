#!/usr/bin/env python3
"""Expected value of sample information for the 30 candidate measurements (reviewer comment on Section 7.4).

Decision: classify a state as single-phase FCC or not, with a loss of one for a wrong classification and zero
otherwise. With probability p of FCC, the Bayes action is the more probable class and its expected loss is
min(p, 1 - p). For a candidate measurement c,
    EVSI_c = min(p0, 1 - p0) - E_y[min(p(y), 1 - p(y))],
where p(y) is the FCC frequency after reweighting the retained vectors with the hypothetical observation y.
The hypothetical observations and the weights are those of chapter/analyze_decisions.py (same seed and the same
order of random draws), so that the values can be compared one to one with the variance criterion used there,
U = mean of p(1 - p). Both are given for the decision state alone and averaged over the cells of the decision map.

Environment: sampling and analysis. Run from chapter/:  python ../revision/evsi_ranking.py
-> revision/data/evsi_ranking.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "chapter"))
import common as C  # noqa: E402
from analyze_decisions import SIG  # noqa: E402


def value_of(R, sigma, F, dec, rng, rng2):
    good = np.isfinite(R)
    truths = np.where(good)[0]
    y = R[truths] + sigma * rng.standard_normal(len(truths))
    Rg = np.where(good, R, np.nan)
    L = -0.5 * ((y[:, None] - Rg[None, :]) / sigma) ** 2
    L = np.where(np.isfinite(L), L, -np.inf)
    L -= L.max(1, keepdims=True)
    W = np.exp(L)
    W /= W.sum(1, keepdims=True)
    P = W @ F
    pd = W @ dec
    for _ in range(200):  # the bootstrap draws of analyze_decisions.py, to keep the random sequence aligned
        rng.integers(0, len(truths), len(truths))
    p0, pd0 = F.mean(0), dec.mean()
    risk = lambda p: np.minimum(p, 1 - p)  # noqa: E731
    var = lambda p: p * (1 - p)  # noqa: E731
    e_pt = risk(pd0) - risk(pd)
    e_map = risk(p0).mean() - risk(P).mean(1)
    bs = lambda a: float(np.std([a[rng2.integers(0, len(a), len(a))].mean() for _ in range(200)]))  # noqa: E731
    return {"evsi_point": float(e_pt.mean()), "evsi_point_se_boot": bs(e_pt), "risk_point_now": float(risk(pd0)),
            "evsi_map": float(e_map.mean()), "evsi_map_se_boot": bs(e_map), "risk_map_now": float(risk(p0).mean()),
            "dU_point": float(var(pd0) - var(pd).mean()), "dU_map": float(var(p0).mean() - var(P).mean(1).mean()),
            "frac_decision_changes": float(np.mean((pd > 0.5) != (pd0 > 0.5)))}


def main():
    e = dict(np.load(C.DATA / "ensembles.npz"))
    B1 = np.load(C.DATA / "boundaries_first.npz")
    e["joint_bcc_bf"], e["joint_fcc_bf"] = B1["joint_bcc_bf1"], B1["joint_fcc_bf1"]
    meta = json.loads((C.DATA / "ensembles_meta.json").read_text())
    for c in meta["candidates"]:
        if c["kind"] in ("x_bcc_boundary", "x_fcc_boundary"):
            k = "bcc_bf" if c["kind"] == "x_bcc_boundary" else "fcc_bf"
            e["joint_resp"][:, c["i"]] = e[f"joint_{k}"][:, int(np.argmin(abs(C.TT - c["T"])))]
    F = e["joint_fccmap"].astype(float).reshape(len(e["joint_theta"]), -1)
    dec = (e["joint_region"] == "FCC_A1").astype(float)
    stored = json.loads((C.DATA / "chapter_numbers.json").read_text())["ranking"]
    rng, rng2 = np.random.default_rng(20261108), np.random.default_rng(20261222)
    rank, worst = [], 0.0
    for c in meta["candidates"]:
        kind = "x" if c["kind"].startswith("x_") else "mu"
        by = {}
        for sname, s in SIG[kind].items():
            by[sname] = value_of(e["joint_resp"][:, c["i"]], s, F, dec, rng, rng2)
            worst = max(worst, abs(by[sname]["dU_map"] - stored[c["i"]]["by_sigma"][sname]["dU_map"]))
        rank.append({**c, "by_sigma": by})
    out = {"loss": "0-1 loss on the classification as single-phase FCC",
           "max_abs_difference_dU_map_from_chapter_numbers": worst, "ranking": rank, "comparison": {}}
    lab = lambda r: f"{r['kind']} T={r['T']:.0f}" + ("" if r["x_Ni"] is None else f" x={r['x_Ni']}")  # noqa: E731
    for sname in ("calibrated_unknown",):
        g = lambda k: np.array([r["by_sigma"][sname][k] for r in rank])  # noqa: E731
        cmp = {}
        for a, b in (("evsi_map", "dU_map"), ("evsi_point", "dU_point"), ("evsi_point", "evsi_map"),
                     ("evsi_point", "dU_map")):
            cmp[f"spearman_{a}_vs_{b}"] = float(spearmanr(g(a), g(b))[0])
        for k in ("evsi_point", "evsi_map", "dU_point", "dU_map"):
            cmp[f"top5_{k}"] = [f"{lab(rank[i])} ({g(k)[i]:.4f})" for i in np.argsort(g(k))[::-1][:5]]
        out["comparison"][sname] = cmp
    (RUN / "revision/data/evsi_ranking.json").write_text(json.dumps(out, indent=1))
    print("largest difference of dU_map from chapter_numbers.json:", worst)
    print("risk now: point", rank[0]["by_sigma"]["calibrated_unknown"]["risk_point_now"],
          "map", rank[0]["by_sigma"]["calibrated_unknown"]["risk_map_now"])
    print(json.dumps(out["comparison"], indent=1))
    for r in rank:
        b = r["by_sigma"]["calibrated_unknown"]
        print(f"{lab(r):34s} evsi_pt {b['evsi_point']:.4f}±{b['evsi_point_se_boot']:.4f}  evsi_map {b['evsi_map']:.4f}"
              f"  dU_pt {b['dU_point']:.4f}  dU_map {b['dU_map']:.4f}  flips {b['frac_decision_changes']:.3f}")


if __name__ == "__main__":
    main()
