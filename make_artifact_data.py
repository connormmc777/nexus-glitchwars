"""Build the compact series the artifact renders."""
import json, numpy as np
from nexus.sim import run_match
from nexus.measure import weekly, composition_residual, piecewise
from nexus.experiment import ARMS, ARM_DOC
import nexus.engine as E

SEEDS = 24
out = {"arms": {}, "retool_weeks": list(E.RETOOL_WEEKS[1:]),
       "zones": list(E.ZONES), "batteries": list(E.BATTERIES)}

for arm, kw in ARMS.items():
    rate = np.zeros(E.WEEKS); jet = np.zeros(E.WEEKS); res = np.zeros(E.WEEKS)
    wave = np.zeros(E.WEEKS)
    for s in range(SEEDS):
        rows, _ = run_match(seed=s, **kw)
        wk = weekly(rows)
        r, _ = composition_residual(wk)
        rate += [w["rate"] for w in wk]; jet += [w["jet_share"] for w in wk]
        wave += [w["wave"] for w in wk]; res += r
    n = SEEDS
    pw = piecewise(res / n)
    out["arms"][arm] = dict(doc=ARM_DOC[arm],
                            rate=(rate / n).round(4).tolist(),
                            jet=(jet / n).round(4).tolist(),
                            wave=(wave / n).round(1).tolist(),
                            resid=(res / n).round(5).tolist(),
                            fit={k: (round(v, 5) if isinstance(v, float) else v)
                                 for k, v in pw.items()})

# one full replay, arm A: nightly counts plus where in the lane the wave died,
# and the weekly stock by battery type (what the policy net actually bought)
rows, _ = run_match(seed=0, **ARMS["A_loop_step"])
out["replay"] = [dict(n=r["night"], w=r["week"], lp=r["launched_prop"],
                      lj=r["launched_jet"], kp=round(r["kills_prop"], 1),
                      kj=round(r["kills_jet"], 1), ar=round(r["arrived"], 1),
                      js=round(r["h_jet_share"], 3),
                      zk=r["zone_kills"]) for r in rows]
out["build"] = []
for r in rows:
    if r["night"] % 7 == 0:
        st = np.array(r["h_stock"]).reshape(3, 3)
        out["build"].append(dict(w=r["week"], bud=round(r["h_budget"], 2),
                                 by_type=[round(float(v), 1) for v in st.sum(1)],
                                 by_zone=[round(float(v), 1) for v in st.sum(0)],
                                 st=[round(float(v), 1) for v in st.flatten()]))
out["experiment"] = json.load(open("results/experiment.json"))
out["sensitivity"] = json.load(open("results/sensitivity.json"))
json.dump(out, open("results/artifact_data.json", "w"))
print("wrote results/artifact_data.json",
      round(len(json.dumps(out)) / 1024), "KB")
