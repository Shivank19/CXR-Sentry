"""Synthetic end-to-end check of the evaluation module (no real data)."""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
rng = np.random.default_rng(0)
def make(split, n):
    ids = [f"{split}{i}" for i in range(n)]
    ref = pd.DataFrame(rng.choice(["positive", "negative", "not_mentioned"], (n, 5), p=[.2, .3, .5]), columns=F)
    gen = ref.copy(); flip = rng.random((n, 5)) < .1
    gen[flip] = "positive"
    err = ((gen == "positive") & (ref != "positive")).any(axis=1) | ((ref == "positive") & (gen != "positive")).any(axis=1)
    sig = err.to_numpy() * rng.random(n) + rng.random(n) * .5
    for d in (ref, gen): d.insert(0, "study_id", ids); d.insert(1, "split", split)
    gen["mean_nll"] = rng.random(n)
    unc = pd.DataFrame({"study_id": ids, "semantic_entropy": sig * (rng.random(n) < .5), "finding_state_entropy": sig / 2})
    dis = pd.DataFrame({"study_id": ids, "disagreement": sig * .8 + rng.random(n) * .3})
    return ref, gen, unc, dis
tmp = Path(tempfile.mkdtemp()); parts = [make("dev", 300), make("test", 400)]
pd.concat([p[0] for p in parts]).to_csv(tmp / "labels_reference.csv", index=False)
pd.concat([p[1] for p in parts]).to_csv(tmp / "labels_greedy.csv", index=False)
for (_, _, u, _), s in zip(parts, ("dev", "test")): u.to_csv(tmp / f"uncertainty_{s}_t0.7_p0.90.csv", index=False)
(tmp/"dis").mkdir()
for p_, sp in zip(parts, ("dev","test")): p_[3].rename(columns={"disagreement":"disagreement_score"}).to_csv(tmp/"dis"/f"{sp}.csv", index=False)
json.dump({"sampling_tag": "t0.7_p0.90"}, (tmp / "frozen_sampling_settings.json").open("w"))
r = subprocess.run([sys.executable, "-m", "cxr_sentry.evaluation.run_eval", "--handoff", str(tmp), "--disagreement-dir",
                    str(tmp / "dis"), "--out", str(tmp / "out"), "--reps", "100"], capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:]); assert r.returncode == 0
assert (tmp / "out" / "budget_comparison_E_test.csv").exists()
res = pd.read_csv(tmp / "out" / "budget_comparison_E_test.csv"); b = res[res.budget == .2].set_index("method")
assert b.loc["combined", "error_capture"] > b.loc["random", "error_capture"]; print("OK")
