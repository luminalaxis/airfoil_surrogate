"""학습 곡선: 학습 형상 수를 줄여 cst8+geom MLP(64×3, 시드 5개)의 test/test_ood MAE를 잰다."""
import sys, json, numpy as np
from pathlib import Path
from multiprocessing import Pool
from airfoil_surrogate.dataset import load_dataset, GEOM_COLUMNS
from airfoil_surrogate.learn import MLPEnsemble, TrainOptions, feature_columns
rows = load_dataset(Path(sys.argv[1]) / "runs/dataset/dataset.csv")
ok = {"converged", "oscillating"}
rows = [r for r in rows if r["conv_state"] in ok]
cols = feature_columns(rows, "cst8") + list(GEOM_COLUMNS)
tr_shapes = sorted({r["shape"] for r in rows if r["split"] == "train"})
def job(a):
    k, rep = a
    rng = np.random.default_rng(1000 * rep + k)
    keep = set(rng.choice(tr_shapes, size=k, replace=False))
    tr = [r for r in rows if r["shape"] in keep]
    va = [r for r in rows if r["split"] == "val"]
    m = MLPEnsemble(TrainOptions(hidden=[64, 64, 64], n_seeds=5)); m.fit(tr, va, cols, np.ones(len(tr)))
    out = {"k": k, "rep": rep}
    for sp in ("test", "test_ood"):
        ev = [r for r in rows if r["split"] == sp]
        p = m.predict(ev)
        for t in ("cl", "log10_cd"):
            out[f"{sp}_{t}"] = float(np.mean(np.abs(p[t] - np.array([r[t] for r in ev]))))
    return out
if __name__ == "__main__":
    jobs = [(k, rep) for k in (20, 40, 80, 120) for rep in range(3)] + [(157, rep) for rep in range(3)]
    with Pool(5) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    for k in sorted({r["k"] for r in res}):
        g = [r for r in res if r["k"] == k]
        print(k, *(f"{key} {np.mean([r[key] for r in g]):.4f}±{np.std([r[key] for r in g]):.4f}" for key in ("test_cl", "test_log10_cd", "test_ood_cl", "test_ood_log10_cd")))
