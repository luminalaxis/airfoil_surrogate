"""run_seeds.sh 결과 정리: 실험별 기준 대비 MAE 차이의 시드 5벌 평균 ± 표준편차 (MLP, all 조건)."""
import csv
import statistics as st
from pathlib import Path

import sys
CMP = Path(__file__).resolve().parent.parent / "runs/ml/_compare"
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "seed"   # lr03seed: run_lr03.sh 결과
EXPS = ["e1_cst8", "e2_small", "e2_large", "i1_stall3", "i2_ood30", "i3_resid", "i4_c8geom", "i4b_c8geom", "geomadd"]
SUFFIX = ["", "_s5", "_s10", "_s15", "_s20"]
KEYS = [("test", "d_mae_cl"), ("test_ood", "d_mae_cl"), ("test_ood", "d_mae_log10_cd")]


def deltas(path: Path) -> dict:
    out = {}
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        if r["condition"] == "all" and r["model"] == "mlp" and r["d_mae_cl"]:
            sig = lambda k: float(r[k + "_lo95"]) * float(r[k + "_hi95"]) > 0  # CI가 0을 포함하지 않음
            out.update({(r["split"], k): (float(r[k]), sig(k)) for k in ("d_mae_cl", "d_mae_log10_cd")})
    return out


print(f"{'실험':<12}" + "".join(f"{s + ' ' + k[6:]:>30}" for s, k in KEYS) + "   (평균 ± 표준편차, 유의한 시드 수/전체)")
for e in EXPS:
    runs = [deltas(p) for s in SUFFIX if (p := CMP / f"{PREFIX}_{e}{s}.csv").exists()]
    cells = []
    for key in KEYS:
        v = [d[key] for d in runs if key in d]
        if not v:
            cells.append("-"); continue
        m = st.mean(x for x, _ in v); sd = st.stdev(x for x, _ in v) if len(v) > 1 else 0.0
        cells.append(f"{m:+.4f} ± {sd:.4f} ({sum(s for _, s in v)}/{len(v)})")
    print(f"{e:<12}" + "".join(f"{c:>30}" for c in cells))
