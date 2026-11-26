"""학습 데이터 2배용 형상 고르기: 학습 분포 안에서 CST 공간을 고르게 덮도록 farthest-point sampling.

사용: python -I select_uniform.py <프로젝트 폴더> <UIUC coord_seligFmt 폴더> <개수> <출력 폴더>
출력: new_rows.csv (airfoils.csv에 붙일 행), names.txt (한 줄에 하나)
후보: UIUC 좌표 + NACA 4자리 격자. 기존 형상·test_ood 변형(이름 앞 4글자)·test_ood와 CST 거리가 가까운 형상 제외,
      두께 6~20%, 캠버 ≤ 6.3%, CST 피팅 오차 < 0.004c, 학습 형상의 CST 범위 안.
선택: 이미 있는 학습 형상 + 고른 형상과의 최소 거리가 가장 먼 후보를 하나씩 추가 (불확실성 순이 아님:
      불확실성 순으로 고르면 진동 해가 몰림).
"""
import sys, warnings
from pathlib import Path
import numpy as np
from airfoil_surrogate.dataset import shape_features, load_dataset
warnings.filterwarnings("ignore")
proj, coords, K, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
rows = load_dataset(proj / "runs/dataset/dataset.csv")
shapes = {}
for r in rows:
    shapes.setdefault(r["shape"], r)
lines = (proj / "airfoils.csv").read_text(encoding="utf-8").splitlines()[1:]
existing = {l.split(",")[0].lower() for l in lines} | {Path(l.split(",")[1]).stem.lower() for l in lines}
existing |= {l.split(",")[1].strip().zfill(4) for l in lines}
ood = sorted(s for s, r in shapes.items() if r["split"] == "test_ood")
cst = sorted(k for k in rows[0] if k.startswith("cst16_") and k[6] in "ul" and k[7:].isdigit())
X = np.array([[shapes[s][c] for c in cst] for s in shapes])
mu, sd = X.mean(0), X.std(0) + 1e-12
z = lambda v: (np.asarray(v, float) - mu) / sd
train_z = z([[shapes[s][c] for c in cst] for s in shapes if shapes[s]["split"] != "test_ood"])
ood_z = z([[shapes[s][c] for c in cst] for s in ood])
thr = float(np.median(np.sort(np.linalg.norm(train_z[:, None] - train_z[None], axis=2), 1)[:, 1]))
pool = [(f.stem.lower(), str(f.resolve()), f"airfoils/{f.stem.lower()}.dat", "uiuc_x2") for f in sorted(coords.glob("*.dat"))]
pool += [(f"naca{m}{p}{t:02d}", f"{m}{p}{t:02d}", f"{m}{p}{t:02d}", "naca4_x2")
         for m in range(0, 7) for p in ([0] if m == 0 else range(2, 7)) for t in range(6, 21, 2)]
cand = []
for name, src, spec, fam in pool:
    if name in existing or spec in existing or any(name.startswith(o[:4]) for o in ood):
        continue
    try:
        f, _ = shape_features(src, Path("/"), [8])
    except Exception:
        continue
    if not (0.06 <= f["thickness"] <= 0.20 and f["camber"] <= 0.063 and f["cst16_max_err"] < 0.004
            and f["te_thickness"] < 0.01):
        continue
    zc = z([f[c] for c in cst])
    if (np.linalg.norm(ood_z - zc, axis=1).min() < thr or np.linalg.norm(train_z - zc, axis=1).min() > 2 * thr
            or (zc < train_z.min(0)).any() or (zc > train_z.max(0)).any()):
        continue
    if f["camber"] > 0.005 and not 0.15 <= f["camber_x"] <= 0.6:
        continue
    cand.append((name, spec, fam, zc))
print(f"후보 {len(cand)}개 (UIUC {sum(c[2] == 'uiuc_x2' for c in cand)}, NACA {sum(c[2] == 'naca4_x2' for c in cand)})")
if len(cand) < K:
    sys.exit(f"후보가 {K}개보다 적습니다.")
Z = np.array([c[3] for c in cand])
dmin = np.linalg.norm(Z[:, None] - train_z[None], axis=2).min(1)
picked = []
for _ in range(K):
    i = int(np.argmax(dmin))
    picked.append(i)
    dmin = np.minimum(dmin, np.linalg.norm(Z - Z[i], axis=1))
    dmin[i] = -1
sel = [cand[i] for i in picked]
(out / "new_rows.csv").write_bytes("".join(f"{n},{s},{f}\n" for n, s, f, _ in sel).encode("utf-8"))
(out / "names.txt").write_bytes(("\n".join(n for n, *_ in sel) + "\n").encode("utf-8"))
print(f"{K}개 선택 (UIUC {sum(s[2] == 'uiuc_x2' for s in sel)}, NACA {sum(s[2] == 'naca4_x2' for s in sel)}) → {out}")
