"""근거 없이 정했던 ML 값 3가지 점검. 선택은 val MAE로만 하고 test·test_ood는 고른 설정에서 한 번만 본다.

  python tools/tune.py lgbm      LightGBM 격자 (runs/ml/tune_lgbm_*)
  python tools/tune.py mlp       MLP lr × weight decay 격자, CST16·64×64 (runs/ml/tune_mlp_*)
  python tools/tune.py summary   val MAE 순위 (기본값 대비 비율)
  python tools/tune.py stall [run]  near_stall 창 ±1/2/3° 민감도 (기본 main_base 예측 재사용, 재학습 없음)
"""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ML = ROOT / "runs/ml"
LGBM_GRID = dict(num_leaves=[15, 31, 63], min_data_in_leaf=[5, 10, 20, 40], learning_rate=[0.03, 0.1],
                 feature_fraction=[0.7, 0.9])
MLP_GRID = dict(lr=[3e-4, 1e-3, 3e-3, 1e-2], weight_decay=[0.0, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2])


def tag(d: dict) -> str:
    return "_".join(f"{k[:3]}{v:g}" for k, v in d.items())


def run_grid(kind: str) -> None:
    from airfoil_surrogate.config import load_config
    from airfoil_surrogate.learn import LGBMModel, TrainOptions, train

    cfg = load_config(ROOT / "project.toml")
    grid = LGBM_GRID if kind == "lgbm" else MLP_GRID
    default = dict(LGBMModel.params)
    for values in itertools.product(*grid.values()):
        d = dict(zip(grid, values))
        name = f"tune_{kind}_{tag(d)}"
        if (ML / name / "run.json").exists():
            continue
        if kind == "lgbm":
            LGBMModel.params = {**default, **d}
            opts = TrainOptions(models=["lgbm"], name=name)
        else:
            opts = TrainOptions(models=["mlp"], name=name, **d)
        train(cfg, opts)
        print(name, flush=True)


def val_mae(run: str, model: str) -> tuple[float, float] | None:
    p = ML / run / "metrics.csv"
    if not p.exists():
        return None
    for r in csv.DictReader(p.open(encoding="utf-8-sig")):
        if r["model"] == model and r["split"] == "val" and r["condition"] == "all":
            return float(r["mae_cl"]), float(r["mae_log10_cd"])


def summary() -> None:
    for kind, model in (("lgbm", "lgbm"), ("mlp", "mlp")):
        ref = val_mae("main_base", model)
        rows = [(p.name, val_mae(p.name, model)) for p in ML.glob(f"tune_{kind}_*") if val_mae(p.name, model)]
        # 두 목표를 기본값 대비 비율로 평균해 순위 (1보다 작으면 기본값보다 나음)
        rows.sort(key=lambda x: (x[1][0] / ref[0] + x[1][1] / ref[1]) / 2)
        print(f"\n== {model}: 기본값(main_base) val MAE  CL {ref[0]:.4f}  log10CD {ref[1]:.4f}  ({len(rows)}개 설정)")
        for name, (cl, cd) in rows:
            print(f"  {name:<45} CL {cl:.4f} ({cl / ref[0]:.3f})  CD {cd:.4f} ({cd / ref[1]:.3f})")


def stall() -> None:
    from airfoil_surrogate.learn import apply_regime_conformal, regime_conformal_factors

    rows = list(csv.DictReader((ML / (sys.argv[2] if len(sys.argv) > 2 else "main_base") / "predictions.csv").open(encoding="utf-8-sig")))
    for r in rows:
        for k in ("aoa", "reynolds", "cl", "log10_cd"):
            r[k] = float(r[k])
    conv = [r for r in rows if r["conv_state"] == "converged"]
    # mark_near_stall과 같은 규칙: 형상별 CL 최대 받음각, 범위 끝이면 실속 미관측
    best, top = {}, {}
    for r in conv:
        top[r["shape"]] = max(top.get(r["shape"], -1e9), r["aoa"])
        if r["shape"] not in best or r["cl"] > best[r["shape"]][0]:
            best[r["shape"]] = (r["cl"], r["aoa"])
    print("창  분할      모델  구간         n   MAE CL  MAE logCD  포함률 CL/CD(regime 보정)")
    for w in (1.0, 2.0, 3.0):
        for r in conv:
            cl_max, a_max = best[r["shape"]]
            r["near_stall"] = int(top[r["shape"]] > a_max and abs(r["aoa"] - a_max) <= w + 1e-9)
            r["regime"] = ("near_stall" if r["near_stall"] else
                           "post_stall" if r["aoa"] > a_max else "attached")
        for model in [m for m in ("lgbm", "mlp") if f"{m}_cl" in rows[0]]:
            # train()과 같게: 보정 배수는 val(converged), 적용은 진동 케이스를 포함한 전체 평가 행
            allp = {k: np.array([float(r[f"{model}_{k}"]) for r in rows])
                    for k in ("cl", "cl_lo", "cl_hi", "log10_cd", "log10_cd_lo", "log10_cd_hi")}
            ev = [r for r in rows if r["eval_split"] != "val"]
            evi = [i for i, r in enumerate(rows) if r["eval_split"] != "val"]
            ci = [i for i, r in enumerate(rows) if r["conv_state"] == "converged"]
            preds = {k: v[ci] for k, v in allp.items()}
            val = [i for i, r in enumerate(conv) if r["eval_split"] == "val"]
            f = regime_conformal_factors([conv[i] for i in val], {k: v[val] for k, v in preds.items()}, w)
            full = apply_regime_conformal(ev, {k: v[evi] for k, v in allp.items()}, f, w)
            pos = {i: j for j, i in enumerate(evi)}
            cal = {k: np.array([v[pos[i]] if i in pos else np.nan for i in ci]) for k, v in full.items()}
            for split in ("test", "test_ood"):
                for reg in ("attached", "near_stall", "post_stall"):
                    idx = [i for i, r in enumerate(conv) if r["eval_split"] == split and r["regime"] == reg]
                    if not idx:
                        continue
                    y = {t: np.array([conv[i][t] for i in idx]) for t in ("cl", "log10_cd")}
                    mae = {t: np.abs(preds[t][idx] - y[t]).mean() for t in y}
                    cov = {t: ((y[t] >= cal[f"{t}_lo"][idx]) & (y[t] <= cal[f"{t}_hi"][idx])).mean() for t in y}
                    print(f"±{w:g}  {split:<9} {model:<5} {reg:<11} {len(idx):>4}  {mae['cl']:.4f}  {mae['log10_cd']:.4f}"
                          f"     {cov['cl']:.2f} / {cov['log10_cd']:.2f}")


if __name__ == "__main__":
    {"lgbm": lambda: run_grid("lgbm"), "mlp": lambda: run_grid("mlp"), "summary": summary, "stall": stall}[sys.argv[1]]()
