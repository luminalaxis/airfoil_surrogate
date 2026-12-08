# 인공지능개론 4조: 결과 재현 안내

보고서의 회귀 모델 결과(기준 방법, LightGBM, MLP 앙상블)를 이 폴더에서 다시 계산하는 방법입니다.
Fluent 해석으로 만든 데이터셋(`dataset/dataset.csv`)이 들어 있어서 **ANSYS Fluent 없이** 학습과 평가를 할 수 있습니다.
기본 비교 실행은 일반 노트북에서 1분 이내에 끝납니다.

## 1. 설치 (저장소 루트에서, 한 번만)

파이썬 3.11 이상이 필요합니다 (3.14에서 확인).

```bash
git clone https://github.com/luminalaxis/airfoil_surrogate
cd airfoil_surrogate
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -e ".[ml]"
```

numpy, matplotlib, gmsh, LightGBM, PyTorch(CPU)가 설치됩니다.

## 2. 실행 (이 폴더에서)

```bash
cd report_materials
```

**기본 비교** (보고서 본문 표): 기준 방법 / LightGBM / MLP 5-시드 앙상블

```bash
afs --no-banner train --lr 0.03 --name repro_base
```

화면에 모델 × 분할(val / test / test_ood) × 유동 구간(attached / near_stall / post_stall)별 MAE와 형상 단위 부트스트랩 95% 신뢰구간이 나옵니다.
결과 파일은 `ml/repro_base/`(`metrics.csv`, `predictions.csv`, `run.json`)에 저장됩니다.

**통제 실험 1** (형상 특성 수: CST 16개 → 8개)

```bash
afs --no-banner train --model mlp --lr 0.03 --features cst8 --name repro_e1_cst8
afs --no-banner compare repro_base repro_e1_cst8 --model mlp --name repro_e1
```

**통제 실험 2** (MLP 은닉층: 32×2 / 64×2 / 128×3)

```bash
afs --no-banner train --model mlp --lr 0.03 --hidden 32,32 --name repro_e2_small
afs --no-banner train --model mlp --lr 0.03 --hidden 128,128,128 --name repro_e2_large
afs --no-banner compare repro_base repro_e2_small repro_e2_large --model mlp --name repro_e2
```

`compare`는 같은 케이스만으로 기준 대비 차이와 95% 신뢰구간을 계산합니다 (구간이 0을 포함하지 않으면 `*`). 결과는 `ml/_compare/`에 저장됩니다.

**사례 분석 10개** (정상·실패·경계 사례와 사례별 CL-α, log10 CD-α 그래프)

```bash
afs --no-banner edge-cases --run repro_base
```

그 밖의 옵션은 `afs train --help`로 볼 수 있습니다. 보고서의 개선 실험은 `--stall-weight 3`, `--ood-train-fraction 0.3`, `--residual`, `--features cst8 --geom`, 예측 구간 보정은 `--conformal regime`입니다.

메쉬 생성·Fluent 해석·데이터셋 재생성 명령(`mesh`, `run`, `plan`, `collect`, `dataset` 등)은 `configs/lock.toml`의 `train_only = true`로 막혀 있습니다. 해석 결과와 메쉬(약 21GB)는 저장소에 들어 있지 않고, 해석에는 ANSYS Fluent 라이선스가 필요하기 때문입니다.

## 3. 보고서 수치와 맞춰 보기

시드가 고정돼 있어 같은 결과가 나옵니다. 깨끗한 가상환경에서 위 기본 비교를 실행해 기록된 결과와 소수 5자리까지 일치하는 것을 확인했습니다.

| 다시 실행한 결과 | 보고서에 쓴 기록 |
|---|---|
| `ml/repro_base` 기준 방법, LightGBM | `results/runs/main_base/metrics.csv` |
| `ml/repro_base` MLP | `results/runs/lr03_base/metrics.csv` |
| `ml/repro_e1_cst8`, `repro_e2_*` | `results/runs/lr03_e1_cst8`, `lr03_e2_small`, `lr03_e2_large` |
| 시드 민감도 (`--seed-offset 5/10/15/20`) | `results/runs/*_s5` ~ `*_s20`, `results/compare/` |

예: test 분할 전체 MAE CL은 기준 방법 0.372, LightGBM 0.046, MLP 0.023입니다.

## 폴더 구성

| 위치 | 내용 |
|---|---|
| `dataset/` | 학습 데이터 `dataset.csv`(케이스별 CST 계수·받음각·CL·CD·수렴 상태·분할), 형상 단위 분할 `split.json`, Fluent 결과 정리 `summary.csv`, CST 피팅 그림 |
| `results/runs/` | 보고서에 쓴 모든 학습 실행의 `metrics.csv`, `run.json` (주요 실행은 `predictions.csv`도) |
| `results/compare/` | 실행 간 비교 결과 |
| `figures/` | 보고서 그림, 사례 분석 그래프 |

## 소스 코드 위치 (저장소 루트 기준)

| 처리 과정 | 파일 |
|---|---|
| 학습·평가: 기준 방법, LightGBM, MLP 앙상블, 부트스트랩 신뢰구간, 예측 구간 보정 | `airfoil_surrogate/learn.py` (`Baseline`, `LGBMModel`, `MLPEnsemble`, `ShapeBootstrap`, `conformal_factors`) |
| 데이터셋 생성: CST 특성, 형상 단위 분할(누수 방지), test_ood 분리 | `airfoil_surrogate/dataset.py` (`assign_splits`), `airfoil_surrogate/cst.py` (`fit_cst`) |
| 수렴 판정 (converged / oscillating / diverged) | `airfoil_surrogate/convergence.py` (`classify`) |
| 실행 간 비교, 사례 분석 | `airfoil_surrogate/analysis.py` (`compare`, `edge_cases`) |
| 명령줄 (`afs`) | `airfoil_surrogate/cli.py` |
| 설정 파일 (모두 최상위 `configs/`에서 관리) | `configs/report_materials/project.toml`(이 폴더의 학습 설정), `configs/examples/airfoil_dataset/*.toml`(본 해석과 재해석·메쉬 독립성·Transition SST 실험 설정), `configs/lock.toml`(잠금) |
| Fluent 해석 설정 (재현에는 Fluent 필요) | `examples/airfoil_dataset/journal.jou`, `airfoils.csv`, `FLUENT_BASE_CASE_AIRFOIL.md` |
| 보조 스크립트 (튜닝, 시드 요약 등) | `examples/airfoil_dataset/tools/` |
