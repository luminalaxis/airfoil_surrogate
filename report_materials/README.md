# 발표·보고서 자료 모음

`bash report_materials/collect.sh`로 원본(`airfoil_surrogate/`, `examples/airfoil_dataset/runs/`)에서 다시 복사됨.
**Fluent 재실행이 끝나고 다시 학습한 뒤 한 번 더 실행할 것** — 지금 결과는 2026-11-26 기준.

## 과제 요구 항목 → 자료 위치

| 요구 항목 (안내문) | 넣을 내용 | 파일 |
|---|---|---|
| 문제와 자료 | 입력: 형상 CST 계수 + 받음각, 목표: CL·log10 CD, Fluent 2D 해석(Re 456,346) | `code/fluent/project.toml`, `code/fluent/journal.jou`, `code/fluent/FLUENT_BASE_CASE_AIRFOIL.md`, `figures/fig1_pipeline.png` (최신 흐름도, `flowchart.png`는 기획서 당시) |
| 자료 출처·전처리 | UIUC 익형 좌표 → CST 피팅, 수렴 판정(converged/oscillating/diverged) | `code/cst.py` (`fit_cst`), `code/convergence.py` (`classify`), `data/cst_fits.png`, `data/oscillating_severity.csv` |
| 분할·누수 방지 | 형상 단위 분할(같은 형상의 받음각은 같은 분할), `high_camber` 계열은 통째로 test_ood | `code/dataset.py` (`assign_splits`), `data/split.json`, `data/dataset.csv` |
| 기준 방법 | 얇은 익형 이론 CL = 2π(α−α0), CD = 학습 평균 | `code/learn.py` (`class Baseline`) |
| 모델 비교 (2개) | LightGBM(분위 회귀 구간), MLP 5-시드 앙상블 | `code/learn.py` (`LGBMModel`, `MLPEnsemble`), `results/runs/cst16_h64x64/metrics.csv` |
| 통제 실험 1 | 특성 수: cst16 → cst8 | `results/runs/e1_cst8_s*/` vs `results/runs/full2124_regime/` |
| 통제 실험 2 | MLP 은닉층: 32×2 / 64×2 / 128×3 | `results/runs/e2_small_s*/`, `e2_large_s*/`, 격자 탐색 `g_w*_d*_s*/` |
| 조건별 평가 (어려운 조건) | attached / near_stall / post_stall, test_ood(처음 보는 계열), 수렴 상태별 | `code/learn.py` (`flow_regime`, `conditions`, `evaluate`), 모든 `metrics.csv`의 `condition` 열 |
| 신뢰구간 | 형상 단위 부트스트랩 95% CI | `code/learn.py` (`ShapeBootstrap`) |
| 사례 분석 10개 | 정상·실패·경계 사례 + 그래프 | `figures/edge_cases_*/` (`edge_cases.csv` + png), `code/analysis.py` (`edge_cases`) |
| 개선 실험 (개선 3·4는 기획서 수정으로 추가) | 실속 가중(`w14_stall3`), OOD 일부 학습(`w14_ood30`), 잔차 학습(`x2124_resid`, `y_c8resid`), 형상 물리량(`y_geom`, `y_c8geom`) | `results/runs/`, `results/compare/`, `code/tools/compare_models.py` |
| 예측 구간 보정 (기획서 수정으로 추가) | split conformal, 유동 구간별(Mondrian) | `code/learn.py` (`conformal_factors`, `regime_conformal_factors`) |
| 학습 곡선 | 학습 형상 수 vs 오차 | `code/tools/learning_curve.py` |

## 실행 이름 → 데이터 버전

| 실행 | 학습 케이스 | 용도 |
|---|---|---|
| `cst16_h64x64` | 684 | 중간발표 기준 결과 (사례 분석 포함) |
| `full2124_regime`, `e1_*`, `e2_*`, `w14_*`, `g_*`, `x2124_*`, `y_*`, `z_*` | 1,404 | 통제·개선 실험 (`_s0`~`_s20`: 시드 5벌) |
| `x2conv_*`, `x2osc_*`, `dt01_*` | 2,274–2,304 | 이전 데이터 실험 |
| `B1_*` | 4,273 | B1(새 형상 261개) 반영 |
| `main_*` (`_s5`~`_s20`: 시드 묶음), `main_i4b_c8geom*` | 4,273 | 최종 보고서 본문 (`run_main.sh`, `run_seeds.sh`). 사례 분석 그림: `figures/edge_cases_main_base/` |

실행 간 앙상블(`ens_*`)은 계획에서 제외해 이 자료에 넣지 않음.

각 실행 폴더: `run.json`(설정), `metrics.csv`(모델 × 분할 × 조건별 MAE·구간 포함률·95% CI). 주요 실행만 `predictions.csv` 포함.

보고서 그림 1·2(`figures/fig1_pipeline.png`, `fig2_parity.png`): `python report_materials/make_figures.py`. 보고서 생성: `node build_report.js`(docx), `python build_hwp.py --pdf`(hwp·pdf, 약 30분).
