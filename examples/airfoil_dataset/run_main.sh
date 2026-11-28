#!/usr/bin/env bash
# 본론용 결과: 현재 데이터셋으로 기획서 실험 전체 (모델 구조 고정, 같은 분할·같은 지표)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
R="python -m airfoil_surrogate --no-banner --no-clear"
mkdir -p logs/main
t() { n=$1; shift; [ -f runs/ml/$n/run.json ] || { echo "[$(date +%H:%M)] train $n"; $R train "$@" --name $n > logs/main/$n.txt 2>&1; }; }
t main_base                                                    # 기본 비교: 기준 방법 / LightGBM / MLP (cst16, 64×64)
t main_e1_cst8      --features cst8                            # 실험 1
t main_e2_small     --model mlp --hidden 32,32                 # 실험 2
t main_e2_large     --model mlp --hidden 128,128,128
t main_i1_stall3    --stall-weight 3                           # 개선 1
t main_i2_ood30     --ood-train-fraction 0.3                   # 개선 2
t main_i3_resid     --residual                                 # 개선 3 (추가)
t main_i4_c8geom    --model mlp --hidden 64,64,64 --features cst8 --geom   # 개선 4 (추가)
t main_pi_global    --conformal global                         # 예측 구간 보정 (추가)
t main_pi_regime    --conformal regime
c() { n=$1; shift; $R compare "$@" --name $n > logs/main/cmp_$n.txt 2>&1; }
c main_base   main_base
c main_e1     main_base main_e1_cst8 --model lgbm mlp
c main_e2     main_base main_e2_small main_e2_large --model mlp
c main_i1     main_base main_i1_stall3 --model lgbm mlp
c main_i2     main_base main_i2_ood30 --model lgbm mlp
c main_i3     main_base main_i3_resid --model lgbm mlp
c main_i4     main_base main_i4_c8geom --model mlp
c main_pi     main_base main_pi_global main_pi_regime --model lgbm mlp
$R edge-cases --run main_base > logs/main/edge_cases.txt 2>&1
echo "[$(date +%H:%M)] 완료"
