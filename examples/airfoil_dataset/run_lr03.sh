#!/usr/bin/env bash
# run_seeds.sh와 같은 MLP 실험을 학습률 0.03으로 다시 (tools/tune.py: val 기준 CST16 최적 lr, 기본 1e-3은 약 60 에폭에서 멈춰 덜 학습됨)
# 결과 정리: python tools/seed_summary.py lr03seed
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
R="python -m airfoil_surrogate --no-banner --no-clear"
mkdir -p logs/lr03
t() { n=$1; shift; [ -f runs/ml/$n/run.json ] || { echo "[$(date +%H:%M)] train $n"; $R train --model mlp --lr 0.03 "$@" --name $n > logs/lr03/$n.txt 2>&1; }; }
c() { n=$1; shift; $R compare "$@" --model mlp --name $n > logs/lr03/cmp_$n.txt 2>&1; }
for s in 0 5 10 15 20; do
  x=$([ $s = 0 ] && echo "" || echo "_s$s")
  t lr03_base$x          --seed-offset $s
  t lr03_e1_cst8$x       --features cst8 --seed-offset $s
  t lr03_e2_small$x      --hidden 32,32 --seed-offset $s
  t lr03_e2_large$x      --hidden 128,128,128 --seed-offset $s
  t lr03_i1_stall3$x     --stall-weight 3 --seed-offset $s
  t lr03_i2_ood30$x      --ood-train-fraction 0.3 --seed-offset $s
  t lr03_i3_resid$x      --residual --seed-offset $s
  t lr03_i4_c8geom$x     --hidden 64,64,64 --features cst8 --geom --seed-offset $s
  t lr03_i4b_c8geom$x    --features cst8 --geom --seed-offset $s
  for e in e1_cst8 e2_small e2_large i1_stall3 i2_ood30 i3_resid i4_c8geom i4b_c8geom; do
    c lr03seed_${e}$x lr03_base$x lr03_$e$x
  done
  c lr03seed_geomadd$x lr03_e1_cst8$x lr03_i4b_c8geom$x
  c lr03seed_base$x main_base$x lr03_base$x      # 학습률만 바꾼 효과
done
t lr03_pi_regime --conformal regime
echo "[$(date +%H:%M)] 완료"
