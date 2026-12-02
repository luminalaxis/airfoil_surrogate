#!/usr/bin/env bash
# 표 8·9 시드 민감도: run_main.sh의 MLP 실험을 시드 묶음 4벌(5, 10, 15, 20) 더 돌리고 compare로 짝지어 비교.
# 시드 0 = run_main.sh 결과. 개선 4 대조: cst8 + geom을 64×64로 (실험 1과 은닉층을 맞춤)
# 결과 정리: python tools/seed_summary.py
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
R="python -m airfoil_surrogate --no-banner --no-clear"
mkdir -p logs/seeds
t() { n=$1; shift; [ -f runs/ml/$n/run.json ] || { echo "[$(date +%H:%M)] train $n"; $R train --model mlp "$@" --name $n > logs/seeds/$n.txt 2>&1; }; }
c() { n=$1; shift; $R compare "$@" --model mlp --name $n > logs/seeds/cmp_$n.txt 2>&1; }
for s in 0 5 10 15 20; do
  x=$([ $s = 0 ] && echo "" || echo "_s$s")
  t main_i4b_c8geom$x --features cst8 --geom --seed-offset $s
  [ $s = 0 ] || {
    t main_base$x          --seed-offset $s
    t main_e1_cst8$x       --features cst8 --seed-offset $s
    t main_e2_small$x      --hidden 32,32 --seed-offset $s
    t main_e2_large$x      --hidden 128,128,128 --seed-offset $s
    t main_i1_stall3$x     --stall-weight 3 --seed-offset $s
    t main_i2_ood30$x      --ood-train-fraction 0.3 --seed-offset $s
    t main_i3_resid$x      --residual --seed-offset $s
    t main_i4_c8geom$x     --hidden 64,64,64 --features cst8 --geom --seed-offset $s
  }
  for e in e1_cst8 e2_small e2_large i1_stall3 i2_ood30 i3_resid i4_c8geom i4b_c8geom; do
    c seed_${e}$x main_base$x main_$e$x
  done
  c seed_geomadd$x main_e1_cst8$x main_i4b_c8geom$x   # 형상 물리량의 순수 효과 (CST 8개, 64×64 동일)
done
echo "[$(date +%H:%M)] 완료"
