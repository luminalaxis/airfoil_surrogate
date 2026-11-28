#!/usr/bin/env bash
# B1(새 형상) 반영: 데이터셋 재생성 → 학습 4설정 × 시드 5 → 이전 데이터 실행과 비교
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
R="python -m airfoil_surrogate --no-banner --no-clear"
mkdir -p logs
while powershell -c "Get-Process -Id 6072 -ea 0" | grep -q 6072; do sleep 10; done   # afs run의 마지막 collect 대기
$R collect --no-plots > logs/B1_collect.log 2>&1
$R dataset > logs/B1_dataset.log 2>&1
declare -A C=( [c8rg]="--features cst8 --residual --geom" [c8geom]="--features cst8 --geom"
               [geom]="--features cst16 --geom" [w64d3]="--features cst16" )
for k in c8rg c8geom geom w64d3; do for s in 0 5 10 15 20; do
  [ -f "runs/ml/B1_${k}_s$s/run.json" ] && continue
  echo "[$(date +%H:%M)] train B1_${k}_s$s"
  $R train --model mlp ${C[$k]} --hidden 64,64,64 --conformal regime --seed-offset $s --name "B1_${k}_s$s" > /dev/null
done; done
python tools/compare_models.py x2conv_c8geom_s0 B1_c8geom_s0 | tee logs/B1_compare.txt
echo "[$(date +%H:%M)] 완료"
