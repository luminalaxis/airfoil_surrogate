#!/usr/bin/env bash
# A(두꺼운 익형 진동 케이스 스텝 0.01 재해석) + B(새 형상 261개) 를 한 번에 실행하고 학습·비교까지.
# 사용 (Git Bash):  cd /c/airfoil_surrogate/examples/airfoil_dataset && ./run_AB.sh
#   J=5 ./run_AB.sh    동시 해석 수 (기본 4: 라이선스 5세션 중 1개는 CFD-Post 등 직접 쓸 여유. 6개부터 라이선스 오류)
# 중간에 멈춰도 다시 실행하면 이어서 진행 (끝난 단계는 .stage/ 에 기록, 끝난 케이스는 runner가 건너뜀).
# 로그: logs/run_AB.log   단계: A1 → A2 → A3 → B1 → B2 → B3 → B4
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
J=${J:-4}
R="python -m airfoil_surrogate --no-banner --no-clear"
mkdir -p .stage logs rerun_A rerun_B
touch rerun_A/swapped.txt rerun_B/swapped.txt
exec > >(tee -a logs/run_AB.log) 2>&1

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
stage() { [ -f ".stage/$1" ] && { say "skip $1 (이미 완료)"; return 1; }; say "start $1: $2"; }
done_stage() { touch ".stage/$1"; say "done $1"; }

copy_meshes() {  # $1 = 케이스 목록, $2 = 재해석 폴더 (없는 메쉬는 runner가 새로 만듦)
  mkdir -p "$2/_meshes"
  for s in $(sed 's/_Re.*//' "$1" | sort -u); do
    for m in "${s}_c0.3" "${s#naca}_c0.3"; do
      [ -d "runs/_meshes/$m" ] && [ ! -d "$2/_meshes/$m" ] && cp -r "runs/_meshes/$m" "$2/_meshes/" && break
    done
  done
}

train_set() {  # $1 = 이름 접두사 → runs/ml/<접두사>_*, 앙상블 ens_<접두사>_sel
  declare -A C=( [c8rg]="--features cst8 --residual --geom" [c8geom]="--features cst8 --geom"
                 [geom]="--features cst16 --geom" [w64d3]="--features cst16" )
  for k in c8rg c8geom geom w64d3; do for s in 0 5 10 15 20; do
    [ -f "runs/ml/$1_${k}_s$s/run.json" ] && continue
    $R train --model mlp ${C[$k]} --hidden 64,64,64 --conformal regime --seed-offset $s --name "$1_${k}_s$s" > /dev/null
  done; done
  $R ensemble $(ls runs/ml | grep "^$1_") --select --name "ens_$1_sel" > /dev/null
}

# ---- A: 두꺼운 익형 oscillating 759건, 스텝 0.01 · 1500회 (약 6~7시간)
if stage A1 "재해석 $(wc -l < list_A.txt)건 (-j $J)"; then
  copy_meshes list_A.txt rerun_A
  $R -c project_A.toml run --only $(cat list_A.txt) -j "$J" > logs/A1_run.log 2>&1 || true
  done_stage A1
fi
if stage A2 "수렴한 케이스를 runs/ 로 반영"; then
  $R -c project_A.toml collect --no-plots > logs/A2_collect.log 2>&1
  python tools/swap_in.py rerun_A
  done_stage A2
fi
if stage A3 "데이터셋 재생성 + 학습 (A 반영)"; then
  $R collect --no-plots > logs/A3_collect.log 2>&1
  $R dataset > logs/A3_dataset.log 2>&1
  train_set A
  python tools/compare_models.py ens_x2conv_sel ens_A_sel rerun_converged.txt rerun_A/swapped.txt | tee logs/A3_compare.txt
  done_stage A3
fi

# ---- B: 새 형상 261개 × 12 받음각 = 3,132건 (스텝 0.05 · 600회, 약 17시간)
if stage B1 "새 형상 3,132건 (-j $J)"; then
  $R mesh --only $(cat tools/x3/patterns.txt) > logs/B1_mesh.log 2>&1 || true
  $R run --only $(cat tools/x3/patterns.txt) -j "$J" > logs/B1_run.log 2>&1 || true
  done_stage B1
fi
if stage B2 "새 형상 중 두꺼운 익형 진동 케이스 스텝 0.01 재해석 (약 5시간)"; then
  $R collect --no-plots > logs/B2_collect.log 2>&1
  $R dataset > logs/B2_dataset.log 2>&1
  python tools/osc_list.py runs/dataset/dataset.csv --shapes tools/x3/names.txt > list_B.txt
  say "B 재해석 대상 $(wc -l < list_B.txt)건"
  if [ -s list_B.txt ]; then
    copy_meshes list_B.txt rerun_B
    $R -c project_B2.toml run --only $(cat list_B.txt) -j "$J" > logs/B2_run.log 2>&1 || true
  fi
  done_stage B2
fi
if stage B3 "수렴한 케이스를 runs/ 로 반영"; then
  if [ -s list_B.txt ]; then
    $R -c project_B2.toml collect --no-plots > logs/B3_collect.log 2>&1
    python tools/swap_in.py rerun_B
  fi
  done_stage B3
fi
if stage B4 "데이터셋 재생성 + 학습 (A+B) + 비교"; then
  $R collect --no-plots > logs/B4_collect.log 2>&1
  $R dataset > logs/B4_dataset.log 2>&1
  grep -a "수렴 상태\|train\|val\|test" logs/B4_dataset.log || true
  train_set AB
  say "== 이전 최종 모델 대비"
  python tools/compare_models.py ens_x2conv_sel ens_AB_sel rerun_converged.txt rerun_A/swapped.txt rerun_B/swapped.txt | tee logs/B4_compare.txt
  say "== A만 반영한 모델 대비"
  python tools/compare_models.py ens_A_sel ens_AB_sel rerun_B/swapped.txt | tee -a logs/B4_compare.txt
  done_stage B4
fi
say "전체 완료. 결과: runs/ml/ens_AB_sel, 비교: logs/B4_compare.txt"
