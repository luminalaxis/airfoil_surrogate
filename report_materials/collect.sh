#!/usr/bin/env bash
# 발표·보고서 자료 모으기. 해석·학습을 다시 돌린 뒤 이 스크립트를 다시 실행하면 최신 결과로 덮어씀.
# 사용: bash report_materials/collect.sh   (저장소 루트에서)
set -e
cd "$(dirname "$0")/.."
OUT=report_materials
EX=examples/airfoil_dataset
RUNS=$EX/runs

# 1. 핵심 코드 (개인 질의: 핵심 처리 과정 설명용)
mkdir -p $OUT/code/tools $OUT/code/fluent
cp airfoil_surrogate/{learn,dataset,cst,convergence,cli,results,geometry,analysis,plots}.py $OUT/code/
cp $EX/tools/*.py $OUT/code/tools/
cp $EX/{project.toml,journal.jou,airfoils.csv} $OUT/code/fluent/
cp docs/FLUENT_BASE_CASE_AIRFOIL.md $OUT/code/fluent/

# 2. 데이터와 분할 (문제 정의·자료, 누수 방지)
mkdir -p $OUT/data
cp $RUNS/dataset/{dataset.csv,split.json,cst_fits.png} $OUT/data/
cp $RUNS/{summary.csv,ranking.csv,oscillating_severity.csv} $OUT/data/ 2>/dev/null || true

# 3. 학습 결과: 모든 실행의 지표·설정 (작음), 주요 실행은 예측값까지
mkdir -p $OUT/results/runs
for d in $RUNS/ml/*/; do
  n=$(basename "$d"); case $n in _compare|ens_*) continue;; esac
  mkdir -p $OUT/results/runs/$n
  cp "$d"metrics.csv "$d"run.json $OUT/results/runs/$n/ 2>/dev/null || true
done
for n in lr03_base main_base cst16_h64x64 full2124_regime; do
  [ -f $RUNS/ml/$n/predictions.csv ] && cp $RUNS/ml/$n/predictions.csv $OUT/results/runs/$n/
done
rm -rf $OUT/results/compare && cp -r $RUNS/ml/_compare $OUT/results/compare

# 4. 그림: 사례 분석 10개, 흐름도
mkdir -p $OUT/figures
for n in lr03_base main_base cst16_h64x64 full2124_regime; do
  [ -d $RUNS/ml/$n/edge_cases_mlp ] && rm -rf $OUT/figures/edge_cases_$n && cp -r $RUNS/ml/$n/edge_cases_mlp $OUT/figures/edge_cases_$n
done
cp docs/flowchart.png $OUT/figures/
echo "완료: $OUT"
