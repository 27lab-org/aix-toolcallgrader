#!/bin/bash
# E2 실험 묶음 (끝난 run 은 자동으로 건너뜀). 시험셋(--eval-test)은 최종 설정 확정 후 1회만 별도 실행.
#   tmux new -d -s grid "bash train/run_grid.sh"     로그: runs/grid.log
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

run_tf() {
  name=$1; shift
  [ -f "runs/$name/result.json" ] && { echo "skip $name"; return; }
  echo "== $(date '+%m-%d %H:%M') start $name $*"
  $PY train/baseline_tfidf.py --name "$name" "$@" > "runs/$name.log" 2>&1 \
    && echo "   done $(tr -d '\n ' < "runs/$name/result.json")" \
    || echo "   FAILED $name (runs/$name.log)"
}

run_nn() {
  name=$1; shift
  [ -f "runs/$name/result.json" ] && { echo "skip $name"; return; }
  echo "== $(date '+%m-%d %H:%M') start $name $*"
  $PY train/train.py --name "$name" "$@" > "runs/$name.log" 2>&1 \
    && echo "   done $(tr -d '\n ' < "runs/$name/result.json")" \
    || echo "   FAILED $name (runs/$name.log)"
}

mkdir -p runs
{
  # 1. 공정한 TF-IDF 기준선 (클래스 가중치 유/무 모두 확인, 관리자 답안 일괄 제외)
  run_tf tfidf-gold-balanced --labels gold --class-weight balanced --drop-admin
  run_tf tfidf-gold-none     --labels gold --class-weight none     --drop-admin
  run_tf tfidf-opus-balanced --labels opus --class-weight balanced --drop-admin

  # 2. 학생 본 학습 (H1·H2 동일 문항 통제 비교: --paired-h2 기본 켜짐, 질문 중심 풀링 + sqrt 가중치)
  for s in 42 43 44; do
    run_nn "gold-s$s" --labels gold --drop-admin --seed "$s"
  done
  for s in 42 43 44; do
    run_nn "opus-s$s" --labels opus --drop-admin --seed "$s"
  done

  # 3. 다중 정답 집합 손실(marginal) 및 가중치 해제 비교 (시드 42)
  run_nn gold-marginal-s42 --labels gold --loss marginal --drop-admin --seed 42
  run_nn gold-nocw-s42     --labels gold --class-weight none --drop-admin --seed 42

  # 4. 층화 추출 + 최소 300스텝 보장 데이터 효율 곡선
  run_nn gold-n500-s42  --labels gold --train-size 500  --min-steps 300 --drop-admin --seed 42
  run_nn gold-n1200-s42 --labels gold --train-size 1200 --min-steps 300 --drop-admin --seed 42

  # 5. 검증셋 통계 유의성(McNemar·부트스트랩) 및 CPU/int8 속도 자동 분석
  if [ -f "runs/gold-s42/result.json" ] && [ -f "runs/tfidf-gold-balanced/result.json" ]; then
    $PY train/evaluate_and_bench.py --run runs/gold-s42 --compare runs/tfidf-gold-balanced --split val --bench-cpu \
      > runs/eval_gold_vs_tfidf.json 2>&1 || true
  fi
  if [ -f "runs/gold-s42/result.json" ] && [ -f "runs/opus-s42/result.json" ]; then
    $PY train/evaluate_and_bench.py --run runs/gold-s42 --compare runs/opus-s42 --split val \
      > runs/eval_gold_vs_opus.json 2>&1 || true
  fi
  echo "== $(date '+%m-%d %H:%M') all done"
} >> runs/grid.log 2>&1
