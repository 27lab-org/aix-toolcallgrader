# E2·E3 학생 모델 학습 및 평가 파이프라인

사전학습 인코더(`laya-ko` / ModernBERT 등)에 분류 헤드(18클래스)를 붙여 미세조정하고, 공정한 TF-IDF 기준선·프런티어 제로샷 기준선·CPU 추론 속도/int8 양자화·통계 유의성 검정을 수행한다.
수업 연결: Lightning(9주), BERT 분류(10주), 전이학습(11주).

## 준비

```bash
python -m venv .venv
.venv/bin/python -m pip install torch
.venv/bin/python -m pip install -r train/requirements.txt
```

## 1. 데이터 내보내기 및 검수 집계 복구 (`prepare_data.py`)

```bash
python train/prepare_data.py --gold-dir <검수 결과 폴더>
```

- `review-log-v1.jsonl`이 있으면 3인 공통 검수 문항(122건) 다수결을 재계산해 기존에 유실된 골드 24건을 복구한다.
- `testset-human-v1.jsonl`이 있으면 보류(`hold=true`) 표를 배제하고 `also_ok` 2인 이상 합의를 복원하며, 관리자 대리 투표 유무에 따른 다수결 변동을 `data/summary.md`에 감사 기록한다(`--test-admin-policy drop|keep`, 기본 `drop`).
- `holdout` 53건에 사람 다수결 라벨이 존재하면 자동으로 `test` 분할로 통합하여 18개 클래스 전체 시험셋을 구성한다.
- `dataset/v1_v2_relabel.json`을 통해 v1의 알람·반복 알림 7건을 `gold`·`opus` 양쪽 모두 `cronjob`으로 일관 보정하고, `train` 내 `val`/`test` 쌍둥이 템플릿 누수 문장을 자동 제외한다.

## 2. 기준선 (`baseline_tfidf.py`, CPU 수 초)

```bash
python train/baseline_tfidf.py --labels gold --class-weight balanced --drop-admin
python train/baseline_tfidf.py --labels gold --class-weight none     --drop-admin
python train/baseline_tfidf.py --labels opus --class-weight balanced --drop-admin
```

- `runs/tfidf-*/val_predictions.jsonl`을 학생 모델과 동일한 형식으로 저장하므로 곧바로 쌍체 통계 검정에 넣을 수 있다.

## 3. 학생 모델 학습 (`train.py`)

```bash
# 파이프라인 확인 (64건 스모크 테스트)
python train/train.py --smoke

# 본 학습: 질문 토큰 중심 풀링(--pool request) + 역빈도 제곱근 가중치(--class-weight sqrt)
python train/train.py --backbone laya:2nugu/laya-ko --labels gold --drop-admin --seed 42

# H2 비교: 동일 문항 집합(--paired-h2 기본 켜짐)에서 Opus 라벨로 학습
python train/train.py --backbone laya:2nugu/laya-ko --labels opus --drop-admin --seed 42

# 채점기용 다중 허용 정답 손실(marginal log-likelihood)
python train/train.py --backbone laya:2nugu/laya-ko --labels gold --loss marginal --drop-admin --seed 42

# 층화 추출 + 최소 300스텝 보장 데이터 효율 실험
python train/train.py --labels gold --train-size 500 --min-steps 300 --drop-admin --seed 42
```

- 입력: `[CLS] 이전 대화(최신 우선 보존) [SEP] 요청 [SEP]`, 최대 128토큰에서도 `요청` 문장이 잘리지 않도록 보장.
- 전체 실험 묶음 실행: `bash train/run_grid.sh`
- `--eval-test`는 검증셋 분석으로 최종 설정을 확정한 뒤 **마지막에 단 한 번만** 실행한다.

## 4. 통계 검정 · 세부 분석 · CPU 속도/int8 벤치마크 (`evaluate_and_bench.py`)

```bash
# 두 모델 McNemar 정확 검정 + 10,000회 쌍체 부트스트랩 95% 신뢰구간 + CPU 단건 지연시간/int8 양자화 측정
python train/evaluate_and_bench.py --run runs/gold-s42 --compare runs/tfidf-gold-balanced --split val --bench-cpu

# 프런티어 제로샷 기준선 (H1 검증용)
python train/frontier_baseline.py --provider anthropic --model claude-sonnet-4-5 --split val --drop-admin
python train/evaluate_and_bench.py --run runs/gold-s42 --compare runs/frontier-claude-sonnet-4-5 --split val
```
