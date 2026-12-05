"""통계 유의성 검정 · 세부 오류 분석 · 채점기(Grader)/계단식(H5) 지표 · CPU 속도/int8 양자화 벤치마크

사용 예:
    # 1. 단일 실행 상세 분석 (클래스별 F1, 언어별, 맥락별, 보정 오차 ECE, Grader 오탐/누락, H5 계단식)
    python train/evaluate_and_bench.py --run runs/gold-s42 --split val

    # 2. 두 모델 통계 검정 (정확한 이항 McNemar 검정 + 10,000회 쌍체 부트스트랩 95% 신뢰구간)
    python train/evaluate_and_bench.py --run runs/gold-s42 --compare runs/tfidf-gold-balanced --split val

    # 3. 개별 검수자(A/B/C) 대비 Cohen's kappa (다수결 상한 착시 배제)
    python train/evaluate_and_bench.py --run runs/gold-s42 --split test --human-votes ../aix-review-export-20261124/testset-human-v1.jsonl

    # 4. CPU 단건(batch=1) 추론 지연시간(목표 <= 200ms) 및 동적 int8 양자화 정확도·속도 비교
    python train/evaluate_and_bench.py --run runs/gold-s42 --split val --bench-cpu
"""
import argparse
import collections
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
V1_CLASSES = {"weather", "calendar_list", "calendar_create", "web_search", "map_search", "fx", "mail_read", "none"}


def read_jsonl(p: Path):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_enriched_preds(pred_path: Path, data_path: Path) -> list[dict]:
    preds = read_jsonl(pred_path)
    meta = {r["id"]: r for r in read_jsonl(data_path)} if data_path.exists() else {}
    out = []
    for p in preds:
        m = meta.get(p["id"], {})
        r = dict(p)
        if "gold_also_ok" not in r:
            r["gold_also_ok"] = m.get("gold_also_ok") or []
        if "opus" not in r:
            r["opus"] = m.get("opus")
        if "has_context" not in r:
            r["has_context"] = bool((m.get("context") or "").strip())
        out.append(r)
    return sorted(out, key=lambda x: x["id"])


def exact_mcnemar_pvalue(b_only: int, a_only: int) -> float:
    """불일치 쌍 (n01, n10)에 대한 정확한 양측 이항 McNemar p-value (scipy 불필요)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap(y: list[str], loose_sets: list[set], pred_a: list[str], pred_b: list[str],
                     labels: list[str], n_boot: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    y_arr = np.array(y)
    pa_arr = np.array(pred_a)
    pb_arr = np.array(pred_b)
    ca = np.array([p == g for p, g in zip(pred_a, y)], dtype=np.float64)
    cb = np.array([p == g for p, g in zip(pred_b, y)], dtype=np.float64)
    la = np.array([p in s for p, s in zip(pred_a, loose_sets)], dtype=np.float64)
    lb = np.array([p in s for p, s in zip(pred_b, loose_sets)], dtype=np.float64)

    d_acc = np.empty(n_boot, dtype=np.float64)
    d_lacc = np.empty(n_boot, dtype=np.float64)
    d_f1 = np.empty(n_boot, dtype=np.float64)

    # 빠른 매크로 F1 벡터화 계산을 위해 정수 인덱스 변환
    l2i = {c: i for i, c in enumerate(labels)}
    C = len(labels)
    yi = np.array([l2i[g] for g in y_arr], dtype=np.int64)
    pai = np.array([l2i[p] for p in pa_arr], dtype=np.int64)
    pbi = np.array([l2i[p] for p in pb_arr], dtype=np.int64)

    def fast_macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
        tp = np.bincount(yt[yt == yp], minlength=C).astype(np.float64)
        fp_tp = np.bincount(yp, minlength=C).astype(np.float64)
        fn_tp = np.bincount(yt, minlength=C).astype(np.float64)
        denom = fp_tp + fn_tp
        f1s = np.where(denom > 0, 2.0 * tp / denom, 0.0)
        return float(f1s.mean())

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d_acc[b] = ca[idx].mean() - cb[idx].mean()
        d_lacc[b] = la[idx].mean() - lb[idx].mean()
        d_f1[b] = fast_macro_f1(yi[idx], pai[idx]) - fast_macro_f1(yi[idx], pbi[idx])

    def summarize(diffs: np.ndarray, obs: float) -> dict:
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p_pos = np.mean(diffs <= 0)
        p_neg = np.mean(diffs >= 0)
        pval = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        return {"diff": round(obs, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_boot": round(pval, 4)}

    return {
        "acc": summarize(d_acc, float(ca.mean() - cb.mean())),
        "loose_acc": summarize(d_lacc, float(la.mean() - lb.mean())),
        "macro_f1": summarize(d_f1, fast_macro_f1(yi, pai) - fast_macro_f1(yi, pbi)),
    }


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def compute_ece(confs: np.ndarray, corrects: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if np.any(m):
            ece += (m.sum() / n) * abs(float(corrects[m].mean()) - float(confs[m].mean()))
    return round(ece, 4)


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.3, 3.0, 55):
        p = softmax_np(logits, float(t))
        nll = -np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-9, 1.0)).mean()
        if nll < best_nll:
            best_nll, best_t = float(nll), float(t)
    return round(best_t, 3)


def grader_and_cascade_metrics(rows: list[dict], labels: list[str]) -> dict:
    """채점기(Grader) 관점의 오탐/누락 및 H5 계단식 넘김(불확실성 기준) 시뮬레이션."""
    if not rows or "logits" not in rows[0]:
        return {}
    l2i = {c: i for i, c in enumerate(labels)}
    logits = np.array([r["logits"] for r in rows], dtype=np.float64)
    y_idx = np.array([l2i[r["gold"]] for r in rows], dtype=np.int64)
    temp = fit_temperature(logits, y_idx)
    probs = softmax_np(logits, temp)
    raw_probs = softmax_np(logits, 1.0)

    pred_idx = probs.argmax(axis=-1)
    strict_ok = (pred_idx == y_idx).astype(np.float64)
    ece_raw = compute_ece(raw_probs.max(axis=-1), strict_ok)
    ece_cal = compute_ece(probs.max(axis=-1), strict_ok)

    # 1) 채점기(Grader) 집합 판정 평가:
    #    - 허용 보조 정답(also_ok)에 대한 거짓 기각률(False Reject): top-1 argmax 만 쓰면 100% 기각되나,
    #      보정 확률 임계값(p >= tau, 예: 0.15) 집합 판정기에서는 수용 가능.
    also_total, also_accepted_tau = 0, 0
    neg_total, neg_false_accept = 0, 0
    tau = 0.15
    for i, r in enumerate(rows):
        valid_set = {r["gold"], *(r.get("gold_also_ok") or [])}
        for a in r.get("gold_also_ok") or []:
            if a in l2i and a != r["gold"]:
                also_total += 1
                if probs[i, l2i[a]] >= tau:
                    also_accepted_tau += 1
        for c_name, c_idx in l2i.items():
            if c_name not in valid_set:
                neg_total += 1
                if probs[i, c_idx] >= tau:
                    neg_false_accept += 1

    # 2) H5 계단식 넘김(Cascade): Top-2 누적 확률(다중 정답 모호성 보호) vs 엔트로피 기반 선택적 정확도
    loose_ok = np.array([
        labels[int(pred_idx[i])] in {r["gold"], *(r.get("gold_also_ok") or [])}
        for i, r in enumerate(rows)
    ], dtype=np.float64)
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=-1)
    order = np.argsort(ent)  # 엔트로피 낮은(확신 높은) 순

    cascade = {}
    n = len(rows)
    for defer_pct in (0, 10, 20, 30):
        keep_n = max(1, int(round(n * (1.0 - defer_pct / 100.0))))
        kept = order[:keep_n]
        # 넘긴 건을 프런티어(가정 정확도 95% 및 오라클 100%)가 처리했을 때의 시스템 전체 loose_acc
        kept_acc = float(loose_ok[kept].mean())
        sys_oracle = (loose_ok[kept].sum() + (n - keep_n) * 1.0) / n
        sys_f95 = (loose_ok[kept].sum() + (n - keep_n) * 0.95) / n
        cascade[f"defer_{defer_pct}pct"] = {
            "student_kept_loose_acc": round(kept_acc, 4),
            "system_loose_acc_if_frontier95": round(float(sys_f95), 4),
            "system_loose_acc_oracle": round(float(sys_oracle), 4),
        }

    return {
        "best_temperature": temp,
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "grader_set_threshold_0.15": {
            "also_ok_count": also_total,
            "also_ok_false_reject_rate_argmax": 1.0 if also_total else None,
            "also_ok_false_reject_rate_set": round(1.0 - also_accepted_tau / also_total, 4) if also_total else None,
            "invalid_tool_false_accept_rate": round(neg_false_accept / max(1, neg_total), 4),
        },
        "h5_entropy_cascade": cascade,
    }


def benchmark_cpu(run_dir: Path, data_dir: Path, split: str) -> dict:
    """저장된 best.ckpt 로 CPU 단건(batch=1) 지연시간과 동적 int8 양자화 성능·속도를 측정한다."""
    import torch
    from train import ToolClassifier, encode_pair_batch, load_backbone

    cfg = json.load(open(run_dir / "config.json", encoding="utf-8"))
    ckpt_path = run_dir / "best.ckpt"
    if not ckpt_path.exists():
        return {"error": f"{ckpt_path} 파일이 없습니다."}

    labels = json.load(open(data_dir / "labels.json", encoding="utf-8"))
    l2i = {c: i for i, c in enumerate(labels)}
    ev_rows = [r for r in read_jsonl(data_dir / f"{split}.jsonl") if r.get("gold")]
    if cfg.get("drop_admin"):
        ev_rows = [r for r in ev_rows if not r.get("is_admin")]

    class DummyArgs:
        def __init__(self, d):
            self.__dict__.update(d)
            self.pool = d.get("pool", "mean")
            self.dropout = d.get("dropout", 0.1)
            self.loss = d.get("loss", "ce")
            self.label_smoothing = d.get("label_smoothing", 0.0)

    a = DummyArgs(cfg)
    enc, tok, _ = load_backbone(cfg["backbone"], cfg.get("backbone_revision"))
    model = ToolClassifier(enc, len(labels), a)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    # class_weights 버퍼 호환 처리
    sd_clean = {k: v for k, v in sd.items() if k != "class_weights"}
    model.load_state_dict(sd_clean, strict=False)
    model.eval().cpu()

    def eval_and_time(m):
        latencies_ms = []
        preds = []
        with torch.inference_mode():
            # 워밍업 5회
            for r in ev_rows[:5]:
                b = encode_pair_batch(tok, [r.get("context", "")], [r["request"]], cfg.get("max_len", 128))
                _ = m(b["input_ids"], b["attention_mask"], b["request_mask"])
            for r in ev_rows:
                t0 = time.perf_counter()
                b = encode_pair_batch(tok, [r.get("context", "")], [r["request"]], cfg.get("max_len", 128))
                lg = m(b["input_ids"], b["attention_mask"], b["request_mask"])
                pr = int(lg.argmax(dim=-1).item())
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                preds.append(labels[pr])
        y = [r["gold"] for r in ev_rows]
        lat = np.array(latencies_ms)
        return {
            "acc": round(float(accuracy_score(y, preds)), 4),
            "macro_f1": round(float(f1_score(y, preds, average="macro", labels=labels, zero_division=0)), 4),
            "mean_ms": round(float(lat.mean()), 2),
            "p50_ms": round(float(np.percentile(lat, 50)), 2),
            "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "meets_200ms_goal": bool(np.percentile(lat, 95) <= 200.0),
        }

    fp32_res = eval_and_time(model)
    q_model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    int8_res = eval_and_time(q_model)
    return {"fp32": fp32_res, "int8_dynamic": int8_res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="분석할 run 폴더 (예: runs/gold-s42)")
    ap.add_argument("--compare", default=None, help="비교 대상 run 폴더 (예: runs/tfidf-gold-balanced)")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--human-votes", default=None, help="개별 검수자 kappa 비교용 testset-human-v1.jsonl 경로")
    ap.add_argument("--bench-cpu", action="store_true", help="CPU 단건 속도 및 int8 양자화 벤치마크 실행")
    ap.add_argument("--out", default=None, help="결과 마크다운/JSON 저장 경로")
    a = ap.parse_args()

    data_dir = Path(a.data)
    labels = json.load(open(data_dir / "labels.json", encoding="utf-8"))
    run_a = Path(a.run)
    rows_a = load_enriched_preds(run_a / f"{a.split}_predictions.jsonl", data_dir / f"{a.split}.jsonl")

    y = [r["gold"] for r in rows_a]
    pa = [r["pred"] for r in rows_a]
    loose_sets = [{r["gold"], *(r.get("gold_also_ok") or [])} for r in rows_a]

    v1_list = [c for c in labels if c in V1_CLASSES]
    v2_list = [c for c in labels if c not in V1_CLASSES]
    prec, rec, f1s, sup = precision_recall_fscore_support(y, pa, labels=labels, zero_division=0)

    # 혼동 상위 쌍
    conf_pairs = collections.Counter((g, p) for g, p in zip(y, pa) if g != p)

    # 언어별·맥락별·Opus 불일치 문항별 점수
    by_lang = {}
    for lg in sorted({r["lang"] for r in rows_a}):
        sub = [r for r in rows_a if r["lang"] == lg]
        by_lang[lg] = {
            "n": len(sub),
            "acc": round(sum(r["pred"] == r["gold"] for r in sub) / len(sub), 4),
            "loose_acc": round(sum(r["pred"] in {r["gold"], *r["gold_also_ok"]} for r in sub) / len(sub), 4),
        }
    by_ctx = {}
    for has_c in (False, True):
        sub = [r for r in rows_a if bool(r["has_context"]) == has_c]
        if sub:
            by_ctx["has_context" if has_c else "no_context"] = {
                "n": len(sub),
                "acc": round(sum(r["pred"] == r["gold"] for r in sub) / len(sub), 4),
            }

    disc_opus = [r for r in rows_a if r.get("opus") and r["opus"] != r["gold"]]
    h2_sub = {
        "n_gold_neq_opus": len(disc_opus),
        "student_matches_gold": sum(r["pred"] == r["gold"] for r in disc_opus),
        "student_matches_opus": sum(r["pred"] == r["opus"] for r in disc_opus),
    } if disc_opus else None

    kappa_info = {"vs_majority_gold": round(float(cohen_kappa_score(y, pa, labels=labels)), 4)}
    if a.human_votes and Path(a.human_votes).exists():
        hv = {x["id"]: x.get("labels") or {} for x in read_jsonl(Path(a.human_votes))}
        per_rater_k = {}
        for slot in ("A", "B", "C"):
            ry, rp = [], []
            for r in rows_a:
                d = hv.get(r["id"], {}).get(slot)
                if d and not d.get("hold") and d.get("first") in labels:
                    ry.append(d["first"])
                    rp.append(r["pred"])
            if len(ry) >= 10:
                per_rater_k[slot] = round(float(cohen_kappa_score(ry, rp, labels=labels)), 4)
        if per_rater_k:
            kappa_info["vs_individual_raters"] = per_rater_k
            kappa_info["mean_vs_individual_rater"] = round(sum(per_rater_k.values()) / len(per_rater_k), 4)

    report = {
        "run": run_a.name,
        "split": a.split,
        "n": len(rows_a),
        "acc": round(float(accuracy_score(y, pa)), 4),
        "loose_acc": round(sum(p in s for p, s in zip(pa, loose_sets)) / len(rows_a), 4),
        "macro_f1_all18": round(float(f1_score(y, pa, average="macro", labels=labels, zero_division=0)), 4),
        "macro_f1_v1_8cls": round(float(np.mean([f1s[labels.index(c)] for c in v1_list])), 4),
        "macro_f1_v2_10cls": round(float(np.mean([f1s[labels.index(c)] for c in v2_list])), 4),
        "cohen_kappa": kappa_info,
        "by_lang": by_lang,
        "by_context": by_ctx,
        "discordant_gold_vs_opus": h2_sub,
        "per_class": {
            c: {"support": int(sup[i]), "prec": round(float(prec[i]), 3),
                "rec": round(float(rec[i]), 3), "f1": round(float(f1s[i]), 3)}
            for i, c in enumerate(labels)
        },
        "top_confusions": [{"gold": g, "pred": p, "count": cnt} for (g, p), cnt in conf_pairs.most_common(12)],
        "grader_and_calibration": grader_and_cascade_metrics(rows_a, labels),
    }

    if a.compare:
        run_b = Path(a.compare)
        rows_b = load_enriched_preds(run_b / f"{a.split}_predictions.jsonl", data_dir / f"{a.split}.jsonl")
        map_b = {r["id"]: r for r in rows_b}
        common = [r for r in rows_a if r["id"] in map_b]
        yb = [r["gold"] for r in common]
        pa_c = [r["pred"] for r in common]
        pb_c = [map_b[r["id"]]["pred"] for r in common]
        ls_c = [{r["gold"], *(r.get("gold_also_ok") or [])} for r in common]

        a_only_strict = sum((x == g) and (z != g) for x, z, g in zip(pa_c, pb_c, yb))
        b_only_strict = sum((x != g) and (z == g) for x, z, g in zip(pa_c, pb_c, yb))
        a_only_loose = sum((x in s) and (z not in s) for x, z, s in zip(pa_c, pb_c, ls_c))
        b_only_loose = sum((x not in s) and (z in s) for x, z, s in zip(pa_c, pb_c, ls_c))

        report["comparison"] = {
            "run_a": run_a.name,
            "run_b": run_b.name,
            "n_paired": len(common),
            "mcnemar_strict": {
                "a_right_b_wrong": a_only_strict,
                "a_wrong_b_right": b_only_strict,
                "p_exact": round(exact_mcnemar_pvalue(b_only_strict, a_only_strict), 4),
            },
            "mcnemar_loose": {
                "a_right_b_wrong": a_only_loose,
                "a_wrong_b_right": b_only_loose,
                "p_exact": round(exact_mcnemar_pvalue(b_only_loose, a_only_loose), 4),
            },
            "paired_bootstrap_10k": paired_bootstrap(yb, ls_c, pa_c, pb_c, labels),
        }

    if a.bench_cpu:
        report["cpu_benchmark"] = benchmark_cpu(run_a, data_dir, a.split)

    out_json = json.dumps(report, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).write_text(out_json + "\n", encoding="utf-8")
    else:
        default_out = run_a / f"analysis_{a.split}.json"
        default_out.write_text(out_json + "\n", encoding="utf-8")
    print(out_json)


if __name__ == "__main__":
    main()
