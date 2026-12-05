"""기준선: 글자 n-gram TF-IDF + 로지스틱 회귀 (CPU, 수 초).

학생 모델과 완전히 공정하게 비교하고 McNemar·부트스트랩 검정에 바로 넣을 수 있도록:
- --class-weight balanced|none 모두 지원
- --paired-h2 및 --drop-admin 동일 지원
- runs/<이름>/val_predictions.jsonl 과 result.json 을 학생 모델과 동일한 형식으로 저장

예:
    python train/baseline_tfidf.py --labels gold --class-weight balanced
    python train/baseline_tfidf.py --labels gold --class-weight none
    python train/baseline_tfidf.py --labels opus --class-weight balanced
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(p: Path):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def is_admin_row(r: dict) -> bool:
    if "is_admin" in r:
        return bool(r["is_admin"])
    rev, wb = r.get("reviewer"), r.get("written_by")
    return rev is not None and wb is not None and rev != wb


def text_of(r: dict, tag_request: bool = True) -> str:
    ctx = (r.get("context") or "").strip()
    req = r["request"].strip()
    if not ctx:
        return f"[요청] {req}" if tag_request else req
    return f"[문맥] {ctx}\n[요청] {req}" if tag_request else f"{ctx}\n{req}"


def dump_preds(path: Path, ev_rows: list, labels: list, clf_classes: list, probs: np.ndarray):
    cls_to_col = {c: i for i, c in enumerate(clf_classes)}
    with open(path, "w", encoding="utf-8") as f:
        for r, pr_vec in zip(ev_rows, probs):
            full_prob = np.zeros(len(labels), dtype=np.float64)
            for idx_l, c in enumerate(labels):
                if c in cls_to_col:
                    full_prob[idx_l] = pr_vec[cls_to_col[c]]
            pred_idx = int(np.argmax(full_prob))
            top3_idx = np.argsort(-full_prob)[:3]
            log_p = np.log(np.clip(full_prob, 1e-9, 1.0))
            f.write(json.dumps({
                "id": r["id"],
                "lang": r["lang"],
                "has_context": bool((r.get("context") or "").strip()),
                "request": r["request"],
                "gold": r["gold"],
                "gold_also_ok": r.get("gold_also_ok") or [],
                "opus": r.get("opus"),
                "pred": labels[pred_idx],
                "conf": round(float(full_prob[pred_idx]), 4),
                "top3": [[labels[int(j)], round(float(full_prob[int(j)]), 4)] for j in top3_idx],
                "logits": [round(float(x), 5) for x in log_p.tolist()],
            }, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--labels", choices=["gold", "opus"], default="gold")
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--paired-h2", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--drop-admin", action="store_true")
    ap.add_argument("--tag-request", action=argparse.BooleanOptionalAction, default=True,
                    help="문맥과 요청 앞에 [문맥]/[요청] 구분자 부착 (기본 켜짐)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--eval-test", action="store_true")
    a = ap.parse_args()

    d = Path(a.data)
    labels = json.load(open(d / "labels.json", encoding="utf-8"))
    raw_tr = read_jsonl(d / "train.jsonl")
    if a.paired_h2:
        tr = [r for r in raw_tr if r.get("gold") and r.get("opus")]
    else:
        tr = [r for r in raw_tr if r.get(a.labels)]
    if a.drop_admin:
        tr = [r for r in tr if not is_admin_row(r)]

    cw = "balanced" if a.class_weight == "balanced" else None
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True, min_df=2)
    X = vec.fit_transform([text_of(r, a.tag_request) for r in tr])
    clf = LogisticRegression(max_iter=3000, C=10, class_weight=cw).fit(X, [r[a.labels] for r in tr])

    run_name = a.name or f"tfidf-{a.labels}-{a.class_weight}" + ("-noadmin" if a.drop_admin else "")
    out_dir = ROOT / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out_dir / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    splits = ["val"] + (["test"] if a.eval_test else [])
    res = {"train_labels": a.labels, "class_weight": a.class_weight, "train_n": len(tr)}
    for s in splits:
        ev = [r for r in read_jsonl(d / f"{s}.jsonl") if r.get("gold")]
        if a.drop_admin and s == "val":
            ev = [r for r in ev if not is_admin_row(r)]
        probs = clf.predict_proba(vec.transform([text_of(r, a.tag_request) for r in ev]))
        pred = clf.classes_[np.argmax(probs, axis=-1)]
        y = [r["gold"] for r in ev]
        loose = [p == r["gold"] or p in (r.get("gold_also_ok") or []) for p, r in zip(pred, ev)]
        acc = round(float(accuracy_score(y, pred)), 4)
        lacc = round(sum(loose) / max(1, len(ev)), 4)
        mf1 = round(float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)), 4)
        res[f"{s}_n"] = len(ev)
        res[f"{s}_acc"] = acc
        res[f"{s}_loose_acc"] = lacc
        res[f"{s}_macro_f1"] = mf1
        dump_preds(out_dir / f"{s}_predictions.jsonl", ev, labels, list(clf.classes_), probs)

    json.dump(res, open(out_dir / "result.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
