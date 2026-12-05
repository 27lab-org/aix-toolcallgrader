"""학습 전 laya-ko vs 미세조정 모델 비교 (val, 사람 정답, 관리자 답 제외).

학습 전 모델에는 우리 18클래스 헤드가 없으므로, 인코더를 얼린 채 CLS 벡터만 뽑아
로지스틱 회귀 헤드만 학습한다(linear probe). 인코더까지 학습한 것과의 차이 = 미세조정 효과.

    python results/base_vs_finetuned.py --data data   # data/train.jsonl, val.jsonl, labels.json 필요 (저장소에 없음)
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "train"))
import predict as P  # noqa: E402
import train as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data"))
a = ap.parse_args()
D = Path(a.data)
labels = json.load(open(D / "labels.json"))
rows = lambda s: [r for r in T.read_jsonl(D / f"{s}.jsonl") if r.get("gold") and not T.is_admin_row(r)]
tr, va = rows("train"), rows("val")
dev = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def cls_feats(enc, tok, rs):
    enc = enc.to(dev).eval()
    out = []
    for r in rs:
        ids = P.encode(tok, r.get("context", ""), r["request"], 128).to(dev)
        out.append(enc(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0, 0].float().cpu().numpy())
    return np.stack(out)


def score(y, p):
    return accuracy_score(y, p), f1_score(y, p, labels=sorted(set(y)), average="macro")


yt, yv = [r["gold"] for r in tr], [r["gold"] for r in va]
enc, tok, rev = T.load_backbone("laya:2nugu/laya-ko", "b68ecaf6ff6d1e8a5b60aa20c4e07a61cd4cb2e0")
Xt, Xv = cls_feats(enc, tok, tr), cls_feats(enc, tok, va)
clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(Xt, yt)
res = {"base_frozen_probe": score(yv, clf.predict(Xv))}

m = P.load()
pv = [max(p, key=p.get) for p in (P.probs(m, r["request"], r.get("context", "")) for r in va)]
res["finetuned_model_dir"] = score(yv, pv)
print(f"train {len(tr)}  val {len(va)}")
for k, (acc, f1) in res.items():
    print(f"{k:22s} acc {acc:.3f}  macro-F1 {f1:.3f}")
json.dump({k: {"acc": v[0], "macro_f1": v[1]} for k, v in res.items()}, open(ROOT / "results/base_vs_finetuned.json", "w"), indent=1)
