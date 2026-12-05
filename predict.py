"""툴콜 채점기 실행 예시: 요청(과 이전 대화)을 넣으면 처음 불러야 할 도구를 고른다.

    pip install torch "transformers>=5" safetensors
    python predict.py "내일 부산 비 와?"
    python predict.py --context "회의 3시로 잡아줘" "그거 30분 늦춰줘"
    python predict.py --grade calendar_create "내일 오후 3시에 치과 예약 넣어줘"   # 채점: 이 도구 선택이 허용되는가

model/ 은 laya-ko(2nugu/laya-ko, Apache-2.0) 인코더를 사람 정답으로 미세조정한 가중치(fp16)다.
GitHub 파일 크기 제한(100MB) 때문에 큰 텐서는 행 단위 조각(::partNN)으로 나눠 두었고 여기서 다시 붙인다.
"""
import argparse, json, re
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

MODEL = Path(__file__).resolve().parent / "model"


def load(model_dir=MODEL):
    sd = {}
    for f in sorted(model_dir.glob("weights-*.safetensors")):
        sd.update(load_file(f))
    merged, parts = {}, {}
    for k, v in sd.items():
        m = re.fullmatch(r"(.+)::part(\d+)", k)
        if m:
            parts.setdefault(m[1], []).append((int(m[2]), v))
        else:
            merged[k] = v
    for k, ps in parts.items():
        merged[k] = torch.cat([v for _, v in sorted(ps, key=lambda x: x[0])], 0)
    enc = AutoModel.from_config(AutoConfig.from_pretrained(model_dir))
    enc.load_state_dict({k[8:]: v.float() for k, v in merged.items() if k.startswith("encoder.")}, strict=False)
    head = torch.nn.Linear(enc.config.hidden_size, merged["head.weight"].shape[0])
    head.load_state_dict({"weight": merged["head.weight"].float(), "bias": merged["head.bias"].float()})
    meta = json.load(open(model_dir / "grader.json", encoding="utf-8"))
    return enc.eval(), head.eval(), AutoTokenizer.from_pretrained(model_dir), meta


def encode(tok, context, request, max_len):
    """[CLS] 이전 대화(뒤쪽 우선) [SEP] 요청 [SEP] — 요청은 잘리지 않게 한다 (train/train.py 와 같음)."""
    req = tok.encode(request.strip(), add_special_tokens=False)
    ctx = tok.encode(context.strip(), add_special_tokens=False) if context and context.strip() else []
    if ctx and len(req) < max_len - 3:
        ids = [tok.cls_token_id] + ctx[-(max_len - 3 - len(req)):] + [tok.sep_token_id] + req + [tok.sep_token_id]
    else:
        ids = [tok.cls_token_id] + req[: max_len - 2] + [tok.sep_token_id]
    return torch.tensor([ids])


@torch.no_grad()
def probs(model, request, context=""):
    enc, head, tok, meta = model
    ids = encode(tok, context, request, meta["max_len"])
    h = enc(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[:, 0]  # pool=cls
    p = torch.softmax(head(h)[0] / meta["temperature"], -1)
    return dict(zip(meta["labels"], p.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--context", default="")
    ap.add_argument("--grade", metavar="TOOL", help="채점할 도구 이름: 확률이 tau 이상이면 허용")
    a = ap.parse_args()
    model = load()
    p = probs(model, a.request, a.context)
    top = sorted(p.items(), key=lambda x: -x[1])[:3]
    print("추천 도구:", top[0][0])
    for k, v in top:
        print(f"  {k:16s} {v:.3f}")
    if a.grade:
        tau = model[3]["tau"]
        print(f"채점 {a.grade}: {'허용' if p.get(a.grade, 0) >= tau else '기각'} (p={p.get(a.grade, 0):.3f}, tau={tau})")


if __name__ == "__main__":
    main()
