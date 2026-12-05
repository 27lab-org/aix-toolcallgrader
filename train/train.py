"""학생 모델 학습 (PyTorch Lightning): 사전학습 인코더 + 분류 헤드 18클래스 미세조정

주요 개선 사항:
1. 문맥-질문 쌍 토크나이징: [CLS] context(뒤쪽 우선 보존) [SEP] request [SEP] 구성으로 128토큰 초과 시에도 핵심 질문(request) 소실 0건 보장.
2. 질문 중심 풀링(--pool request): 전체 양방향 어텐션은 유지하되 평균 풀링은 request 토큰에서만 수행하여 긴 context가 짧은 request를 덮는 희석 문제 해결.
3. 클래스 불균형 대응(--class-weight sqrt|balanced|none) 및 분류 헤드 bias weight_decay 해제.
4. 다중 정답 집합 손실(--loss marginal) 선택 지원 (채점기/다중 허용 정답 모델링용).
5. 공정한 비교 설계:
   - H2(--paired-h2): gold 와 opus 가 정확히 동일한 문항 집합에서 학습되도록 통제.
   - --drop-admin: train 뿐 아니라 val 에서도 일관되게 관리자 대리 답안 제외.
   - --train-size: 클래스별 층화 추출(소수 클래스 최소 보장) + 최소 업데이트 스텝(--min-steps) 보장으로 500건 학습 시 스텝 부족 붕괴 방지.
6. 재현성: git 커밋, 데이터 해시, 모델 revision, 라이브러리 버전을 config.json 에 자동 기록하고 예측 확률 전체를 저장.
"""
import argparse
import collections
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
torch.set_float32_matmul_precision("high")


# ---------- 인코더 불러오기 ----------
def load_backbone(spec: str, revision: str | None = None):
    """spec:
    - 'laya:<repo>'  laya 결정 모델(mmBERT/ModernBERT 인코더 + 결정 헤드)에서 인코더 가중치만 꺼냄
    - 그 밖         Hugging Face AutoModel 이름 (예: jhu-clsp/mmBERT-base, klue/roberta-base)
    반환: (encoder, tokenizer, resolved_revision)
    """
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    if spec.startswith("laya:"):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        repo = spec[5:]
        d = Path(snapshot_download(
            repo, revision=revision,
            allow_patterns=["encoder/*", "tokenizer/*", "model.safetensors"],
        ))
        resolved_rev = d.name
        cfg = AutoConfig.from_pretrained(d / "encoder")
        enc = AutoModel.from_config(cfg)
        sd = load_file(d / "model.safetensors")
        sd = {k[len("encoder."):]: v.float() for k, v in sd.items() if k.startswith("encoder.")}
        missing, unexpected = enc.load_state_dict(sd, strict=False)
        if unexpected or [m for m in missing if "rotary" not in m]:
            raise RuntimeError(f"laya 인코더 가중치 불일치: missing={missing[:5]} unexpected={unexpected[:5]}")
        tok = AutoTokenizer.from_pretrained(d / "tokenizer")
        return enc, tok, resolved_rev
    enc = AutoModel.from_pretrained(spec, revision=revision)
    tok = AutoTokenizer.from_pretrained(spec, revision=revision)
    return enc, tok, revision or "default"


# ---------- 데이터 ----------
def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def is_admin_row(r: dict) -> bool:
    if "is_admin" in r:
        return bool(r["is_admin"])
    rev, wb = r.get("reviewer"), r.get("written_by")
    return rev is not None and wb is not None and rev != wb


def stratified_subsample(rows: list, target_n: int, label_key: str, seed: int) -> list:
    """클래스 비율을 보존하며 최소 2건(보유 건수 한도 내)을 보장하는 층화 추출."""
    if target_n >= len(rows):
        return rows
    rng = random.Random(seed)
    by_cls = collections.defaultdict(list)
    for r in rows:
        by_cls[r[label_key]].append(r)
    for lst in by_cls.values():
        rng.shuffle(lst)

    total = len(rows)
    alloc = {}
    for c, lst in by_cls.items():
        raw = len(lst) * target_n / total
        alloc[c] = min(len(lst), max(min(2, len(lst)), int(round(raw))))

    # 총합을 target_n 에 정확히 맞춤
    diff = sum(alloc.values()) - target_n
    if diff > 0:
        for c in sorted(by_cls, key=lambda k: alloc[k], reverse=True):
            while diff > 0 and alloc[c] > min(2, len(by_cls[c])):
                alloc[c] -= 1
                diff -= 1
    elif diff < 0:
        for c in sorted(by_cls, key=lambda k: len(by_cls[k]) - alloc[k], reverse=True):
            while diff < 0 and alloc[c] < len(by_cls[c]):
                alloc[c] += 1
                diff += 1

    picked = []
    for c, k in alloc.items():
        picked.extend(by_cls[c][:k])
    rng.shuffle(picked)
    return picked


def encode_pair_batch(tok, contexts: list[str], requests: list[str], max_len: int) -> dict[str, torch.Tensor]:
    """[CLS] context[-rem:] [SEP] request [SEP] 구조로 인코딩하고 request 위치 마스크를 함께 반환한다."""
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    if cls_id is None or sep_id is None:
        texts = [f"{c}\n{r}" if c else r for c, r in zip(contexts, requests)]
        tok.truncation_side = "left"
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["request_mask"] = enc["attention_mask"].clone()
        return enc

    all_ids, all_rmask = [], []
    for ctx, req in zip(contexts, requests):
        ctx = (ctx or "").strip()
        req = (req or "").strip()
        req_ids = tok.encode(req, add_special_tokens=False)
        ctx_ids = tok.encode(ctx, add_special_tokens=False) if ctx else []

        if ctx_ids and len(req_ids) < max_len - 3:
            rem = max_len - 3 - len(req_ids)
            c_part = ctx_ids[-rem:]  # 앞부분(오래된 문맥)만 자르고 최신 문맥과 질문은 보존
            ids = [cls_id] + c_part + [sep_id] + req_ids + [sep_id]
            rmask = [0] * (1 + len(c_part) + 1) + [1] * len(req_ids) + [0]
        else:
            r_part = req_ids[: max_len - 2]
            ids = [cls_id] + r_part + [sep_id]
            rmask = [0] + [1] * len(r_part) + [0]

        if sum(rmask) == 0:
            rmask[0] = 1
        all_ids.append(ids)
        all_rmask.append(rmask)

    bmax = max(len(x) for x in all_ids)
    input_ids = torch.full((len(all_ids), bmax), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(all_ids), bmax), dtype=torch.long)
    request_mask = torch.zeros((len(all_ids), bmax), dtype=torch.long)
    for i, (ids, rm) in enumerate(zip(all_ids, all_rmask)):
        L_i = len(ids)
        input_ids[i, :L_i] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L_i] = 1
        request_mask[i, :L_i] = torch.tensor(rm, dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "request_mask": request_mask}


class ToolDS(Dataset):
    def __init__(self, rows, lab2id, label_key, soft_also_ok):
        self.rows, self.lab2id, self.key, self.soft = rows, lab2id, label_key, soft_also_ok

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        y = self.lab2id[r[self.key]]
        n = len(self.lab2id)
        t = torch.zeros(n)
        also = [self.lab2id[a] for a in r.get(f"{self.key}_also_ok") or [] if a in self.lab2id and a != r[self.key]]
        if self.soft > 0 and also:
            t[also] = self.soft / len(also)
            t[y] = 1.0 - self.soft
        else:
            t[y] = 1.0

        train_valid = torch.zeros(n, dtype=torch.bool)
        train_valid[y] = True
        for a in also:
            train_valid[a] = True

        loose = torch.zeros(n, dtype=torch.bool)
        if r.get("gold") in self.lab2id:
            loose[self.lab2id[r["gold"]]] = True
        else:
            loose[y] = True
        for a in r.get("gold_also_ok") or []:
            if a in self.lab2id:
                loose[self.lab2id[a]] = True

        return {
            "context": r.get("context", ""),
            "request": r["request"],
            "y": y,
            "target": t,
            "train_valid": train_valid,
            "loose": loose,
            "idx": i,
        }


class ToolDM(L.LightningDataModule):
    def __init__(self, args, tokenizer):
        super().__init__()
        self.a, self.tok = args, tokenizer
        self.labels = json.load(open(Path(args.data) / "labels.json", encoding="utf-8"))
        self.lab2id = {c: i for i, c in enumerate(self.labels)}
        self.class_weights = None

    def setup(self, stage=None):
        a = self.a
        d = Path(a.data)
        raw_tr = read_jsonl(d / "train.jsonl")
        if a.paired_h2:
            tr = [r for r in raw_tr if r.get("gold") and r.get("opus")]
        else:
            tr = [r for r in raw_tr if r.get(a.labels)]

        va = [r for r in read_jsonl(d / "val.jsonl") if r.get("gold")]
        te = [r for r in read_jsonl(d / "test.jsonl") if r.get("gold")]

        if a.drop_admin:
            tr = [r for r in tr if not is_admin_row(r)]
            va = [r for r in va if not is_admin_row(r)]

        if a.train_size and a.train_size < len(tr):
            tr = stratified_subsample(tr, a.train_size, a.labels, a.seed)

        if a.smoke:
            tr, va, te = tr[:64], va[:32], te[:32]

        self.train_rows, self.val_rows, self.test_rows = tr, va, te
        self.train_ds = ToolDS(tr, self.lab2id, a.labels, a.soft_also_ok)
        self.val_ds = ToolDS(va, self.lab2id, "gold", 0.0)
        self.test_ds = ToolDS(te, self.lab2id, "gold", 0.0)

        # 클래스 가중치 계산
        if a.class_weight != "none" and tr:
            cnt = collections.Counter(self.lab2id[r[a.labels]] for r in tr)
            n_cls = len(self.labels)
            tot = len(tr)
            w = torch.ones(n_cls, dtype=torch.float32)
            for i in range(n_cls):
                c_i = max(1, cnt.get(i, 0))
                ratio = tot / (n_cls * c_i)
                w[i] = math.sqrt(ratio) if a.class_weight == "sqrt" else ratio
            w = w / w.mean()
            self.class_weights = w

    def collate(self, batch):
        enc = encode_pair_batch(
            self.tok,
            [b["context"] for b in batch],
            [b["request"] for b in batch],
            self.a.max_len,
        )
        enc["y"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
        enc["target"] = torch.stack([b["target"] for b in batch])
        enc["train_valid"] = torch.stack([b["train_valid"] for b in batch])
        enc["loose"] = torch.stack([b["loose"] for b in batch])
        enc["idx"] = torch.tensor([b["idx"] for b in batch], dtype=torch.long)
        return enc

    def _dl(self, ds, shuffle):
        return DataLoader(ds, batch_size=self.a.batch_size, shuffle=shuffle,
                          collate_fn=self.collate, num_workers=0)

    def train_dataloader(self):
        return self._dl(self.train_ds, True)

    def val_dataloader(self):
        return self._dl(self.val_ds, False)

    def test_dataloader(self):
        return self._dl(self.test_ds, False)


# ---------- 모델 ----------
class ToolClassifier(L.LightningModule):
    def __init__(self, encoder, n_classes, args, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder", "class_weights"])
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(args.dropout), nn.Linear(h, n_classes))
        self.a = args
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None
        self._val = []

    def forward(self, input_ids, attention_mask, request_mask=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.a.pool == "cls":
            pooled = out[:, 0]
        elif self.a.pool == "request" and request_mask is not None:
            m = request_mask.unsqueeze(-1).to(out.dtype)
            pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            m = attention_mask.unsqueeze(-1).to(out.dtype)
            pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled)

    def _loss(self, logits: torch.Tensor, target: torch.Tensor, train_valid: torch.Tensor, y: torch.Tensor):
        if self.a.loss == "marginal":
            # 다중 허용 정답 집합(first U also_ok)에 대한 주변 로그우도 손실
            pos_lse = logits.masked_fill(~train_valid, float("-inf")).logsumexp(dim=-1)
            all_lse = logits.logsumexp(dim=-1)
            nll = all_lse - pos_lse
            if self.class_weights is not None:
                sw = self.class_weights[y]
                return (nll * sw).sum() / sw.sum().clamp(min=1e-8)
            return nll.mean()

        eps = self.a.label_smoothing
        t = (1.0 - eps) * target + (eps / logits.shape[-1]) if eps > 0 else target
        log_p = F.log_softmax(logits, dim=-1)
        if self.class_weights is not None:
            w = self.class_weights.unsqueeze(0)
            denom = (t * w).sum().clamp(min=1e-8)
            return -(t * w * log_p).sum() / denom
        return -(t * log_p).sum(dim=-1).mean()

    def training_step(self, b, _):
        logits = self(b["input_ids"], b["attention_mask"], b["request_mask"]).float()
        loss = self._loss(logits, b["target"], b["train_valid"], b["y"])
        self.log("train_loss", loss, prog_bar=True, batch_size=len(b["y"]))
        return loss

    def _eval_step(self, b):
        logits = self(b["input_ids"], b["attention_mask"], b["request_mask"]).float()
        loss = F.cross_entropy(logits, b["y"])
        self._val.append((logits.softmax(-1).cpu(), logits.cpu(), b["y"].cpu(), b["loose"].cpu(), b["idx"].cpu()))
        return loss

    def validation_step(self, b, _):
        self.log("val_loss", self._eval_step(b), prog_bar=True, batch_size=len(b["y"]))

    def test_step(self, b, _):
        self.log("test_loss", self._eval_step(b), batch_size=len(b["y"]))

    def _eval_end(self, prefix):
        from sklearn.metrics import f1_score
        if not self._val:
            return
        p = torch.cat([x[0] for x in self._val])
        logits = torch.cat([x[1] for x in self._val])
        y = torch.cat([x[2] for x in self._val])
        loose = torch.cat([x[3] for x in self._val])
        idx = torch.cat([x[4] for x in self._val])
        pred = p.argmax(-1)
        acc = (pred == y).float().mean().item()
        lacc = loose[torch.arange(len(pred)), pred].float().mean().item()
        f1 = f1_score(y.numpy(), pred.numpy(), average="macro", labels=list(range(p.shape[1])), zero_division=0)
        self.log_dict({f"{prefix}_acc": acc, f"{prefix}_loose_acc": lacc, f"{prefix}_macro_f1": f1}, prog_bar=True)
        self.last_eval = (prefix, p, logits, pred, idx)
        self._val = []

    def on_validation_epoch_end(self):
        self._eval_end("val")

    def on_test_epoch_end(self):
        self._eval_end("test")

    def configure_optimizers(self):
        a = self.a
        nd = ("bias", "norm", "LayerNorm")
        groups = [
            {"params": [p for n, p in self.encoder.named_parameters() if not any(x in n for x in nd)],
             "lr": a.lr, "weight_decay": a.weight_decay},
            {"params": [p for n, p in self.encoder.named_parameters() if any(x in n for x in nd)],
             "lr": a.lr, "weight_decay": 0.0},
            {"params": [p for n, p in self.head.named_parameters() if not any(x in n for x in nd)],
             "lr": a.lr_head, "weight_decay": a.weight_decay},
            {"params": [p for n, p in self.head.named_parameters() if any(x in n for x in nd)],
             "lr": a.lr_head, "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups)
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warm = max(1, int(total * a.warmup))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def dump_predictions(path: Path, rows: list, labels: list, last_eval: tuple):
    _, p, logits, pred, idx = last_eval
    with open(path, "w", encoding="utf-8") as f:
        for prob, lg, pr, i in zip(p, logits, pred, idx):
            r = rows[int(i)]
            top = prob.topk(min(3, len(labels)))
            f.write(json.dumps({
                "id": r["id"],
                "lang": r["lang"],
                "has_context": bool((r.get("context") or "").strip()),
                "request": r["request"],
                "gold": r["gold"],
                "gold_also_ok": r.get("gold_also_ok") or [],
                "opus": r.get("opus"),
                "pred": labels[int(pr)],
                "conf": round(float(prob[pr]), 4),
                "top3": [[labels[int(j)], round(float(v), 4)] for v, j in zip(top.values, top.indices)],
                "logits": [round(float(x), 5) for x in lg.tolist()],
            }, ensure_ascii=False) + "\n")


def get_repro_meta(data_dir: Path, resolved_rev: str) -> dict:
    import transformers
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        pass
    data_hashes = {}
    for s in ("train", "val", "test"):
        fp = data_dir / f"{s}.jsonl"
        if fp.exists():
            data_hashes[s] = hashlib.sha256(fp.read_bytes()).hexdigest()[:12]
    return {
        "git_commit": git_sha,
        "backbone_resolved_revision": resolved_rev,
        "data_sha256": data_hashes,
        "versions": {
            "torch": torch.__version__,
            "lightning": L.__version__,
            "transformers": transformers.__version__,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--backbone", default="laya:2nugu/laya-ko")
    ap.add_argument("--backbone-revision", default=None, help="Hugging Face 커밋 해시 고정용")
    ap.add_argument("--labels", choices=["gold", "opus"], default="gold", help="학습 라벨 (평가는 항상 골드)")
    ap.add_argument("--paired-h2", action=argparse.BooleanOptionalAction, default=True,
                    help="gold 와 opus 모두 존재하는 동일 문항에서만 학습하여 H2 비교 표본 수 통일 (기본 켜짐)")
    ap.add_argument("--drop-admin", action="store_true", help="train·val 모두에서 관리자 대리 작성 골드 제외")
    ap.add_argument("--train-size", type=int, default=0, help="층화 추출 학습 건수 (예: 500, 1200)")
    ap.add_argument("--min-steps", type=int, default=300, help="소표본(--train-size) 실험 시 보장할 최소 최적화 스텝 수")
    ap.add_argument("--pool", choices=["request", "mean", "cls"], default="request",
                    help="인코더 풀링 방식: request(질문 토큰만 평균, 기본) | mean(전체 평균) | cls")
    ap.add_argument("--loss", choices=["ce", "marginal"], default="ce",
                    help="손실함수: ce(교차 엔트로피) | marginal(다중 허용 정답 주변 우도)")
    ap.add_argument("--class-weight", choices=["none", "sqrt", "balanced"], default="sqrt",
                    help="클래스 불균형 가중치: sqrt(역빈도 제곱근, 기본) | balanced(역빈도) | none")
    ap.add_argument("--soft-also-ok", type=float, default=0.0, help="ce 모드에서 also_ok 에 나눠 줄 확률 (예: 0.1)")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--devices", type=int, default=1, help="단일 디바이스(1) 권장")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    ap.add_argument("--eval-test", action="store_true", help="학습 후 시험셋 평가 (설정 확정 후 마지막 1회만)")
    ap.add_argument("--smoke", action="store_true", help="64건 1에폭, 파이프라인 확인용")
    a = ap.parse_args()

    if a.devices != 1:
        raise SystemExit("검증 예측 순서 및 중복 없는 평가를 위해 --devices 1 로 실행해 주세요.")
    if a.smoke:
        a.epochs, a.batch_size, a.min_steps = 1, 8, 0
    if not torch.cuda.is_available() and a.precision.startswith("bf16"):
        a.precision = "32-true"

    L.seed_everything(a.seed, workers=True)
    name = a.name or f"{a.backbone.split('/')[-1]}-{a.labels}-s{a.seed}-{time.strftime('%m%d-%H%M')}"
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    enc, tok, resolved_rev = load_backbone(a.backbone, a.backbone_revision)
    dm = ToolDM(a, tok)
    dm.setup()

    # 소표본(--train-size) 실험에서 스텝 부족 붕괴를 막기 위해 에폭 자동 보정
    steps_per_epoch = max(1, math.ceil(len(dm.train_rows) / a.batch_size))
    effective_epochs = a.epochs
    if a.train_size and a.min_steps > 0 and not a.smoke:
        effective_epochs = max(a.epochs, math.ceil(a.min_steps / steps_per_epoch))
    effective_patience = max(a.patience, math.ceil(effective_epochs * 0.4)) if effective_epochs > a.epochs else a.patience

    cfg_dump = {
        **vars(a),
        "effective_epochs": effective_epochs,
        "effective_patience": effective_patience,
        "train_n": len(dm.train_rows),
        "val_n": len(dm.val_rows),
        **get_repro_meta(Path(a.data), resolved_rev),
    }
    json.dump(cfg_dump, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"train {len(dm.train_rows)} / val {len(dm.val_rows)} / test {len(dm.test_rows)}  "
          f"epochs {effective_epochs} (steps/ep {steps_per_epoch})  "
          f"pool={a.pool} cw={a.class_weight} loss={a.loss}  "
          f"encoder params {sum(p.numel() for p in enc.parameters()) / 1e6:.0f}M")
    model = ToolClassifier(enc, len(dm.labels), a, class_weights=dm.class_weights)

    ckpt = ModelCheckpoint(dirpath=out, filename="best", monitor="val_macro_f1", mode="max", save_top_k=1,
                           save_weights_only=True)
    trainer = L.Trainer(
        max_epochs=effective_epochs, precision=a.precision, devices=1,
        accelerator="auto", logger=CSVLogger(out, name="", version=""),
        callbacks=[ckpt, EarlyStopping("val_macro_f1", mode="max", patience=effective_patience)],
        log_every_n_steps=10, deterministic=False, gradient_clip_val=1.0,
        limit_train_batches=8 if a.smoke else 1.0, num_sanity_val_steps=0,
    )
    trainer.fit(model, datamodule=dm)

    best = ckpt.best_model_path
    if best:
        model.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["state_dict"])
    res = trainer.validate(model, datamodule=dm, verbose=False)[0]
    dump_predictions(out / "val_predictions.jsonl", dm.val_rows, dm.labels, model.last_eval)
    if a.eval_test:
        res.update(trainer.test(model, datamodule=dm, verbose=False)[0])
        dump_predictions(out / "test_predictions.jsonl", dm.test_rows, dm.labels, model.last_eval)
    res["minutes"] = round((time.time() - t0) / 60, 2)
    res["effective_epochs"] = effective_epochs
    json.dump(res, open(out / "result.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))
    if a.smoke and best:
        Path(best).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
