"""AIX 최종 시험 1회 (2026-12-04, laya-ko 유지, 새 학습 없음).
통합 시험셋 = 기존 test 중 다수결 있는 237 + 관리자 1인 블라인드 holdout 53. 원본 test/holdout 은 안 바꿈.
온도 T 와 채점기 τ 는 각 모델의 val 에서만 정하고 시험셋에는 고정값으로 적용한다.
사용: HF_HUB_OFFLINE=1 python results/final_eval.py  (데이터·체크포인트는 저장소에 없음, 경로는 기록용)
"""
import argparse, collections, importlib.util, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/final-20261204"
D = ROOT / "data"
HOLDOUT = D / "holdout-labeled.jsonl"
HUMAN = D / "testset-human-v1.jsonl"
OLD_CODE = ROOT / "train/train_v1.py"
sys.path.insert(0, str(ROOT / "train"))
import train as NT  # noqa: E402
from evaluate_and_bench import fit_temperature, softmax_np, exact_mcnemar_pvalue  # noqa: E402

spec = importlib.util.spec_from_file_location("oldtrain", OLD_CODE)
OT = importlib.util.module_from_spec(spec); spec.loader.exec_module(OT)

rd = NT.read_jsonl
labels = json.load(open(D / "labels.json"))
l2i = {c: i for i, c in enumerate(labels)}
TAUS = np.round(np.arange(0.01, 0.51, 0.01), 2)


# ---------- 1. 통합 시험셋 (새 파일) ----------
def build_merged():
    p = D / "test_merged_20261204.jsonl"
    te = [dict(r, source="test") for r in rd(D / "test.jsonl") if r.get("gold")]
    ho = [dict(r, source="holdout", orig_split="holdout", is_admin=False, gold_also_ok=[]) for r in rd(HOLDOUT)]
    assert len(te) == 237 and len(ho) == 53 and all(r["gold"] in l2i for r in te + ho)
    assert not ({r["id"] for r in te} & {r["id"] for r in ho})
    with open(p, "w", encoding="utf-8") as f:
        for r in te + ho:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # TF-IDF 스크립트용 데이터 폴더 (test.jsonl 만 통합본, 나머지는 원본 링크)
    dm = OUT / "data_merged"; dm.mkdir(exist_ok=True)
    for n, t in [("train.jsonl", D / "train.jsonl"), ("val.jsonl", D / "val.jsonl"),
                 ("labels.json", D / "labels.json"), ("test.jsonl", p)]:
        if not (dm / n).exists():
            os.symlink(t, dm / n)
    return te + ho


# ---------- 2. 추론 ----------
@torch.no_grad()
def infer(run_dir: Path, rows: list, old=False):
    cfg = json.load(open(run_dir / "config.json"))
    a = argparse.Namespace(**cfg)
    M = OT if old else NT
    if old:
        enc, tok = OT.load_backbone(cfg["backbone"])
    else:
        enc, tok, _ = NT.load_backbone(cfg["backbone"], cfg.get("backbone_revision"))
    m = M.ToolClassifier(enc, len(labels), a)
    sd = torch.load(run_dir / "best.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    sd.pop("class_weights", None)
    m.load_state_dict(sd)
    m.cuda().eval()
    amp = cfg.get("precision") == "16-mixed"
    out = []
    for i in range(0, len(rows), 64):
        b = rows[i:i + 64]
        if old:
            e = tok([OT.text_of(r) for r in b], padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
            args = (e["input_ids"].cuda(), e["attention_mask"].cuda())
        else:
            e = NT.encode_pair_batch(tok, [r.get("context", "") for r in b], [r["request"] for r in b], a.max_len)
            args = (e["input_ids"].cuda(), e["attention_mask"].cuda(), e["request_mask"].cuda())
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(m(*args).float().cpu())
    del m, enc
    torch.cuda.empty_cache()
    return torch.cat(out).numpy()


def tfidf_logits(val, test):
    name = "b-tfidf-gold-balanced"
    if not (OUT / name / "test_predictions.jsonl").exists():
        subprocess.run([sys.executable, str(ROOT / "train/baseline_tfidf.py"), "--data", str(OUT / "data_merged"),
                        "--labels", "gold", "--class-weight", "balanced", "--drop-admin", "--eval-test",
                        "--name", f"final-20261204/{name}"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    get = lambda s, rows: (lambda m: np.array([m[r["id"]] for r in rows]))(
        {x["id"]: x["logits"] for x in rd(OUT / name / f"{s}_predictions.jsonl")})
    return get("val", val), get("test", test)


# ---------- 3. 지표 ----------
def macro_f1_present(y, p, classes):
    y, p = np.asarray(y), np.asarray(p)
    f = []
    for c in classes:
        tp = np.sum((y == c) & (p == c)); den = np.sum(y == c) + np.sum(p == c)
        f.append(2 * tp / den if den else 0.0)
    return float(np.mean(f))


def router(rows, pred):
    y = [r["gold"] for r in rows]
    present = sorted(set(y))
    return {"n": len(rows),
            "acc": round(float(np.mean([p == g for p, g in zip(pred, y)])), 4),
            "loose_acc": round(float(np.mean([p in {r["gold"], *r["gold_also_ok"]} for p, r in zip(pred, rows)])), 4),
            "macro_f1": round(macro_f1_present(y, pred, present), 4), "n_classes": len(present)}


def grader_counts(rows, probs, tau):
    also_n = also_rej = inv_n = inv_acc = gold_rej = 0
    for r, pr in zip(rows, probs):
        valid = {r["gold"], *r["gold_also_ok"]}
        gold_rej += pr[l2i[r["gold"]]] < tau
        for a in r["gold_also_ok"]:
            if a in l2i and a != r["gold"]:
                also_n += 1; also_rej += pr[l2i[a]] < tau
        for c, i in l2i.items():
            if c not in valid:
                inv_n += 1; inv_acc += pr[i] >= tau
    return {"tau": float(tau), "also_ok_n": also_n,
            "also_ok_reject_rate": round(also_rej / also_n, 4) if also_n else None,
            "gold_reject_rate": round(gold_rej / len(rows), 4),
            "invalid_accept_rate": round(inv_acc / inv_n, 4)}


def pick_tau(val, probs):
    def j(t):
        g = grader_counts(val, probs, t)
        valid_n = len(val) + g["also_ok_n"]
        valid_rej = g["gold_reject_rate"] * len(val) + (g["also_ok_reject_rate"] or 0) * g["also_ok_n"]
        return (1 - valid_rej / valid_n) - g["invalid_accept_rate"]  # Youden J (val)
    return float(max(TAUS, key=j))


def compare(rows, pa, pb, n_boot=10000, seed=42):
    """a=개선 후, b=개선 전. McNemar(정확 이항) + 10,000회 쌍체 부트스트랩."""
    y = np.array([r["gold"] for r in rows]); pa, pb = np.array(pa), np.array(pb)
    loose = [{r["gold"], *r["gold_also_ok"]} for r in rows]
    ca, cb = pa == y, pb == y
    la = np.array([p in s for p, s in zip(pa, loose)]); lb = np.array([p in s for p, s in zip(pb, loose)])
    present = sorted(set(y))
    rng = np.random.default_rng(seed)
    obs = {"acc": ca.mean() - cb.mean(), "loose_acc": la.mean() - lb.mean(),
           "macro_f1": macro_f1_present(y, pa, present) - macro_f1_present(y, pb, present)}
    bs = {k: np.empty(n_boot) for k in obs}
    for b in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        bs["acc"][b] = ca[ix].mean() - cb[ix].mean()
        bs["loose_acc"][b] = la[ix].mean() - lb[ix].mean()
        bs["macro_f1"][b] = macro_f1_present(y[ix], pa[ix], present) - macro_f1_present(y[ix], pb[ix], present)
    boot = {k: {"diff": round(float(obs[k]), 4),
                "ci95": [round(float(x), 4) for x in np.percentile(bs[k], [2.5, 97.5])],
                "p_boot": round(float(min(1.0, 2 * min(np.mean(bs[k] <= 0), np.mean(bs[k] >= 0)))), 4)} for k in obs}
    a1, b1 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    a2, b2 = int(np.sum(la & ~lb)), int(np.sum(~la & lb))
    return {"n": len(y), "mcnemar_strict": {"after_only": a1, "before_only": b1, "p": round(exact_mcnemar_pvalue(b1, a1), 4)},
            "mcnemar_loose": {"after_only": a2, "before_only": b2, "p": round(exact_mcnemar_pvalue(b2, a2), 4)},
            "bootstrap_10k": boot}


def human_bound(test, preds_d):
    """검수자 한 명 vs 나머지 둘(둘이 같은 답일 때만). 보류·관리자 대리 작성 칸 제외. 기존 test 237 만."""
    hv = {x["id"]: x["labels"] for x in rd(HUMAN)}
    byid = {r["id"]: r for r in test}
    res = {}
    for s in "ABC":
        y, p, ids = [], [], []
        for i, r in byid.items():
            lab = hv.get(i, {})
            ok = lambda k: k in lab and not lab[k].get("hold") and lab[k].get("written_by") == k and lab[k].get("first") in l2i
            others = [k for k in "ABC" if k != s]
            if ok(s) and all(ok(k) for k in others) and lab[others[0]]["first"] == lab[others[1]]["first"]:
                y.append(lab[others[0]]["first"]); p.append(lab[s]["first"]); ids.append(i)
        d_acc = [float(np.mean([pd[i] == yy for i, yy in zip(ids, y)])) for pd in preds_d]
        res[s] = {"n": len(y), "acc": round(float(np.mean(np.array(y) == np.array(p))), 4),
                  "macro_f1": round(macro_f1_present(y, p, sorted(set(y))), 4),
                  "d_acc_same_items_mean": round(float(np.mean(d_acc)), 4)}
    res["mean_acc"] = round(float(np.mean([res[s]["acc"] for s in "ABC"])), 4)
    return res


# ---------- 4. 실행 ----------
def main():
    merged = build_merged()
    val = [r for r in rd(D / "val.jsonl") if r.get("gold") and not NT.is_admin_row(r)]
    for r in val:
        r["gold_also_ok"] = r.get("gold_also_ok") or []
    src = {k: [i for i, r in enumerate(merged) if r["source"] == k] for k in ("test", "holdout")}

    V3, V4, OLD = ROOT / "runs/val-20261203", ROOT / "runs/val-20261204", ROOT / "runs/v1"
    models = [("c-laya-old-gold-s42", OLD / "gold-s42", True)]
    models += [(f"d-laya-cls-sqrt-s{s}", V3 / f"d-cls-sqrt-s{s}", False) for s in (42, 43, 44)]
    models += [(f"e-mmbert-s{s}", V4 / f"e-mmbert-s{s}", False) for s in (42, 43, 44)]
    models += [("f-marginal-s42", V3 / "d2-marginal-s42", False)]

    logits = {}
    vl, tl = tfidf_logits(val, merged); logits["b-tfidf-gold-balanced"] = (vl, tl)
    for name, rdir, old in models:
        logits[name] = (infer(rdir, val, old), infer(rdir, merged, old))

    tr = [r for r in rd(D / "train.jsonl") if r.get("gold") and r.get("opus") and not NT.is_admin_row(r)]
    maj = collections.Counter(r["gold"] for r in tr).most_common(1)[0][0]

    results, preds = {}, {}
    pd = (OUT / "preds"); pd.mkdir(exist_ok=True)
    results["a-majority"] = {"majority_class": maj, "all": router(merged, [maj] * len(merged)),
                             **{k: router([merged[i] for i in ix], [maj] * len(ix)) for k, ix in src.items()},
                             "val": router(val, [maj] * len(val))}
    preds["a-majority"] = [maj] * len(merged)
    for name, (vlg, tlg) in logits.items():
        T = fit_temperature(vlg, np.array([l2i[r["gold"]] for r in val]))
        vp, tp = softmax_np(vlg, T), softmax_np(tlg, T)
        tau = pick_tau(val, vp)
        pred = [labels[i] for i in tp.argmax(1)]
        preds[name] = pred
        results[name] = {
            "val": router(val, [labels[i] for i in vp.argmax(1)]), "temperature_val": T, "tau_val": tau,
            "all": router(merged, pred),
            **{k: router([merged[i] for i in ix], [pred[i] for i in ix]) for k, ix in src.items()},
            "grader_val": grader_counts(val, vp, tau),
            "grader_all": grader_counts(merged, tp, tau),
            **{f"grader_{k}": grader_counts([merged[i] for i in ix], tp[ix], tau) for k, ix in src.items()},
        }
        with open(pd / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r, p, lg in zip(merged, tp, tlg):
                f.write(json.dumps({"id": r["id"], "source": r["source"], "gold": r["gold"], "gold_also_ok": r["gold_also_ok"],
                                    "pred": labels[int(p.argmax())], "conf_T": round(float(p.max()), 4),
                                    "logits": [round(float(x), 5) for x in lg]}, ensure_ascii=False) + "\n")

    comps = {}
    dn = [f"d-laya-cls-sqrt-s{s}" for s in (42, 43, 44)]
    for n in dn:
        comps[f"{n}_vs_c"] = {"all": compare(merged, preds[n], preds["c-laya-old-gold-s42"]),
                             **{k: compare([merged[i] for i in ix], [preds[n][i] for i in ix],
                                           [preds["c-laya-old-gold-s42"][i] for i in ix]) for k, ix in src.items()}}
    comps["b_tfidf_vs_d-s42"] = {"all": compare(merged, preds["d-laya-cls-sqrt-s42"], preds["b-tfidf-gold-balanced"])}
    test_rows = [merged[i] for i in src["test"]]
    hb = human_bound(test_rows, [{merged[i]["id"]: preds[n][i] for i in src["test"]} for n in dn])

    json.dump({"merged_file": str(D / "test_merged_20261204.jsonl"), "n": {k: len(v) for k, v in src.items()},
               "results": results, "comparisons": comps, "human_bound_test237": hb},
              open(OUT / "final_results.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: (v["all"], v.get("grader_all")) for k, v in results.items()}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
