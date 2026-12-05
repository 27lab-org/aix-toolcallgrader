"""시드 44 공개 모델(model/)의 최종 시험 290건: 지표(분수 포함), 언어별 공정성, CPU 속도.

    # 1) 지표 + 언어별 (공개 파일만 있으면 됨)
    python results/language_cpu.py metrics
    #    비교 모델 예측 파일(비공개)이 있으면: --compare b=preds/b.jsonl c=preds/c.jsonl
    # 2) CPU 속도: 모델 1회 로딩 후 290문장을 한 문장씩(batch 1), 첫 10개 워밍업 제외
    python results/language_cpu.py cpu
    # (참고) 공개 예측 파일 만들기: 시험셋 + final_eval.py 의 예측 파일(logits)에서
    python results/language_cpu.py build --test test_merged.jsonl --preds d-laya-cls-sqrt-s44.jsonl

언어는 시험 문항의 lang 필드(ko/en/mix, 문장을 만들 때 붙인 값)로 나눈다.
같이 적는 문자 비율 기준: 요청 문장의 한글 음절 수 h, 라틴 문자 수 l 에서
h/(h+l) >= 0.9 → ko, <= 0.1 → en, 그 사이 → mix (h+l=0 이면 ko).
macro-F1 은 그 부분집합의 정답에 나온 클래스만 평균한다 (final_eval.py 와 같음).
채점기: 확률(온도 T 로 보정) >= τ 인 도구를 허용. 오답 수용률 = 허용집합(gold+also_ok) 밖 (문항, 도구) 쌍 중 허용된 비율.
"""
import argparse, json, math, platform, statistics, sys, time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRED = HERE / "final-test-predictions-s44.jsonl"
OUT = HERE / "final-test-s44.json"


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def frac(a, b):
    return {"num": a, "den": b, "frac": f"{a}/{b}", "value": round(a / b, 4) if b else None}


def char_lang(s):
    h = sum("가" <= c <= "힣" for c in s)
    l = sum(c.isascii() and c.isalpha() for c in s)
    if h + l == 0:
        return "ko"
    r = h / (h + l)
    return "ko" if r >= 0.9 else "en" if r <= 0.1 else "mix"


def macro_f1(y, p):
    fs = []
    for c in sorted(set(y)):
        tp = sum(a == c and b == c for a, b in zip(y, p))
        den = sum(a == c for a in y) + sum(b == c for b in p)
        fs.append(2 * tp / den if den else 0.0)
    return round(sum(fs) / len(fs), 4), len(fs)


def router(rows, pred):
    y = [r["gold"] for r in rows]
    f1, nc = macro_f1(y, pred)
    return {"n": len(rows),
            "acc": frac(sum(a == b for a, b in zip(y, pred)), len(rows)),
            "loose_acc": frac(sum(p in {r["gold"], *r["gold_also_ok"]} for r, p in zip(rows, pred)), len(rows)),
            "macro_f1": f1, "n_classes": nc}


def grader(rows, labels):
    also_n = also_rej = inv_n = inv_acc = gold_rej = 0
    for r in rows:
        ok, valid = set(r["grader_allowed"]), {r["gold"], *r["gold_also_ok"]}
        gold_rej += r["gold"] not in ok
        also = [a for a in r["gold_also_ok"] if a != r["gold"]]
        also_n += len(also); also_rej += sum(a not in ok for a in also)
        inv = [c for c in labels if c not in valid]
        inv_n += len(inv); inv_acc += sum(c in ok for c in inv)
    return {"invalid_accept": frac(inv_acc, inv_n), "also_ok_reject": frac(also_rej, also_n),
            "gold_reject": frac(gold_rej, len(rows))}


def labels_meta():
    return json.load(open(HERE.parent / "model/grader.json", encoding="utf-8"))


def cmd_build(a):
    meta = labels_meta(); L, T, tau = meta["labels"], meta["temperature"], meta["tau"]
    pr = {x["id"]: x for x in rd(a.preds)}
    with open(PRED, "w", encoding="utf-8", newline="\n") as f:
        for r in rd(a.test):
            lg = [x / T for x in pr[r["id"]]["logits"]]
            m = max(lg); e = [math.exp(x - m) for x in lg]; s = sum(e); p = [x / s for x in e]
            order = sorted(range(len(L)), key=lambda i: -p[i])
            assert L[order[0]] == pr[r["id"]]["pred"]
            f.write(json.dumps({"id": r["id"], "source": r["source"], "lang": r["lang"], "request": r["request"],
                                "context": r.get("context", ""), "gold": r["gold"], "gold_also_ok": r["gold_also_ok"],
                                "pred": L[order[0]], "top3": [[L[i], round(p[i], 4)] for i in order[:3]],
                                "grader_allowed": [L[i] for i in order if p[i] >= tau]}, ensure_ascii=False) + "\n")
    print("wrote", PRED)


def by_lang(rows, pred, key):
    return {g: router([r for r in rows if key(r) == g], [p for r, p in zip(rows, pred) if key(r) == g])
            for g in ("ko", "en", "mix")}


def cmd_metrics(a):
    rows, L = rd(PRED), labels_meta()["labels"]
    pred = [r["pred"] for r in rows]
    out = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    out["model"] = "model/ (laya-ko, cls, sqrt class weight, lr 5e-5, seed 44), T=2.45, tau=0.06 (val only)"
    out["all"] = {**router(rows, pred), "grader": grader(rows, L)}
    for s in ("test", "holdout"):
        sub = [r for r in rows if r["source"] == s]
        out[s] = {**router(sub, [r["pred"] for r in sub]), "grader": grader(sub, L)}
    out["language_rule"] = ("lang field of each test item (ko/en/mix, set when the sentence was written); "
                            "cross-check by request characters: hangul share h/(h+l) >= 0.9 ko, <= 0.1 en, else mix")
    out["language_s44"] = by_lang(rows, pred, lambda r: r["lang"])
    agree = sum(char_lang(r["request"]) == r["lang"] for r in rows)
    out["language_char_rule_agreement"] = frac(agree, len(rows))
    out["language_s44_char_rule"] = by_lang(rows, pred, lambda r: char_lang(r["request"]))
    for spec in a.compare or []:
        name, path = spec.split("=", 1)
        m = {x["id"]: x["pred"] for x in rd(path)}
        cp = [m[r["id"]] for r in rows]
        out.setdefault("language_compare", {"note": "from prediction files not in this repo"})[name] = {
            "all": router(rows, cp), **by_lang(rows, cp, lambda r: r["lang"])}
    json.dump(out, open(OUT, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("all", "test", "holdout", "language_s44")}, ensure_ascii=False, indent=1))


def cmd_cpu(a):
    import torch, transformers
    sys.path.insert(0, str(HERE.parent))
    import predict
    torch.set_num_threads(a.threads or torch.get_num_threads())
    t0 = time.perf_counter(); model = predict.load(); load_s = time.perf_counter() - t0
    rows = rd(PRED)
    lat, same = [], 0
    for r in rows:
        t = time.perf_counter(); p = predict.probs(model, r["request"], r.get("context", ""))
        lat.append((time.perf_counter() - t) * 1000)
        same += max(p, key=p.get) == r["pred"]
    m = sorted(lat[a.warmup:])
    q = lambda x: m[min(len(m) - 1, math.ceil(x * len(m)) - 1)]
    cpu = platform.processor()
    try:
        import subprocess
        if sys.platform == "win32":
            cpu = subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True).stdout.strip() or cpu
        else:
            cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    res = {"cpu": cpu, "os": platform.platform(), "torch": torch.__version__, "transformers": transformers.__version__,
           "threads": torch.get_num_threads(), "model_load_s": round(load_s, 2), "n": len(m), "warmup_excluded": a.warmup,
           "batch": 1, "latency_ms": {"p50": round(q(0.5), 1), "p95": round(q(0.95), 1), "mean": round(statistics.mean(m), 1),
                                       "max": round(m[-1], 1)},
           "same_pred_as_file": frac(same, len(rows))}
    out = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    out["cpu_benchmark"] = res
    json.dump(out, open(OUT, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--test", required=True); b.add_argument("--preds", required=True)
    m = sp.add_parser("metrics"); m.add_argument("--compare", nargs="*")
    c = sp.add_parser("cpu"); c.add_argument("--warmup", type=int, default=10); c.add_argument("--threads", type=int)
    a = ap.parse_args()
    {"build": cmd_build, "metrics": cmd_metrics, "cpu": cmd_cpu}[a.cmd](a)
