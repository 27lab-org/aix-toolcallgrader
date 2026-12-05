"""프런티어 모델 제로샷 기준선 평가 (H1 검증용: 학생 모델이 프런티어 대비 2점 이내인가)

수정된 tools-v2.json(18클래스)과 라벨 경계 규칙을 그대로 프롬프트에 넣어 평가하며,
결과를 runs/frontier-<모델명>/<split>_predictions.jsonl 로 저장하여 evaluate_and_bench.py 로 즉시 검정할 수 있다.

환경변수:
    OPENAI_API_KEY (+ 선택 OPENAI_BASE_URL) 또는 ANTHROPIC_API_KEY

사용 예:
    python train/frontier_baseline.py --provider anthropic --model claude-sonnet-4-5 --split val
    python train/frontier_baseline.py --provider openai --model gpt-4o --split val
"""
import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(p: Path):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build_system_prompt() -> str:
    tools = json.load(open(ROOT / "tools-v2.json", encoding="utf-8"))["classes"]
    g1 = (ROOT / "labeling-guide.md").read_text(encoding="utf-8").split("## 3.")[1].split("## 4.")[0].strip()
    g2 = (ROOT / "labeling-guide-v2.md").read_text(encoding="utf-8").split("## 2.")[1].split("## 3.")[0].strip()
    tool_lines = [
        f"- {t['id']} ({t['name_ko']}): 언제={t['when']} | 아닐 때={t['not_when']}"
        for t in tools
    ]
    cls_ids = ", ".join(t["id"] for t in tools)
    return (
        "너는 Nous Hermes 에이전트가 사용자 요청을 받고 처음 호출해야 할 도구 클래스를 고르는 채점 기준 모델이다.\n"
        f"선택 가능한 클래스 18개: {cls_ids}\n\n"
        "[중요 원칙]\n"
        "- 일정 추가·변경·취소 요청은 first를 반드시 'calendar_create'로 출력한다.\n"
        "- 되묻기(정보 부족), 못 하는 일(메일/문자 발송, 기기 제어 등), 일반 상식·잡담은 'none'이다.\n"
        "- 이전 대화가 주어지면 반드시 문맥을 반영한다.\n\n"
        "[도구 18개 정의]\n" + "\n".join(tool_lines) + "\n\n"
        "[경계 규칙 1~12]\n" + g1 + "\n\n"
        "[경계 규칙 13~23]\n" + g2 + "\n\n"
        '반드시 JSON 한 줄만 출력하라: {"first": "<18개 클래스 중 하나>", "confidence": 0.0~1.0}'
    )


def call_llm(provider: str, model: str, sys_prompt: str, user_msg: str) -> tuple[str, float]:
    if provider == "anthropic":
        key = os.environ["ANTHROPIC_API_KEY"]
        body = json.dumps({
            "model": model, "max_tokens": 80, "temperature": 0.0,
            "system": sys_prompt, "messages": [{"role": "user", "content": user_msg}],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            txt = json.loads(resp.read().decode("utf-8"))["content"][0]["text"]
    else:
        key = os.environ["OPENAI_API_KEY"]
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        body = json.dumps({
            "model": model, "max_tokens": 80, "temperature": 0.0,
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/chat/completions", data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]

    m = re.search(r"\{.*\}", txt, re.S)
    obj = json.loads(m.group(0)) if m else {"first": txt.strip(), "confidence": 0.5}
    return str(obj.get("first", "none")).strip(), float(obj.get("confidence", 0.8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--drop-admin", action="store_true")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    d = Path(a.data)
    labels = json.load(open(d / "labels.json", encoding="utf-8"))
    valid = set(labels)
    ev = [r for r in read_jsonl(d / f"{a.split}.jsonl") if r.get("gold")]
    if a.drop_admin and a.split == "val":
        ev = [r for r in ev if not r.get("is_admin")]

    run_name = a.name or f"frontier-{re.sub(r'[^A-Za-z0-9_.-]+', '-', a.model)}"
    out_dir = ROOT / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / f"{a.split}_predictions.jsonl"

    # 중단 시 이어서 실행 가능하도록 기존 캐시 로드
    done = {x["id"]: x for x in read_jsonl(pred_file)} if pred_file.exists() else {}
    sys_prompt = build_system_prompt()

    with open(pred_file, "a", encoding="utf-8") as f:
        for r in ev:
            if r["id"] in done:
                continue
            ctx = (r.get("context") or "").strip()
            msg = f"이전 대화:\n{ctx}\n\n사용자 요청:\n{r['request']}" if ctx else f"사용자 요청:\n{r['request']}"
            pred_cls, conf = call_llm(a.provider, a.model, sys_prompt, msg)
            if pred_cls not in valid:
                pred_cls = "none"
            rec = {
                "id": r["id"], "lang": r["lang"], "has_context": bool(ctx),
                "request": r["request"], "gold": r["gold"],
                "gold_also_ok": r.get("gold_also_ok") or [], "opus": r.get("opus"),
                "pred": pred_cls, "conf": round(conf, 4),
                "top3": [[pred_cls, round(conf, 4)]],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[r["id"]] = rec
            time.sleep(0.05)

    ordered = [done[r["id"]] for r in ev]
    pred_file.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered), encoding="utf-8")
    y = [x["gold"] for x in ordered]
    p = [x["pred"] for x in ordered]
    loose = [x["pred"] in {x["gold"], *(x.get("gold_also_ok") or [])} for x in ordered]
    res = {
        "model": a.model, f"{a.split}_n": len(ordered),
        f"{a.split}_acc": round(float(accuracy_score(y, p)), 4),
        f"{a.split}_loose_acc": round(sum(loose) / max(1, len(ordered)), 4),
        f"{a.split}_macro_f1": round(float(f1_score(y, p, average="macro", labels=labels, zero_division=0)), 4),
    }
    json.dump(res, open(out_dir / "result.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
