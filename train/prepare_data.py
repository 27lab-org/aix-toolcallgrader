"""학습용 데이터 내보내기 및 검수 집계 복구:
문장(저장소) + Opus 라벨(저장소) + 사람 검수 결과(--gold-dir) → data/*.jsonl

해결한 기존 문제:
1. v2 3인 공통 검수(122건)에서 A 단독 선택(break)으로 증발한 24건: review-log-v1.jsonl 에 B·C 검수가 있으면 다수결 복구.
2. 시험셋(testset-human-v1.jsonl 있을 때): 보류(hold=true) 투표 자동 배제 + also_ok 다수결(>=2명) 복원 + 관리자 대리 투표 사전 감사.
3. v2 holdout(53건): 사람 다수결 라벨이 존재하면 test 분할로 자동 병합하여 18개 전체 클래스 시험셋 구성.
4. v1(8클래스) → v2(18클래스) 기준 충돌: dataset/v1_v2_relabel.json 의 알람·반복 알림 7건을 gold·opus 모두 cronjob 으로 일관 보정.
5. train ↔ val/test 쌍둥이 문장 누수: 정규화 3-gram Jaccard >= 0.72 또는 숫자 마스킹 동일 템플릿인 train 복제본을 표시(leak_to_eval) 및 기본 제외.
"""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def norm_for_sim(ctx: str, req: str, mask_digits: bool = False) -> str:
    s = f"{ctx.strip()}\n{req.strip()}".lower() if ctx.strip() else req.strip().lower()
    if mask_digits:
        s = re.sub(r"\d+", "#", s)
    return re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)


def char_ngrams(s: str, n: int = 3) -> set:
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def is_near_dup(a: dict, b: dict, thresh: float = 0.72) -> bool:
    if bool(a.get("context", "").strip()) != bool(b.get("context", "").strip()):
        return False
    ma = norm_for_sim(a.get("context", ""), a["request"], mask_digits=True)
    mb = norm_for_sim(b.get("context", ""), b["request"], mask_digits=True)
    if len(ma) >= 8 and ma == mb:
        return True
    sa = norm_for_sim(a.get("context", ""), a["request"], mask_digits=False)
    sb = norm_for_sim(b.get("context", ""), b["request"], mask_digits=False)
    ga, gb = char_ngrams(sa, 3), char_ngrams(sb, 3)
    if not ga or not gb:
        return False
    return len(ga & gb) / len(ga | gb) >= thresh


def recover_shared_from_log(log_path: Path, clean_v2_labels: dict, planted_key: dict, valid_classes: set) -> dict:
    """review-log-v1.jsonl 에 여러 검수자 기록이 있을 때 공통 문항을 다수결 복구한다."""
    if not log_path.exists():
        return {}
    by_id = collections.defaultdict(list)
    for row in read_jsonl(log_path):
        by_id[row["id"]].append(row)

    recovered = {}
    for item_id, logs in by_id.items():
        cands = []
        for lg in logs:
            v = lg.get("verdict")
            if v == "hold":
                continue
            # 심은 오답 판별: planted 필드, KEY-planted, 또는 저장소 깨끗한 v2 라벨과의 불일치
            is_planted = bool(lg.get("planted"))
            if item_id in planted_key:
                is_planted = not bool(planted_key[item_id].get("label_is_correct", not planted_key[item_id].get("p", 0)))
            elif item_id in clean_v2_labels and lg.get("shown_label"):
                is_planted = lg["shown_label"].get("first") != clean_v2_labels[item_id].get("first")

            hm = lg.get("human") or {}
            first = hm.get("first")
            if not first or first not in valid_classes:
                continue
            if v == "ok" and is_planted:
                continue  # 심은 오답에 속은 FP 제외
            who = lg.get("reviewer") or "A"
            wb = lg.get("written_by") or who
            also = [a for a in (hm.get("also_ok") or []) if a in valid_classes and a != first]
            cands.append({
                "who": who, "written_by": wb, "first": first, "also": also,
                "nc": bool(hm.get("needs_confirm")),
                "source": "human_confirmed" if v == "ok" else "human_corrected",
            })
        if not cands:
            continue
        cnt = collections.Counter(c["first"] for c in cands)
        win_first, top_votes = cnt.most_common(1)[0]
        if len(cands) >= 2 and top_votes < 2:
            # 2명 이상 유효 응답이 서로 다를 때 정답표(KEY-planted)가 있으면 그 쪽 채택
            pk = planted_key.get(item_id, {})
            true_first = (pk.get("correct") or {}).get("first") or pk.get("t")
            if true_first in cnt:
                win_first, top_votes = true_first, cnt[true_first]
            else:
                continue
        min_also = min(2, len(cands))
        also_ok = [
            c for c in valid_classes
            if c != win_first and sum(1 for x in cands if x["first"] == c or c in x["also"]) >= min_also
        ]
        winners = [x for x in cands if x["first"] == win_first]
        rev = winners[0]["who"] if len(winners) == 1 else "+".join(x["who"] for x in winners)
        all_self = all(x["written_by"] == x["who"] for x in winners)
        wb = rev if all_self else "+".join(x["written_by"] for x in winners)
        src = "human_corrected" if any(x["source"] == "human_corrected" for x in winners) else "human_confirmed"
        recovered[item_id] = {
            "id": item_id,
            "split": logs[0].get("split", "train"),
            "label": {"first": win_first, "also_ok": also_ok, "source": src, "votes": top_votes},
            "reviewer": rev,
            "written_by": wb,
        }
    return recovered


def aggregate_testset(ts_path: Path, valid_classes: set, drop_admin_votes: bool = True):
    """testset-human-v1.jsonl 에서 hold 배제 + also_ok 합의 + 관리자 투표 감사를 수행한다."""
    if not ts_path.exists():
        return {}, {"admin_vote_count": 0, "changed_ids": []}
    rows = read_jsonl(ts_path)
    out = {}
    admin_votes = 0
    changed_ids = []

    def solve_one(per: dict, skip_admin: bool):
        ds = []
        for slot in ("A", "B", "C"):
            d = (per or {}).get(slot)
            if not d or d.get("hold") or not d.get("first"):
                continue
            if d["first"] not in valid_classes:
                continue
            wb = d.get("written_by") or slot
            if skip_admin and wb != slot:
                continue
            ds.append({"who": slot, "written_by": wb, "first": d["first"], "also": d.get("also_ok") or []})
        if not ds:
            return None
        cnt = collections.Counter(x["first"] for x in ds)
        win_first, top_votes = cnt.most_common(1)[0]
        if top_votes < 2:
            return None
        also_ok = [
            c for c in valid_classes
            if c != win_first and sum(1 for x in ds if x["first"] == c or c in x["also"]) >= 2
        ]
        winners = [x for x in ds if x["first"] == win_first]
        rev = "+".join(x["who"] for x in winners)
        all_self = all(x["written_by"] == x["who"] for x in winners)
        wb = rev if all_self else "+".join(x["written_by"] for x in winners)
        return {"label": {"first": win_first, "also_ok": also_ok, "source": "human_majority", "votes": top_votes},
                "reviewer": rev, "written_by": wb}

    for r in rows:
        per = r.get("labels") or {}
        for slot in ("A", "B", "C"):
            d = per.get(slot)
            if d and not d.get("hold") and d.get("first") and (d.get("written_by") or slot) != slot:
                admin_votes += 1
        res_keep = solve_one(per, skip_admin=False)
        res_drop = solve_one(per, skip_admin=True)
        k_first = res_keep["label"]["first"] if res_keep else None
        d_first = res_drop["label"]["first"] if res_drop else None
        if k_first != d_first:
            changed_ids.append(r["id"])
        chosen = res_drop if drop_admin_votes else res_keep
        if chosen:
            out[r["id"]] = {"id": r["id"], "split": "test", **chosen}
    return out, {"admin_vote_count": admin_votes, "changed_ids": changed_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-dir", default=str(ROOT.parent / "aix-review-export-20261124"),
                    help="검수 결과 내보내기 폴더 (gold-labels-v1.jsonl 등이 있는 곳)")
    ap.add_argument("--planted-key", default=None, help="선택: KEY-planted.jsonl 경로")
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--test-admin-policy", choices=["drop", "keep"], default="drop",
                    help="시험셋 3인 투표 집계 시 관리자 대리 투표 처리 규칙 (점수 확인 전 확정)")
    ap.add_argument("--no-v2-relabel", action="store_true", help="v1->v2 알람/반복 알림 7건 cronjob 보정 끄기")
    ap.add_argument("--no-dedup-leaks", action="store_true", help="train 내 val/test 쌍둥이 문장 제외 끄기")
    args = ap.parse_args()

    labels = [c["id"] for c in json.load(open(ROOT / "tools-v2.json", encoding="utf-8"))["classes"]]
    valid_set = set(labels)

    items = read_jsonl(ROOT / "dataset/tool-choice-v1.all.jsonl") + \
        read_jsonl(ROOT / "dataset/tool-choice-v2add.all.jsonl")
    opus = {x["id"]: x["label"] for x in
            read_jsonl(ROOT / "dataset/tool-choice-v1.labeled.jsonl") +
            read_jsonl(ROOT / "dataset/tool-choice-v2add.labeled.jsonl")}
    clean_v2 = {x["id"]: x for x in read_jsonl(ROOT / "dataset/labels/labels-v2add.jsonl")}

    relabel_map = {}
    relabel_file = ROOT / "dataset/v1_v2_relabel.json"
    if not args.no_v2_relabel and relabel_file.exists():
        relabel_map = json.load(open(relabel_file, encoding="utf-8")).get("overrides", {})

    gold_dir = Path(args.gold_dir)
    gold_file = gold_dir / "gold-labels-v1.jsonl"
    if not gold_file.exists():
        raise SystemExit(f"골드 라벨 파일이 없습니다: {gold_file}")
    gold = {x["id"]: x for x in read_jsonl(gold_file)}

    planted_key = {}
    if args.planted_key and Path(args.planted_key).exists():
        planted_key = {x["id"]: x for x in read_jsonl(Path(args.planted_key))}

    # 1) review-log-v1.jsonl 로부터 누락된 공통 검수 문항 복구
    recovered_rv = recover_shared_from_log(gold_dir / "review-log-v1.jsonl", clean_v2, planted_key, valid_set)
    recovered_count = 0
    for item_id, rec in recovered_rv.items():
        if item_id not in gold or not (gold[item_id].get("label") or {}).get("first"):
            gold[item_id] = rec
            recovered_count += 1

    # 2) testset-human-v1.jsonl 로부터 hold 배제 + also_ok 복원 + 관리자 투표 감사
    ts_recalc, ts_audit = aggregate_testset(
        gold_dir / "testset-human-v1.jsonl", valid_set, drop_admin_votes=(args.test_admin_policy == "drop")
    )
    if ts_recalc:
        # testset-human-v1.jsonl 이 있으면 시험셋 전체를 재집계 결과로 교체 (다수결 미달 시 기존 항목도 제거)
        for k in [k for k, v in gold.items() if v.get("split") in ("test", "gold", "holdout")]:
            gold.pop(k, None)
        gold.update(ts_recalc)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    seen = set()
    relabel_applied = 0

    for it in items:
        if it["id"] in seen:
            raise SystemExit(f"중복 id {it['id']}")
        seen.add(it["id"])
        orig_split = it["split"]
        g = gold.get(it["id"])
        o = opus.get(it["id"])

        # holdout 문항에 사람 다수결 골드가 붙었으면 test 분할로 승격 (18개 클래스 통합 시험셋)
        if orig_split == "gold":
            split = "test"
        elif orig_split == "holdout" and g and (g.get("label") or {}).get("first"):
            split = "test"
        else:
            split = orig_split

        if g and g.get("split") not in (split, orig_split, "test", "holdout"):
            raise SystemExit(f"분할 불일치 {it['id']}: {split} vs {g.get('split')}")

        gl = dict(g["label"]) if (g and g.get("label")) else {}
        op = dict(o) if o else {}

        # v1 -> v2 cronjob 충돌 일관 보정
        if it["id"] in relabel_map:
            ov = relabel_map[it["id"]]
            if gl.get("first") == "none":
                gl["first"] = ov["first"]
                gl["also_ok"] = list(ov.get("also_ok", []))
            if op.get("first") == "none":
                op["first"] = ov["first"]
                op["also_ok"] = list(ov.get("also_ok", []))
            relabel_applied += 1

        reviewer = g.get("reviewer") if g else None
        written_by = g.get("written_by") if g else None
        is_admin = bool(g and reviewer is not None and written_by is not None and written_by != reviewer)

        r = {
            "id": it["id"], "split": split, "orig_split": orig_split,
            "lang": it["lang"], "type": it.get("type"),
            "context": it.get("context", ""), "request": it["request"],
            "gold": gl.get("first"),
            "gold_also_ok": [a for a in (gl.get("also_ok") or []) if a in valid_set and a != gl.get("first")],
            "gold_source": gl.get("source"),
            "gold_votes": gl.get("votes"),
            "reviewer": reviewer,
            "written_by": written_by,
            "is_admin": is_admin,
            "opus": op.get("first") if op else None,
            "opus_also_ok": [a for a in (op.get("also_ok") or []) if a in valid_set and a != op.get("first")],
            "opus_conf": op.get("confidence") if op else None,
        }
        for k in ("gold", "opus"):
            if r[k] is not None and r[k] not in valid_set:
                raise SystemExit(f"모르는 클래스 {r[k]} ({it['id']})")
        all_rows.append(r)

    # 3) train ↔ val/test/holdout 쌍둥이 템플릿 누수 검사 및 train 측 제외
    eval_pool = [r for r in all_rows if r["split"] in ("val", "test", "holdout")]
    leaked_train_ids = []
    rows = collections.defaultdict(list)
    for r in all_rows:
        if r["split"] == "train":
            matched_eval = next((ev["id"] for ev in eval_pool if is_near_dup(r, ev)), None)
            r["leak_eval_id"] = matched_eval
            if matched_eval and not args.no_dedup_leaks:
                leaked_train_ids.append((r["id"], matched_eval))
                continue
        rows[r["split"]].append(r)

    hashes = {}
    for split in ("train", "val", "test", "holdout"):
        rs = sorted(rows.get(split, []), key=lambda x: x["id"])
        rows[split] = rs
        p = out / f"{split}.jsonl"
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
        p.write_text(content, encoding="utf-8")
        hashes[split] = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]

    json.dump(labels, open(out / "labels.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"hashes": hashes, "test_admin_policy": args.test_admin_policy,
               "v2_relabel_applied": relabel_applied, "recovered_shared_gold": recovered_count,
               "dropped_leaked_train": len(leaked_train_ids)},
              open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 요약 마크다운
    L = ["# 학습 데이터 요약 (prepare_data.py 생성)", "",
         "| split | 전체 | 골드 있음 | Opus 있음 | 관리자 대리 작성 |", "|---|---|---|---|---|"]
    for s in ("train", "val", "test", "holdout"):
        rs = rows.get(s, [])
        L.append(f"| {s} | {len(rs)} | {sum(r['gold'] is not None for r in rs)} | "
                 f"{sum(r['opus'] is not None for r in rs)} | {sum(r['is_admin'] for r in rs)} |")
    L += ["", "## 전처리 및 복구 요약", "",
          f"- review-log 기반 공통 검수 누락 복구: {recovered_count}건",
          f"- v1 → v2 `cronjob` 기준 충돌 일관 보정: {relabel_applied}건",
          f"- train 내 val/test 쌍둥이 문장 누수 제거: {len(leaked_train_ids)}건",
          f"- 시험셋 관리자 대리 투표 수: {ts_audit['admin_vote_count']}건 "
          f"(제외 시 다수결 변경 문항: {len(ts_audit['changed_ids'])}건 {ts_audit['changed_ids']}), 적용 정책: `{args.test_admin_policy}`",
          ""]
    L += ["## 골드 클래스 분포 (train / val / test)", "", "| 클래스 | train | val | test |", "|---|---|---|---|"]
    cnt = {s: collections.Counter(r["gold"] for r in rows.get(s, []) if r["gold"]) for s in ("train", "val", "test")}
    for c in labels:
        L.append(f"| {c} | {cnt['train'][c]} | {cnt['val'][c]} | {cnt['test'][c]} |")
    tr = [r for r in rows["train"] if r["gold"] and r["opus"]]
    agree = sum(r["gold"] == r["opus"] for r in tr)
    L += ["", f"train에서 골드 = Opus first: {agree}/{len(tr)} ({agree / max(len(tr), 1):.1%})"]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:15]))


if __name__ == "__main__":
    main()
