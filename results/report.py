"""final_results.json -> report.md (표). 사용: python report.py runs/final-20261204"""
import json, statistics as st, sys
R = sys.argv[1]
d = json.load(open(f"{R}/final_results.json"))
res, cmp_, hb = d["results"], d["comparisons"], d["human_bound_test237"]
L = []
p = L.append


def ms(vals):
    return f"{st.mean(vals):.3f}" + (f" ±{st.stdev(vals):.3f}" if len(vals) > 1 else "")


groups = [("(a) 다수 클래스", ["a-majority"]), ("(b) TF-IDF 골드+가중치", ["b-tfidf-gold-balanced"]),
          ("(c) 지난번 laya-ko gold-s42 (11-27, 개선 전)", ["c-laya-old-gold-s42"]),
          ("(d) 이번 laya-ko cls·sqrt·lr5e-5 3시드", [f"d-laya-cls-sqrt-s{s}" for s in (42, 43, 44)]),
          ("(e) 참고: mmBERT-base 3시드", [f"e-mmbert-s{s}" for s in (42, 43, 44)]),
          ("(f) marginal 손실 s42", ["f-marginal-s42"])]

p(f"# 최종 시험 (통합 290건 = test {d['n']['test']} + holdout {d['n']['holdout']})\n")
p("macro-F1 은 정답에 나온 클래스만. 채점기 = val 에서 정한 T·τ 고정, 허용집합 p≥τ.\n")
p("## 전체 290\n")
p("| 모델 | acc | loose acc | macro-F1 | 채점기 also_ok 기각률 | 채점기 오답 수용률 | 골드 기각률 | val macro-F1 |")
p("|---|---|---|---|---|---|---|---|")
for title, ks in groups:
    g = lambda part, m: [res[k][part][m] for k in ks if res[k].get(part) and res[k][part].get(m) is not None]
    gr = lambda m: ms(g("grader_all", m)) if g("grader_all", m) else "-"
    p(f"| {title} | {ms(g('all','acc'))} | {ms(g('all','loose_acc'))} | {ms(g('all','macro_f1'))} | {gr('also_ok_reject_rate')} | {gr('invalid_accept_rate')} | {gr('gold_reject_rate')} | {ms(g('val','macro_f1'))} |")
p("\n## 출처별\n")
p("| 모델 | test237 acc | test237 loose | test237 F1 | holdout53 acc | holdout53 F1 |")
p("|---|---|---|---|---|---|")
for title, ks in groups:
    g = lambda part, m: [res[k][part][m] for k in ks]
    p(f"| {title} | {ms(g('test','acc'))} | {ms(g('test','loose_acc'))} | {ms(g('test','macro_f1'))} | {ms(g('holdout','acc'))} | {ms(g('holdout','macro_f1'))} |")
p("\n## (c) → (d) 학습 개선 검정 (d 시드별, 290건)\n")
p("| 비교 | 범위 | Δacc [95%CI] p_boot | Δloose p_boot | ΔF1 [95%CI] p_boot | McNemar strict (후만/전만, p) |")
p("|---|---|---|---|---|---|")
for k, v in cmp_.items():
    for s, c in v.items():
        b = c["bootstrap_10k"]
        m = c["mcnemar_strict"]
        f = lambda x: f"{x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}] p={x['p_boot']}"
        p(f"| {k} | {s} | {f(b['acc'])} | {b['loose_acc']['diff']:+.3f} p={b['loose_acc']['p_boot']} | {f(b['macro_f1'])} | {m['after_only']}/{m['before_only']}, p={m['p']} |")
p("\n## 사람 상한 (기존 test 237, 검수자 1명 vs 나머지 둘이 같은 답인 문항)\n")
p("| 검수자 | n | 사람 acc | 사람 macro-F1 | 같은 문항 (d) acc |")
p("|---|---|---|---|---|")
for s in "ABC":
    h = hb[s]
    p(f"| {s} | {h['n']} | {h['acc']:.3f} | {h['macro_f1']:.3f} | {h['d_acc_same_items_mean']:.3f} |")
p(f"\n사람 평균 acc {hb['mean_acc']:.3f}\n")
p("## 모델별 T·τ (val)\n")
p("| 모델 | T | τ |\n|---|---|---|")
for k, v in res.items():
    if "tau_val" in v:
        p(f"| {k} | {v['temperature_val']} | {v['tau_val']} |")
open(f"{R}/report.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
