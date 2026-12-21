"""results_regime*.json 에서 문서용 표(마크다운)를 뽑는다. python research/make_regime_tables.py"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
dv = json.loads((H / "results_regime_dev.json").read_text(encoding="utf-8"))
ho = json.loads((H / "results_regime.json").read_text(encoding="utf-8"))
NAMES = {"us_etf": "미국 ETF 12종 일봉", "us_stock": "미국 대형주 5종 일봉", "crypto_1d": "코인 6종 일봉", "crypto_4h": "코인 3종 4시간봉", "crypto_1h": "코인 3종 1시간봉"}


CLF = {"adx": "ADX", "ma200": "200일선", "er": "효율비율", "chop": "촙지수", "bbw": "볼린저폭", "vote_strict": "투표(엄격)", "vote_major": "투표(다수)"}
OSC = {"rsi": "RSI", "stoch": "스토캐스틱", "pctb": "%B", "willr": "윌리엄스%R", "cci": "CCI"}
TRD = {"macross": "이평교차", "donchian": "돈치안", "macd": "MACD"}
MODE = {"long": "롱만", "longshort": "롱+숏", "cash": "하락=현금", "short": "하락=숏"}


def label(key):
    """전략 키를 한글 이름으로 (표 칸 안에 | 가 들어가면 안 된다)."""
    p = key.split("|")
    if p[0] == "bh":
        return "사서 보유"
    if p[0] == "combo":
        return f"[{CLF[p[1]]}] 횡보:{OSC[p[2]]}({MODE[p[3]]}) + 추세:{TRD[p[4]]}({MODE[p[5]]})"
    if p[0] == "osc_only":
        return f"[{CLF[p[1]]}] 횡보만:{OSC[p[2]]}({MODE[p[3]]})"
    if p[0] == "trend_only":
        return f"[{CLF[p[1]]}] 추세만:{TRD[p[2]]}({MODE[p[3]]})"
    if p[0] == "always_osc":
        return f"항상 오실레이터:{OSC[p[1]]}({MODE[p[2]]})"
    return f"항상 추세:{TRD[p[1]]}({MODE[p[2]]})"


def label_spy(k):
    if k.startswith("replica_with"):
        return "기존 규칙 간이 복제 (SPY40/TLT20/GLD20/IEF20 + 코인 5%)"
    if k.startswith("replica_no"):
        return "기존 규칙 간이 복제, 코인 없음"
    return "SPY 단독: " + label("bh" if k == "SPY SPY 보유" else k[4:])


def pc(x, d=1):
    return "-" if x is None else f"{x * 100:.{d}f}%"


def row(name, m, extra=""):
    name = label(name)
    if name == "사서 보유":
        m = {**m, "trades": None, "time_in_market": None, "win_rate": None}
    return f"| {name} | {pc(m['cagr'])} | {m['sharpe']:.2f} | {pc(m['mdd'], 0)} | {m.get('trades') or '-'} | {pc(m.get('time_in_market'), 0)} | {pc(m.get('win_rate'), 0)} |{extra}"


print("## 개발 구간 표")
for f, d in dv["families"].items():
    pcb = f"{round(d['primary_cost_bp'])}bp"
    print(f"\n### {NAMES[f]} (비용 한쪽 {pcb}), 개발 구간")
    print("| 전략 | 연수익 | 샤프 | 최대낙폭 | 거래 | 시장 체류 | 승률 |\n|---|---|---|---|---|---|---|")
    for k, det in d["dev_detail"].items():
        print(row(k, det["dev"]["by_cost"][pcb]))
    print(f"\n보정 후 통과(홀름 p<0.05, 알파>0): {d['n_significant_holm']}개 / 최소 홀름 p = {d['min_holm_p']:.3f}")

print("\n## 봉인 구간 표")
for f, d in ho["families"].items():
    pcb = f"{round(d['primary_cost_bp'])}bp"
    print(f"\n### {NAMES[f]} (비용 {pcb}), 봉인 구간 2022-01 ~")
    print("| 전략 | 연수익 | 샤프 | 최대낙폭 | 거래 | 시장 체류 | 승률 | 알파 t | 홀름 p | 생존 |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in d["rows"]:
        m = r["hold"]["by_cost"][pcb]
        ex = f" {r['hold_alpha_t']:.2f} | {r['hold_holm_p']:.2f} | {'예' if r['survives'] else '아니오'} |" if not r["is_baseline"] else " - | - | - |"
        print(row(r["key"], m, ex))
    b = [r for r in d["rows"] if r["key"] == "bh"][0]["hold"]["by_cost"][pcb]
    print(f"| (참고) 사서 보유 | {pc(b['cagr'])} | {b['sharpe']:.2f} | {pc(b['mdd'], 0)} | | | | | | |")

print("\n## 비용 단계별 연수익 (봉인 구간) 과 손익분기")
for f, d in ho["families"].items():
    print(f"\n### {NAMES[f]}")
    print("| 전략 | 0bp | 5bp | 10bp | 15bp | 25bp | 연수익 0 되는 비용 | 사서 보유와 같아지는 비용 |\n|---|---|---|---|---|---|---|---|")
    for r in d["rows"]:
        bc = r["hold"]["by_cost"]
        be = r["hold"]["break_even"]
        print(f"| {label(r['key'])} | " + " | ".join(pc(bc[f'{c}bp']['cagr']) for c in (0, 5, 10, 15, 25)) + f" | {be['zero_bp'] if be['zero_bp'] is not None else '200+'}bp | {be['vs_bh_bp'] if be['vs_bh_bp'] is not None else '200+'}bp |")

print("\n## 장세별 분해 (봉인 구간, 비용 후가 아닌 총수익 연율)")
for f, d in ho["families"].items():
    print(f"\n### {NAMES[f]}")
    print("| 전략 | 장세 | 비중 | 전략 연율 | 같은 시기 사서 보유 연율 |\n|---|---|---|---|---|")
    best = max((r for r in d["rows"] if not r["is_baseline"]), key=lambda r: r["hold"]["by_cost"][pcb]["sharpe"])
    for r in [best]:
        br = r["hold"].get("by_regime")
        if not br:
            continue
        for reg, v in br.items():
            if v["share"] > 0.005:
                print(f"| {label(r['key'])} | {reg} | {pc(v['share'], 0)} | {pc(v['strategy_ann'])} | {pc(v['bh_ann'])} |")

print("\n## 판정기 진단 (개발 구간)")
for f in ("us_etf", "crypto_1d"):
    print(f"\n### {NAMES[f]}")
    print("| 판정기 | 장세 | 머문 비중 | 이후 20봉 추세 효율 | 이후 20봉 평균 수익 | 올랐던 비율 |\n|---|---|---|---|---|---|")
    for clf, x in dv["families"][f]["diagnostics"]["classifier"].items():
        for reg in ("UP", "DOWN", "SIDE", "UNC"):
            v = x[reg]
            print(f"| {CLF[clf]} | {reg} | {pc(v['share'], 0)} | {v['fwd_efficiency'] or 0:.3f} | {pc(v['fwd_return'])} | {pc(v['fwd_up_share'], 0)} |")

print("\n## SPY 단독: 기존 규칙 간이 복제와 비교")
for w, t in (("dev", "2005~2021"), ("hold", "2022~"), ("all", "전체")):
    print(f"\n### {t}\n| 전략 | 연수익 | 샤프 | 최대낙폭 |\n|---|---|---|---|")
    for k, m in ho["spy_vs_replica"][w].items():
        print(f"| {label_spy(k)} | {pc(m['cagr'])} | {m['sharpe']:.2f} | {pc(m['mdd'], 0)} |")

print("\n## 부품별 기여 (개발 구간, 전체 변형 평균)")
import numpy as np

print("| 시장 | 횡보 엔진을 붙이면 샤프 평균 변화 | 더 좋아진 비율 | 하락장에 숏을 쓰면 샤프 평균 변화 | 사서 보유보다 샤프 높은 변형 | 사서 보유보다 낙폭 얕은 변형 | 보정 전 p<0.05 | 보정 후 통과 |\n|---|---|---|---|---|---|---|---|")
for f, D in dv["families"].items():
    V = D["variants"]
    ds, cs = [], []
    for k, v in V.items():
        if v["spec"][0] == "combo":
            _, clf, o, om, tr, dn = v["spec"]
            ds.append(v["sharpe"] - V["|".join(["trend_only", clf, tr, dn])]["sharpe"])
        if v["spec"][0] == "trend_only" and v["spec"][3] == "short":
            cs.append(v["sharpe"] - V["|".join(["trend_only", v["spec"][1], v["spec"][2], "cash"])]["sharpe"])
    nb = [v for k, v in V.items() if k != "bh"]
    bh = D["bh_dev"]
    print(f"| {NAMES[f]} | {np.mean(ds):+.2f} | {np.mean(np.array(ds) > 0) * 100:.0f}% | {np.mean(cs):+.2f} | {sum(v['sharpe'] > bh['sharpe'] for v in nb)}/{len(nb)} | {sum(v['mdd'] > bh['mdd'] for v in nb)}/{len(nb)} | {sum(v['alpha_p'] < 0.05 for v in nb)} | {D['n_significant_holm']} |")

print("\n## 장세별 엔진 수익 (개발 구간, 연율, 가림 없이 항상 켠 엔진 평균; 종목·판정기 ADX)")
for f in ("us_etf", "crypto_1d"):
    e = dv["families"][f]["diagnostics"]["engine_by_regime"]["adx"]
    print(f"\n### {NAMES[f]}\n| 엔진 | 상승장 | 하락장 | 횡보장 | 불분명 |\n|---|---|---|---|---|")
    print(f"| 사서 보유 | " + " | ".join(pc(e["bh_ann"][r]) for r in ("UP", "DOWN", "SIDE", "UNC")) + " |")
    for k, v in e["engines_mean"].items():
        a, m = k.split("|")
        name = ("오실레이터 5종 평균" if a == "always_osc" else "추세추종 3종 평균") + f" ({MODE[m]})"
        print(f"| {name} | " + " | ".join(pc(v[r]) for r in ("UP", "DOWN", "SIDE", "UNC")) + " |")
    print("| (각 장세에 머문 비중) | " + " | ".join(pc(e["share"][r], 0) for r in ("UP", "DOWN", "SIDE", "UNC")) + " |")
