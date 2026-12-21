"""results_ma40w.json -> docs/MA40W.md 에 붙일 표(마크다운)를 표준출력으로 낸다.   python research/make_ma40w_tables.py"""
import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parent / "results_ma40w.json").read_text(encoding="utf-8"))
S = R["series"]
NAME = {"SP500_IDX": "S&P 500 지수", "SPY": "SPY (S&P 500 ETF)", "NASDAQ_IDX": "나스닥 종합지수", "QQQ": "QQQ (나스닥100 ETF)",
        "KOSPI_IDX": "코스피 지수", "KODEX200": "KODEX 200", "BTC": "비트코인"}
VN = {"sma40w": "40주 단순(기본)", "sma40w_b1": "40주 ±1% 띠", "sma40w_b3": "40주 ±3% 띠", "ema40w": "40주 지수평균",
      "sma200d": "200일선(참고)", "sma10m": "10개월선(참고)"}
p = lambda x, d=1: "-" if x is None else f"{x * 100:.{d}f}%"       # noqa: E731
f2 = lambda x: "-" if x is None else f"{x:.2f}"                       # noqa: E731


def main():
    for k, s in S.items():
        h = s["hold"]["headline"]
        print(f"\n### {NAME[k]} ({s['eval_start']} ~ {s['eval_end']}, 비교 비용 한쪽 {R['meta']['headline_cost_bp']['BTC' if k == 'BTC' else 'equity']}bp, 다음 월요일 시가 체결)\n")
        print("| 방식 | 연수익 | 샤프 | 최대낙폭 | 시장에 있던 비율 | 연 거래 횟수 | 휘핍소(왕복 손실≤8주) | 최악의 해 |\n|---|---|---|---|---|---|---|---|")
        wy = h.get("worst_year")
        print(f"| 사서 보유 | {p(h['cagr'])} | {f2(h['sharpe'])} | {p(h['mdd'], 0)} | 100% | {h['trades_per_year']:.1f} | - | {wy['year']}년 {p(wy['return'], 0)} |")
        for v, x in s["variants"].items():
            m = x["headline"]; wy = m.get("worst_year")
            print(f"| {VN[v]} | {p(m['cagr'])} | {f2(m['sharpe'])} | {p(m['mdd'], 0)} | {p(m['time_in_market'], 0)} | {m['trades_per_year']:.1f} | {m['whipsaws']} / 왕복 {m['round_trips']} | {wy['year']}년 {p(wy['return'], 0)} |")
    print("\n### 비용·체결 시점별 연수익 (40주 단순, 사서 보유 괄호)\n")
    print("| 계열 | 비용 0 | 5bp | 10bp | 25bp | 금요일 종가 체결(10bp) |\n|---|---|---|---|---|---|")
    for k, s in S.items():
        g, hg = s["variants"]["sma40w"]["grid"], s["hold"]["grid"]
        row = " | ".join(f"{p(g['open'][str(b)]['cagr'])} ({p(hg['open'][str(b)]['cagr'])})" for b in (0, 5, 10, 25))
        print(f"| {NAME[k]} | {row} | {p(g['close']['10']['cagr'])} ({p(hg['close']['10']['cagr'])}) |")
    print("\n### 위기 구간 (40주 단순 vs 사서 보유, 구간 수익률 / 구간 중 최대낙폭)\n")
    print("| 계열 | 구간 | 40주 규칙 | 사서 보유 | 비고 |\n|---|---|---|---|---|")
    for k, s in S.items():
        for n, c in s["variants"]["sma40w"]["crisis"].items():
            print(f"| {NAME[k]} | {n} | {p(c['strat'], 0)} (낙폭 {p(c['strat_mdd'], 0)}) | {p(c['hold'], 0)} (낙폭 {p(c['hold_mdd'], 0)}) | {'일부 구간만(' + c['from'] + '부터)' if c['partial'] else ''} |")
    print("\n### 10년 단위 (40주 단순 vs 사서 보유, 연수익 / 최대낙폭)\n")
    print("| 계열 | 기간 | 40주 규칙 | 사서 보유 |\n|---|---|---|---|")
    for k, s in S.items():
        for n, d in s["variants"]["sma40w"]["decades"].items():
            print(f"| {NAME[k]} | {n} ({d['start'][:7]}~{d['end'][:7]}) | {p(d['strat_cagr'])} / {p(d['strat_mdd'], 0)} | {p(d['hold_cagr'])} / {p(d['hold_mdd'], 0)} |")
    print("\n### 굴러가는 창 (40주 단순)\n")
    print("| 계열 | 창 | 창 개수 | 연수익이 보유보다 높았던 비율 | 낙폭이 보유보다 작았던 비율 | 연수익 차이 중앙값 | 최악 |\n|---|---|---|---|---|---|---|")
    for k, s in S.items():
        r = s["variants"]["sma40w"]["rolling"]
        if r:
            print(f"| {NAME[k]} | {r['window_years']}년 | {r['windows']} | {p(r['share_cagr_beats_hold'], 0)} | {p(r['share_mdd_better'], 0)} | {p(r['median_cagr_diff'])}p | {p(r['worst_cagr_diff'])}p |")
    print("\n### 봉인 구간 확인 (개발 구간 샤프가 가장 높았던 변형)\n")
    print("| 계열 | 봉인 시작 | 개발 최고 변형 | 그 변형 봉인 구간 연수익 / 샤프 / 낙폭 | 같은 구간 사서 보유 | 40주 단순 봉인 구간 |\n|---|---|---|---|---|---|")
    for k, s in S.items():
        sel = s["selection"]; b = sel["dev_best"]; ho, hh = sel["holdout_of_best"], sel["holdout_hold"]; pp = s["variants"]["sma40w"]["holdout"]
        t = lambda m: "-" if not m else f"{p(m['cagr'])} / {f2(m['sharpe'])} / {p(m['mdd'], 0)}"      # noqa: E731
        print(f"| {NAME[k]} | {s['holdout_start']} | {VN[b]} | {t(ho)} | {t(hh)} | {t(pp)} |")
    print("\n### 통계 검정 (샤프가 사서 보유보다 높은지, 단측 p값)\n")
    print("| 계열 | 변형 | 전체 구간 p | Holm 보정 | 봉인 구간 p | Holm 보정 |\n|---|---|---|---|---|---|")
    for k, s in S.items():
        for v, x in s["variants"].items():
            a, b = x["test"]["full"], x["test"].get("holdout")
            print(f"| {NAME[k]} | {VN[v]} | {a['p']:.3f} | {a['p_holm']:.2f} | {'-' if not b else format(b['p'], '.3f')} | {'-' if not b else format(b['p_holm'], '.2f')} |")
    print("\n검정 요약:", R["tests_full"], R["tests_holdout"])
    print("\n### 세금 반영(미국 ETF, 연수익)\n")
    print("| 계열 | 방식 | 세전 | 세후 |\n|---|---|---|---|")
    for k in ("SPY", "QQQ"):
        s = S[k]
        print(f"| {NAME[k]} | 사서 보유 | {p(s['hold']['headline']['cagr'])} | {p(s['variants']['sma40w']['tax']['hold_after_tax_cagr'])} |")
        for v, x in s["variants"].items():
            print(f"| {NAME[k]} | {VN[v]} | {p(x['headline']['cagr'])} | {p(x['tax']['strat_after_tax_cagr'])} |")
    print("\n### 코스피 현금 금리 민감도 (미국 단기금리를 현금 수익으로 가정)\n")
    for k in ("KOSPI_IDX", "KODEX200"):
        x = S[k]["variants"]["sma40w"]["cash_sensitivity_us_rate"]
        print(f"- {NAME[k]}: 40주 {p(x['strat']['cagr'])} / 샤프 {f2(x['strat']['sharpe'])}, 사서 보유 {p(x['hold']['cagr'])} / {f2(x['hold']['sharpe'])}")


if __name__ == "__main__":
    main()
