"""알고리즘 매매 과거 시험 (지수 확장) — SPY 에서 쓴 '시장 스위치' 규칙(A, B50, B0)을 다른 지수·업종 ETF 에 그대로 돌린다.
실제 주문·증권사 연결·API 키 없음. 과거 가격으로만 계산한다. 규칙·비용·세금 근사는 research/backtest_algo.py 와 같다.

미리 정한 규칙 (결과를 보기 전에 고정, 변형 목록이 전부):
  A         그 지수 ETF 를 사서 계속 보유 (기준선)
  B50_s1    신호 1 이 '높다'면 절반을 단기국채로, B0_s1 은 전부 단기국채로
  B50_s2    신호 2 로 같은 규칙, B0_s2
  신호 1: SPY/VIX/신용 스프레드로 만든 기존 '시장이 4주 안에 6% 넘게 빠질 확률' 그대로.
  신호 2: 같은 모델을 그 지수 자신의 목표와 추세로 다시 맞춤.
          - 목표: 그 지수가 4주 안에 -6% × k 이하로 빠짐. k = 2005년 이전(2000~2004) 주간 변동성의 (그 지수 / SPY) 비.
            (시험 해 자료는 쓰지 않는다. 변동성이 큰 지수는 더 깊은 하락을, 작은 지수는 더 얕은 하락을 목표로 삼는다.)
          - 특성: 변동성 지수(QQQ 는 VXN, 나머지는 VIX; DIA 의 VXD 는 2005-11 부터, RVX 는 자료 없음) + 신용 스프레드 + 그 지수 자신의 추세 3개.
  '높다' = 그 해 훈련 구간 확률의 상위 15% 기준값 (해마다 훈련 자료만으로 다시 정함).
시험 규칙: 해마다 그 해 시작 전에 결과가 끝난 자료로 모델을 다시 맞춤 (2005~, 신호 2 가 늦게 시작하면 두 신호가 모두 있는 첫 주부터).
주간: 금요일 종가로 판단, 다음 거래일 종가에 거래. 비용 한쪽 0.15%. 세금 근사는 backtest_algo 와 같다.

    python research/backtest_algo_indexes.py [--out research/results_algo_indexes.json] [--log research/cache/indexes.log]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import backtest_algo as ba  # noqa: E402
import drop_model as dm  # noqa: E402

CACHE = HERE / "cache"
BROAD = {"QQQ": "나스닥 100", "DIA": "다우", "IWM": "러셀 2000 소형주", "MDY": "S&P 400 중형주"}
SECTORS = {"XLK": "기술", "XLF": "금융", "XLE": "에너지", "XLV": "헬스케어", "XLY": "경기소비재", "XLP": "필수소비재",
           "XLI": "산업재", "XLB": "소재", "XLU": "유틸리티"}
NAMES = {"SPY": "S&P 500 (참고)", **BROAD, **SECTORS}
VOL_INDEX = {"QQQ": "^VXN"}              # 나머지는 ^VIX
CUT_BASE = ba.MKT_CUT                    # SPY 의 목표 -6%
K_SPAN = ("2000-01-01", "2004-12-31")    # 신호 2 목표 크기를 정하는 자료 구간 (시험 해 이전)
SIGNALS = ("s1", "s2")
STRATEGIES = ["A"] + [f"{b}_{s}" for s in SIGNALS for b in ("B50", "B0")]
OWN_FEATURES = ["vix_l", "credit", "spy_tr", "spy_dd", "spy13"]       # 이름은 같고, 값은 그 지수 자신의 것 (market_features 재사용)
EARLY_YEARS = (2000, 2001, 2002)
SYMS = ["SPY", *BROAD, *SECTORS]


def vol_ratio(idx_w, spy_w, span=K_SPAN):
    """신호 2 의 목표 배율 k: span 구간 주간 수익률 표준편차의 (그 지수 / SPY). 시험 해 자료는 쓰지 않는다."""
    a, b = idx_w.loc[span[0]:span[1]], spy_w.loc[span[0]:span[1]]
    ra, rb = (a / a.shift(1) - 1), (b / b.shift(1) - 1)
    ok = ra.notna() & rb.notna()
    return float(ra[ok].std() / rb[ok].std())


def own_target(idx_w, k):
    """그 지수가 4주(주간 종가 기준) 안에 CUT_BASE × k 이하로 빠졌나 (1/0, 미정이면 NaN)."""
    return ba.tail_flag(idx_w.to_frame("X"), ba.H, CUT_BASE * k)["X"].to_numpy(float)


def own_features(idx_d, vol_d, credit):
    """신호 2 의 특성: 변동성 지수, 신용 스프레드, 그 지수의 40주 이평 대비, 52주 고점 대비, 13주 수익."""
    return dm.market_features(idx_d.dropna(), vol_d.dropna(), credit)


def common_start(*probs, first_test=ba.FIRST_TEST):
    """두 신호 확률이 모두 있는 첫 주 (그 이전은 한쪽 신호가 없어 비교가 공정하지 않다). first_test 이전이면 first_test."""
    first = max(p.first_valid_index() for p in probs)
    return max(first, pd.Timestamp(f"{first_test}-01-01"))


def switch_weights(rule, valid, pm, thr):
    """(지수, 현금) 비중 표. rule 은 'A', 'B50', 'B0'."""
    W = np.zeros((len(valid), 2))
    for i, t in enumerate(valid):
        W[i] = (1.0, 0.0) if rule == "A" else ba.market_weights(rule, pm.get(t, np.nan), thr.get(t.year))
    return pd.DataFrame(W, index=valid, columns=["IDX", "CASH"])


def run_one(sym, R_idx, cash_ret, signals, ref_start, log_fn=print):
    """한 지수: 신호별 A/B50/B0 시뮬레이션. signals: {'s1': (pm, thr), 's2': (pm, thr)}.
    시험 구간 = 두 신호가 모두 있는 첫 주 ~ 마지막 (체결가·현금 수익이 있는 주)."""
    ok = R_idx.notna() & cash_ret.notna()
    valid = R_idx.index[ok.to_numpy() & (R_idx.index >= ref_start)]
    two = pd.DataFrame({"IDX": R_idx.loc[valid], "CASH": cash_ret.loc[valid]})
    cash_v = cash_ret.loc[valid]
    sims = {}
    for name in STRATEGIES:
        rule, sig = (name.split("_") + [None])[:2] if name != "A" else ("A", None)
        pm, thr = signals[sig] if sig else (None, None)
        sims[name] = ba.simulate(switch_weights(rule, valid, pm, thr), two, cash_v, cash_col="CASH")
    return sims, valid, cash_v


def early_hold(daily_sym, years=EARLY_YEARS):
    """참고: 2000~2002 에 그냥 보유했다면 (모델은 이때 쓸 수 없어 B 는 시험 불가). 일별 종가 기준 연 수익률."""
    s = daily_sym.dropna()
    out = {}
    for y in years:
        p = s[s.index.year == y]
        prev = s[s.index.year == y - 1]
        if len(p) > 200 and len(prev):
            out[str(y)] = float(p.iloc[-1] / prev.iloc[-1] - 1)
    return out


def switch_effect(res):
    """A 대비 B 의 변화 요약 (연수익 비용 후 차이, 최대낙폭 개선, 샤프 차이)."""
    a = res["A"]
    out = {}
    for n in STRATEGIES[1:]:
        r = res[n]
        out[n] = {"연수익 변화(%p, 비용 후)": 100 * (r["연수익률(비용 후)"] - a["연수익률(비용 후)"]),
                  "최대낙폭 개선(%p)": 100 * (r["최대낙폭"] - a["최대낙폭"]),
                  "샤프 변화": r["샤프"] - a["샤프"]}
    return out


def clean(o):
    """JSON 에 NaN 이 들어가지 않도록 NaN/inf -> None (재귀)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


# ---------------------------------------------------------------- 전체 실행

def load_inputs():
    with open(CACHE / "index_etf_long.pkl", "rb") as f:
        daily = pickle.load(f).sort_index().astype("float64")
    macro = pd.read_csv(CACHE / "macro_daily.csv", parse_dates=["date"]).set_index("date")
    return daily, macro


def run(out_path, log_path=None):
    lg = lambda m: ba.log(m, log_path)
    daily, macro = load_inputs()
    daily = daily.loc["1999-01-01":]
    syms = [s for s in SYMS if s in daily.columns]
    cw, ex, last_day, exec_day = ba.week_tables(daily[syms])
    credit = macro["credit"].dropna()
    spy_w = cw["SPY"]

    # 신호 1: SPY 모델 (backtest_algo 와 같음), 지수와 무관하게 한 번만
    mk1 = dm.market_features(daily["SPY"], daily["^VIX"], credit).reindex(cw.index)
    pm1, thr1 = ba.walk_forward_market(mk1, ba.tail_flag(spy_w.to_frame("SPY"), ba.H, ba.MKT_CUT)["SPY"].to_numpy(float))
    lg(f"신호 1 (SPY) 완료: 확률 시작 {pm1.first_valid_index().date()}")

    # 현금 주간 수익률 (기존과 같은 정의)
    irx = macro["irx"].ffill().reindex(daily.index, method="ffill")
    days = (exec_day.shift(-1) - exec_day).dt.days
    ld = last_day.dropna()
    cash_ret = pd.Series(irx.reindex(ld.index.map(last_day)).to_numpy() / 100 * days.reindex(ld.index).to_numpy() / 365, index=ld.index).reindex(cw.index)
    R_all = (ex.shift(-1) / ex - 1)
    R_all = R_all.where(R_all.abs() < 20)

    res_all, meta = {}, {}
    for sym in syms:
        vol_sym = VOL_INDEX.get(sym, "^VIX")
        k = 1.0 if sym == "SPY" else vol_ratio(cw[sym], spy_w)
        y2 = own_target(cw[sym], k)
        mk2 = own_features(daily[sym], daily[vol_sym], credit).reindex(cw.index)
        pm2, thr2 = ba.walk_forward_market(mk2, y2, feats=OWN_FEATURES)
        if pm2.first_valid_index() is None:
            lg(f"{sym}: 신호 2 를 만들 수 없음 (자료 부족) — 건너뜀")
            continue
        start = common_start(pm1.reindex(cw.index), pm2)
        sims, valid, cash_v = run_one(sym, R_all[sym], cash_ret, {"s1": (pm1, thr1), "s2": (pm2, thr2)}, start)
        res = {n: ba.summarize(s, cash_v) for n, s in sims.items()}
        for n in STRATEGIES[1:]:
            res[n]["기준 대비"] = {"기준": "A", **ba.excess_stats(sims[n]["net"], sims["A"]["net"])}
        res["A"]["세금 후(끝까지 보유, 마지막에 한 번 팖)"] = ba.tax_deferred((1 + sims["A"]["net"]).prod() - 1, len(valid) / ba.WEEKS_PER_YEAR)
        ycheck = {"s1": ba.tail_flag(cw[sym].to_frame("X"), ba.H, CUT_BASE)["X"].to_numpy(float), "s2": y2}
        checks = {s: ba.market_check(pm, th, ycheck[s], valid) for s, (pm, th) in {"s1": (pm1, thr1), "s2": (pm2, thr2)}.items()}
        res_all[sym] = {"이름": NAMES[sym], "결과": res, "A 대비": switch_effect(res), "신호 확인": checks}
        meta[sym] = {"시험 기간": [str(valid.min().date()), str(valid.max().date())], "주 수": len(valid),
                     "신호 2 변동성 지수": vol_sym, "신호 2 목표(4주 하락)": CUT_BASE * k, "k": k,
                     "참고: 2000~2002 보유 수익률": early_hold(daily[sym])}
        lg(f"{sym} 완료: {meta[sym]['시험 기간']}, k={k:.2f}, A={res['A']['연수익률(비용 후)']:.3f}, "
           f"B50_s1={res['B50_s1']['연수익률(비용 후)']:.3f}, B50_s2={res['B50_s2']['연수익률(비용 후)']:.3f}")
    out = {"규칙": {"가정": {"비용(한쪽)": ba.COST, "시작 자금(원)": ba.START_KRW, "양도세": ba.TAX_RATE, "공제(원/년)": ba.TAX_FREE_KRW,
                           "B 기준 분위": ba.THRESH_Q, "기본 목표": f"{ba.H}주 {CUT_BASE:.0%} (신호 2 는 지수별 k 배)",
                           "신호 2 k 계산 구간": list(K_SPAN)},
                 "전략": STRATEGIES,
                 "신호": {"s1": "SPY/VIX/신용 기존 시장 하락 확률", "s2": "그 지수 자신의 하락 목표·추세로 다시 맞춤 (QQQ 는 VXN)"}},
           "지수": res_all, "메타": meta,
           "2000~2002": "해마다 다시 맞추려면 학습 자료가 150주 이상 필요해 첫 시험은 2005년부터다. 2000~2002 는 보유 수익률만 참고로 적는다.",
           "단기국채": "^IRX (3개월 국채금리)"}
    out = clean(out)
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_algo_indexes.json"))
    ap.add_argument("--log", default=str(CACHE / "indexes.log"))
    a = ap.parse_args()
    run(a.out, a.log)
