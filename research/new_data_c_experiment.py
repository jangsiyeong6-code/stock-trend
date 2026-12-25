"""새 자료 C(SEC 공시 사건 · 실적/재무 · 시장 전체 포지셔닝)가 예측을 좋게 하는가? — 앱의 공식은 바꾸지 않고 연구만 한다.

틀은 research/new_data_b_experiment.py 와 같다 (같은 패널·같은 분할·같은 평가 함수를 그대로 가져다 쓴다).
  * 큰 하락 확률 4개(1주 -5% / 1개월 -10% / 12주 -20% / 6개월 -20%): drop_model.py 의 '2단계 모델'.
  * 오를 확률 3개(1개월 / 6개월 / 1년 뒤 종가가 지금보다 높은가).
  각각에 새 특성 묶음을 더한 모델과 '같은 행'에서 비교 (새 특성이 있는 행만 남겨 두 모델이 같은 행으로 학습·시험).
규칙: 2022-01-01 전에 결과가 끝난 행으로만 학습, 2022+ 로 시험. 비교는 전부 센다(묶음 x 목표). p 는 h주 덩어리 군집 단측 t 검정(Brier 차이), 본페로니로 비교 수만큼 곱한다.
미래 정보 방지: 모든 공시·재무 값은 '접수일'이 속한 주의 **다음 주**부터 쓴다 (금요일 장 마감 뒤 접수된 것이 그 주 종가에 반영됐다고 착각하지 않도록 한 주 늦춘다).
      시장 전체 자료(VIX·CFTC)는 그 주 금요일까지 알려진 값이다 (CFTC 는 기준 화요일 + 3일 = 금요일 공개).
별도로 '사건 기준율'(어떤 공시가 뜬 뒤 6개월 안에 -20% 이상 빠진 비율)을 센다: 같은 해·같은 변동성 구간(5분위)의 다른 종목-주 평균과 견준다.

    python research/new_data_c_experiment.py            # 결과: research/results_new_data_c.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import new_data_b_experiment as nb  # noqa: E402

DATA = ROOT / "data"
OUT = HERE / "results_new_data_c.json"
nb.TRAIN_START = pd.Timestamp("2017-01-01")         # 공시는 2016 부터 있으므로 B 보다 1년 더 일찍부터 (공매도 이력 제약이 없다)
nb.new_features = lambda weeks, tickers: {}          # B 의 특성은 여기서 쓰지 않는다 (패널만 가져온다)
SPLIT = nb.SPLIT

GROUPS = {
    "NT 지연공시(10-K·10-Q)": ["nt52"],
    "8-K 위험 항목(감사인교체·정정·상장요건·파산·손상)": ["i401_52", "i402_52", "i301_52", "i103_52", "i206_52", "i502_26"],
    "증자 공시(S-3·424B)": ["offer26", "s3_52"],
    "공시 전체": ["nt52", "i401_52", "i402_52", "i301_52", "i103_52", "i206_52", "i502_26", "offer26", "s3_52"],
    "실적 서프라이즈(SUE·전년비)": ["sue", "eps_pct", "rev_yoy"],
    "실적 후 표류(발표 주 수익률·이후)": ["ear_gap", "ear_ret", "ear_recent"],
    "실적 전체": ["sue", "eps_pct", "rev_yoy", "ear_gap", "ear_ret", "ear_recent"],
    "재무 품질(발생액·부채·이자보상·희석)": ["accruals", "leverage", "intcov", "dilution"],
    "부실 점수(Altman Z·Ohlson O·현금소진)": ["altman_z", "ohlson_o", "gc_proxy"],
    "재무 전체": ["accruals", "leverage", "intcov", "dilution", "altman_z", "ohlson_o", "gc_proxy"],
    "VIX 기간구조": ["vts_short", "vts_mid", "vts_long"],
    "CFTC 선물 포지션": ["cot_es_lev", "cot_es_am", "cot_nq_lev"],
    "시장 포지셔닝 전체": ["vts_short", "vts_mid", "vts_long", "cot_es_lev", "cot_es_am", "cot_nq_lev"],
}
GROUPS["전부"] = sorted({c for k in ("공시 전체", "실적 전체", "재무 전체", "시장 포지셔닝 전체") for c in GROUPS[k]},
                       key=lambda c: [c for k in ("공시 전체", "실적 전체", "재무 전체", "시장 포지셔닝 전체") for c in GROUPS[k]].index(c))
STALE = {"fund": 60, "sue": 20, "shares": 80}


# ---------------------------------------------------------------- 순수 함수 (tests/test_collect_filings_earnings.py 에서 시험)

def prev_year_match(f, col):
    """각 행의 '1년 전 같은 분기' 값 (분기말 날짜가 364일 +-20일 안에서 가장 가까운 행)."""
    l = f[["ticker", "end"]].copy()
    l["end_py"] = l["end"] - pd.Timedelta(days=364)
    r = f[["ticker", "end", col]].rename(columns={"end": "end_r", col: col + "_py"}).sort_values("end_r")
    m = pd.merge_asof(l.sort_values("end_py"), r, left_on="end_py", right_on="end_r", by="ticker", direction="nearest",
                      tolerance=pd.Timedelta(days=20))
    return m.set_index(["ticker", "end"])[col + "_py"]


def ttm(f, col):
    """최근 4개 분기 합 (4분기가 이어져 있을 때만: 첫 분기말~마지막 분기말 250~290일)."""
    g = f.groupby("ticker")
    s = g[col].transform(lambda x: x.rolling(4, min_periods=4).sum())
    span = g["end"].transform(lambda x: x - x.shift(3)).dt.days
    return s.where(span.between(250, 290))


def fund_rows(f):
    """분기 재무 표(data/fundamentals_quarterly.csv.gz) -> 종목·공개일별 특성 행. 모두 그 분기 공시 접수일(avail) 기준."""
    f = f.sort_values(["ticker", "end"]).reset_index(drop=True)
    f["avail"] = f.groupby("ticker")["avail"].cummax()                         # 늦게 접수된 과거 분기가 있어도 공개 시점이 거꾸로 가지 않게
    key = ["ticker", "end"]
    for c in ("eps", "rev"):
        f[c + "_py"] = prev_year_match(f, c).reindex(pd.MultiIndex.from_frame(f[key])).to_numpy()
    f["eps_diff"] = f["eps"] - f["eps_py"]
    sd = f.groupby("ticker")["eps_diff"].transform(lambda x: x.shift(1).rolling(8, min_periods=4).std())
    f["sue"] = (f["eps_diff"] / sd.clip(lower=0.01)).clip(-10, 10)
    f["rev_yoy"] = (f["rev"] / f["rev_py"].where(f["rev_py"] > 0) - 1).clip(-1, 3)
    for c in ("ni", "cfo", "opinc", "intexp", "rev", "pretax"):
        if c in f:
            f[c + "_ttm"] = ttm(f, c)
    f["ni_ttm_py"] = f.groupby("ticker")["ni_ttm"].shift(4)
    ta = f["assets"].where(f["assets"] > 0)
    liab = f["liab"].fillna(f["assets"] - f["equity"])
    f["accruals"] = ((f["ni_ttm"] - f["cfo_ttm"]) / ta).clip(-1, 1)
    f["leverage"] = (liab / ta).clip(0, 3)
    intexp = f["intexp_ttm"].where(f["intexp_ttm"] > 0)
    f["intcov"] = (f["opinc_ttm"] / intexp).clip(-5, 30).fillna(pd.Series(np.where(f["opinc_ttm"].notna(), 30.0, np.nan), index=f.index))   # 이자 비용이 없으면 부담 없음(30)
    wc = (f["ca"] - f["cl"]) / ta
    f["wc_ta"], f["tl"], f["tl_ta"] = wc, liab, liab / ta
    f["re_ta"] = (f["re"] / ta).clip(-5, 2)
    f["ebit_ta"] = (f["opinc_ttm"] / ta).clip(-2, 1)
    f["sales_ta"] = (f["rev_ttm"] / ta).clip(0, 5)
    nita = (f["ni_ttm"] / ta).clip(-2, 1)
    futl = (f["cfo_ttm"] / liab.where(liab > 0)).clip(-2, 2)
    intwo = ((f["ni_ttm"] < 0) & (f["ni_ttm_py"] < 0)).astype(float).where(f["ni_ttm_py"].notna())
    chin = ((f["ni_ttm"] - f["ni_ttm_py"]) / (f["ni_ttm"].abs() + f["ni_ttm_py"].abs()).replace(0, np.nan))
    f["ohlson_o"] = (-1.32 - 0.407 * np.log(ta / 1e6) + 6.03 * f["tl_ta"].clip(0, 3) - 1.43 * wc.clip(-2, 2) + 0.0757 * (f["cl"] / f["ca"].where(f["ca"] > 0)).clip(0, 10)
                     - 1.72 * (liab > f["assets"]).astype(float) - 2.37 * nita - 1.83 * futl + 0.285 * intwo - 0.521 * chin).clip(-10, 10)
    burn = -f["cfo_ttm"].where(f["cfo_ttm"] < 0)
    f["gc_proxy"] = ((f["equity"] < 0) & (f["cfo_ttm"] < 0) & (f["cash"] < burn)).astype(float).where(f["cfo_ttm"].notna() & f["equity"].notna() & f["cash"].notna())
    return f


def altman_z(wc_ta, re_ta, ebit_ta, sales_ta, mve, tl):
    """Altman Z' (제조업 공개기업형): 1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 시총/부채 + 1.0 매출/TA. 시총은 그 주 종가 x 발행주식수."""
    return (1.2 * wc_ta + 1.4 * re_ta + 3.3 * ebit_ta + 0.6 * (mve / tl.where(tl > 0)).clip(0, 50) + 1.0 * sales_ta).clip(-5, 15)


def vix_term(m):
    """VIX 기간구조 세 값 (로그 비율): 짧은쪽 = log(VIX9D/VIX), 중간 = log(VIX/VIX3M), 긴쪽 = log(VIX3M/VIX6M). 0 보다 크면 역전(단기 공포)."""
    return pd.DataFrame({"vts_short": np.log(m["vix9d"] / m["vix"]), "vts_mid": np.log(m["vix"] / m["vix3m"]), "vts_long": np.log(m["vix3m"] / m["vix6m"])}, index=m.index)


def event_lift(rows, flag, ycol, expected_col):
    """한 사건의 기준율 = 사건 행에서 ycol(1=큰 하락)의 평균, 기대 = 같은 해·변동성 구간 평균(expected_col)의 사건 행 평균, 배율 = 기준율/기대."""
    e = rows[flag]
    n = int(len(e))
    if n == 0:
        return None
    return {"사건 수": n, "사건 후 비율": float(e[ycol].mean()), "같은 해·변동성 평균": float(e[expected_col].mean()),
            "배율": float(e[ycol].mean() / e[expected_col].mean()) if e[expected_col].mean() > 0 else None}


# ---------------------------------------------------------------- 행렬 만들기

def to_matrix(df, col, weeks, tickers, fill=0.0):
    m = df.pivot_table(index="week", columns="ticker", values=col, aggfunc="sum")
    return m.reindex(index=weeks, columns=tickers).fillna(fill)


def filing_features(weeks, tickers):
    ev = pd.read_csv(DATA / "filings_events_weekly.csv.gz", parse_dates=["week"])
    M = {c: to_matrix(ev, c, weeks, tickers) for c in ["nt10k", "nt10q", "i401", "i402", "i502", "i301", "i103", "i206", "i202", "s3", "b424"]}
    last = ev["week"].max()
    roll = lambda m, n: m.shift(1).rolling(n, min_periods=1).sum()          # noqa: E731  (그 주 접수는 다음 주부터)
    nt = M["nt10k"] + M["nt10q"]
    F = {"nt52": (roll(nt, 52) > 0).astype(float), "i401_52": (roll(M["i401"], 52) > 0).astype(float),
         "i402_52": (roll(M["i402"], 52) > 0).astype(float), "i301_52": (roll(M["i301"], 52) > 0).astype(float),
         "i103_52": (roll(M["i103"], 52) > 0).astype(float), "i206_52": (roll(M["i206"], 52) > 0).astype(float),
         "i502_26": np.log1p(roll(M["i502"], 26)), "offer26": np.log1p(roll(M["b424"], 26)), "s3_52": (roll(M["s3"], 52) > 0).astype(float)}
    late = pd.Series(weeks > last + pd.Timedelta(days=7), index=weeks)
    F = {k: v.mask(late, axis=0) for k, v in F.items()}
    return F, M, {k: M[k] for k in ("nt10k", "nt10q", "i401", "i402", "i502", "i301", "i103", "i206", "s3", "b424")}


def earnings_features(weeks, tickers, i202, cw, spy, fr):
    """발표 주(8-K 2.02 접수 주) 이후의 흐름 + 분기 실적 서프라이즈."""
    pos = pd.DataFrame(np.where(i202.to_numpy() > 0, np.arange(len(weeks))[:, None], np.nan), index=weeks, columns=tickers).ffill()
    # 발표 주 e 가 t-1 이하인 가장 최근 발표 (그 주 접수는 다음 주부터 알 수 있음)
    pos = pos.shift(1)
    idx = np.arange(len(weeks))[:, None] - pos.to_numpy()
    close, sclose = cw.to_numpy(), spy.reindex(weeks).to_numpy()[:, None]
    e = pos.to_numpy()
    ok = ~np.isnan(e)
    ei = np.where(ok, e, 0).astype(int)
    cols = np.arange(len(tickers))[None, :]
    c_before = close[np.maximum(ei - 1, 0), cols]
    c_e = close[ei, cols]
    s_before, s_e = sclose[np.maximum(ei - 1, 0), 0], sclose[ei, 0]
    recent = ok & (idx >= 1) & (idx <= 13)
    gap = (c_e / c_before - 1) - (s_e / s_before - 1)
    ret = (close / c_before - 1) - (sclose / s_before - 1)
    F = {"ear_gap": pd.DataFrame(np.where(recent, np.clip(gap, -0.5, 0.5), 0.0), index=weeks, columns=tickers),
         "ear_ret": pd.DataFrame(np.where(recent, np.clip(ret, -0.8, 1.0), 0.0), index=weeks, columns=tickers),
         "ear_recent": pd.DataFrame(recent.astype(float), index=weeks, columns=tickers)}
    # 분기 서프라이즈 (재무 표의 공개일 기준, 다음 주부터)
    t = fr[["ticker", "avail", "sue", "eps_diff", "rev_yoy"]].dropna(subset=["sue"])
    a = nb.asof_by_week(t, ["sue", "eps_diff", "rev_yoy"], "avail", weeks, STALE["sue"])
    F["sue"] = a["sue"].shift(1)
    F["eps_pct"] = (a["eps_diff"].shift(1) / cw.shift(1)).clip(-0.1, 0.1)
    F["rev_yoy"] = a["rev_yoy"].shift(1)
    F = {k: v.reindex(columns=tickers) for k, v in F.items()}
    first = pd.Series(weeks > weeks[0] + pd.Timedelta(days=7 * 13), index=weeks)
    for k in ("ear_gap", "ear_ret", "ear_recent"):
        F[k] = F[k].where(first, np.nan, axis=0)
    return F


def fundamental_features(weeks, tickers, fr, cw):
    sh_tab = pd.read_csv(DATA / "shares_outstanding.csv.gz", parse_dates=["avail"])
    sh = nb.asof_by_week(sh_tab, ["shares"], "avail", weeks, STALE["shares"])["shares"].reindex(columns=tickers)
    cols = ["accruals", "leverage", "intcov", "ohlson_o", "gc_proxy", "wc_ta", "re_ta", "ebit_ta", "sales_ta", "tl"]
    a = nb.asof_by_week(fr[["ticker", "avail", *cols]], cols, "avail", weeks, STALE["fund"])
    a = {k: v.shift(1).reindex(columns=tickers) for k, v in a.items()}
    mve = cw * sh.shift(1)
    F = {c: a[c] for c in ("accruals", "leverage", "intcov", "ohlson_o", "gc_proxy")}
    F["altman_z"] = altman_z(a["wc_ta"], a["re_ta"], a["ebit_ta"], a["sales_ta"], mve, a["tl"])
    F["dilution"] = (sh / sh.shift(52) - 1).clip(-0.5, 1.0).shift(1)
    return F


def market_features(weeks):
    m = pd.read_csv(DATA / "market_positioning_weekly.csv.gz", parse_dates=["week"]).set_index("week").reindex(weeks)
    out = vix_term(m)
    for c in ("cot_es_lev", "cot_es_am", "cot_nq_lev"):
        out[c] = m[c]
    return out


# ---------------------------------------------------------------- 패널 · 사건 기준율

def build_panel():
    A = nb.build_panel()                                   # 종목 특성 · 목표 · 시장 1단계 확률 (B 와 같은 정의)
    cw = nb.weekly_matrix()
    weeks, tickers = cw.index, list(cw.columns)
    fr = fund_rows(pd.read_csv(DATA / "fundamentals_quarterly.csv.gz", parse_dates=["end", "avail"]))
    ev_f, M, EV = filing_features(weeks, tickers)
    spy = nb.yf_daily("SPY", "spy_d")
    spy_w = spy.groupby(spy.index.to_period("W-SAT").start_time).last().reindex(weeks)
    F = {**ev_f, **earnings_features(weeks, tickers, M["i202"], cw, spy_w, fr), **fundamental_features(weeks, tickers, fr, cw)}
    st = pd.DataFrame({k: v.stack(future_stack=True) for k, v in F.items()})
    st.index.names = ["week", "ticker"]
    A = A.merge(st.reset_index(), on=["week", "ticker"], how="left")
    mk = market_features(weeks)
    for c in mk.columns:
        A[c] = A["week"].map(mk[c])
    return A, EV, weeks, tickers


def first_event_flag(m, quiet=26):
    """사건이 있는 주 중 직전 quiet 주에 같은 사건이 없던 주만 1."""
    had = (m > 0).astype(float)
    prior = had.shift(1).rolling(quiet, min_periods=1).sum().fillna(0)
    return ((had > 0) & (prior == 0)).stack(future_stack=True)


def event_base_rates(A, EV, weeks):
    """사건별 6개월·12주·1개월 큰 하락 비율과 6개월·1년 상승 비율. 기대 = 같은 해·변동성 5분위의 평균."""
    A = A.copy()
    A["year"] = A["week"].dt.year
    A["vq"] = A.groupby("week")["lvol"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    targets = {"drop26": "6개월 안에 -20% 이상", "drop12": "12주 안에 -20% 이상", "drop4": "1개월 안에 -10% 이상", "up26": "6개월 뒤 종가가 더 높음", "up52": "1년 뒤 종가가 더 높음"}
    avail = [t for t in targets if t in A.columns]
    for t in avail:
        A[f"exp_{t}"] = A.groupby(["year", "vq"])[t].transform("mean")
    defs = {"NT 10-K(연차 보고서 지연 신고)": EV["nt10k"], "NT 10-Q(분기 보고서 지연 신고)": EV["nt10q"], "8-K 4.01 감사인 교체": EV["i401"],
            "8-K 4.02 재무제표 비신뢰·정정": EV["i402"], "8-K 3.01 상장 유지 요건 미달 통지": EV["i301"], "8-K 1.03 파산 신청": EV["i103"],
            "8-K 2.06 자산 손상": EV["i206"], "8-K 5.02 임원·이사 변동(CEO/CFO 구분 못 함)": EV["i502"],
            "S-3 증자 등록": EV["s3"], "424B 증자·공모 설명서": EV["b424"]}
    first = pd.DataFrame({k: first_event_flag(m) for k, m in defs.items()}).reset_index()
    first.columns = ["week", "ticker", *defs.keys()]
    A = A.merge(first, on=["week", "ticker"], how="left")
    rows = []
    quarter = A["week"].dt.to_period("Q").astype(str).to_numpy()
    for name in defs:
        flag = A[name].fillna(False).astype(bool)
        r = {"사건": name, "표본": "2017~(전 기간)"}
        for t in avail:
            sub = A[flag & A[t].notna()]
            lift = event_lift(sub, np.ones(len(sub), bool), t, f"exp_{t}")
            if lift is None:
                continue
            # 분기 군집 부트스트랩으로 배율의 신뢰구간 (겹치는 구간이 많아 단순 표준오차는 너무 좁다)
            q = quarter[(flag & A[t].notna()).to_numpy()]
            obs, exp_ = sub[t].to_numpy(), sub[f"exp_{t}"].to_numpy()
            uq = np.unique(q)
            rng = np.random.default_rng(0)
            sums = {u: (obs[q == u].sum(), exp_[q == u].sum()) for u in uq}
            arr = np.array([sums[u] for u in uq])
            boots = []
            for _ in range(2000):
                pick = arr[rng.integers(0, len(uq), len(uq))]
                if pick[:, 1].sum() > 0:
                    boots.append(pick[:, 0].sum() / pick[:, 1].sum())
            lift["배율 95% 구간"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None
            lift["전체 평균"] = float(A.loc[A[t].notna(), t].mean())
            r[targets[t]] = lift
        rows.append(r)
    # 규칙 기반 부실 대용치 (재무 표 규칙: 자기자본 < 0 이고 영업현금흐름 < 0 이고 현금 < 1년 소진액): 사건이 아니라 상태
    gc = A["gc_proxy"] == 1
    r = {"사건": "부실 대용치(자기자본<0 & 현금이 1년 소진액보다 적음) — 상태", "표본": "상태가 켜진 주-종목 전부"}
    for t in avail:
        sub = A[gc & A[t].notna()]
        lift = event_lift(sub, np.ones(len(sub), bool), t, f"exp_{t}")
        if lift:
            lift["전체 평균"] = float(A.loc[A[t].notna(), t].mean())
            r[targets[t]] = lift
    rows.append(r)
    return rows


MKT_GROUPS = {"VIX 기간구조": ["vts_short", "vts_mid", "vts_long"], "CFTC 선물 포지션": ["cot_es_lev", "cot_es_am", "cot_nq_lev"],
              "시장 포지셔닝 전체": ["vts_short", "vts_mid", "vts_long", "cot_es_lev", "cot_es_am", "cot_nq_lev"]}


def market_stage_tests(tally):
    """시장 자료는 종목 단계가 아니라 1단계(S&P 500 ETF 가 h주 안에 MKT_CUT 넘게 빠질 확률)에 넣어 본다. 학습 = 결과가 SPLIT 전에 끝난 주(2011~), 시험 = SPLIT 이후 주.
    기준 = 앱의 1단계 특성(VIX 수준·추세·낙폭 등) 그대로, 새 = 거기에 새 열 추가. 주 하나가 한 행이라 표본이 작다(시험 약 200주)."""
    from scipy import stats  # noqa: F401
    spy_d, vix_d = nb.yf_daily("SPY", "spy_d"), nb.yf_daily("^VIX", "vix_d")
    mk = nb.dm.market_features(spy_d, vix_d, None)
    spy_w = nb.dm.weekly_close(spy_d)
    mk["spy"] = spy_w
    new = market_features(mk.index)
    out = []
    for g, extra in MKT_GROUPS.items():
        for h, cut in nb.MKT_CUT.items():
            mn = nb.fwd_min(spy_w.to_frame("s"), h)["s"].reindex(mk.index)
            y = (mn <= cut).astype(float).where(mn.notna())
            Xb = mk[nb.MKT_COLS]
            Xn = pd.concat([Xb, new[extra]], axis=1)
            ok = Xn.notna().all(axis=1) & y.notna()
            end = mk.index + pd.Timedelta(days=7 * h)
            tr, te = (ok & (end <= SPLIT)).to_numpy(), (ok & (mk.index >= SPLIT)).to_numpy()
            if tr.sum() < 300 or te.sum() < 100:
                out.append({"변형": g, "목표": f"시장 하락 {h}주", "계산": "표본 부족"})
                continue
            fits = {}
            for key, X in (("기준", Xb), ("새 특성", Xn)):
                m = nb.dm.fit_logit(X[tr].to_numpy(float), y[tr].to_numpy(float), lam=10.0)
                fits[key] = nb.dm.predict_logit(m, X[te].to_numpy(float))
            yt = y[te].to_numpy(float)
            diff = (fits["새 특성"] - yt) ** 2 - (fits["기준"] - yt) ** 2
            m_, se, gg, p = nb.p4.t_p_better(nb.p3.block_ids(mk.index[te], h), diff)
            r = {"변형": g, "목표": f"시장 하락 {h}주(S&P 500 ETF {cut:.0%} 넘게)", "건수": {"학습": int(tr.sum()), "시험": int(te.sum())},
                 "기준(새 특성 없음)": nb.loss_metrics(fits["기준"], yt, mk.index[te].year.to_numpy()), "새 특성 있음": nb.loss_metrics(fits["새 특성"], yt, mk.index[te].year.to_numpy()),
                 "Brier 차이(새-기준)": float(m_), "p(개선)": float(p)}
            r["AUC 차이"] = r["새 특성 있음"]["AUC"] - r["기준(새 특성 없음)"]["AUC"]
            r["ECE 차이"] = r["새 특성 있음"]["ECE"] - r["기준(새 특성 없음)"]["ECE"]
            tally.append(("mkt", h, g))
            out.append(r)
            print(f"[시장] {g[:12]:12s} {h:>2d}주 Brier {r['기준(새 특성 없음)']['Brier']:.5f} -> {r['새 특성 있음']['Brier']:.5f} AUC {r['기준(새 특성 없음)']['AUC']:.3f} -> "
                  f"{r['새 특성 있음']['AUC']:.3f} n={r['건수']['시험']} p {p:.3f}", flush=True)
    return out


# ---------------------------------------------------------------- 실행

def coverage():
    out = {}
    for f, col, label in (("filings_events_weekly.csv.gz", "week", "공시 사건(주별 건수)"), ("fundamentals_quarterly.csv.gz", "end", "분기 재무(XBRL)"),
                          ("market_positioning_weekly.csv.gz", "week", "시장 포지셔닝(주별)")):
        p = DATA / f
        d = pd.read_csv(p, parse_dates=[col])
        out[f] = {"설명": label, "행": int(len(d)), "종목": int(d["ticker"].nunique()) if "ticker" in d else None, "처음": str(d[col].min().date()),
                  "마지막": str(d[col].max().date()), "MB": round(p.stat().st_size / 1e6, 2)}
    m = pd.read_csv(DATA / "market_positioning_weekly.csv.gz", parse_dates=["week"])
    out["시장 열별 마지막 값 날짜"] = {c: str(m.loc[m[c].notna(), "week"].max().date()) for c in m.columns[1:]}
    return out


def run_all(path=OUT):
    A, EV, weeks, tickers = build_panel()
    avail = {g: all(c in A.columns for c in cols) for g, cols in GROUPS.items()}
    results, tally = [], []
    targets = [("drop", h) for h in nb.DROP] + [("up", h) for h in nb.UP_H]
    reference = [nb.run_one(A, kind, h, "기준 전체 표본(새 특성 없음)", [], []) for kind, h in targets]
    for g, cols in GROUPS.items():
        if not avail[g]:
            continue
        for kind, h in targets:
            results.append(nb.run_one(A, kind, h, g, cols, tally))
            r = results[-1]
            if "p(개선)" in r:
                print(f"{g[:24]:24s} {kind}{h:<3d} Brier {r['기준(새 특성 없음)']['Brier']:.5f} -> {r['새 특성 있음']['Brier']:.5f}  "
                      f"AUC {r['기준(새 특성 없음)']['AUC']:.3f} -> {r['새 특성 있음']['AUC']:.3f}  n={r['건수']['시험']}  p {r['p(개선)']:.3f}", flush=True)
    market = market_stage_tests(tally)
    n = len(tally)
    for r in results + market:
        if "p(개선)" in r:
            r["p 본페로니"] = min(1.0, r["p(개선)"] * n)
    cols_all = sorted({c for cols in GROUPS.values() for c in cols} & set(A.columns))
    base_rates = event_base_rates(A, EV, weeks)
    out = {"설명": __doc__.split("\n")[0], "분할": f"학습 = 결과가 {SPLIT.date()} 전에 끝난 행, 시험 = {SPLIT.date()}+ 시작 행", "비교 수": n,
           "본페로니 기준 p": 0.05 / max(n, 1), "특성 채워진 비율(패널 전체)": {c: float(A[c].notna().mean()) for c in cols_all},
           "기준 전체 표본": reference, "자료 범위": coverage(), "패널 행": int(len(A)), "사건 기준율": base_rates, "결과": results, "시장 단계(S&P 500 ETF) 결과": market}
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    run_all(ap.parse_args().out)
