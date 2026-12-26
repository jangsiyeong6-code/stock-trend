"""분기 실적 발표 전후의 주가 움직임 (미국 시가총액 3억 달러 이상, 시점 정확 목록 + 폐지 종목 포함). 연구만, 앱·모델 파일은 바꾸지 않음. 규칙 기반, AI/LLM 없음.

설명: docs/EARNINGS_MOVES.md.   python -W ignore research/earnings_moves.py [--refresh]

세 가지 질문 (결과를 보기 전에 정함):
  A. 실적 발표 주에는 주간 변동이 얼마나 더 크고, 큰 하락(−5%·−10%·−20%) 주는 얼마나 더 자주 나오나.
  B. 앱의 1주·1개월·12주·6개월 큰 하락 확률(data/drop_model.json)은 '그 기간 안에 실적 발표가 있을 종목'에서 낮게/높게 나오나. (연구용 덧붙임 시험 포함)
  C. 실적 발표 주에 크게 오르거나 내린 뒤, 그 방향으로 1–3개월 더 가나(실적 후 표류, PEAD). 비용을 빼고도 남나.

실적 발표일 (시점 정확): 자료 창고 sec_filings (SEC 공시 색인, 상장폐지 회사 포함, 회사 고유번호 CIK 기준).
  분기·연차 보고서(10-Q·10-K·10-KT)마다, 그 보고서의 결산일(report_date)부터 접수일 사이에 접수된 8-K 항목 2.02(실적 발표)가 있으면 그 가장 이른 접수를 발표로 쓰고(근거 'k8'),
  없으면 보고서 접수일 자체를 쓴다(근거 'periodic'; 실제 발표보다 늦을 수 있어 비교용 '깨끗한 구간'에서는 뺀다).
  접수 시각(UTC)을 뉴욕 시간으로 바꿔 오후 4시 이후·주말이면 반응일을 다음 영업일로 본다. 반응 주 = 반응일이 속한 일요일 시작 주.
  data/earnings_dates.csv·data/earnings_results.csv 는 '오늘 목록' 종목만 있어서(폐지 종목 없음 = 생존 편향) 쓰지 않는다.

반칙 막기 (중요):
  * '이 주 안에 실적이 있다'를 실제 발표일로 정하면 '발표 때까지 살아남았다'는 미래 정보가 들어간다(폐지될 종목은 발표가 없으므로 깃발이 0). B 의 본 분석은 과거 발표일만으로 만든 '예상 발표 주'(작년 같은 분기 +52주, 직전 발표 +13주)를 쓴다.
    실제 발표일 깃발은 '반칙 시연'으로만 따로 낸다.
  * 폐지 종목은 가격이 끝난 뒤 앞선 연구와 같은 규칙(delisted_measure.with_terminal)으로 폐지 주 수익률을 붙이되, A(주간 변동 비교)에서는 그 합성 마지막 주를 뺀다. C(표류)에서는 넣는다(실적 후 파산하는 종목이 짧은 쪽 수익에 중요).
  * 목록: 그 주에 시가총액 3억 달러 이상인 종목만(W.elig). X(오늘은 작아진 살아 있는 종목)·D(폐지) 포함.
사전 기준(CRITERIA)은 아래. 결과를 본 뒤 바꾸지 않았다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import delisted_measure as dmz  # noqa: E402
import drop_model as dm  # noqa: E402
import drop_plus_failure_risk as dpf  # noqa: E402

DATA = ROOT / "data"
CACHE = HERE / "cache"
OUT = HERE / "results_earnings_moves.json"
WAREHOUSE = Path(os.environ.get("STOCK_DATA_DIR", "C:/stock-data"))
SEED = 20261226
MOVE_MIN = 0.03
TEST_YEARS = (2022, 2023, 2024, 2025, 2026)
EVENT_YEARS = tuple(range(2018, 2027))
PERIODS = {"2018–2020": (2018, 2020), "2021–2023": (2021, 2023), "2024–2026": (2024, 2026)}
HORIZ = {1: -0.05, 4: -0.10, 12: -0.20, 26: -0.20}           # 앱과 같은 구간: 주 -> 큰 하락 기준
DRIFT_H = (4, 12)                                           # 1개월·3개월(12주; 13주는 다음 실적 주와 겹치기 쉬워 12주로)
BIG_UP, BIG_DN, Z_BIG = 0.10, -0.10, 2.0
COST_ONE_WAY, BORROW_YEAR = 0.003, 0.03                      # 한쪽 비용 0.3%, 공매도 빌리는 값 연 3%
START = pd.Timestamp("2018-01-07")
CRITERIA = {                                                 # 결과를 보기 전에 정한 기준
    "B 덧붙임: Brier 상대 개선": 0.01, "B 덧붙임: 해마다 더 나은 해(5년 중)": 4, "B 덧붙임: 홀름 보정 p": 0.05, "B 덧붙임: ECE 나빠지지 않음": True,
    "C 표류: 비용 뺀 거래당 초과수익": 0.01, "C 표류: 홀름 보정 p": 0.05, "C 표류: 사건 연도 중 양수인 해(9년 중)": 6, "C 표류: 3개 기간 모두 양수": True, "C 표류: 비용 2배에서도 양수": True}


# ---------------------------------------------------------------- 순수 함수 (tests/test_earnings_moves.py)

def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    out, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def reaction_date(acceptance_utc):
    """접수 시각(UTC 문자열) -> 시장이 반응하는 날: 뉴욕 시간 오후 4시 이후면 다음 영업일, 주말이면 월요일."""
    t = pd.to_datetime(pd.Series(acceptance_utc), utc=True, errors="coerce").dt.tz_convert("America/New_York")
    d = t.dt.tz_localize(None).dt.normalize()
    after = (t.dt.hour >= 16).astype(int)
    d = d + pd.to_timedelta(after, unit="D")
    wd = d.dt.day_of_week
    return d + pd.to_timedelta(np.where(wd == 5, 2, np.where(wd == 6, 1, 0)), unit="D")


def week_start(d):
    """날짜(Series) -> 그 날이 속한 일요일 시작 주."""
    d = pd.Series(pd.to_datetime(d))
    return (d - pd.to_timedelta((d.dt.day_of_week + 1) % 7, unit="D")).dt.normalize()


def match_events(f, max_lag_days=130):
    """한 회사의 공시 표 -> 실적 발표 사건표. f 열: form, filing_date, report_date, acceptance, items.
    보고서(10-Q·10-K·10-KT)마다 [결산일, 접수일] 안의 8-K 2.02 중 가장 이른 것을 발표로, 없으면 보고서 접수를 발표로."""
    per = f[f["form"].isin(["10-Q", "10-K", "10-KT"])].sort_values("filing_date")
    k8 = f[(f["form"] == "8-K") & f["items"].fillna("").str.contains("2.02", regex=False)].sort_values("acceptance")
    rows = []
    for p in per.itertuples():
        rd = p.report_date if pd.notna(p.report_date) else p.filing_date - pd.Timedelta(days=45)
        if (p.filing_date - rd).days > max_lag_days or p.filing_date < rd:
            continue
        c = k8[(k8["filing_date"] >= rd) & (k8["filing_date"] <= p.filing_date)]
        if len(c):
            rows.append((c.iloc[0]["acceptance"], "k8", rd))
        else:
            rows.append((p.acceptance, "periodic", rd))
    ev = pd.DataFrame(rows, columns=["acceptance", "src", "period_end"])
    if ev.empty:
        return ev.assign(react=pd.NaT, week=pd.NaT)
    ev["react"] = reaction_date(ev["acceptance"]).to_numpy()
    ev = ev.dropna(subset=["react"]).sort_values("react").drop_duplicates("react").reset_index(drop=True)
    ev["week"] = week_start(ev["react"])
    return ev


def clean_weeks(ev, weeks, max_gap_days=130):
    """'깨끗한 구간' 주 마스크: 연달아 두 발표가 모두 8-K 근거이고 간격이 130일 이하이면 그 사이 주(앞 발표 다음 주부터 뒤 발표 주까지)가 깨끗하다
    (그 안에 다른 발표가 빠져 있을 수 없다). 비교용 '발표 없는 주'가 실제로 발표 없는 주인 것만 남기려는 장치."""
    m = np.zeros(len(weeks), bool)
    e = ev.sort_values("react").reset_index(drop=True)
    for i in range(1, len(e)):
        a, b = e.iloc[i - 1], e.iloc[i]
        if a["src"] == "k8" and b["src"] == "k8" and (b["react"] - a["react"]).days <= max_gap_days:
            m |= (weeks > a["week"]) & (weeks <= b["week"])
    return m


def expected_flags(ev_weeks, weeks, h):
    """(예상) 발표 주 깃발: 주 w 의 끝에서 알 수 있는 과거 발표만으로, 앞으로 h주(w+1..w+h) 안에 발표가 있을 것으로 예상하나.
    규칙: 작년 같은 분기(발표 주 + 52주)와 직전 발표 + 13주 중 하나라도 그 구간에 들어가면 1. 이미 일어난 발표만 쓴다."""
    n = len(weeks)
    ev_idx = np.unique(np.asarray([weeks.get_loc(w) for w in ev_weeks if w in weeks], int))
    out = np.zeros(n, bool)
    for j in ev_idx:                                        # 작년 같은 분기: w + 1 <= j + 52 <= w + h  ->  w in [j+52-h, j+51]
        lo, hi = j + 52 - h, j + 51
        if hi >= 0 and lo <= n - 1:
            out[max(lo, 0):min(hi, n - 1) + 1] = True
    for a, b in zip(ev_idx, np.append(ev_idx[1:], n + 99)):  # 직전 발표 + 13주: 다음 발표 전(w <= b-1)에만 의미
        lo, hi = max(a + 13 - h, a), min(a + 12, b - 1, n - 1)
        if hi >= lo:
            out[lo:hi + 1] = True
    return out


def actual_flags(ev_weeks, weeks, h):
    """(반칙 시연) 실제로 앞으로 h주 안에 발표가 있었나. 폐지될 종목은 발표가 없어 0 이 되는 미래 정보가 들어 있다."""
    n = len(weeks)
    idx = np.unique(np.asarray([weeks.get_loc(w) for w in ev_weeks if w in weeks], int))
    out = np.zeros(n, bool)
    for j in idx:
        out[max(j - h, 0):max(j, 0)] = True                 # w in [j-h, j-1]
    return out


def _blocks(lo, L, block, nb, rng):
    st = rng.integers(0, L, nb)
    return lo + ((st[:, None] + np.arange(block)[None, :]) % L).ravel()[:L]


def block_boot_mean(week_idx, vals, B=2000, block=8, seed=SEED, one_sided_greater=True):
    """사건 수준 값(vals)의 평균과 같은 주끼리 묶은(블록) 부트스트랩 95% 구간, 평균이 0 이하라는 귀무가설의 한쪽 p."""
    v = np.asarray(vals, float)
    w = np.asarray(week_idx, int)
    ok = np.isfinite(v)
    v, w = v[ok], w[ok]
    if len(v) < 5:
        return {"평균": float("nan"), "구간": [float("nan")] * 2, "p": 1.0, "n": int(len(v))}
    nw = int(w.max()) + 1
    s = np.bincount(w, weights=v, minlength=nw)
    c = np.bincount(w, minlength=nw).astype(float)
    mu = v.mean()
    active = np.where(c > 0)[0]
    lo = int(active.min())
    L = int(active.max()) + 1 - lo
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(L / block))
    means, nulls = np.empty(B), np.empty(B)
    s0 = s - mu * c
    for i in range(B):
        idx = _blocks(lo, L, block, nb, rng)
        den = c[idx].sum()
        means[i] = s[idx].sum() / den if den else np.nan
        nulls[i] = s0[idx].sum() / den if den else np.nan
    p = float(np.nanmean(nulls >= mu)) if one_sided_greater else float(np.nanmean(np.abs(nulls) >= abs(mu)))
    return {"평균": float(mu), "구간": [float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))], "p": max(p, 1 / B), "n": int(len(v))}


def ratio_boot(a, b, B=500, block=8, seed=SEED):
    """같은 주끼리 묶은 부트스트랩으로 mean(a)/mean(b) 의 95% 구간. a, b = (주 번호 배열, 값 배열)."""
    wa, va = a
    wb, vb = b
    nw = int(max(wa.max(), wb.max())) + 1
    sa, ca = np.bincount(wa, weights=va, minlength=nw), np.bincount(wa, minlength=nw).astype(float)
    sb, cb = np.bincount(wb, weights=vb, minlength=nw), np.bincount(wb, minlength=nw).astype(float)
    act = np.where((ca > 0) | (cb > 0))[0]
    lo, L = int(act.min()), int(act.max()) + 1 - int(act.min())
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(L / block))
    out = np.empty(B)
    for i in range(B):
        idx = _blocks(lo, L, block, nb, rng)
        out[i] = (sa[idx].sum() / ca[idx].sum()) / (sb[idx].sum() / cb[idx].sum())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def logit(p):
    return dm.logit(p)


# ---------------------------------------------------------------- 1. 발표일 (SEC 공시 색인)

def ticker_cik_map(symbols):
    """심볼 -> CIK: us_master(지금·폐지 종목), pit_listings_finra, us_ticker_history 순."""
    import duckdb
    con = duckdb.connect(str(WAREHOUSE / "warehouse.duckdb"), read_only=True)
    out = {}
    for q in ("select ticker, cik from us_master where cik is not null", "select symbol as ticker, cik from pit_listings_finra where cik is not null",
              "select ticker, cik from us_ticker_history where cik is not null"):
        d = con.execute(q).df()
        for t, c in zip(d["ticker"], d["cik"]):
            if t in symbols and t not in out:
                out[t] = int(c)
    return out


def load_events(ciks):
    import duckdb
    con = duckdb.connect(str(WAREHOUSE / "warehouse.duckdb"), read_only=True)
    con.register("ck", pd.DataFrame({"cik": sorted(set(int(c) for c in ciks))}))
    f = con.execute("""select cik, form, filing_date, report_date, acceptance, items from sec_filings
                       where cik in (select cik from ck) and filing_date >= DATE '2015-06-01'
                         and (form in ('10-Q','10-K','10-KT') or (form = '8-K' and items like '%2.02%'))""").df()
    for c in ("filing_date", "report_date"):
        f[c] = pd.to_datetime(f[c])
    evs = {}
    for cik, g in f.groupby("cik"):
        e = match_events(g)
        if len(e):
            evs[int(cik)] = e
    return evs


# ---------------------------------------------------------------- 2. 세계와 표

def build_panels(W, evs, colcik):
    """(주 x 열) 깃발: E(실적 반응 주), CL(깨끗한 구간), EXP(예상 발표 있음), ACT(실제 발표 있음, 반칙 시연)."""
    wk = W.weeks
    cols = list(W.close.columns)
    E = np.zeros((len(wk), len(cols)), bool)
    CL = np.zeros_like(E)
    EXP = {h: np.zeros_like(E) for h in HORIZ}
    ACT = {h: np.zeros_like(E) for h in (4, 12)}
    cover = {"열": len(cols), "CIK 찾음": 0, "발표 4개 이상": 0}
    src_n = {"k8": 0, "periodic": 0}
    for j, c in enumerate(cols):
        cik = W.cik.get(c) if W.kind[c] == "D" else colcik.get(c)
        if cik is None:
            continue
        cover["CIK 찾음"] += 1
        ev = evs.get(int(cik))
        if ev is None or len(ev) < 4:
            continue
        cover["발표 4개 이상"] += 1
        for s in ev["src"]:
            src_n[s] += 1
        idx = wk.get_indexer(ev["week"])
        E[idx[idx >= 0], j] = True
        CL[:, j] = clean_weeks(ev, wk)
        for h in HORIZ:
            EXP[h][:, j] = expected_flags(ev["week"], wk, h)
        for h in ACT:
            ACT[h][:, j] = actual_flags(ev["week"], wk, h)
    return E, CL, EXP, ACT, cover, src_n


def terminal_mask(W):
    """D 열의 마지막 유효 주(폐지 주 합성 수익률이 붙는 곳)."""
    m = np.zeros(W.close.shape, bool)
    for j, c in enumerate(W.close.columns):
        if W.kind[c] == "D":
            lv = W.close[c].last_valid_index()
            if lv is not None:
                m[W.close.index.get_loc(lv), j] = True
    return m


# ---------------------------------------------------------------- 3. A. 발표 주의 움직임

def part_a(W, E, CL):
    wk = W.weeks
    close = W.close
    ret = (close / close.shift(1) - 1).to_numpy()
    sret = (W.spy / W.spy.shift(1) - 1).to_numpy()
    ex = ret - sret[:, None]
    sd26 = pd.DataFrame(ex).rolling(26, min_periods=20).std().shift(1).to_numpy()      # 직전 26주 초과수익률 표준편차(사전에 알 수 있는 값)
    base = W.elig.to_numpy() & np.isfinite(ret) & np.isfinite(sd26) & CL & ~terminal_mask(W) & (wk >= START)[:, None]
    yr = np.asarray(wk.year)[:, None] * np.ones((1, ret.shape[1]), int)
    wi = np.arange(len(wk))[:, None] * np.ones((1, ret.shape[1]), int)

    def stats(mask):
        r, x, z = ret[mask], ex[mask], np.abs(ex[mask]) / sd26[mask]
        return {"주-종목 수": int(mask.sum()), "평균 |수익률|": float(np.abs(r).mean()), "평균 |초과수익률|": float(np.abs(x).mean()), "변동 대비 |초과|(직전 26주 표준편차 몇 배)": float(z.mean()),
                "큰 하락 −5% 이하": float((r <= -0.05).mean()), "큰 하락 −10% 이하": float((r <= -0.10).mean()), "큰 하락 −20% 이하": float((r <= -0.20).mean()),
                "큰 상승 +10% 이상": float((r >= 0.10).mean()), "평균 수익률": float(r.mean()), "초과수익률 −10% 이하": float((x <= -0.10).mean())}

    def block(kind_mask):
        m = base & kind_mask
        e, n = stats(m & E), stats(m & ~E)
        ratios = {k: (e[k] / n[k] if n[k] else float("nan")) for k in e if k not in ("주-종목 수", "평균 수익률")}
        out = {"발표 주": e, "그 밖의 주": n, "배율": ratios}
        for key, f in (("평균 |수익률|", np.abs), ("큰 하락 −10% 이하", lambda a: (a <= -0.10).astype(float)), ("큰 하락 −5% 이하", lambda a: (a <= -0.05).astype(float))):
            out["배율"][key + " 95% 구간"] = ratio_boot((wi[m & E], f(ret[m & E])), (wi[m & ~E], f(ret[m & ~E])))
        per = []
        for j in range(ret.shape[1]):
            me, mn = (m & E)[:, j], (m & ~E)[:, j]
            if me.sum() >= 3 and mn.sum() >= 12:
                per.append(np.abs(ret[me, j]).mean() / np.abs(ret[mn, j]).mean())
        out["종목별 짝지은 |수익률| 배율 중앙값"] = {"값": float(np.median(per)), "종목 수": len(per), "배율>1 인 종목 비율": float(np.mean(np.asarray(per) > 1))}
        return out

    kinds = np.asarray([W.kind[c] for c in close.columns])
    res = {"전체": block(np.ones_like(E))}
    for nm, k in (("오늘 목록 종목(S)만", "S"), ("낙오 종목(X)만", "X"), ("폐지 종목(D)만", "D")):
        res[nm] = block(np.broadcast_to(kinds == k, E.shape))
    by_year = {}
    for y in EVENT_YEARS:
        m = base & (yr == y)
        e, n = stats(m & E), stats(m & ~E)
        by_year[str(y)] = {"발표 주 평균 |수익률|": e["평균 |수익률|"], "그 밖의 주": n["평균 |수익률|"], "배율": e["평균 |수익률|"] / n["평균 |수익률|"],
                          "큰 하락 −10% 발표 주": e["큰 하락 −10% 이하"], "큰 하락 −10% 그 밖": n["큰 하락 −10% 이하"], "발표 주 수": e["주-종목 수"]}
    res["해마다"] = by_year
    around = {}                                     # 발표 주 = 0, +1 = 발표 다음 주 ...
    for off in range(-3, 5):
        sh = np.roll(E, off, axis=0)
        if off > 0:
            sh[:off] = False
        elif off < 0:
            sh[off:] = False
        m = base & sh
        around[str(off)] = {"평균 |수익률|": float(np.abs(ret[m]).mean()), "큰 하락 −10% 이하": float((ret[m] <= -0.10).mean()), "n": int(m.sum())}
    res["발표 앞뒤 주"] = around
    res["기간별 배율"] = {}
    for nm, (a, b) in PERIODS.items():
        m = base & (yr >= a) & (yr <= b)
        e, n = stats(m & E), stats(m & ~E)
        res["기간별 배율"][nm] = {"평균 |수익률|": e["평균 |수익률|"] / n["평균 |수익률|"], "큰 하락 −10%": e["큰 하락 −10% 이하"] / n["큰 하락 −10% 이하"], "큰 하락 −5%": e["큰 하락 −5% 이하"] / n["큰 하락 −5% 이하"]}
    return res


# ---------------------------------------------------------------- 4. B. 앱 확률 (발표가 구간 안에 있나)

def part_b(W, E, EXP, ACT):
    model = dm.load_model()
    wk = W.weeks
    sf = dmz.stock_feature_frames(W.close, W.spy)
    mk = dm.market_features(dpf.load_daily("SPY"), dpf.load_daily("^VIX"), dpf.load_credit()).reindex(wk)
    ok = (sf["move"].abs() >= MOVE_MIN).to_numpy() & W.elig.to_numpy() & W.tmask.to_numpy() & (wk >= dpf.PANEL_START)[:, None]
    for k in dm.STOCK_FEATURES:
        ok &= np.isfinite(sf[k].to_numpy())
    ok &= np.isfinite(mk[dm.MARKET_FEATURES].to_numpy()).all(axis=1)[:, None]
    r, c = np.where(ok)
    A = pd.DataFrame({"week": wk[r], "col": W.close.columns[c].to_numpy()})
    for k in dm.STOCK_FEATURES:
        A[k] = sf[k].to_numpy()[r, c]
    for h, cut in HORIZ.items():
        fwd, _, drop = dmz.outcomes(W, h, -cut)
        A[f"y{h}"] = drop.to_numpy()[r, c]
        A[f"ret{h}"] = fwd.to_numpy()[r, c]
        A[f"end{h}"] = A["week"] + pd.Timedelta(days=7 * h)
        spec = model["horizons"][str(h)]
        pm1 = dm.predict_logit(spec["part1"]["full"], mk[dm.MARKET_FEATURES].to_numpy()[r])
        p = dm.predict_logit(spec["part2"]["full"], dm.stock_matrix(logit(pm1), {k: A[k].to_numpy() for k in dm.STOCK_FEATURES}))
        rc = spec.get("recalibration")
        A[f"app{h}"] = sigmoid(rc["a"] + rc["b"] * logit(p)) if rc else p
        A[f"exp{h}"] = EXP[h][r, c]
        if h in ACT:
            A[f"act{h}"] = ACT[h][r, c]
        cff = W.cff
        fmin = cff.iloc[::-1].rolling(h, min_periods=1).min().iloc[::-1].shift(-1) / cff - 1
        A[f"min{h}"] = fmin.where(W.tmask).to_numpy()[r, c]
        act_h = np.zeros_like(E)
        for (i, j) in np.argwhere(E):
            act_h[max(i - h, 0):i, j] = True
        A[f"realized{h}"] = act_h[r, c]
    res = {"행": int(len(A)), "종류별": {k: int(v) for k, v in pd.Series([W.kind[x] for x in A["col"]]).value_counts().items()}, "예상 발표 주 정확도": {}}
    for h in HORIZ:
        e, a = A[f"exp{h}"].to_numpy(bool), A[f"realized{h}"].to_numpy(bool)
        res["예상 발표 주 정확도"][str(h)] = {"예상=1 비율": float(e.mean()), "실제 발표 있음 비율": float(a.mean()), "예상 적중(예상=1 중 실제 있음)": float((a & e).sum() / max(e.sum(), 1)),
                                      "재현율(실제 있음 중 예상=1)": float((a & e).sum() / max(a.sum(), 1))}
    grp = {}
    for h in HORIZ:
        d = A[np.isfinite(A[f"y{h}"]) & np.isfinite(A[f"app{h}"])]
        g = {}
        pairs = [("예상 발표 있음", d[f"exp{h}"] == 1), ("예상 발표 없음", d[f"exp{h}"] == 0)]
        if h in ACT:
            pairs += [("(반칙 시연) 실제 발표 있음", d[f"act{h}"] == 1), ("(반칙 시연) 실제 발표 없음", d[f"act{h}"] == 0)]
        for nm, m in pairs:
            s = d[m]
            g[nm] = {"행": int(len(s)), "앱 확률 평균": float(s[f"app{h}"].mean()), "실제 큰 하락 비율": float(s[f"y{h}"].mean()), "차이(실제−앱, %p)": float(100 * (s[f"y{h}"].mean() - s[f"app{h}"].mean())),
                     "큰 하락한 행의 평균 최저 수익률": float(s.loc[s[f"y{h}"] == 1, f"min{h}"].mean()), "구간 끝 수익률 평균": float(s[f"ret{h}"].mean()), "구간 최저 수익률 평균": float(s[f"min{h}"].mean())}
        yrs = {}
        for y in sorted(set(d["week"].dt.year)):
            dy = d[d["week"].dt.year == y]
            e, n = dy[dy[f"exp{h}"] == 1], dy[dy[f"exp{h}"] == 0]
            if len(e) > 200 and len(n) > 200:
                yrs[str(y)] = {"예상 발표 있음 차이 %p": float(100 * (e[f"y{h}"].mean() - e[f"app{h}"].mean())), "없음 차이 %p": float(100 * (n[f"y{h}"].mean() - n[f"app{h}"].mean())), "행(있음)": int(len(e))}
        g["해마다"] = yrs
        grp[str(h)] = g
    res["그룹별 예측 대 실제"] = grp
    wf, pvals, keys = {}, [], []
    for h in HORIZ:
        d = A[np.isfinite(A[f"y{h}"]) & np.isfinite(A[f"app{h}"])].reset_index(drop=True)
        y = d[f"y{h}"].to_numpy(float)
        lo = logit(d[f"app{h}"].to_numpy(float))[:, None]
        XA, XB = lo, np.hstack([lo, d[f"exp{h}"].to_numpy(float)[:, None]])
        pa, pb, coef = np.full(len(d), np.nan), np.full(len(d), np.nan), {}
        for Y in TEST_YEARS:
            tr = (d[f"end{h}"] < pd.Timestamp(f"{Y}-01-01")).to_numpy()
            te = (d["week"].dt.year == Y).to_numpy()
            if tr.sum() < 500 or not te.any():
                continue
            ma, mb = dm.fit_logit(XA[tr], y[tr], lam=1.0), dm.fit_logit(XB[tr], y[tr], lam=1.0)
            pa[te], pb[te] = dm.predict_logit(ma, XA[te]), dm.predict_logit(mb, XB[te])
            sdv = np.asarray(mb["sd"])[1]
            coef[str(Y)] = float(np.asarray(mb["w"])[2] / sdv) if sdv > 0 else float("nan")
        te = np.isfinite(pa)
        t = dpf.paired_week_test(d.loc[te, "week"].to_numpy(), (pa[te] - y[te]) ** 2, (pb[te] - y[te]) ** 2, B=1000)
        by_year = {}
        for Y in TEST_YEARS:
            m = te & (d["week"].dt.year == Y).to_numpy()
            if m.any():
                by_year[str(Y)] = {"Brier 보정만": brier(pa[m], y[m]), "Brier 보정+발표 깃발": brier(pb[m], y[m]), "행": int(m.sum()), "개선": brier(pa[m], y[m]) - brier(pb[m], y[m])}
        ma_, mb_ = dpf.metrics(pa[te], y[te]), dpf.metrics(pb[te], y[te])
        wf[str(h)] = {"시험 행": int(te.sum()), "보정만": ma_, "보정+발표 깃발": mb_, "Brier 상대 개선": (ma_["Brier"] - mb_["Brier"]) / ma_["Brier"], "검정": t, "해마다": by_year,
                      "더 나은 해": int(sum(v["개선"] > 0 for v in by_year.values())), "깃발 계수(로짓 단위, 연도별)": coef}
        pvals.append(t["p"])
        keys.append(str(h))
    for k, p in zip(keys, holm(pvals)):
        w = wf[k]
        w["홀름 보정 p"] = float(p)
        w["사전 기준 충족"] = bool(w["Brier 상대 개선"] >= CRITERIA["B 덧붙임: Brier 상대 개선"] and w["더 나은 해"] >= CRITERIA["B 덧붙임: 해마다 더 나은 해(5년 중)"]
                                and p < CRITERIA["B 덧붙임: 홀름 보정 p"] and w["보정+발표 깃발"]["ECE"] <= w["보정만"]["ECE"])
    res["덧붙임 시험(해마다 앞으로 굴리기, 시험 2022–2026)"] = wf
    return res


# ---------------------------------------------------------------- 5. C. 실적 후 표류

def vol_quintile(sd, ok):
    """주마다 변동(sd) 5분위 (같은 주 안에서). 종목이 50개 미만인 주는 -1."""
    q = np.full(sd.shape, -1, int)
    for i in range(sd.shape[0]):
        m = ok[i] & np.isfinite(sd[i])
        if m.sum() >= 50:
            q[i, m] = np.minimum((pd.Series(sd[i, m]).rank(pct=True).to_numpy() * 5).astype(int), 4)
    return q


def control_forward(f, q, valid):
    """같은 주·같은 변동 5분위 종목의 평균 앞으로 수익률 (대조)."""
    ctrl = np.full(f.shape, np.nan)
    for i in range(f.shape[0]):
        for k in range(5):
            m = valid[i] & (q[i] == k)
            if m.sum() >= 20:
                ctrl[i, m] = f[i, m].mean()
    return ctrl


def part_c(W, E):
    wk = W.weeks
    close = W.close
    ret = (close / close.shift(1) - 1).to_numpy()
    sret = (W.spy / W.spy.shift(1) - 1).to_numpy()
    ex = ret - sret[:, None]
    sd26 = pd.DataFrame(ex).rolling(26, min_periods=20).std().shift(1).to_numpy()
    elig, tm = W.elig.to_numpy(), W.tmask.to_numpy()
    kinds = np.asarray([W.kind[c] for c in close.columns])
    q = vol_quintile(sd26, elig & tm)
    z = ex / sd26
    names = {"up10": "크게 오름(초과수익률 +10% 이상)", "dn10": "크게 내림(초과수익률 −10% 이하)", "upz": f"크게 오름(변동 대비 +{Z_BIG:g}배 이상)", "dnz": f"크게 내림(변동 대비 −{Z_BIG:g}배 이하)"}
    sigs = {names["up10"]: (E & (ex >= BIG_UP), +1), names["dn10"]: (E & (ex <= BIG_DN), -1), names["upz"]: (E & (z >= Z_BIG), +1), names["dnz"]: (E & (z <= -Z_BIG), -1)}
    res = {"사건 수": {}, "표류": {}}
    rows, fwds = {}, {}
    for h in DRIFT_H:
        fwd, _, _ = dmz.outcomes(W, h, 0.2)
        f = fwd.to_numpy()
        valid = elig & tm & np.isfinite(f) & (q >= 0) & np.isfinite(ex) & np.isfinite(sd26)
        abn = f - control_forward(f, q, valid)
        borrow = BORROW_YEAR * h / 52
        for nm, (mask, sign) in sigs.items():
            m = mask & valid & np.isfinite(abn) & (wk >= START)[:, None]
            ii, jj = np.where(m)
            if not len(ii):
                continue
            gross = sign * abn[ii, jj]
            cost = 2 * COST_ONE_WAY + (borrow if sign < 0 else 0.0)
            cost2 = 4 * COST_ONE_WAY + (borrow if sign < 0 else 0.0)
            rows[(h, nm)] = pd.DataFrame({"week": ii, "year": np.asarray(wk.year)[ii], "kind": kinds[jj], "abn": abn[ii, jj], "gross": gross, "net": gross - cost, "net2": gross - cost2})
    keyed = []
    for (h, nm), d in rows.items():
        key = f"{nm} / {h}주"
        res["사건 수"][key] = int(len(d))
        t = block_boot_mean(d["week"].to_numpy(), d["net"].to_numpy(), block=h)
        g = block_boot_mean(d["week"].to_numpy(), d["gross"].to_numpy(), block=h)
        a2 = block_boot_mean(d["week"].to_numpy(), d["abn"].to_numpy(), block=h, one_sided_greater=False)
        by_year = {str(y): {"평균 순수익": float(s["net"].mean()), "n": int(len(s))} for y, s in d.groupby("year")}
        per = {}
        for pn, (a, b) in PERIODS.items():
            s = d[(d["year"] >= a) & (d["year"] <= b)]
            per[pn] = {"평균 순수익": float(s["net"].mean()) if len(s) else float("nan"), "n": int(len(s))}
        res["표류"][key] = {"n": int(len(d)), "방향 초과수익(대조 뺀 앞으로 수익률)": a2, "방향 맞춘 총수익": g, "순수익(비용·빌리는 값 뺌)": t, "순수익, 비용 2배 평균": float(d["net2"].mean()),
                          "폐지 종목 빼고 순수익 평균": float(d[d["kind"] != "D"]["net"].mean()), "해마다": by_year, "기간별": per,
                          "종류별": {k: {"평균 순수익": float(s["net"].mean()), "n": int(len(s))} for k, s in d.groupby("kind")},
                          "양수인 해": int(sum(v["평균 순수익"] > 0 for v in by_year.values())), "해 수": len(by_year), "p(원래)": t["p"]}
        keyed.append(key)
    ls_keys = []
    for (up, dn) in ((names["up10"], names["dn10"]), (names["upz"], names["dnz"])):
        for h in DRIFT_H:
            if (h, up) not in rows or (h, dn) not in rows:
                continue
            su = rows[(h, up)].groupby("week")["net"].agg(["sum", "count"])
            sd_ = rows[(h, dn)].groupby("week")["net"].agg(["sum", "count"])
            wks = su.index.intersection(sd_.index)
            vals = 0.5 * (su.loc[wks, "sum"] / su.loc[wks, "count"] + sd_.loc[wks, "sum"] / sd_.loc[wks, "count"])
            tt = block_boot_mean(wks.to_numpy(), vals.to_numpy(), block=h)
            yrs = pd.Series(vals.to_numpy(), index=np.asarray(wk.year)[wks.to_numpy()]).groupby(level=0).mean()
            key = f"롱(오름)·숏(내림) / {'초과 10%' if up == names['up10'] else '변동 대비 2배'} / {h}주"
            res["표류"][key] = {"주 수": int(len(wks)), "순수익(두 쪽 반반, 주 단위 평균)": tt, "해마다": {str(k): float(v) for k, v in yrs.items()}, "양수인 해": int((yrs > 0).sum()), "해 수": int(len(yrs)), "p(원래)": tt["p"]}
            ls_keys.append(key)
    allk = keyed + ls_keys
    for k, p in zip(allk, holm([res["표류"][k]["p(원래)"] for k in allk])):
        r = res["표류"][k]
        r["홀름 보정 p"] = float(p)
        single = k in keyed
        mean = r["순수익(비용·빌리는 값 뺌)"]["평균"] if single else r["순수익(두 쪽 반반, 주 단위 평균)"]["평균"]
        per_ok = all(v["평균 순수익"] > 0 for v in r["기간별"].values()) if single else True
        cost2_ok = r["순수익, 비용 2배 평균"] > 0 if single else True
        r["사전 기준 충족"] = bool(mean >= CRITERIA["C 표류: 비용 뺀 거래당 초과수익"] and p < CRITERIA["C 표류: 홀름 보정 p"]
                                and r["양수인 해"] >= CRITERIA["C 표류: 사건 연도 중 양수인 해(9년 중)"] and per_ok and cost2_ok)
    res["비교 칸 수(홀름 한 묶음)"] = len(allk)
    path = {}                                             # 표류 모양: 발표 뒤 1–12주 누적 초과수익 (비용 전)
    for nm in (names["up10"], names["dn10"]):
        mask = sigs[nm][0]
        arr = []
        for h in range(1, 13):
            fwd, _, _ = dmz.outcomes(W, h, 0.2)
            f = fwd.to_numpy()
            valid = elig & tm & np.isfinite(f) & (q >= 0)
            ab = f - control_forward(f, q, valid)
            m = mask & valid & (wk >= START)[:, None] & np.isfinite(ab)
            arr.append(float(ab[m].mean()))
        path[nm] = arr
    res["발표 후 1–12주 누적 초과수익(대조 뺌, 비용 전)"] = path
    return res


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    wf = CACHE / "dpf_world.pkl"
    if wf.exists() and not a.refresh:
        W = pd.read_pickle(wf)
    else:
        W = dpf.build_world()
        pd.to_pickle(W, wf)
    print("세계:", W.close.shape, {k: sum(v == k for v in W.kind.values()) for k in "SXD"}, flush=True)
    cc = ticker_cik_map({c for c in W.close.columns if W.kind[c] != "D"})
    ciks = set(cc.values()) | set(W.cik.values())
    ef = CACHE / "earn_events.pkl"
    if ef.exists() and not a.refresh:
        evs = pd.read_pickle(ef)
    else:
        evs = load_events(ciks)
        pd.to_pickle(evs, ef)
    E, CL, EXP, ACT, cover, src_n = build_panels(W, evs, cc)
    kinds = np.asarray([W.kind[c] for c in W.close.columns])
    elig = W.elig.to_numpy()
    yrs = np.asarray(W.weeks.year)
    cov = {"열 수": cover["열"], "CIK 찾음": cover["CIK 찾음"], "발표 4개 이상 있는 열": cover["발표 4개 이상"], "발표 근거(건수)": src_n,
           "열 종류별 발표 있는 비율": {k: float(np.mean([E[:, j].any() for j in np.where(kinds == k)[0]])) for k in "SXD"},
           "그 시점 목록에 든 주-종목 중 깨끗한 구간 비율": float((CL & elig).sum() / elig.sum()),
           "연도별 목록 내 주-종목 중 발표 주 비율": {str(y): float((E & elig & (yrs == y)[:, None]).sum() / (elig & (yrs == y)[:, None]).sum()) for y in range(2018, 2027)}}
    print("발표일 커버리지:", cov, flush=True)
    res = {"설명": "실적 발표 전후 주가 움직임 (research/earnings_moves.py)", "기준(사전)": CRITERIA,
           "발표일 출처": "자료 창고 sec_filings (SEC 공시 색인: 10-Q/10-K/10-KT 접수일 + 8-K 항목 2.02), CIK 기준(폐지 종목 포함)", "커버리지": cov,
           "가정": {"한쪽 거래 비용": COST_ONE_WAY, "공매도 빌리는 값(연)": BORROW_YEAR, "큰 상승/하락": [BIG_UP, BIG_DN], "변동 대비 배수": Z_BIG, "표류 기간(주)": list(DRIFT_H)}}
    res["A 발표 주의 움직임"] = part_a(W, E, CL)
    print("A 끝", flush=True)
    res["B 앱 확률"] = part_b(W, E, EXP, ACT)
    print("B 끝", flush=True)
    res["C 실적 후 표류"] = part_c(W, E)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
