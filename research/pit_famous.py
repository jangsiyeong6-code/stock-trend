"""해마다 다시 고르는 유명 전략 세 개를 '오늘 목록(A)' vs '그때 목록(B)'으로 다시 재기 — 마법공식, 피오트로스키 F 점수, 다우의 개들 (규칙 기반, AI 호출 없음).

재무제표가 있는 종목은 오늘 목록(S)뿐이라(폐지·'살아 있지만 오늘은 3억 밑' 종목의 재무제표는 없다) 이 세 전략은 A -> B(그때 시가총액 3억 이상만) 효과와
'가격 없는 실패 종목이 담겼다면' 민감도만 잴 수 있다. 정의는 research/backtest_famous.py 와 같되 분기 재무표(data/fundamentals_quarterly.csv.gz)에 없는 항목은 아래처럼 바꿨다.
  마법공식: 이익수익률 = 영업이익(최근 4분기 합) / (시가총액 + 장기부채 - 현금), 투하자본수익률 = 영업이익 / (자기자본 + 장기부채 - 현금)  [원문: 순운전자본 + 순고정자산]
  F 점수: 총이익률 대신 영업이익률 (총이익 항목이 없다). 장부가치 / 시가총액 상위 20% 중 7점 이상 (원문 8~9점), 5개 미만이면 현금
  재조정: 해마다 3월 마지막 주 (그때까지 공시된 최근 분기까지), 같은 비중, 52주 보유. 비용은 한쪽 0.15%.
다우의 개들: data/pit_dow30_history.csv (다우 30 구성 변화, 기억에 의존한 값이라 확인 필요) 로 연말 구성을 가려 배당률 상위 10개를 1년 보유.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import delisted_measure as dmz  # noqa: E402
import pit_universe as pu  # noqa: E402

DATA = ROOT / "data"
COST = 0.0015
HOLD = 52
PER_YEAR = 52
FLOW = ["rev", "ni", "cfo", "opinc"]


def quarterly_ttm(fq):
    """분기 표 -> 종목·분기별 최근 4분기 합(흐름 항목)과 전년 같은 시점 값. 4개 분기가 연속(각 80~110일 간격)일 때만."""
    fq = fq.sort_values(["ticker", "end"]).reset_index(drop=True)
    g = fq.groupby("ticker")
    gap = g["end"].diff().dt.days
    fq["ok_gap"] = gap.between(70, 115) | gap.isna()
    for c in FLOW:
        fq[c + "_ttm"] = g[c].transform(lambda s: s.rolling(4, min_periods=4).sum())
    # 4개 구간이 모두 정상 간격이었는지
    fq["span_ok"] = g["ok_gap"].transform(lambda s: s.rolling(4, min_periods=4).min()).fillna(0).astype(bool)
    for c in FLOW:
        fq.loc[~fq["span_ok"], c + "_ttm"] = np.nan
    for c in ["rev_ttm", "ni_ttm", "cfo_ttm", "opinc_ttm", "assets", "ltd", "ca", "cl", "dsh"]:
        fq[c + "_p"] = g[c].shift(4)
    return fq


def latest_rows(fq, t, max_age_days=200):
    """t 에 이미 공시된(avail <= t) 종목별 최근 분기 행 (그 분기말이 t 에서 max_age_days 이내)."""
    f = fq[(fq["avail"] <= t) & (fq["end"] >= t - pd.Timedelta(days=max_age_days))]
    return f.sort_values("end").groupby("ticker").tail(1).set_index("ticker")


def piotroski(r):
    """F 점수 9점 (backtest_famous.piotroski_f 와 같은 정의; 총이익률 -> 영업이익률)."""
    def div(a, b):
        return a / b if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan
    roa, roa_p = div(r["ni_ttm"], r["assets"]), div(r["ni_ttm_p"], r["assets_p"])
    lev, lev_p = np.nan_to_num(div(r["ltd"], r["assets"])), np.nan_to_num(div(r["ltd_p"], r["assets_p"]))
    cr, cr_p = div(r["ca"], r["cl"]), div(r["ca_p"], r["cl_p"])
    om, om_p = div(r["opinc_ttm"], r["rev_ttm"]), div(r["opinc_ttm_p"], r["rev_ttm_p"])
    at, at_p = div(r["rev_ttm"], r["assets"]), div(r["rev_ttm_p"], r["assets_p"])
    if not (np.isfinite(roa) and np.isfinite(r["cfo_ttm"])):
        return np.nan
    ok = lambda *v: bool(np.all(np.isfinite(np.array(v, float))))                       # noqa: E731
    parts = [roa > 0, r["cfo_ttm"] > 0, ok(roa_p) and roa > roa_p, r["cfo_ttm"] > r["ni_ttm"], ok(lev_p) and lev < lev_p,
             ok(cr, cr_p) and cr > cr_p, ok(r["dsh"], r["dsh_p"]) and r["dsh"] <= r["dsh_p"] * 1.0001,
             ok(om, om_p) and om > om_p, ok(at, at_p) and at > at_p]
    return float(sum(bool(p) for p in parts))


def pick_magic(f, mcap):
    f = f.join(mcap.rename("mcap"), how="inner")
    ev = f["mcap"] + f["ltd"].fillna(0) - f["cash"].fillna(0)
    cap = f["equity"] + f["ltd"].fillna(0) - f["cash"].fillna(0)
    ok = (ev > 0) & (cap > 0) & f["opinc_ttm"].notna() & f["mcap"].notna()
    f, ev, cap = f[ok], ev[ok], cap[ok]
    if len(f) < 100:
        return []
    score = (f["opinc_ttm"] / ev).rank(ascending=False) + (f["opinc_ttm"] / cap).rank(ascending=False)
    return list(score.sort_values().index[:30])


def pick_fscore(f, mcap, min_f=7):
    f = f.join(mcap.rename("mcap"), how="inner")
    f = f[(f["equity"] > 0) & (f["assets"] > 0) & (f["mcap"] > 0)]
    if len(f) < 100:
        return []
    f = f.assign(bm=f["equity"] / f["mcap"])
    hi = f[f["bm"] >= f["bm"].quantile(0.8)]
    sc = hi.apply(piotroski, axis=1)
    names = list(sc[sc >= min_f].index)
    return names if len(names) >= 5 else []


def hold_path(close_cff, weeks_idx, t0, picks, prev, last_week):
    """t0 에 같은 비중으로 사서 52주(또는 마지막 주까지) 들고 있는 주간 수익 Series (첫 주에 거래 비용). 고른 게 없으면 현금(0)."""
    wk = weeks_idx[(weeks_idx > t0) & (weeks_idx <= min(t0 + pd.Timedelta(weeks=HOLD), last_week))]
    if len(wk) == 0:
        return pd.Series(dtype=float)
    if not picks:
        return pd.Series(0.0, index=wk)
    p = close_cff.loc[[t0] + list(wk), picks]
    p = p.ffill().div(p.iloc[0])
    p = p.dropna(axis=1, how="all")
    if p.shape[1] == 0:
        return pd.Series(0.0, index=wk)
    v = p.mean(axis=1)
    r = (v / v.shift(1) - 1).iloc[1:]
    turn = 1.0 if not prev else 1 - len(set(picks) & prev) / len(picks)
    r.iloc[0] -= 2 * COST * turn
    return r


def annual_run(W, fq, picker, world, P, fail_adj=None):
    """world: 'A'(오늘 목록 전부, 크기 제한 없음) 또는 'B'(그때 시가총액 3억 이상). fail_adj: (m, R) 이면 가격 없는 실패 종목이 무작위(m 배)로 담긴다고 보고 보유 수익을 조정."""
    close = W.cff
    weeks = W.weeks
    last = weeks[-1]
    surv = [c for c in close.columns if W.kind[c] == "S"]
    S_mcap = P["S_mcap"]
    S_el = P["S_elig"]
    sf52 = dmz.synth_weight(W, HOLD, dmz.FAIL)
    rets, prev, n_pick = [], set(), {}
    for y in range(2017, last.year + 1):
        t0 = weeks[(weeks.year == y) & (weeks.month == 3)]
        if len(t0) == 0:
            continue
        t0 = t0[-1]
        f = latest_rows(fq, t0)
        f = f[f.index.isin(surv)]
        mc = S_mcap.loc[t0].reindex(f.index)
        if world == "B":
            keep = S_el.loc[t0].reindex(f.index).fillna(False)
            f, mc = f[keep], mc[keep]
        else:
            mc = mc[mc.notna()]
            f = f.loc[mc.index]
        picks = picker(f, mc)
        r = hold_path(close, weeks, t0, picks, prev, last)
        if fail_adj is not None and len(r):
            m, R = fail_adj
            share = min(1.0, m * float(sf52.loc[t0]) / max(1, len(f)))
            v = (1 + r).cumprod()
            k = np.arange(1, len(v) + 1) / HOLD
            v2 = (1 - share) * v.to_numpy() + share * (1 + R * k)            # 가격 없는 실패 종목은 보유 기간 안에 (평균적으로 고르게) 폐지돼 R 만큼 잃는다
            r = pd.Series(v2, index=v.index).pipe(lambda s_: s_ / s_.shift(1, fill_value=1.0) - 1)
        n_pick[y] = len(picks)
        prev = set(picks)
        rets.append(r)
    out = pd.concat(rets) if rets else pd.Series(dtype=float)
    return out, n_pick


def dow_membership():
    """연말 다우 30 구성 (data/pit_dow30_history.csv: 2017-12-31 기본 구성 + 변경)."""
    h = pd.read_csv(DATA / "pit_dow30_history.csv", parse_dates=["date"])
    base = list(h.loc[h["date"].eq(pd.Timestamp("2017-12-31")) & h["action"].eq("member"), "ticker"])
    chg = h[h["action"].isin(["add", "remove"])].sort_values("date")
    out = {}
    for y in range(2017, 2027):
        cur = set(base)
        for r in chg.itertuples():
            if r.date <= pd.Timestamp(y, 12, 31):
                (cur.add if r.action == "add" else cur.discard)(r.ticker)
        out[y] = cur
    return out


PRICE_ALIAS = {"UTX": "RTX"}          # 같은 회사의 옛 종목 코드


def dow_dividends(tickers):
    """야후: 종목별 (분할만 보정한 일별 종가, 배당) — research/cache/pit/dow_yf.pkl 에 캐시. 야후가 안 주는 종목은 빠진다."""
    import warnings
    import yfinance as yf
    p = pu.CACHE / "dow_yf.pkl"
    have = pd.read_pickle(p) if p.exists() else {}
    for t in tickers:
        t2 = PRICE_ALIAS.get(t, t)
        if t2 in have:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = yf.Ticker(t2).history(start="2016-01-01", auto_adjust=False, actions=True)
        have[t2] = None if len(h) == 0 else pd.DataFrame({"close": h["Close"].tz_localize(None) if h.index.tz is None else h["Close"].set_axis(h.index.tz_localize(None)),
                                                          "div": h["Dividends"].set_axis(h.index.tz_localize(None)) if h.index.tz is not None else h["Dividends"]})
    pd.to_pickle(have, p)
    return have


def dogs_run(W, members_by_year, yf_data, today_list):
    """연말마다 배당률(지난 12개월 배당 / 연말 종가) 상위 10개를 같은 비중으로 1년. members_by_year: {연도: 집합} 또는 None(= today_list 고정).
    가격이 없는 종목(야후도 표도 안 줌)은 고르지 못하고 빠진다. 반환 (주간 수익, 연도별 정보)."""
    close = W.cff
    weeks = W.weeks
    last = weeks[-1]
    rets, prev, info = [], set(), {}
    for y in range(2017, last.year):
        t0 = weeks[(weeks.year == y) & (weeks.month == 12)]
        if len(t0) == 0:
            continue
        t0 = t0[-1]
        end = pd.Timestamp(y, 12, 31)
        mem = today_list if members_by_year is None else members_by_year[y]
        yld, missing = {}, []
        for t in mem:
            d = yf_data.get(PRICE_ALIAS.get(t, t))
            col = PRICE_ALIAS.get(t, t)
            if d is None or col not in close.columns or not np.isfinite(close.loc[t0, col]):
                missing.append(t)
                continue
            px = d["close"][d["close"].index <= end]
            dv = d["div"][(d["div"].index > end - pd.Timedelta(days=365)) & (d["div"].index <= end)]
            if len(px):
                yld[col] = float(dv.sum() / px.iloc[-1])
        if len(yld) < 10:
            continue
        picks = sorted(yld, key=yld.get, reverse=True)[:10]
        r = hold_path(close, weeks, t0, picks, prev, last)
        rets.append(r)
        prev = set(picks)
        info[y] = {"picks": picks, "missing_price": missing}
    return (pd.concat(rets) if rets else pd.Series(dtype=float)), info


def stats_row(r):
    s = dmz.perf_stats(r, PER_YEAR)
    return {**s}
