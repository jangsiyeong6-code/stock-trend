"""상장폐지 종목을 넣고 다시 재기 — '살아남은 종목만' vs '폐지된 종목 포함' (규칙 기반, AI 호출 없음).

자료: data/weekly_prices.csv.gz (지금 3억 달러 이상 종목 2,740개, 2016-12~), data/delisted_events.csv (SEC 25-NSE 로 만든 폐지 목록),
      data/delisted_weekly.csv.gz (폐지 종목 중 가격을 받아 검증한 것). 만드는 법은 research/delisted_data.py 와 docs/DELISTED.md.

세 가지 '세계'를 같은 주(週)에서 비교한다.
  A. 지금 앱: 오늘 3억 달러 이상인 종목만 (data/weekly_prices.csv.gz 전부)
  B. 같은 규칙을 그때 시점으로: 그 주에 SEC 공개 유통 시가총액이 3억 달러 이상이었던 살아남은 종목만
  C. B + 그 주에 있었다가 나중에 폐지된 종목 (가격이 있으면 실제 가격, 없으면 규칙값)

폐지 종목의 마지막 수익률 규칙 (가격이 폐지 직전에 끊긴 경우, 그리고 가격이 아예 없는 경우):
  파산 -70% (Shumway 1997 의 성능 관련 폐지 평균 -30% 와 전액손실 -100% 의 가운데; 민감도로 -30%, -100% 도 보인다)
  상장 요건 미달·자진·기타 -30% (Shumway 1997)
  인수합병 0% (가격이 없으면 '평균 종목과 같다'고 두어 위쪽 편향을 낮게 잡는다; 민감도로 +25% 프리미엄)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import drop_model as dm  # noqa: E402

DATA = ROOT / "data"
CACHE = HERE / "cache" / "delisted"
FLOAT_MIN = 300e6
FLOAT_LAG_DAYS = 100                  # 10-K 는 결산 뒤 늦게 나온다: 기준일 + 100일 뒤에야 그 값을 안다고 본다 (미래 정보 금지)
EVAL_START = pd.Timestamp("2017-12-03")   # 52주 특성이 갖춰지는 첫 주
SPLIT = pd.Timestamp("2022-01-01")
BASE_H = {4: 0.10, 26: 0.20, 52: 0.30}     # 1개월 -10%, 6개월 -20%, 1년 -30% (앱 목표 4·26 에 1년을 더함)
MODEL_H = (1, 4, 12, 26)
DROP_CUT = {1: 0.05, 4: 0.10, 12: 0.20, 26: 0.20}
TERMINAL = {"파산": -0.70, "상장 요건 미달·자진": -0.30, "기타(사유 불명)": -0.30, "인수합병": 0.0}


# ---------------------------------------------------------------- 불러오기

def load_survivors():
    w = pd.read_csv(DATA / "weekly_prices.csv.gz", dtype={"symbol": str}, parse_dates=["session"])
    w["week"] = w["session"].dt.to_period("W-SAT").dt.start_time
    close = w.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
    weeks = pd.date_range(close.index.min(), close.index.max(), freq="7D")
    return close.reindex(weeks)


def load_spy(weeks):
    s = pd.read_csv(DATA / "spy_weekly.csv", parse_dates=["session"])
    s = s.set_index(s["session"].dt.to_period("W-SAT").dt.start_time)["close"]
    return s.reindex(weeks)


def float_table():
    f = pd.read_csv(CACHE / "float.csv")
    f["cik"] = f["cik"].astype(int)
    f["known"] = pd.to_datetime(f["end"]) + pd.Timedelta(days=FLOAT_LAG_DAYS)
    return f.sort_values("known")


def eligible_matrix(ciks, weeks, flt):
    """cik 목록 x 주 -> 그 주에 아는 가장 최근 공개 유통 시가총액이 3억 달러 이상인가 (bool DataFrame, 열 = cik).
    값이 800일보다 오래되었거나 없으면 False."""
    out = pd.DataFrame(False, index=weeks, columns=list(ciks))
    g = {c: d for c, d in flt[flt["cik"].isin(set(ciks))].groupby("cik")}
    wk = pd.DataFrame({"week": weeks})
    for c, d in g.items():
        m = pd.merge_asof(wk, d[["known", "float"]], left_on="week", right_on="known")
        ok = (m["float"] >= FLOAT_MIN) & ((m["week"] - m["known"]).dt.days <= 800)
        out[c] = ok.to_numpy()
    return out


def ticker_cik_map():
    """SEC company_tickers.json (지금 상장 종목 코드 -> cik). 캐시가 없으면 받는다."""
    p = CACHE / "company_tickers.json"
    if not p.exists():
        sys.path.insert(0, str(HERE))
        import delisted_data as dd
        b = dd.http_get("https://www.sec.gov/files/company_tickers.json")
        p.write_bytes(b)
    d = json.loads(p.read_text(encoding="utf-8"))
    return {v["ticker"].upper(): int(v["cik_str"]) for v in d.values()}


# ---------------------------------------------------------------- 결과(수익·하락) 계산

def forward_outcomes(close, h, cut):
    """각 (주, 종목)의 h주 뒤 수익, 오른 여부, 중간에 한 번이라도 cut 넘게 빠졌는지.
    끝 주 값이 없으면 NaN. 중간 값이 비면(폐지로 끝난 종목) 있는 값만으로 최저를 본다."""
    fwd = close.shift(-h) / close - 1
    fmin = close.iloc[::-1].rolling(h, min_periods=1).min().iloc[::-1].shift(-1) / close - 1
    rise = (fwd > 0).where(fwd.notna())
    drop = (fmin <= -cut).where(fwd.notna()).astype(float).where(fwd.notna())
    return fwd, rise.astype(float), drop


def with_terminal(series, delist_date, reason, rule=None):
    """폐지 종목 가격 끝에 마지막 수익률 규칙을 붙인다: 가격이 폐지일 4주 전보다 일찍 끊긴 경우만, 마지막 값에 규칙 수익을 곱해
    폐지일 주에 놓는다. (OTC 로 계속 거래되어 폐지일을 넘어 자료가 있으면 실제 값을 그대로 쓴다.)"""
    rule = rule or TERMINAL
    s = series.dropna()
    d = pd.Timestamp(delist_date).to_period("W-SAT").start_time
    if s.empty:
        return s
    if s.index.max() >= d - pd.Timedelta(weeks=3):
        return s
    last = float(s.iloc[-1])
    gap = pd.date_range(s.index.max() + pd.Timedelta(weeks=1), d - pd.Timedelta(weeks=1), freq="7D")
    s = pd.concat([s, pd.Series(last, index=gap)])                       # 마지막 값 ~ 폐지 직전 주: 값이 그대로라고 둔다 (폭락은 폐지 주에 한 번에 = 하락을 낮게 잡는 쪽)
    s.loc[d] = last * (1 + rule.get(reason, rule["기타(사유 불명)"]))
    return s.sort_index()


def synth_counts(events, weeks, h, kinds):
    """가격이 없는 폐지 종목: h주 창에 폐지일이 들어가는 (종목, 주) 개수를 주별로 센다.
    events: delist_week, start_week(처음 대상이 된 주), reason 이 있는 DataFrame. 반환 Series(index=weeks)."""
    cnt = pd.Series(0.0, index=weeks)
    for r in events[events["reason"].isin(kinds)].itertuples():
        lo = max(pd.Timestamp(r.start_week), weeks[0])
        t = weeks[(weeks >= max(lo, r.delist_week - pd.Timedelta(weeks=h))) & (weeks < r.delist_week)]
        cnt.loc[t] += 1.0
    return cnt


# ---------------------------------------------------------------- 지표

def auc(y, p, w=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    order = np.argsort(p, kind="mergesort")
    y, p, w = y[order], p[order], w[order]
    # 같은 값은 평균 순위(가중)
    pos, neg = (w * y).sum(), (w * (1 - y)).sum()
    if pos <= 0 or neg <= 0:
        return float("nan")
    cum_neg = np.cumsum(w * (1 - y))
    # 구간별 동점 처리
    uniq, idx = np.unique(p, return_index=True)
    idx = list(idx) + [len(p)]
    total = 0.0
    prev_neg = 0.0
    for a, b in zip(idx[:-1], idx[1:]):
        grp_pos = (w[a:b] * y[a:b]).sum()
        grp_neg = (w[a:b] * (1 - y[a:b])).sum()
        total += grp_pos * (prev_neg + 0.5 * grp_neg)
        prev_neg += grp_neg
    return float(total / (pos * neg))


def brier(y, p, w=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    return float((w * (p - y) ** 2).sum() / w.sum())


def calibration(y, p, w=None, bins=10):
    """예측을 (가중) 분위수 구간으로 나눠 (예측 평균, 실제 비율, 가중 건수) 표와 ECE."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    order = np.argsort(p, kind="mergesort")
    y, p, w = y[order], p[order], w[order]
    cum = np.cumsum(w) / w.sum()
    b = np.minimum((cum * bins - 1e-12).astype(int), bins - 1)
    rows, ece = [], 0.0
    for k in range(bins):
        m = b == k
        if not m.any():
            continue
        ww = w[m]
        pm, ym = float((ww * p[m]).sum() / ww.sum()), float((ww * y[m]).sum() / ww.sum())
        rows.append({"예측 평균": pm, "실제 비율": ym, "건수": float(ww.sum())})
        ece += ww.sum() / w.sum() * abs(pm - ym)
    return rows, float(ece)


def perf_stats(r, per_year):
    """기간 수익률 Series -> CAGR, 연 샤프(현금 0 가정), 최대 낙폭."""
    r = pd.Series(r).dropna()
    if len(r) < 3:
        return {"cagr": float("nan"), "sharpe": float("nan"), "mdd": float("nan"), "n": int(len(r))}
    eq = (1 + r).cumprod()
    years = len(r) / per_year
    cagr = eq.iloc[-1] ** (1 / years) - 1
    sd = r.std(ddof=1)
    sharpe = r.mean() / sd * math.sqrt(per_year) if sd > 0 else float("nan")
    mdd = float((eq / eq.cummax() - 1).min())
    return {"cagr": float(cagr), "sharpe": float(sharpe), "mdd": mdd, "n": int(len(r))}


# ---------------------------------------------------------------- 세계 만들기

def load_events():
    """폐지 사건 표 (대상 = 유통 시가총액 3억 이상, 거래소 이전·펀드·SPAC 제외)."""
    ev = pd.read_csv(DATA / "delisted_events.csv", dtype={"sic": str})
    ev = ev[ev["in_universe"] & (~ev["still_listed"] | (ev["reason"] == "파산")) & ~ev["spac_or_fund"]].copy()
    ev["delist_week"] = pd.to_datetime(ev["delist_date"]).dt.to_period("W-SAT").dt.start_time
    return ev.reset_index(drop=True)


def load_priced():
    """검증을 통과한 폐지 종목 가격: {cik: Series}."""
    p = DATA / "delisted_weekly.csv.gz"
    if not p.exists():
        return {}
    d = pd.read_csv(p, parse_dates=["week"])
    return {int(c): g.set_index("week")["close"].sort_index() for c, g in d.groupby("cik")}


class World:
    """close: 주 x 열(생존 종목 + 가격 있는 폐지 종목). kind[열] = 'S' 또는 'D'. cik[열], elig: 주 x 열 bool (그때 3억 달러 이상인가)."""

    def __init__(self, close, kind, cik, elig, synth, spy):
        self.close, self.kind, self.cik, self.elig, self.synth, self.spy = close, kind, cik, elig, synth, spy
        self.weeks = close.index


def build_world(rule=None):
    rule = rule or TERMINAL
    surv = load_survivors()
    weeks = surv.index
    spy = load_spy(weeks)
    flt = float_table()
    cmap = ticker_cik_map()
    sym_cik = {s: cmap.get(s.upper()) for s in surv.columns}
    ev = load_events()
    surv_ciks = {c for c in sym_cik.values() if c}
    ev = ev[~ev["cik"].isin(surv_ciks)].reset_index(drop=True)        # 지금도 패널에 있는 회사(재상장·이전)는 제외
    priced = load_priced()
    cols, kind, ciks, ev_idx = list(surv.columns), {}, {}, {}
    close = surv.copy()
    for s in surv.columns:
        kind[s], ciks[s] = "S", sym_cik[s]
    n_priced = 0
    for r in ev.itertuples():
        if r.cik in priced:
            s = with_terminal(priced[r.cik], r.delist_date, r.reason, rule)
            name = f"D{r.cik}"
            close[name] = s.reindex(weeks)
            kind[name], ciks[name] = "D", r.cik
            ev_idx[name] = r.Index
            n_priced += 1
    need = {c for c in ciks.values() if c} | set(ev["cik"])
    em = eligible_matrix(need, weeks, flt)
    elig = pd.DataFrame({c: (em[ciks[c]] if ciks[c] in em.columns else pd.Series(False, index=weeks)) for c in close.columns})
    synth = ev[~ev["cik"].isin(priced)].copy()
    synth["start_week"] = [em[c].idxmax() if em[c].any() else pd.NaT for c in synth["cik"]]
    synth["elig_col"] = synth["cik"]
    W = World(close, kind, ciks, elig, synth, spy)
    W.em, W.ev, W.n_priced = em, ev, n_priced
    return W


def synth_weight(W, h, reasons):
    """가격이 없는 폐지 종목 중 reasons 에 속하는 것의 주별 개수: 그 주에 3억 이상이었고 폐지가 앞으로 h주 안인 종목."""
    cnt = pd.Series(0.0, index=W.weeks)
    for r in W.synth[W.synth["reason"].isin(reasons)].itertuples():
        col = W.em[r.cik]
        win = (W.weeks < r.delist_week) & (W.weeks >= r.delist_week - pd.Timedelta(weeks=h)) & col.to_numpy()
        cnt[win] += 1.0
    return cnt


FAIL = ("파산", "상장 요건 미달·자진", "기타(사유 불명)")
MERGE = ("인수합병",)


def prepare(W):
    """앞으로 보는 값을 만들기 위한 준비: 폐지 종목은 마지막 값 뒤를 채우되, 시작점으로는 마지막 주 전까지만 쓴다."""
    c = W.close
    cff = c.copy()
    tmask = c.notna()
    for col in c.columns:
        if W.kind[col] == "D":
            lastw = c[col].last_valid_index()
            cff[col] = c[col].ffill()
            tmask[col] = tmask[col] & (c.index < lastw)
    W.cff, W.tmask = cff, tmask
    return W


def outcomes(W, h, cut):
    fwd = W.cff.shift(-h) / W.cff - 1
    fmin = W.cff.iloc[::-1].rolling(h, min_periods=1).min().iloc[::-1].shift(-1) / W.cff - 1
    ok = W.tmask & fwd.notna()
    return fwd.where(ok), (fwd > 0).astype(float).where(ok), (fmin <= -cut).astype(float).where(ok)


def world_masks(W):
    """세계별 (주 x 열) 포함 마스크. A: 오늘 기준 생존 종목 전부, B: 그때 3억 이상인 생존 종목, C: B + 그때 3억 이상인 가격 있는 폐지 종목."""
    isS = pd.DataFrame({c: W.kind[c] == "S" for c in W.close.columns}, index=W.close.index)
    A = isS & W.tmask
    B = isS & W.elig & W.tmask
    C = (W.elig & W.tmask)
    return {"A": A, "B": B, "C": C}


def _div(a, b):
    return a / b if b else float("nan")


def base_rates(W):
    """h 별 오름 비율·큰 하락 비율: A / B / C(+가격 없는 폐지 종목 규칙값). 전체와 2022+ 로 나눈다."""
    masks = world_masks(W)
    res = {}
    last = W.weeks[-1]
    for h, cut in BASE_H.items():
        fwd, rise, drop = outcomes(W, h, cut)
        wk_ok = (W.weeks >= EVAL_START) & (W.weeks <= last - pd.Timedelta(weeks=h))
        sf = synth_weight(W, h, FAIL)
        sm = synth_weight(W, h, MERGE)
        for per, sel in (("전체", wk_ok), ("2022+", wk_ok & (W.weeks >= SPLIT))):
            row = {}
            for name, m in masks.items():
                mm = m.loc[sel]
                n = float(mm.to_numpy().sum())
                row[name] = {"n": n, "rise": _div(float(rise.loc[sel].where(mm).sum().sum()), n), "drop": _div(float(drop.loc[sel].where(mm).sum().sum()), n)}
            nf, nm = float(sf[sel].sum()), float(sm[sel].sum())
            Cm = masks["C"].loc[sel]
            n0 = float(Cm.to_numpy().sum())
            r0, d0 = float(rise.loc[sel].where(Cm).sum().sum()), float(drop.loc[sel].where(Cm).sum().sum())
            # C + 가격 없는 실패(오름 0, 하락 1): 마지막 수익률 규칙이 -30% 이하이고 컷이 -30% 이하이므로 하락으로 센다
            row["C+가격없음"] = {"n": n0 + nf, "rise": _div(r0, n0 + nf), "drop": _div(d0 + nf, n0 + nf), "synth_fail": nf}
            # 가격 없는 인수합병은 '프리미엄 +25%'면 오름 1, 하락 0 (민감도)
            row["C+가격없음+인수프리미엄"] = {"n": n0 + nf + nm, "rise": _div(r0 + nm, n0 + nf + nm), "drop": _div(d0 + nf, n0 + nf + nm), "synth_merge": nm}
            f15 = 1.5 * nf                                       # 목록이 실패의 2/3 만 잡았다면(유명 실패 점검 결과 근처) 놓친 만큼 더 센다
            row["C+가격없음 x1.5"] = {"n": n0 + f15, "rise": _div(r0, n0 + f15), "drop": _div(d0 + f15, n0 + f15), "synth_fail": f15}
            res[f"h{h}_{per}"] = row
    return res


# ---------------------------------------------------------------- 큰 하락 모델 (앱에서 쓰는 data/drop_model.json 을 그대로)

def market_weekly(weeks, spy):
    vix = pd.read_csv(CACHE / "vix.csv", index_col=0, parse_dates=True)["vix"]
    cr = pd.read_csv(CACHE / "credit.csv", index_col=0, parse_dates=True)["credit"]
    spy_d = spy.dropna()
    spy_d.index = spy_d.index + pd.Timedelta(days=6)          # 주 시작(일) -> 그 주 마지막 날(토) 근처로 두면 weekly_close 가 같은 주로 묶는다
    mk = dm.market_features(spy_d, vix, cr)
    return mk.reindex(weeks)


def stock_feature_frames(close, spy):
    """drop_model.stock_features 를 표 전체에 한 번에 (정의는 같다)."""
    ret, sret = close / close.shift(1) - 1, spy / spy.shift(1) - 1
    var_s = sret.rolling(52, min_periods=40).var()
    beta = ret.rolling(52, min_periods=40).cov(sret).div(var_s, axis=0)
    idio = (ret.rolling(52, min_periods=40).var().sub(beta ** 2 * var_s.to_numpy()[:, None])).clip(lower=1e-8)
    return {"move": ret, "lvol": np.log(ret.rolling(26, min_periods=20).std().clip(lower=1e-4)), "beta": beta,
            "ivol": np.log(np.sqrt(idio)), "max4": ret.rolling(4, min_periods=3).max(),
            "low52": close / close.rolling(52, min_periods=40).min() - 1, "mom": close.shift(4) / close.shift(52) - 1}


def model_predictions(W, model):
    """h 별 (주 x 열) 큰 하락 확률 (특성이 모두 있고 그 주 변동이 3% 이상인 칸만, 나머지 NaN)."""
    mk = market_weekly(W.weeks, W.spy)
    feats = dm.MARKET_FEATURES
    sf = stock_feature_frames(W.close, W.spy)
    ok = np.ones(W.close.shape, bool)
    for k in dm.STOCK_FEATURES:
        ok &= np.isfinite(sf[k].to_numpy())
    ok &= (sf["move"].abs() >= 0.03).to_numpy()
    mok = np.isfinite(mk[feats].to_numpy()).all(axis=1)
    ok &= mok[:, None]
    P = {}
    n = ok.sum()
    for h in MODEL_H:
        spec = model["horizons"][str(h)]
        pm = pd.Series(dm.predict_logit(spec["part1"]["full"], np.nan_to_num(mk[feats].to_numpy(float))), index=W.weeks)
        lp = dm.logit(pm.to_numpy())
        r_idx, c_idx = np.where(ok)
        f = {k: sf[k].to_numpy()[r_idx, c_idx] for k in dm.STOCK_FEATURES}
        X = dm.stock_matrix(lp[r_idx], f)
        p = dm.predict_logit(spec["part2"]["full"], X)
        M = np.full(W.close.shape, np.nan)
        M[r_idx, c_idx] = p
        P[h] = pd.DataFrame(M, index=W.weeks, columns=W.close.columns)
    return P, n


def drop_model_eval(W, model, P):
    masks = world_masks(W)
    last = W.weeks[-1]
    out = {}
    for h in MODEL_H:
        cut = DROP_CUT[h]
        _, _, drop = outcomes(W, h, cut)
        wk_ok = (W.weeks >= EVAL_START) & (W.weeks <= last - pd.Timedelta(weeks=h))
        sf = synth_weight(W, h, FAIL)
        sm = synth_weight(W, h, MERGE)
        for per, sel in (("전체", wk_ok), ("2022+", wk_ok & (W.weeks >= SPLIT))):
            ph = P[h].loc[sel]
            dh = drop.loc[sel]
            blk = {}
            for name in ("A", "B", "C"):
                m = masks[name].loc[sel] & ph.notna() & dh.notna()
                mm = m.to_numpy()
                y, p = dh.to_numpy()[mm], ph.to_numpy()[mm]
                blk[name] = (y, p, np.ones(len(y)))
            # 가격 없는 실패: 그 주 B 의 평균 예측을 쓰고(= 보통 종목과 같다고 보는 낙관적 가정), 그 주 3% 이상 움직인 비율만큼만 센다
            mB = masks["B"].loc[sel]
            pbar = ph.where(mB).mean(axis=1)
            frac3 = (ph.where(mB).notna().sum(axis=1) / mB.sum(axis=1).replace(0, np.nan)).fillna(0)
            wsyn = (sf[sel] * frac3).to_numpy()
            keep = (wsyn > 0) & np.isfinite(pbar.to_numpy())
            ys, ps, ws = np.ones(keep.sum()), pbar.to_numpy()[keep], wsyn[keep]
            y, p, w = blk["C"]
            blk["C+가격없음"] = (np.concatenate([y, ys]), np.concatenate([p, ps]), np.concatenate([w, ws]))
            res = {}
            for name, (yy, pp, ww) in blk.items():
                bins, ece = calibration(yy, pp, ww)
                res[name] = {"n": float(ww.sum()), "base_rate": float((ww * yy).sum() / ww.sum()), "pred_mean": float((ww * pp).sum() / ww.sum()),
                             "brier": brier(yy, pp, ww), "auc": auc(yy, pp, ww), "ece": ece, "bins": bins}
                base = float((ww * yy).sum() / ww.sum())
                res[name]["brier_const"] = float(base * (1 - base))
            out[f"h{h}_{per}"] = res
    return out


# ---------------------------------------------------------------- 주식 고르기 전략 (가격만으로 되는 것: 12-1 모멘텀, 저변동성, 전체 같은 비중)

STRATS = {
    "종목 12-1 모멘텀 상위 10%": ("mom", 0.10, True),
    "저변동성 하위 20%": ("lowvol", 0.20, False),
    "전체 같은 비중": (None, 1.0, True),
}
HOLD = 4                  # 4주(약 한 달)마다 다시 고름
COST = 0.0015             # 한쪽 0.15% (research/backtest_famous.py 와 같다)
PER_YEAR = 13


def strategy_scores(W):
    c = W.close
    ret = c / c.shift(1) - 1
    return {"mom": c.shift(4) / c.shift(52) - 1, "lowvol": ret.rolling(52, min_periods=40).std()}


def run_strategy(W, name, world, adj=None):
    """한 전략·세계의 4주 수익률 Series 와 고른 종목 수. world: 'A','B','C'. adj: 가격 없는 실패 종목 조정(dict) 또는 None."""
    key, frac, top = STRATS[name]
    masks = world_masks(W)[world]
    sc = strategy_scores(W)
    fwd = (W.cff.shift(-HOLD) / W.cff - 1)
    fwd = fwd.where(W.tmask)
    weeks = [w for w in W.weeks if w >= EVAL_START and w <= W.weeks[-1] - pd.Timedelta(weeks=HOLD)]
    weeks = weeks[::HOLD]
    rets, prev, n_picks = {}, set(), {}
    picks_by_week = {}
    for t in weeks:
        m = masks.loc[t] & fwd.loc[t].notna()
        if key is not None:
            m &= sc[key].loc[t].notna()
        names = m[m].index
        if len(names) < 20:
            continue
        if key is None:
            pick = list(names)
        else:
            s = sc[key].loc[t, names].sort_values(ascending=not top)
            pick = list(s.index[:max(1, int(round(len(names) * frac)))])
        r = float(fwd.loc[t, pick].mean())
        K = len(pick)
        turn = 1.0 if not prev else 1 - len(set(pick) & prev) / K
        r -= 2 * COST * turn
        if adj:
            q, ncount, term = adj["q"][name], adj["n"].get(t, 0.0), adj["R"]
            share = min(1.0, q * ncount / K)
            r = r * (1 - share) + term * share
        rets[t] = r
        n_picks[t] = K
        picks_by_week[t] = set(pick)
        prev = set(pick)
    return pd.Series(rets), n_picks, picks_by_week


def failure_hit_rate(W, name, picks_by_week):
    """가격이 있는 폐지(실패) 종목 중, 폐지 직전 다시 고르는 날 그 전략이 담고 있었던 비율 (가격 없는 실패 종목이 담겼을 확률의 추정치).
    분모: 폐지 직전 마지막 재조정일에 그 세계 후보였던 가격 있는 실패 종목. 반환 (비율, 분모, 분자)."""
    reb = sorted(picks_by_week)
    if not reb:
        return float("nan"), 0, 0
    masks = world_masks(W)["C"]
    sc = strategy_scores(W)
    key, frac, top = STRATS[name]
    num = den = 0
    ev = W.ev
    fail_ciks = set(ev[ev["reason"].isin(FAIL)]["cik"])
    for col in W.close.columns:
        if W.kind[col] != "D" or W.cik[col] not in fail_ciks:
            continue
        lastw = W.close[col].last_valid_index()
        prior = [t for t in reb if t < lastw]
        if not prior:
            continue
        t = prior[-1]
        if not masks.loc[t, col]:
            continue
        if key is not None and not np.isfinite(sc[key].loc[t, col]):
            continue
        den += 1
        num += int(col in picks_by_week[t])
    return (num / den if den else float("nan")), den, num


def strategy_table(W):
    out = {}
    last = W.weeks[-1]
    sf4 = synth_weight(W, HOLD, FAIL)
    sm4 = synth_weight(W, HOLD, MERGE)
    for name in STRATS:
        row = {}
        for world in ("A", "B", "C"):
            r, nk, pk = run_strategy(W, name, world)
            row[world] = {**perf_stats(r, PER_YEAR), "avg_picks": float(np.mean(list(nk.values())))}
            if world == "C":
                picksC = pk
                rC = r
        q, den, num = failure_hit_rate(W, name, picksC)
        qq = q if np.isfinite(q) and den >= 10 else (STRATS[name][1])        # 표본이 모자라면 '무작위로 담겼다'(상위 비율)로 둔다
        for lab, term, mult in (("-30%", -0.30, 1.0), ("-70%", -0.70, 1.0), ("-100%", -1.0, 1.0), ("-70% x1.5", -0.70, 1.5)):
            # 가격 없는 실패 종목: 폐지일이 앞으로 4주 안인 개수 x 담길 확률 q
            n = {t: float(sf4.loc[t]) * mult for t in rC.index}
            adj = {"q": {name: qq}, "n": n, "R": term}
            r, nk, pk = run_strategy(W, name, "C", adj=adj)
            row[f"C+가격없음 실패 {lab}"] = {**perf_stats(r, PER_YEAR), "avg_picks": float(np.mean(list(nk.values())))}
        row["hit_rate"] = {"q": q, "denominator": den, "numerator": num, "used": qq}
        out[name] = row
    return out


# ---------------------------------------------------------------- 범위(커버리지) 기록

def coverage(W):
    ev = load_events()
    raw = pd.read_csv(DATA / "delisted_events.csv", dtype={"sic": str})
    audit_p = DATA / "delisted_price_audit.csv"
    audit = pd.read_csv(audit_p) if audit_p.exists() else pd.DataFrame(columns=["cik", "ok", "why"])
    ev["year"] = pd.to_datetime(ev["delist_date"]).dt.year
    ev["has_ticker"] = ev["ticker"].notna() & (ev["ticker"].astype(str) != "")
    pc = set(audit[audit["ok"]]["cik"]) if len(audit) else set()
    ev["has_price"] = ev["cik"].isin(pc)
    by_reason = ev.groupby("reason").agg(n=("cik", "size"), ticker=("has_ticker", "sum"), price=("has_price", "sum")).to_dict("index")
    by_year = ev.groupby("year").agg(n=("cik", "size"), fail=("reason", lambda s: int(s.isin(FAIL).sum())), merge=("reason", lambda s: int((s == "인수합병").sum()))).to_dict("index")
    why = audit[~audit["ok"]]["why"].value_counts().to_dict() if len(audit) else {}
    return {"sec_companies_with_25nse": int(raw.shape[0]) if len(raw) else 0, "events_enriched": int(len(raw)),
            "events_universe": int(len(ev)), "with_ticker": int(ev["has_ticker"].sum()), "with_valid_price": int(ev["has_price"].sum()),
            "by_reason": {k: {kk: int(vv) for kk, vv in v.items()} for k, v in by_reason.items()},
            "by_year": {int(k): {kk: int(vv) for kk, vv in v.items()} for k, v in by_year.items()}, "price_rejected_why": why,
            "survivors_in_panel": int(sum(1 for k in W.kind.values() if k == "S")),
            "survivors_with_cik": int(sum(1 for c, k in W.kind.items() if k == "S" and W.cik[c])),
            "recall_check": recall_check(), "survivors_pit_eligible_share": float((W.elig.loc[W.weeks >= EVAL_START, [c for c in W.close.columns if W.kind[c] == "S"]]).to_numpy().mean())}


KNOWN_FAILURES = {                      # 결과를 보기 전에 기억으로 적은 30개 (시가총액 3억 달러 이상이었던 파산·부실 폐지). 값은 SEC 이름에 맞출 정규식.
    "Hertz": "HERTZ GLOBAL", "JC Penney": "Old COPPER|PENNEY", "Sears": "SEARS HOLDINGS", "Frontier Communications": "FRONTIER COMM",
    "Chesapeake Energy": "CHESAPEAKE ENERGY", "SVB Financial": "SVB FINANCIAL", "First Republic Bank": "FIRST REPUBLIC", "Silvergate": "Silvergate",
    "Bed Bath & Beyond": "Butterfly-1|BED BATH", "Revlon": "REVLON", "WeWork": "WeWork", "Lordstown Motors": "LORDSTOWN|Nu Ride", "Nikola": "NIKOLA",
    "Joann": "JOANN", "Party City": "Party City", "Rite Aid": "RITE AID", "Noble Corp": "^Noble Corp", "Diamond Offshore": "DIAMOND OFFSHORE",
    "Whiting Petroleum": "Whiting", "Oasis Petroleum": "OASIS|Chord Energy", "Extraction Oil & Gas": "Extraction Oil", "California Resources": "California Resources",
    "Valaris": "Valaris", "Akorn": "AKORN", "PG&E": "PG&E", "GTT Communications": "GTT Communications", "Intelsat": "Intelsat",
    "Endo International": "Endo International", "Tupperware": "TUPPERWARE", "Fisker": "FISKER",
}


def recall_check():
    """유명한 실패 종목이 SEC 목록에 들어 있는가 (목록의 놓침 정도를 어림). 반환 {이름: 잡힘 여부}."""
    ev = load_events()                                  # 실제 재는 대상과 같은 거름 (3억 이상·거래소 이전 제외·펀드/SPAC 제외)
    ev = ev[ev["reason"].isin(FAIL)]
    return {label: bool(ev["name"].str.contains(pat, case=False, regex=True, na=False).any()) for label, pat in KNOWN_FAILURES.items()}


def insider_summary():
    """내부자 거래 가격(Form 4) 점으로 본 실패 종목의 폐지 앞 가격 움직임. 점이 있는 종목만, 가격이 아닌 중앙값으로."""
    p = DATA / "delisted_insider_px.csv.gz"
    if not p.exists():
        return {}
    px = pd.read_csv(p, parse_dates=["date"])
    ev = load_events()
    ev = ev[ev["reason"].isin(FAIL)]
    rows = []
    for r in ev.itertuples():
        g = px[px["cik"] == r.cik].sort_values("date")
        d = pd.Timestamp(r.delist_date)
        g = g[g["date"] <= d]
        if len(g) < 2:
            continue
        last = g.iloc[-1]
        old = g[g["date"] <= last["date"] - pd.Timedelta(weeks=40)]
        row = {"cik": r.cik, "reason": r.reason, "n_points": len(g), "last_lag_wk": (d - last["date"]).days / 7, "last_price": float(last["price"])}
        if len(old):
            o = old.iloc[-1]
            row["ret_before_last"] = float(last["price"] / o["price"] - 1)
            row["span_wk"] = (last["date"] - o["date"]).days / 7
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    ret = df["ret_before_last"].dropna()
    out = {"events_with_2plus_points": int(len(df)), "events_total_failures": int(len(ev)),
           "median_last_point_weeks_before_delisting": float(df["last_lag_wk"].median()),
           "with_return_pair": int(len(ret)),
           "median_return_before_last_point": float(ret.median()) if len(ret) else None,
           "share_down_30pct_or_more_before_last_point": float((ret <= -0.30).mean()) if len(ret) else None,
           "share_down_70pct_or_more_before_last_point": float((ret <= -0.70).mean()) if len(ret) else None,
           "by_reason": {k: {"n": int(len(g)), "median_ret": float(g["ret_before_last"].median()) if g["ret_before_last"].notna().any() else None}
                         for k, g in df.groupby("reason")}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_delisted.json"))
    ap.add_argument("--rule", choices=["default", "mild", "severe"], default="default")
    a = ap.parse_args()
    rule = dict(TERMINAL)
    if a.rule == "mild":
        rule.update({"파산": -0.30})
    elif a.rule == "severe":
        rule.update({"파산": -1.0, "상장 요건 미달·자진": -0.50, "기타(사유 불명)": -0.50})
    W = prepare(build_world(rule))
    model = dm.load_model()
    P, nrows = model_predictions(W, model)
    res = {"rule": a.rule, "terminal_rule": rule, "coverage": coverage(W), "world": {"priced_delisted_columns": int(W.n_priced), "unpriced_events": int(len(W.synth))},
           "base_rates": base_rates(W), "drop_model": drop_model_eval(W, model, P), "strategies": strategy_table(W), "insider": insider_summary()}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
