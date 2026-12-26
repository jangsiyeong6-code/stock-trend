"""앱의 '오를 확률'(1개월·6개월·1년)이 실제와 맞는지 '그때 종목 목록'(상장폐지 종목 포함)으로 점검한다. 규칙 기반, AI 호출 없음.
앱 화면·공식은 바꾸지 않는다(연구만). 결과: research/results_rise_calibration.json, 설명: docs/RISE_CALIBRATION.md

    python research/check_rise_calibration.py [--out research/results_rise_calibration.json]

무엇을 하나
  1. 그때 종목 목록 만들기: 저장소에 올라 있는 시점별 목록 파일(data/pit_*, data/delisted_*)과 자료 창고(STOCK_DATA_DIR, 읽기만)의
     상장폐지 종목 일봉으로 만든다. 폐지 종목은 '실제 가격'이 있으면 그 가격, 없으면 폐지일 규칙값(파산 -70% 등)으로 센다. 미래 정보는 쓰지 않는다
     (그때 시가총액 3억 달러 이상이던 주만 포함, 시가총액은 그때 알 수 있던 발행주식수로 계산).
  2. 앱이 그 시점에 보여 줬을 확률 재현(걸어가며 시험): 해마다 1월 1일에 '그 전에 결과가 끝난 행'만으로 모델을 다시 맞추고(앱과 같은 방식:
     오늘 목록 종목, 한 주에 3% 넘게 움직인 주, 종목·시장 특성 10개의 로지스틱), 그 해의 확률을 낸다.
  3. 실제 결과와 비교: 확률 구간별, 해마다, 시가총액 크기별. 평균 예측 vs 실제, Brier.
  4. 절편(수준) 보정만 해마다 '그 전에 끝난 결과'로 맞춰서 다음 해에 적용해 보고(PR #31 큰 하락 보정과 같은 방식), 표본 밖에서 좋아지는지 잰다.
"""
import argparse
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
import drop_model as dm  # noqa: E402
import pit_measure as pm  # noqa: E402
import pit_universe as pu  # noqa: E402

DATA = ROOT / "data"
OUT = HERE / "results_rise_calibration.json"
HORIZONS = (4, 26, 52)                                  # 1개월, 6개월, 1년 (주)
LABEL = {4: "1개월", 26: "6개월", 52: "1년"}
STOCK_COLS = dm.STOCK_FEATURES
MKT_COLS = dm.MARKET_FEATURES_NO_CREDIT                 # 신용 스프레드 없이 (앱도 못 받으면 같은 모델)
MIN_MOVE = 0.03
EVAL_START = dmz.EVAL_START
FIRST_TEST_YEAR = 2019
MIN_TRAIN_ROWS = 15000
MIN_RECAL_WEIGHT = 5000
POST_SPLIT = pd.Timestamp("2022-01-01")
SIZE_EDGES = [3e8, 1e9, 5e9, 2e10]
SIZE_LABELS = ["3억–10억 달러", "10억–50억 달러", "50억–200억 달러", "200억 달러 이상", "크기 모름"]
MERGER_SCENARIOS = ("실제 인수 사례 비율", "인수는 안 오른 것(0%)", "인수는 오른 것(+프리미엄)", "인수 종목 빼기")


# ---------------------------------------------------------------- 순수 함수 (시험 대상)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def fit_intercept(p, y, w, iters=100):
    """가중 로지스틱에서 기울기 1을 고정하고 절편 a 만 맞춘다: y 대 sigmoid(a + logit(p)). 반환 float."""
    z = dm.logit(np.clip(p, 1e-6, 1 - 1e-6))
    a = 0.0
    for _ in range(iters):
        mu = sigmoid(a + z)
        g = float((w * (y - mu)).sum())
        h = float((w * mu * (1 - mu)).sum()) + 1e-9
        step = g / h
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def fit_slope_intercept(p, y, w, iters=100):
    """참고용: 기울기까지 맞춘다. 반환 (a, b)."""
    z = dm.logit(np.clip(p, 1e-6, 1 - 1e-6))
    X = np.column_stack([np.ones_like(z), z])
    beta = np.array([0.0, 1.0])
    for _ in range(iters):
        mu = sigmoid(X @ beta)
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def apply_intercept(p, a, b=1.0):
    return sigmoid(a + b * dm.logit(np.clip(p, 1e-6, 1 - 1e-6)))


def size_bucket(mcap):
    """시가총액(달러) -> 크기 칸 이름. 값이 없으면 '크기 모름'."""
    if mcap is None or not np.isfinite(mcap) or mcap <= 0:
        return SIZE_LABELS[-1]
    return SIZE_LABELS[int(np.searchsorted(SIZE_EDGES[1:], mcap, side="right"))]


def calib_table(p, y, w, k=10):
    """예측 확률을 (가중치 기준) 같은 크기 k칸으로 나눠 칸마다 예측 평균·실제 비율. 반환 (행 목록, ECE)."""
    order = np.argsort(p, kind="mergesort")
    p, y, w = p[order], y[order], w[order]
    cum = np.cumsum(w) / w.sum()
    b = np.minimum((cum * k - 1e-12).astype(int), k - 1)
    rows = []
    for i in range(k):
        s = b == i
        if s.any():
            ww = w[s]
            rows.append({"건수": float(ww.sum()), "예측 평균": float((ww * p[s]).sum() / ww.sum()), "실제 비율": float((ww * y[s]).sum() / ww.sum())})
    ece = sum(r["건수"] * abs(r["예측 평균"] - r["실제 비율"]) for r in rows) / w.sum()
    return rows, float(ece)


def summarize(p, y, w):
    """평균 예측, 실제, 차이(예측-실제), Brier, 상수 기준 Brier(실제 평균만 말했을 때 = 구별력 0), AUC, ECE."""
    wsum = float(w.sum())
    mp, my = float((w * p).sum() / wsum), float((w * y).sum() / wsum)
    return {"건수": wsum, "예측 평균": mp, "실제 비율": my, "차이(예측-실제)": mp - my,
            "Brier": float((w * (p - y) ** 2).sum() / wsum), "Brier(실제 평균만 말함)": my * (1 - my),
            "AUC": float(dmz.auc(y, p, w)), "ECE": calib_table(p, y, w)[1]}


def weekly_brier(week, p, y, w):
    """주별 가중 평균 제곱오차 (Series, index=주) — 덩어리 부트스트랩용."""
    d = pd.DataFrame({"week": week, "se": w * (p - y) ** 2, "w": w})
    g = d.groupby("week")[["se", "w"]].sum()
    return g["se"] / g["w"]


def last_run(dates, max_gap_days=45):
    """날짜(오름차순) 중 마지막 끝에서 거슬러 올라가며 이어진(간격 max_gap_days 이내) 구간의 시작 위치. 다른 회사가 같은 종목 코드를 쓴 이력을 잘라 내는 데 쓴다."""
    d = pd.DatetimeIndex(dates)
    if len(d) == 0:
        return 0
    gaps = np.diff(d.values).astype("timedelta64[D]").astype(int)
    broke = np.where(gaps > max_gap_days)[0]
    return int(broke[-1] + 1) if len(broke) else 0


def weekly_from_daily(s):
    """일별 값 Series(index=날짜) -> 주(일요일 시작)별 마지막 값."""
    s = s.sort_index()
    return s.groupby(s.index.to_period("W-SAT").start_time).last()


# ---------------------------------------------------------------- 그때 종목 목록 만들기

def wh_load(name, **kw):
    from data_warehouse.loader import load
    return load(name, **kw)


def spans_to_matrix(sp, key, cols, weeks):
    """spans 표(start_week,end_week) -> 주 x 열 bool."""
    out = pd.DataFrame(False, index=weeks, columns=cols)
    for r in sp.itertuples():
        k = getattr(r, key)
        if k in out.columns:
            out.loc[(weeks >= pd.Timestamp(r.start_week)) & (weeks <= pd.Timestamp(r.end_week)), k] = True
    return out


def delisted_prices(ev, weeks, rule):
    """폐지 사건마다 실제 가격(자료 창고 일봉 -> 주별). 반환 ({cik: 주별 종가 Series}, 출처 {cik: 'warehouse'|'repo'}).
    같은 종목 코드를 다른 회사가 쓴 경우를 막기 위해: 폐지일 90일 뒤까지만 쓰고, 끝에서부터 이어진 구간만 쓰고, 폐지일 28일 전 이후까지 가격이 있는 것만 받는다."""
    tk = sorted({t for t in ev["ticker"].dropna().unique() if isinstance(t, str)})
    a = wh_load("us_delisted_prices_daily", columns=["ticker", "date", "adj_close"])
    q = ",".join("'%s'" % t.replace("'", "") for t in tk)
    b = wh_load("us_prices_daily", where=f"ticker in ({q})", columns=["ticker", "date", "adj_close"])
    px = pd.concat([a[a["ticker"].isin(tk)], b], ignore_index=True).dropna()
    px = px[px["adj_close"] > 0].drop_duplicates(["ticker", "date"])
    by = {t: g.sort_values("date") for t, g in px.groupby("ticker")}
    out, src = {}, {}
    for r in ev.itertuples():
        g = by.get(r.ticker) if isinstance(r.ticker, str) else None
        if g is None:
            continue
        dd = pd.Timestamp(r.delist_date)
        g = g[g["date"] <= dd + pd.Timedelta(days=90)]
        if g.empty or g["date"].max() < dd - pd.Timedelta(days=28):
            continue
        g = g.iloc[last_run(g["date"]):]
        s = weekly_from_daily(g.set_index("date")["adj_close"])
        if len(s) >= 8:
            out[int(r.cik)], src[int(r.cik)] = s, "warehouse"
    rp = dmz.load_priced()
    for c, s in rp.items():
        if c not in out and c in set(ev["cik"]):
            out[int(c)], src[int(c)] = s, "repo"
    return out, src


def shares_table_for(tickers_by_col, cik_by_col):
    """열 이름 -> (end, val) 발행주식수 관측 표 (S 는 data/shares_outstanding.csv.gz 의 종목 코드, X·D 는 자료 창고의 cik)."""
    obs = {}
    sh = pd.read_csv(DATA / "shares_outstanding.csv.gz", parse_dates=["cover_date"])
    sh = sh.rename(columns={"cover_date": "end", "shares": "val"})
    for sym, g in sh.groupby("ticker"):
        obs[("S", sym)] = g.sort_values("end")[["end", "val"]].reset_index(drop=True)
    ciks = sorted({int(c) for c in cik_by_col.values() if c is not None and np.isfinite(c)})
    if ciks:
        w = wh_load("us_shares_outstanding", where="cik in (%s)" % ",".join(str(c) for c in ciks), columns=["cik", "cover_date", "shares"])
        w = w.rename(columns={"cover_date": "end", "shares": "val"}).dropna()
        for c, g in w.groupby("cik"):
            obs[("C", int(c))] = g.sort_values("end").drop_duplicates("end", keep="last")[["end", "val"]].reset_index(drop=True)
    return obs


def mcap_for(close_col, o):
    if o is None or len(o) == 0:
        return close_col * np.nan
    o = o.copy()
    o["val_adj"] = pu.adjust_shares(o)
    sh = pu.known_asof(close_col.index, o, "end", "val_adj", pu.SHARES_LAG_DAYS, pu.SHARES_MAX_AGE)
    return close_col * sh


def build_world(rule=None):
    rule = rule or dmz.TERMINAL
    sp = pd.read_csv(DATA / "pit_universe_spans.csv.gz", parse_dates=["start_week", "end_week"])
    wp = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol", "session", "close"], dtype={"symbol": str}, parse_dates=["session"])
    wp["week"] = wp["session"].dt.to_period("W-SAT").dt.start_time
    S = wp.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
    weeks = pd.date_range(S.index.min(), S.index.max(), freq="7D")
    S = S.reindex(weeks)
    ex = pd.read_csv(DATA / "pit_extra_weekly.csv.gz", parse_dates=["week"])
    X = ex.pivot_table(index="week", columns="symbol", values="close", aggfunc="last").reindex(weeks)
    Xl = X.where(X > 0)
    S.columns = ["S:" + c for c in S.columns]
    Xl.columns = ["X:" + c for c in Xl.columns]
    spS = sp[sp["kind"] == "S"].assign(key=lambda d: "S:" + d["symbol"])
    spX = sp[sp["kind"] == "X"].assign(key=lambda d: "X:" + d["symbol"])
    eS = spans_to_matrix(spS, "key", list(S.columns), weeks)
    eX = spans_to_matrix(spX, "key", [c for c in Xl.columns], weeks)
    spD = sp[sp["kind"] == "D"].dropna(subset=["cik"])
    Dciks = sorted({int(c) for c in spD["cik"]})
    ev = pu.load_all_events()
    ev = ev[ev["cik"].isin(Dciks)].drop_duplicates("cik").reset_index(drop=True)
    flo = pd.concat([pd.read_csv(DATA / "delisted_events.csv")[["cik", "float_max_3y"]].rename(columns={"float_max_3y": "float_max"}),
                     pd.read_csv(DATA / "pit_recovered_events.csv")[["cik", "float_max"]]]).drop_duplicates("cik")
    ev = ev.merge(flo, on="cik", how="left")
    spD = spD.assign(key=spD["cik"].astype(int))
    em = spans_to_matrix(spD, "key", Dciks, weeks)
    for r in ev.itertuples():                                           # 폐지 주부터는 상장 종목이 아니다
        em.loc[weeks >= r.delist_week, r.cik] = False
    priced, src = delisted_prices(ev, weeks, rule)
    close = pd.concat([S, Xl], axis=1)
    kind = {c: "S" for c in S.columns}
    kind.update({c: "X" for c in Xl.columns})
    cik = {c: None for c in close.columns}
    elig = {c: eS[c] for c in S.columns}
    elig.update({c: eX[c] for c in Xl.columns})
    extra = {}
    for r in ev.itertuples():
        if r.cik in priced:
            s = dmz.with_terminal(priced[r.cik], r.delist_date, r.reason, rule)
            name = f"D:{r.cik}"
            extra[name] = s.reindex(weeks)
            kind[name], cik[name] = "D", int(r.cik)
            elig[name] = em[r.cik]
    if extra:
        close = pd.concat([close, pd.DataFrame(extra)], axis=1)
    el = pd.DataFrame(elig).reindex(columns=close.columns).fillna(False).astype(bool)
    synth = ev[~ev["cik"].isin(priced)].copy()
    spy_d = wh_load("etf_index_daily", where="ticker = 'SPY'", columns=["date", "adj_close"]).set_index("date")["adj_close"].sort_index()
    vix_d = wh_load("etf_index_daily", where="ticker = '^VIX'", columns=["date", "adj_close"]).set_index("date")["adj_close"].sort_index()
    spy_w = dm.weekly_close(spy_d).reindex(weeks)
    W = dmz.World(close, kind, cik, el, synth, spy_w)
    W.em, W.ev, W.priced_src = em, ev, src
    W.spy_d, W.vix_d = spy_d, vix_d
    dmz.prepare(W)
    return W


def build_mcap(W):
    """주 x 열 시가총액(달러): 그때 알 수 있던 발행주식수 x 주간 종가. 값이 없으면 NaN (= '크기 모름')."""
    cmap_x = {}
    fin = pd.read_csv(DATA / "pit_finra_symbols.csv.gz", usecols=["symbol", "cik"])
    xs = dict(zip(fin["symbol"], fin["cik"]))
    cik_by_col = {}
    for c in W.close.columns:
        if W.kind[c] == "X":
            cik_by_col[c] = xs.get(c[2:])
        elif W.kind[c] == "D":
            cik_by_col[c] = W.cik[c]
    obs = shares_table_for({}, cik_by_col)
    out = {}
    for c in W.close.columns:
        if W.kind[c] == "S":
            o = obs.get(("S", c[2:]))
        else:
            k = cik_by_col.get(c)
            o = obs.get(("C", int(k))) if k is not None and np.isfinite(k) else None
        out[c] = mcap_for(W.close[c], o)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 특성·행 만들기

def stock_frame(cw, spy):
    """drop_model.stock_features 와 같은 정의를 행렬로 (research/new_data_b_experiment.py 와 같다)."""
    ret = cw / cw.shift(1) - 1
    sret = spy / spy.shift(1) - 1
    var_s = sret.rolling(52, min_periods=40).var()
    beta = ret.rolling(52, min_periods=40).cov(sret).div(var_s, axis=0)
    idio = (ret.rolling(52, min_periods=40).var() - beta ** 2 * var_s.to_numpy()[:, None]).clip(lower=1e-8)
    return {"move": ret, "lvol": np.log(ret.rolling(26, min_periods=20).std().clip(lower=1e-4)), "beta": beta,
            "ivol": np.log(np.sqrt(idio)), "max4": ret.rolling(4, min_periods=3).max(),
            "low52": cw / cw.rolling(52, min_periods=40).min() - 1, "mom": cw.shift(4) / cw.shift(52) - 1}


def build_rows(W, mcap):
    """(주, 종목) 한 줄씩: 특성 10개, 종류, 포함 여부(그때 3억 이상), 시가총액, 목표별 결과 up{h} (h주 뒤 종가가 지금보다 높은가)."""
    weeks = W.weeks
    mk = dm.market_features(W.spy_d, W.vix_d, None).reindex(pd.date_range(weeks.min(), weeks.max(), freq="7D"))
    feats = stock_frame(W.close, W.spy)
    cols = {k: v.stack(future_stack=True) for k, v in feats.items()}
    for h in HORIZONS:
        _, rise, _ = dmz.outcomes(W, h, 0.2)
        cols[f"up{h}"] = rise.stack(future_stack=True)
    cols["elig"] = W.elig.astype(float).where(W.tmask).stack(future_stack=True)
    cols["mcap"] = mcap.stack(future_stack=True)
    A = pd.DataFrame(cols)
    A.index.names = ["week", "col"]
    A = A.reset_index()
    A = A[(A["move"].abs() >= MIN_MOVE) & (A["week"] >= EVAL_START)]
    A = A.dropna(subset=STOCK_COLS).reset_index(drop=True)
    for c in MKT_COLS:
        A[c] = A["week"].map(mk[c])
    A = A.dropna(subset=MKT_COLS).reset_index(drop=True)
    A["kind"] = A["col"].map(W.kind)
    return A


# ---------------------------------------------------------------- 걸어가며 시험 (앱이 그 시점에 보여 줬을 확률)

def walk_forward(A, h):
    """해마다 1월 1일에 '그 전에 결과가 끝난 오늘 목록(S) 행'만으로 앱과 같은 로지스틱을 맞추고, 그 해의 모든 행에 확률을 붙인다.
    반환 (p 가 붙은 행 DataFrame, 연도별 학습 정보)."""
    ycol = f"up{h}"
    R = A[A[ycol].notna()].reset_index(drop=True)
    feats = STOCK_COLS + MKT_COLS
    X = R[feats].to_numpy(float)
    wk = R["week"]
    ends = wk + pd.to_timedelta(7 * h, unit="D")
    p = np.full(len(R), np.nan)
    info = {}
    for yr in range(FIRST_TEST_YEAR, int(wk.max().year) + 1):
        cut = pd.Timestamp(f"{yr}-01-01")
        tr = ((ends <= cut) & (R["kind"] == "S")).to_numpy()
        te = (wk.dt.year == yr).to_numpy()
        if tr.sum() < MIN_TRAIN_ROWS or te.sum() == 0:
            continue
        m = dm.fit_logit(X[tr], R.loc[tr, ycol].to_numpy(float), lam=1.0)
        p[te] = dm.predict_logit(m, X[te])
        info[yr] = {"학습 행": int(tr.sum()), "학습 실제 비율": float(R.loc[tr, ycol].mean())}
    R["p"] = p
    R["y"] = R[ycol]
    return R[R["p"].notna()].reset_index(drop=True), info


def synthetic_rows(W, R, h, merger_mode, merger_rate):
    """가격 없는 폐지 종목의 '규칙값' 행: 그 주 평균 예측을 붙이고, 실패(파산 등)는 오르지 않음(0), 인수합병은 시나리오대로.
    가중치 = 그 주에 3억 이상이고 폐지가 앞으로 h주 안인 종목 수 x (그 주에 '3% 넘게 움직인' 행의 비율, 모델 행과 같은 모집단으로 맞춤)."""
    C = R[R["elig"] == 1.0]
    wk = W.weeks
    n_el = (W.elig & W.tmask).sum(axis=1)
    n_rows = C.groupby("week").size().reindex(wk).fillna(0)
    frac = (n_rows / n_el.replace(0, np.nan)).fillna(0)
    pbar = C.groupby("week")["p"].mean().reindex(wk)
    out = []
    kinds = [("실패", dmz.FAIL, 0.0)]
    if merger_mode != "인수 종목 빼기":
        my = {"실제 인수 사례 비율": merger_rate, "인수는 안 오른 것(0%)": 0.0, "인수는 오른 것(+프리미엄)": 1.0}[merger_mode]
        kinds.append(("인수", dmz.MERGE, my))
    for name, reasons, yv in kinds:
        cnt = dmz.synth_weight(W, h, reasons)
        w = (cnt * frac)
        keep = (w > 0) & pbar.notna()
        if keep.any():
            out.append(pd.DataFrame({"week": wk[keep.to_numpy()], "p": pbar[keep].to_numpy(), "y": yv, "w": w[keep].to_numpy(), "col": f"(폐지·가격 없음·{name})", "kind": "Z",
                                     "size": "크기 모름"}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["week", "p", "y", "w", "col", "kind", "size"])


def synth_size(W, r_float):
    return size_bucket(r_float)


def pit_frame(W, R, h, merger_mode, merger_rate):
    """평가 표: 그때 목록(그 주에 3억 이상인 종목 행 + 가격 없는 폐지 규칙값 행). 열 week,p,y,w,kind,size,col."""
    C = R[R["elig"] == 1.0].copy()
    C["w"] = 1.0
    C["size"] = [size_bucket(m) for m in C["mcap"]]
    Z = synthetic_rows(W, R, h, merger_mode, merger_rate)
    return pd.concat([C[["week", "p", "y", "w", "kind", "size", "col"]], Z], ignore_index=True)


def old_frame(R):
    """오늘 목록(앱이 쓰던 세계): 오늘 목록 종목(S)의 모든 행."""
    O = R[R["kind"] == "S"].copy()
    O["w"] = 1.0
    O["size"] = [size_bucket(m) for m in O["mcap"]]
    return O[["week", "p", "y", "w", "kind", "size", "col"]]


# ---------------------------------------------------------------- 평가

def by_year(F):
    out = {}
    for yr, g in F.groupby(F["week"].dt.year):
        if g["w"].sum() >= 300:
            s = summarize(g["p"].to_numpy(), g["y"].to_numpy(), g["w"].to_numpy())
            out[int(yr)] = {k: s[k] for k in ("건수", "예측 평균", "실제 비율", "차이(예측-실제)", "Brier", "Brier(실제 평균만 말함)", "ECE")}
    return out


def by_size(F):
    out = {}
    for lab in SIZE_LABELS:
        g = F[F["size"] == lab]
        if g["w"].sum() >= 300:
            s = summarize(g["p"].to_numpy(), g["y"].to_numpy(), g["w"].to_numpy())
            out[lab] = {k: s[k] for k in ("건수", "예측 평균", "실제 비율", "차이(예측-실제)", "Brier", "ECE")}
    return out


def recal_walk(F, h, free_slope=False):
    """해마다: 그 해 1월 1일 전에 결과가 끝난 그때 목록 행(앞선 해의 '표본 밖' 확률)으로 절편을 맞춰 그 해 행에 적용. 반환 (보정 확률 배열, 연도별 계수)."""
    pc = np.full(len(F), np.nan)
    coefs = {}
    wk = F["week"]
    ends = wk + pd.to_timedelta(7 * h, unit="D")
    for yr in sorted(wk.dt.year.unique()):
        cut = pd.Timestamp(f"{yr}-01-01")
        tr = (ends <= cut).to_numpy()
        te = (wk.dt.year == yr).to_numpy()
        if F.loc[tr, "w"].sum() < MIN_RECAL_WEIGHT or te.sum() == 0:
            continue
        p, y, w = F.loc[tr, "p"].to_numpy(), F.loc[tr, "y"].to_numpy(), F.loc[tr, "w"].to_numpy()
        if free_slope:
            a, b = fit_slope_intercept(p, y, w)
        else:
            a, b = fit_intercept(p, y, w), 1.0
        pc[te] = apply_intercept(F.loc[te, "p"].to_numpy(), a, b)
        coefs[int(yr)] = {"a": a, "b": b}
    return pc, coefs


def recal_fixed(F, h, split=POST_SPLIT):
    """PR #31 과 같은 방식: split 전에 결과가 끝난 행으로 절편을 한 번만 맞추고 split 이후 모든 행에 적용. 반환 (보정 확률 배열, a)."""
    ends = F["week"] + pd.to_timedelta(7 * h, unit="D")
    tr = (ends <= split).to_numpy()
    a = fit_intercept(F.loc[tr, "p"].to_numpy(), F.loc[tr, "y"].to_numpy(), F.loc[tr, "w"].to_numpy())
    pc = np.full(len(F), np.nan)
    te = (F["week"] >= split).to_numpy()
    pc[te] = apply_intercept(F.loc[te, "p"].to_numpy(), a)
    return pc, float(a), float(tr.sum())


def trailing_constant(F, h):
    """참고: 모델 없이 '그 해 1월 1일 전에 끝난 그때 목록 실제 비율' 하나만 말하는 확률(표본 밖). 앞선 해가 모자라면 NaN."""
    pc = np.full(len(F), np.nan)
    wk = F["week"]
    ends = wk + pd.to_timedelta(7 * h, unit="D")
    for yr in sorted(wk.dt.year.unique()):
        tr = (ends <= pd.Timestamp(f"{yr}-01-01")).to_numpy()
        te = (wk.dt.year == yr).to_numpy()
        if F.loc[tr, "w"].sum() >= MIN_RECAL_WEIGHT and te.sum():
            pc[te] = float((F.loc[tr, "w"] * F.loc[tr, "y"]).sum() / F.loc[tr, "w"].sum())
    return pc


def compare_recal(F, pc, h, since=None):
    """보정 전후(같은 행)의 평균 차이·Brier·ECE, 그리고 주별 Brier 차이의 덩어리 부트스트랩(음수 = 보정이 좋아짐)."""
    m = np.isfinite(pc)
    if since is not None:
        m &= (F["week"] >= since).to_numpy()
    G = F[m]
    if G["w"].sum() < 300:
        return None
    p0, p1, y, w = G["p"].to_numpy(), pc[m], G["y"].to_numpy(), G["w"].to_numpy()
    pre, post = summarize(p0, y, w), summarize(p1, y, w)
    wb0, wb1 = weekly_brier(G["week"].to_numpy(), p0, y, w), weekly_brier(G["week"].to_numpy(), p1, y, w)
    t = pm.block_bootstrap_diff(wb0.to_numpy(), wb1.to_numpy(), block=max(4, h))
    yr_pre, yr_post = by_year(G), by_year(G.assign(p=p1))
    better_gap = sum(abs(yr_post[k]["차이(예측-실제)"]) < abs(yr_pre[k]["차이(예측-실제)"]) for k in yr_pre if k in yr_post)
    better_brier = sum(yr_post[k]["Brier"] < yr_pre[k]["Brier"] for k in yr_pre if k in yr_post)
    return {"보정 전": {k: pre[k] for k in ("건수", "예측 평균", "실제 비율", "차이(예측-실제)", "Brier", "ECE", "AUC")},
            "보정 후": {k: post[k] for k in ("건수", "예측 평균", "실제 비율", "차이(예측-실제)", "Brier", "ECE", "AUC")},
            "Brier 차이(후-전)": t, "연도별 전": yr_pre, "연도별 후": yr_post,
            "연도 수": len(yr_pre), "차이가 줄어든 해": int(better_gap), "Brier 가 좋아진 해": int(better_brier)}


def run_horizon(W, A, h):
    R, info = walk_forward(A, h)
    # 인수합병 가격 있는 사례의 실제 오른 비율 (가격 없는 인수 종목의 대용값)
    merger_cols = {f"D:{c}" for c in W.ev.loc[W.ev["reason"].isin(dmz.MERGE), "cik"]}
    pm_rows = R[(R["kind"] == "D") & (R["elig"] == 1.0) & R["col"].isin(merger_cols)]
    merger_rate = float(pm_rows["y"].mean()) if len(pm_rows) else 0.5
    res = {"걸어가며 시험 연도": info, "인수합병 가격 있는 사례 오른 비율": merger_rate, "인수합병 가격 있는 사례 행": int(len(pm_rows))}
    scen = {}
    frames = {}
    for mode in MERGER_SCENARIOS:
        F = pit_frame(W, R, h, mode, merger_rate)
        frames[mode] = F
        s = summarize(F["p"].to_numpy(), F["y"].to_numpy(), F["w"].to_numpy())
        F22 = F[F["week"] >= POST_SPLIT]
        s22 = summarize(F22["p"].to_numpy(), F22["y"].to_numpy(), F22["w"].to_numpy())
        scen[mode] = {"전체": {k: s[k] for k in ("건수", "예측 평균", "실제 비율", "차이(예측-실제)", "Brier", "Brier(실제 평균만 말함)", "ECE")},
                      "2022 이후": {k: s22[k] for k in ("건수", "예측 평균", "실제 비율", "차이(예측-실제)", "Brier", "Brier(실제 평균만 말함)", "ECE")}}
    res["인수합병 가정별"] = scen
    F = frames["실제 인수 사례 비율"]                                  # 기본 시나리오
    O = old_frame(R)
    res["오늘 목록(참고)"] = {"전체": {k: v for k, v in summarize(O["p"].to_numpy(), O["y"].to_numpy(), O["w"].to_numpy()).items()},
                           "연도별": by_year(O)}
    p, y, w = F["p"].to_numpy(), F["y"].to_numpy(), F["w"].to_numpy()
    rows, ece = calib_table(p, y, w)
    res["그때 목록"] = {"전체": summarize(p, y, w), "구간": rows, "연도별": by_year(F), "크기별": by_size(F), "종류별 행": {k: float(v) for k, v in F.groupby("kind")["w"].sum().items()}}
    F22 = F[F["week"] >= POST_SPLIT]
    res["그때 목록"]["2022 이후"] = {"요약": summarize(F22["p"].to_numpy(), F22["y"].to_numpy(), F22["w"].to_numpy()),
                                 "구간": calib_table(F22["p"].to_numpy(), F22["y"].to_numpy(), F22["w"].to_numpy())[0], "크기별": by_size(F22)}
    pc, coefs = recal_walk(F, h)
    res["절편 보정"] = {"해마다 계수": coefs, "그때 목록 전체(보정 가능한 해)": compare_recal(F, pc, h), "그때 목록 2022 이후": compare_recal(F, pc, h, POST_SPLIT)}
    res["절편 보정"]["그때 목록 2023 이후"] = compare_recal(F, pc, h, pd.Timestamp("2023-01-01"))
    pf_, a_fix, n_fix = recal_fixed(F, h)
    res["절편 보정(2022-01-01 전 결과로 한 번 맞춤)"] = {"a": a_fix, "학습 행": n_fix, "그때 목록 2022 이후": compare_recal(F, pf_, h, POST_SPLIT), "그때 목록 2023 이후": compare_recal(F, pf_, h, pd.Timestamp("2023-01-01"))}
    pt = trailing_constant(F, h)
    res["모델 없이 지난 평균 비율만 말하기(참고)"] = {"그때 목록 2022 이후": compare_recal(F, pt, h, POST_SPLIT)}
    pcs, coefs_s = recal_walk(F, h, free_slope=True)
    res["기울기도 맞춤(참고)"] = {"해마다 계수": coefs_s, "그때 목록 2022 이후": compare_recal(F, pcs, h, POST_SPLIT)}
    # 오늘 목록에서도 나빠지지 않나: 같은 해별 계수를 오늘 목록 행에 적용
    pco = np.full(len(O), np.nan)
    for yr, c in coefs.items():
        m = (O["week"].dt.year == yr).to_numpy()
        pco[m] = apply_intercept(O.loc[m, "p"].to_numpy(), c["a"], c["b"])
    res["절편 보정"]["오늘 목록 2022 이후"] = compare_recal(O, pco, h, POST_SPLIT)
    # 서로 다른 인수합병 가정에서도 같은 결론인가 (같은 해별 절편을 가정마다 새로 맞춤)
    sens = {}
    for mode in MERGER_SCENARIOS:
        Fm = frames[mode]
        pm_, _ = recal_walk(Fm, h)
        c = compare_recal(Fm, pm_, h, POST_SPLIT)
        if c:
            sens[mode] = {"보정 전 차이": c["보정 전"]["차이(예측-실제)"], "보정 후 차이": c["보정 후"]["차이(예측-실제)"], "Brier 전": c["보정 전"]["Brier"], "Brier 후": c["보정 후"]["Brier"],
                         "Brier 차이 p": c["Brier 차이(후-전)"]["p"]}
    res["인수합병 가정별 절편 보정(2022 이후)"] = sens
    # 앱에 넣는다면 제안할 계수 (이 보고서에만 적는다): 끝난 모든 행으로 절편
    done = (F["week"] + pd.to_timedelta(7 * h, unit="D") <= W.weeks[-1]).to_numpy()
    a_all = fit_intercept(p[done], y[done], w[done])
    res["제안 절편(모든 행)"] = {"a": a_all, "그때 목록 실제 비율": float((w[done] * y[done]).sum() / w[done].sum()), "예측 평균": float((w[done] * p[done]).sum() / w[done].sum()),
                             "보정 후 예측 평균": float((w[done] * apply_intercept(p[done], a_all)).sum() / w[done].sum())}
    # 최근 학습 모델의 확률 범위 (앱 화면에 나올 법한 값)
    res["예측 분포"] = {"5%": float(np.percentile(p, 5)), "50%": float(np.percentile(p, 50)), "95%": float(np.percentile(p, 95))}
    return res


def world_info(W, A):
    ev = W.ev
    return {"주 수": int(len(W.weeks)), "첫 주": str(W.weeks[0].date()), "마지막 주": str(W.weeks[-1].date()),
            "열": {k: int(sum(1 for v in W.kind.values() if v == k)) for k in ("S", "X", "D")},
            "폐지 사건": int(len(ev)), "폐지 사건(이유)": ev["reason"].value_counts().to_dict(),
            "실제 가격이 있는 폐지 사건": int(len(W.priced_src)), "가격 출처": pd.Series(W.priced_src).value_counts().to_dict(),
            "가격이 없어 규칙값으로 센 폐지 사건": int(len(W.synth)), "가격이 없는 폐지(이유)": W.synth["reason"].value_counts().to_dict(),
            "행 수(3% 넘게 움직인 종목-주)": int(len(A)), "종류별 행": A["kind"].value_counts().to_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    W = build_world()
    mcap = build_mcap(W)
    A = build_rows(W, mcap)
    res = {"world": world_info(W, A), "terminal_rule": dmz.TERMINAL, "horizons": {}}
    for h in HORIZONS:
        res["horizons"][str(h)] = run_horizon(W, A, h)
        r = res["horizons"][str(h)]
        s = r["그때 목록"]["2022 이후"]["요약"]
        print(f"{LABEL[h]}: 그때 목록 2022 이후 예측 {s['예측 평균']:.3f} 실제 {s['실제 비율']:.3f} Brier {s['Brier']:.4f} (상수 {s['Brier(실제 평균만 말함)']:.4f}) ECE {s['ECE']:.4f}", flush=True)
        c = r["절편 보정"]["그때 목록 2022 이후"]
        if c:
            print(f"   절편 보정(걸어가며) 차이 {c['보정 전']['차이(예측-실제)']:+.3f} -> {c['보정 후']['차이(예측-실제)']:+.3f}, Brier {c['보정 전']['Brier']:.4f} -> {c['보정 후']['Brier']:.4f}, p {c['Brier 차이(후-전)']['p']:.3f}", flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float, allow_nan=False), encoding="utf-8")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
