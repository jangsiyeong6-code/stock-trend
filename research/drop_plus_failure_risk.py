"""앱의 '크게 떨어질 확률'(12주 −20%, 6개월 −20%)에 '실패 위험 점수'를 입력으로 더하면 더 잘 맞는가? (연구만, 앱·모델 파일은 바꾸지 않음. 규칙 기반, AI/LLM 없음)

설명: docs/DROP_PLUS_FAILURE_RISK.md.   python -W ignore research/drop_plus_failure_risk.py [--cache-only] [--perms 20]

설계 (결과를 보기 전에 정함):
  * 종목 목록: 시점 정확 목록(data/pit_universe_spans.csv.gz: 그때 시가총액 3억 달러 이상). 오늘 목록(S) + 그때는 컸던 살아 있는 낙오(X) + 폐지 종목(D).
    가격은 자료 창고(C:/stock-data, 읽기만)의 일별 수정종가를 주간(일요일 시작, 마지막 거래일 값)으로. 가격이 없는 폐지 종목은 특성을 만들 수 없어 빠진다(문서에 수를 적음).
    가격이 끝난 폐지 종목은 앞선 연구와 같은 규칙(delisted_measure.with_terminal: 파산 −70%, 요건 미달·기타 −30%, 인수합병 0%)으로 폐지 주 수익률을 붙인다.
  * 행: 한 주에 3% 넘게 움직인 종목-주(앱·앞선 연구와 같음), 2019-01 이후. 결과(12주·6개월 안에 −20% 넘게 떨어졌나)는 주간 종가 기준.
  * 실패 위험 점수: failure_risk_score.py 의 점수표(특성 6개)를 '시험 연도 전에 결과가 끝난 행으로만' 다시 학습해(미래 정보 없음) 월말 값을 만들고,
    각 주에는 그 주 시작 전 마지막 월말 값을 쓴다. 입력 = (1) 위험 점수(표준화 로그 확률), (2) 점수 없음 표시, (3) 이미 파산 신청 표시.
  * 반칙 막기(중요): 이 저장소는 오늘 목록 종목(S)의 공매도·내부자·재무만 모았다. 낙오 종목(X)은 '점수 없음'인데 그것 자체가 "오늘 목록에 없다 = 나중에 작아졌다"는 미래 정보다.
    그래서 본 분석은 X 를 빼고(S + 폐지 D), 폐지 종목의 자료 없는 구간(폐지 3년 전 이전)은 중립(점수 0, 없음 표시 0)으로 둔다. X 를 중립으로 넣은 것과 S 만 쓴 것은 민감도로 함께 낸다.
  * 두 가지 방식으로 비교 (둘 다 해마다 앞으로 굴리기: 시험 연도 전에 결과가 끝난 행으로만 학습, 시험 2022 · 2023 · 2024 · 2025 · 2026):
      V1 새로 학습: 앱과 같은 2단계 모델(시장 확률 + 종목 특성 6개 + 곱 2개)을 2019년부터의 행으로 맞춘 것 (A1)  vs  A1 + 실패 위험 입력 (B1)
      V2 앱 위에 얹기: 지금 앱 모델(data/drop_model.json 그대로)의 확률을 기준으로, 작은 보정만 (A2)  vs  보정 + 실패 위험 입력 (B2)
    (V2 의 앱 계수는 2026년까지의 자료로 맞춘 것이라 절대 성적은 약간 낙관적이다. 두 쪽이 똑같이 그 혜택을 받으므로 '차이'를 본다.)
  * '운' 거르기: 같은 주를 묶은 덩어리 부트스트랩, 홀름 보정, 해마다 방향 일관성, 위험 점수를 같은 달 안에서 섞은 가짜 입력(위약) 분포, 사전에 정한 기준(CRITERIA).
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
import failure_panel as fpn  # noqa: E402
import failure_risk as fr  # noqa: E402
import failure_risk_score as frs  # noqa: E402
import pit_measure as pm  # noqa: E402

DATA = ROOT / "data"
CACHE = HERE / "cache"
OUT = HERE / "results_drop_plus_failure_risk.json"
WAREHOUSE = Path(os.environ.get("STOCK_DATA_DIR", "C:/stock-data"))

HORIZONS = (12, 26)
DROP = {12: -0.20, 26: -0.20}
MKT_CUT = {12: -0.10, 26: -0.12}
TEST_YEARS = (2022, 2023, 2024, 2025, 2026)
PANEL_START = pd.Timestamp("2019-01-06")         # 실패 위험 점수가 있는 첫 주
WEEKS_START, LAST_WEEK = pd.Timestamp("2017-06-04"), pd.Timestamp("2026-12-13")
MOVE_MIN = 0.03
GRID_START, GRID_END = pd.Timestamp("2018-12-31"), pd.Timestamp("2026-11-30")
FR_COLS = frs.VALIDATED_FEATURES
BANDS = ["상위 1%", "상위 1–5%", "상위 5–10%", "나머지 90%", "점수 없음", "이미 파산 신청", "자료 수집 안 됨(중립)"]
CRITERIA = {                                   # 결과를 보기 전에 정한 기준 ('제안할 만하다'는 모두 충족)
    "Brier 상대 개선": 0.01, "AUC 개선": 0.01, "해마다 더 나은 해": 4, "홀름 보정 p": 0.05, "위약 95% 초과": True, "보정 오차(ECE) 나빠지지 않음": True}
SEED = 20261226


# ---------------------------------------------------------------- 순수 함수 (tests/test_drop_plus_failure_risk.py)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def logit(p):
    return dm.logit(p)


def tail_flag(close, h, cut):
    """h주 안(주간 종가 기준)에 한 번이라도 cut 이하로 떨어졌나 (1/0, 아직이면 NaN). 시장(SPY)용."""
    path = np.fmin.reduce([(close.shift(-k) / close - 1).to_numpy() for k in range(1, h + 1)])
    flag = (path <= cut).astype(float)
    flag[~np.isfinite(path) | ~np.isfinite(close.shift(-h).to_numpy())] = np.nan
    return pd.Series(flag, index=close.index)


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def logloss(p, y):
    p, y = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_slope(p, y, iters=30):
    """y 를 sigmoid(a + b * logit(p)) 로 설명할 때의 (절편 a, 기울기 b). b = 1, a = 0 이면 확률이 잘 맞는다. b < 1 이면 확률이 극단적(과신), b > 1 이면 소심."""
    z, y = logit(p), np.asarray(y, float)
    X = np.column_stack([np.ones(len(z)), z])
    w = np.array([0.0, 1.0])
    for _ in range(iters):
        q = sigmoid(X @ w)
        s = np.clip(q * (1 - q), 1e-9, None)
        step = np.linalg.solve(X.T @ (X * s[:, None]) + 1e-6 * np.eye(2), X.T @ (y - q))
        w += np.clip(step, -1.0, 1.0)
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0]), float(w[1])


def ece(p, y, bins=10):
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    d["b"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    g = d.groupby("b").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return float((g["n"] * (g["pred"] - g["obs"]).abs()).sum() / g["n"].sum())


def metrics(p, y):
    a, b = calibration_slope(p, y)
    return {"행": int(len(y)), "예측 평균": float(np.mean(p)), "실제": float(np.mean(y)), "Brier": brier(p, y), "로그손실": logloss(p, y),
            "AUC": fr.auc(p, y), "ECE": ece(p, y), "보정 절편": a, "보정 기울기": b}


def month_risk_rank(t, score, ok):
    """월(t)마다 점수가 있는 행(ok)만 줄 세운 위험 순위 비율 (0 = 가장 위험). 점수가 없는 행은 NaN."""
    s = pd.Series(np.where(ok, score, np.nan), index=np.arange(len(score)))
    r = s.groupby(np.asarray(t)).rank(ascending=False, method="average")
    n = s.groupby(np.asarray(t)).transform("count")
    return ((r - 1) / n).to_numpy()


def band_of(rank, scored, bankrupt):
    """위험 순위 비율 -> 등급 이름 (앱과 같은 경계: 1%, 5%, 10%)."""
    out = np.full(len(rank), "점수 없음", dtype=object)
    for lo, hi, nm in ((0, 0.01, "상위 1%"), (0.01, 0.05, "상위 1–5%"), (0.05, 0.10, "상위 5–10%"), (0.10, 1.01, "나머지 90%")):
        out[scored & (rank >= lo) & (rank < hi)] = nm
    out[bankrupt] = "이미 파산 신청"
    return out


def paired_week_test(week, a, b, block=13, B=2000, seed=SEED):
    """같은 주끼리 묶은 Brier 차이 (b 가 더 좋으면 양수 개선 = a - b). 반환 {개선, 95% 구간, 한쪽 p(개선이 0 이하일 확률)}."""
    d = pd.DataFrame({"w": week, "d": a - b}).groupby("w")["d"].mean().sort_index().to_numpy()
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    means, nulls, c = np.empty(B), np.empty(B), d - d.mean()
    for i in range(B):
        idx = ((rng.integers(0, n, nb)[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        means[i], nulls[i] = d[idx].mean(), c[idx].mean()
    p = float((nulls >= d.mean()).mean())
    return {"개선": float(d.mean()), "구간": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], "p": max(p, 1 / B), "주 수": int(n)}


# ---------------------------------------------------------------- 1. 가격 세계

def load_weekly(tickers, start="2017-01-01"):
    """자료 창고에서 일별 수정종가 -> 주간(일요일 시작) 마지막 거래일 값. 읽기 전용."""
    import duckdb
    con = duckdb.connect(str(WAREHOUSE / "warehouse.duckdb"), read_only=True)
    con.register("tk", pd.DataFrame({"ticker": sorted(set(tickers))}))
    q = f"""select ticker, date - to_days(cast(dayofweek(date) as integer)) as week, arg_max(adj_close, date) as close
            from (select ticker, date, adj_close from us_prices_daily union all select ticker, date, adj_close from us_delisted_prices_daily)
            where date >= DATE '{start}' and ticker in (select ticker from tk) and adj_close > 0 group by 1, 2"""
    d = con.execute(q).df()
    d["week"] = pd.to_datetime(d["week"])
    return d.pivot_table(index="week", columns="ticker", values="close", aggfunc="last").sort_index()


def load_daily(ticker, table="etf_index_daily"):
    import duckdb
    con = duckdb.connect(str(WAREHOUSE / "warehouse.duckdb"), read_only=True)
    d = con.execute(f"select date, adj_close from {table} where ticker = ? and adj_close > 0 order by date", [ticker]).df()
    return pd.Series(d["adj_close"].to_numpy(float), index=pd.to_datetime(d["date"]))


def load_credit():
    import duckdb
    con = duckdb.connect(str(WAREHOUSE / "warehouse.duckdb"), read_only=True)
    d = con.execute("select date, value from fred_series where series_id = 'BAA10Y' and value is not null order by date").df()
    return pd.Series(d["value"].to_numpy(float), index=pd.to_datetime(d["date"]))


class World:
    pass


World.__module__ = "drop_plus_failure_risk"       # 직접 실행해도 캐시(pickle)를 다른 곳에서 읽을 수 있게


def build_world():
    """시점 정확 목록의 가격 표 (주 x 열), 포함 마스크, 열 종류. D 열 이름은 'D<cik>'."""
    sp = pd.read_csv(DATA / "pit_universe_spans.csv.gz", parse_dates=["start_week", "end_week"])
    sp = sp.dropna(subset=["symbol"]).copy()
    sp["symbol"] = sp["symbol"].astype(str)
    sp["reason"] = sp["method_or_reason"].str.split("|").str[0]
    weeks = pd.date_range(WEEKS_START, LAST_WEEK, freq="7D")
    px = load_weekly(sp["symbol"].unique(), start="2017-01-01").reindex(weeks)
    cols, kind, elig, cik, delist, reason = {}, {}, {}, {}, {}, {}
    n_unpriced = {"파산": 0, "상장 요건 미달·자진": 0, "기타(사유 불명)": 0, "인수합병": 0}
    n_priced = dict(n_unpriced)
    for r in sp[sp["kind"] != "D"].itertuples():
        e = elig.setdefault(r.symbol, pd.Series(False, index=weeks))
        e[(weeks >= r.start_week) & (weeks <= r.end_week)] = True
        kind[r.symbol] = "S" if kind.get(r.symbol, "X") == "S" or r.kind == "S" else "X"
    S = {s: px[s] for s in elig if s in px.columns and px[s].notna().sum() >= 60}
    for r in sp[sp["kind"] == "D"].itertuples():
        name = f"D{int(r.cik)}"
        have = r.symbol in px.columns and px[r.symbol].notna().sum() >= 60
        if not have:
            n_unpriced[r.reason] = n_unpriced.get(r.reason, 0) + 1
            continue
        s = px[r.symbol][(weeks >= r.start_week - pd.Timedelta(weeks=60)) & (weeks <= r.end_week + pd.Timedelta(weeks=26))]
        if s.notna().sum() < 30:
            n_unpriced[r.reason] = n_unpriced.get(r.reason, 0) + 1
            continue
        s = dmz.with_terminal(s, r.end_week + pd.Timedelta(days=3), r.reason)
        S[name] = s.reindex(weeks)
        e = pd.Series(False, index=weeks)
        e[(weeks >= r.start_week) & (weeks <= r.end_week)] = True
        elig[name], kind[name], cik[name], delist[name], reason[name] = e, "D", int(r.cik), r.end_week, r.reason
        n_priced[r.reason] = n_priced.get(r.reason, 0) + 1
    W = World()
    W.close = pd.DataFrame(S).reindex(weeks)
    W.elig = pd.DataFrame({c: elig[c] for c in W.close.columns}).reindex(weeks).fillna(False).astype(bool)
    W.kind = {c: kind[c] for c in W.close.columns}
    W.cik, W.delist, W.reason = cik, delist, reason
    W.weeks = weeks
    W.n_priced, W.n_unpriced = n_priced, n_unpriced
    spy = dm.weekly_close(load_daily("SPY"))
    W.spy = spy.reindex(weeks)
    dmz.prepare(W)
    return W


# ---------------------------------------------------------------- 2. 시장 확률과 종목 특성

def market_table():
    spy_d, vix_d, cr = load_daily("SPY"), load_daily("^VIX"), load_credit()
    mk = dm.market_features(spy_d, vix_d, cr)
    spyw = dm.weekly_close(spy_d).reindex(mk.index)
    for h in HORIZONS:
        mk[f"m{h}"] = tail_flag(spyw, h, MKT_CUT[h])
    return mk


def rolling_market_prob(mk, h, first_year=2005, lam=10.0):
    """1단계: 해마다 그 해 시작 전에 결과가 끝난 주로만 다시 맞춘 '시장이 h주 안에 크게 빠질 확률' (미래 정보 없음)."""
    wk = mk.index
    y, X = mk[f"m{h}"].to_numpy(float), mk[dm.MARKET_FEATURES].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    out = pd.Series(np.nan, index=wk)
    for Y in range(first_year, 2027):
        tr = ((wk + pd.Timedelta(days=7 * h)) < pd.Timestamp(f"{Y}-01-01")) & ok & np.isfinite(y)
        sel = ok & (wk.year == Y)
        if tr.sum() < 150 or not sel.any():
            continue
        out[sel] = dm.predict_logit(dm.fit_logit(X[tr], y[tr], lam=lam), X[sel])
    return out


def stock_week_table(W, mk, model):
    """한 주에 3% 넘게 움직인 종목-주 표: 특성, 결과(drop12, drop26), 시장 확률, 앱 모델 확률."""
    sf = dmz.stock_feature_frames(W.close, W.spy)
    ok = (sf["move"].abs() >= MOVE_MIN).to_numpy() & W.elig.to_numpy() & W.tmask.to_numpy() & (W.close.index >= PANEL_START)[:, None]
    for k in dm.STOCK_FEATURES:
        ok &= np.isfinite(sf[k].to_numpy())
    mkw = mk.reindex(W.weeks)
    ok &= np.isfinite(mkw[dm.MARKET_FEATURES].to_numpy()).all(axis=1)[:, None]
    r, c = np.where(ok)
    A = pd.DataFrame({"week": W.weeks[r], "col": W.close.columns[c].to_numpy(), "move": sf["move"].to_numpy()[r, c]})
    for k in dm.STOCK_FEATURES:
        A[k] = sf[k].to_numpy()[r, c]
    A["kind"] = A["col"].map(W.kind)
    for h in HORIZONS:
        _, _, drop = dmz.outcomes(W, h, -DROP[h])
        A[f"drop{h}"] = drop.to_numpy()[r, c]
        A[f"end{h}"] = A["week"] + pd.Timedelta(days=7 * h)
        pmk = rolling_market_prob(mk, h).reindex(W.weeks).to_numpy()[r]
        A[f"lp{h}"] = logit(pmk)
        spec = model["horizons"][str(h)]
        pm1 = dm.predict_logit(spec["part1"]["full"], mkw[dm.MARKET_FEATURES].to_numpy()[r])
        X = dm.stock_matrix(logit(pm1), {k: A[k].to_numpy() for k in dm.STOCK_FEATURES})
        p = dm.predict_logit(spec["part2"]["full"], X)
        rc = spec.get("recalibration")
        A[f"app{h}"] = sigmoid(rc["a"] + rc["b"] * logit(p)) if rc else p
    return A.reset_index(drop=True)


# ---------------------------------------------------------------- 3. 실패 위험 입력 (그때 알 수 있던 값)

def shares_caps(W):
    """(주 x 열) 시가총액 근사 = 종가 x 발행주식수(공개 시점 계단식, 없으면 오늘 값). 폐지 열은 사건표의 공개 유통 시가총액."""
    import collect_short_insider_13f as cs
    sh = cs.read_shares()
    sh = sh[sh["ticker"].isin(W.close.columns)]
    shp = sh.pivot_table(index=sh["avail"].dt.to_period("W-SAT").dt.start_time, columns="ticker", values="shares", aggfunc="last")
    shw = shp.reindex(shp.index.union(W.weeks)).sort_index().ffill().reindex(W.weeks).reindex(columns=W.close.columns)
    uni = pd.read_csv(DATA / "universe_300m.csv").set_index("symbol")
    now = (uni["market_cap"] / uni["price"]).reindex(W.close.columns)
    shw = shw.fillna(pd.DataFrame(np.tile(now.to_numpy(), (len(shw), 1)), index=shw.index, columns=shw.columns))
    return W.close * shw


def build_fr_grid(W):
    """월말 x 종목(주 단위 가격 열) 표에 failure_panel 의 add_* 로 실패 위험 특성을 붙인다. D 열은 키 'D:CIK', 나머지는 'S:티커'."""
    cap = shares_caps(W)
    ev = pd.read_csv(DATA / "delisted_events.csv").set_index("cik")["float_usd"]
    ts = pd.date_range(GRID_START, GRID_END, freq="ME")
    rows = []
    for t in ts:
        i = W.weeks.searchsorted(t - pd.Timedelta(days=6), side="right") - 1
        c = W.close.iloc[i]
        ok = c.notna() & W.elig.iloc[i] & ((t - W.weeks[i]).days < 14)
        names = c.index[ok.to_numpy()]
        keys = ["D:" + str(W.cik[n]) if W.kind[n] == "D" else "S:" + n for n in names]
        capv = [float(ev.get(W.cik[n], np.nan)) if W.kind[n] == "D" else float(cap.iloc[i][n]) for n in names]
        rows.append(pd.DataFrame({"key": keys, "t": t, "cap": capv, "col": names}))
    g = pd.concat(rows, ignore_index=True)
    for f in (fpn.add_short, fpn.add_insider, fpn.add_filings, fpn.add_fundamentals):
        g = f(g)
    return g


def foreign_keys():
    cov = frs.load_coverage()
    return {"S:" + s for s, c in cov.items() if c.get("xbrl") == "ifrs-full" or frs.is_foreign(c.get("forms"))}


def fr_scores(grid, panel, year):
    """시험 연도(year) 전에 결과가 끝난 행으로만 점수표를 다시 학습해 격자 전체의 점수를 낸다.
    반환 (확률 p 배열, 점수가 있는 행 여부, 이미 파산 신청 여부)."""
    main = panel[~panel["in_bankruptcy"]].reset_index(drop=True)
    y, usable = fr.make_labels(main, 365, True)
    use = main[usable].reset_index(drop=True)
    use["y"] = y[usable]
    tr = use[use["t"] + pd.Timedelta(days=365) < pd.Timestamp(f"{year}-01-01")]
    predict, info = fr.fit_scorecard(tr, tr["y"].to_numpy(), FR_COLS)
    ok = (grid[["si_pct", "sv_ratio"]].notna().any(axis=1) & grid["altman_z"].notna() & ~grid["key"].isin(foreign_keys())).to_numpy() & ~grid["in_bankruptcy"].to_numpy()
    p = np.full(len(grid), np.nan)
    p[ok] = predict(grid[ok])
    return p, ok, grid["in_bankruptcy"].to_numpy().astype(bool), int(len(tr)), int(tr["y"].sum())


def attach_fr(A, grid, panel, year, delist=None):
    """주 x 종목 표 A 에 (그 주 시작 전 마지막 월말의) 실패 위험 입력을 붙인다. 해당 연도의 점수표 사용.
    자료를 '모으지 않아서' 점수가 없는 행은 중립(점수 0, 없음 표시 0)으로 둔다: (1) 낙오 종목 X: 이 저장소는 오늘 목록 종목의 공매도·내부자·재무만 모았다.
    '오늘 목록에 없다'는 것 자체가 미래 정보(나중에 3억 달러 밑으로 내려감)라서 '점수 없음' 표시로 쓰면 반칙이다. (2) 폐지 종목 D 의 폐지 3년(1,100일) 이전 구간: 자료를 폐지 3년 전부터만 모았다."""
    p, ok, bk, ntr, nfail = fr_scores(grid, panel, year)
    g = grid[["col", "t"]].copy()
    g["p"], g["ok"], g["bk"] = p, ok, bk
    g["rank"] = month_risk_rank(g["t"], g["p"].to_numpy(), ok)
    g = g.sort_values("t")
    m = pd.merge_asof(A[["week", "col"]].reset_index().sort_values("week"), g, left_on="week", right_on="t", by="col", tolerance=pd.Timedelta(days=40)).sort_values("index")
    scored = m["ok"].fillna(False).to_numpy(bool)
    bkm = m["bk"].fillna(False).to_numpy(bool)
    z = logit(m["p"].to_numpy(float))
    mu, sd = np.nanmean(z), np.nanstd(z)
    out = pd.DataFrame({"fr": np.where(scored, (z - mu) / sd, 0.0), "fr_na": (~scored & ~bkm).astype(float), "fr_bk": bkm.astype(float),
                        "rank": m["rank"].to_numpy(float), "scored": scored, "t": m["t"].to_numpy()})
    neutral = (A["kind"].to_numpy() == "X")
    if delist is not None:
        dl = A["col"].map(delist)
        neutral |= ((A["kind"].to_numpy() == "D") & (A["week"] < dl - pd.Timedelta(days=fpn.DELIST_WINDOW_DAYS)).to_numpy())
    neutral &= ~scored
    out.loc[neutral, ["fr", "fr_na", "fr_bk"]] = 0.0
    out["neutral"] = neutral
    out["band"] = band_of(out["rank"].to_numpy(float), scored, bkm)
    out.loc[neutral, "band"] = "자료 수집 안 됨(중립)"
    for nm, k in (("b1", "상위 1%"), ("b5", "상위 1–5%"), ("b10", "상위 5–10%")):
        out[nm] = (out["band"] == k).astype(float)
    out["tr_rows"], out["tr_fail"] = ntr, nfail
    return out


# ---------------------------------------------------------------- 4. 해마다 앞으로 굴리기

def base_matrix(A, h):
    return dm.stock_matrix(A[f"lp{h}"].to_numpy(float), {k: A[k].to_numpy(float) for k in dm.STOCK_FEATURES})


TESTS = (("V1", "A1", "B1"), ("V2", "A2c", "B2"), ("V1 점수만", "A1", "B1s"), ("V2 점수만", "A2c", "B2s"), ("V1 표시만", "A1", "B1n"), ("V2 표시만", "A2c", "B2n"),
         ("V1 등급표시", "A1", "B1b"), ("V2 등급표시", "A2c", "B2b"))
ARMS = {
    "A1": "앱 구조를 새로 학습",
    "B1": "A1 + 실패 위험 점수",
    "B1b": "A1 + 위험 등급(상위 1%·1–5%·5–10% 표시)",
    "B1s": "A1 + 위험 점수만(점수 없음 표시 제외)",
    "B1n": "A1 + '점수 없음·이미 파산' 표시만(점수 제외)",
    "A2": "앱 모델 그대로(JSON)",
    "A2c": "앱 확률의 작은 보정",
    "B2": "앱 확률의 작은 보정 + 실패 위험 점수",
    "B2b": "앱 확률의 작은 보정 + 위험 등급 표시",
    "B2s": "앱 확률의 작은 보정 + 위험 점수만",
    "B2n": "앱 확률의 작은 보정 + '점수 없음·이미 파산' 표시만",
}


def arm_matrices(A, F, h):
    base = base_matrix(A, h)
    off = logit(A[f"app{h}"].to_numpy(float))[:, None]
    fr3 = F[["fr", "fr_na", "fr_bk"]].to_numpy(float)
    br = F[["b1", "b5", "b10", "fr_na", "fr_bk"]].to_numpy(float)
    sc, na = F[["fr"]].to_numpy(float), F[["fr_na", "fr_bk"]].to_numpy(float)
    return {"A1": base, "B1": np.hstack([base, fr3]), "B1b": np.hstack([base, br]), "B1s": np.hstack([base, sc]), "B1n": np.hstack([base, na]),
            "A2c": off, "B2": np.hstack([off, fr3]), "B2b": np.hstack([off, br]), "B2s": np.hstack([off, sc]), "B2n": np.hstack([off, na])}


def walk_forward(A, Fy, h, shuffle_seed=None):
    """해마다: 시험 연도 전에 결과가 끝난 행으로 학습, 그 해 행을 예측. 반환 {팔: 확률 배열(시험 행만 값)}와 시험 마스크."""
    y = A[f"drop{h}"].to_numpy(float)
    P = {a: np.full(len(A), np.nan) for a in ("A1", "B1", "B1b", "B1s", "B1n", "A2", "A2c", "B2", "B2b", "B2s", "B2n")}
    P["A2"] = A[f"app{h}"].to_numpy(float).copy()
    test_year = np.full(len(A), 0)
    for Y in TEST_YEARS:
        F = Fy[Y]
        if shuffle_seed is not None:
            F = shuffle_fr(F, A, np.random.default_rng(shuffle_seed + Y))
        M = arm_matrices(A, F, h)
        tr = ((A[f"end{h}"] < pd.Timestamp(f"{Y}-01-01")) & np.isfinite(y)).to_numpy()
        te = (A["week"].dt.year == Y).to_numpy() & np.isfinite(y)
        for arm, X in M.items():
            use = tr & np.isfinite(X).all(axis=1)
            sel = te & np.isfinite(X).all(axis=1)
            m = dm.fit_logit(X[use], y[use], lam=1.0)
            P[arm][sel] = dm.predict_logit(m, X[sel])
        test_year[te] = Y
    return P, test_year


def shuffle_fr(F, A, rng):
    """위약: 같은 달 안에서 실패 위험 입력(점수·점수 없음·파산·등급)을 종목끼리 섞는다 (정보는 없고 모양만 같다)."""
    F = F.copy()
    cols = ["fr", "fr_na", "fr_bk", "b1", "b5", "b10"]
    for t, idx in F.groupby(F["t"].fillna(pd.Timestamp("1970-01-01"))).indices.items():
        perm = rng.permutation(idx)
        F.iloc[idx, [F.columns.get_loc(c) for c in cols]] = F.iloc[perm][cols].to_numpy()
    return F


def evaluate(A, P, test_year, h, extra_years=True):
    y = A[f"drop{h}"].to_numpy(float)
    res = {"전체": {}, "연도별": {}, "등급별": {}, "검정": {}}
    arms = [a for a in P]
    ok = np.isfinite(y) & (test_year > 0)
    for a in arms:
        ok &= np.isfinite(P[a])
    res["표본"] = {"행": int(ok.sum()), "종목-주": int(ok.sum()), "회사·종목 수": int(A.loc[ok, "col"].nunique()), "기본 비율": float(y[ok].mean())}
    for a in arms:
        res["전체"][a] = metrics(P[a][ok], y[ok])
    for Y in TEST_YEARS:
        sel = ok & (test_year == Y)
        if sel.sum() < 500:
            continue
        res["연도별"][str(Y)] = {a: metrics(P[a][sel], y[sel]) for a in arms}
        res["연도별"][str(Y)]["_기본비율"] = float(y[sel].mean())
        res["연도별"][str(Y)]["_행"] = int(sel.sum())
    return res, ok


def scored_only(A, Fy, P, ok, h, test_year):
    """실패 위험 점수가 실제로 있는 행만 따로: 점수 없음 표시의 덕을 빼고 '점수 자체'가 더하는 것을 본다."""
    y = A[f"drop{h}"].to_numpy(float)
    sc = np.zeros(len(A), bool)
    for Y in TEST_YEARS:
        sel = test_year == Y
        sc[sel] = Fy[Y]["scored"].to_numpy()[sel]
    sel = ok & sc
    out = {"행": int(sel.sum()), "실제": float(y[sel].mean())}
    for a in ("A1", "B1", "B1s", "A2c", "B2", "B2s"):
        out[a] = {"Brier": brier(P[a][sel], y[sel]), "AUC": fr.auc(P[a][sel], y[sel]), "ECE": ece(P[a][sel], y[sel])}
    for v, a, b in (("V1", "A1", "B1"), ("V2", "A2c", "B2")):
        out[f"검정 {v}"] = paired_week_test(A["week"].to_numpy()[sel], (P[a][sel] - y[sel]) ** 2, (P[b][sel] - y[sel]) ** 2, block=max(4, h))
        out[f"해마다 개선 {v}"] = {str(Y): brier(P[a][sel & (test_year == Y)], y[sel & (test_year == Y)]) - brier(P[b][sel & (test_year == Y)], y[sel & (test_year == Y)]) for Y in TEST_YEARS}
    return out


def band_table(A, F_by_year, P, ok, h, test_year):
    """실패 위험 등급 안에서 두 쪽(A, B)의 성적. 등급은 시험 연도에 쓴 점수표 기준."""
    y = A[f"drop{h}"].to_numpy(float)
    band = np.empty(len(A), dtype=object)
    for Y in TEST_YEARS:
        sel = test_year == Y
        band[sel] = F_by_year[Y]["band"].to_numpy()[sel]
    out = {}
    for b in BANDS:
        sel = ok & (band == b)
        if sel.sum() < 50:
            out[b] = {"행": int(sel.sum())}
            continue
        row = {"행": int(sel.sum()), "실제": float(y[sel].mean()), "종목 수": int(A.loc[sel, "col"].nunique())}
        for a in ("A1", "B1", "B1s", "B1n", "A2c", "B2", "B2s", "B2n"):
            row[a] = {"예측 평균": float(P[a][sel].mean()), "Brier": brier(P[a][sel], y[sel]), "AUC": fr.auc(P[a][sel], y[sel]) if 0 < y[sel].sum() < sel.sum() else None}
        n_all = float(ok.sum())
        row["개선 기여(전체 Brier 개선 중 이 등급이 만든 몫, V1)"] = float(sel.sum() / n_all * (row["A1"]["Brier"] - row["B1"]["Brier"]))
        row["개선 기여(V2)"] = float(sel.sum() / n_all * (row["A2c"]["Brier"] - row["B2"]["Brier"]))
        out[b] = row
    return out


def tests(A, P, ok, h, year_res):
    """사전에 정한 비교(V1: B1 대 A1, V2: B2 대 A2c)의 덩어리 부트스트랩 + 해마다 일관성."""
    y = A[f"drop{h}"].to_numpy(float)
    wk = A["week"].to_numpy()
    out = {}
    for name, a, b in TESTS:
        t = paired_week_test(wk[ok], (P[a][ok] - y[ok]) ** 2, (P[b][ok] - y[ok]) ** 2, block=max(4, h))
        years = {Y: year_res[Y][a]["Brier"] - year_res[Y][b]["Brier"] for Y in year_res}
        t["해마다 개선(Brier A−B)"] = {Y: float(v) for Y, v in years.items()}
        t["더 나은 해"] = int(sum(v > 0 for v in years.values()))
        t["연도 수"] = len(years)
        out[name] = t
    return out


def placebo(A, Fy, h, n_perm, base_gain):
    """실패 위험 입력을 같은 달 안에서 섞어 같은 시험을 n_perm 번: Brier 개선(A−B)의 분포. 진짜 개선이 위약의 95%를 넘는가."""
    y = A[f"drop{h}"].to_numpy(float)
    gains = {"V1": [], "V2": [], "V1 점수만": [], "V2 점수만": []}
    for k in range(n_perm):
        P, ty = walk_forward(A, Fy, h, shuffle_seed=SEED + 1000 * (k + 1))
        ok = np.isfinite(y) & (ty > 0)
        for a in P:
            ok &= np.isfinite(P[a])
        for v, a, b in (("V1", "A1", "B1"), ("V2", "A2c", "B2"), ("V1 점수만", "A1", "B1s"), ("V2 점수만", "A2c", "B2s")):
            gains[v].append(brier(P[a][ok], y[ok]) - brier(P[b][ok], y[ok]))
    return {v: {"위약 평균": float(np.mean(g)), "위약 95%": float(np.percentile(g, 95)), "위약 최대": float(np.max(g)), "진짜": float(base_gain[v]),
                "진짜가 위약 95% 초과": bool(base_gain[v] > np.percentile(g, 95)), "횟수": int(len(g))} for v, g in gains.items()}


def verdict(res):
    """사전 기준 (CRITERIA) 대비 판정."""
    out = {}
    for h in HORIZONS:
        r = res[str(h)]
        for v, a, b in (("V1", "A1", "B1"), ("V2", "A2c", "B2"), ("V1 점수만", "A1", "B1s"), ("V2 점수만", "A2c", "B2s")):
            t = r["검정"][v]
            ba, bb = r["전체"][a]["Brier"], r["전체"][b]["Brier"]
            rel = (ba - bb) / ba
            auc_gain = r["전체"][b]["AUC"] - r["전체"][a]["AUC"]
            checks = {"Brier 상대 개선 ≥ 1%": rel >= CRITERIA["Brier 상대 개선"], "AUC 개선 ≥ 0.01": auc_gain >= CRITERIA["AUC 개선"],
                      "5개 시험 연도 중 4개 이상 개선": t["더 나은 해"] >= CRITERIA["해마다 더 나은 해"], "홀름 보정 p < 0.05": t["p_holm"] < CRITERIA["홀름 보정 p"],
                      "위약 95% 초과": r.get("위약", {}).get(v, {}).get("진짜가 위약 95% 초과", False),
                      "ECE 나빠지지 않음": r["전체"][b]["ECE"] <= r["전체"][a]["ECE"]}
            out[f"{h}주" if h == 12 else "6개월"] = out.get(f"{h}주" if h == 12 else "6개월", {})
            out[f"{h}주" if h == 12 else "6개월"][v] = {"Brier 상대 개선": float(rel), "AUC 개선": float(auc_gain), **{k: bool(c) for k, c in checks.items()}, "모두 충족": bool(all(checks.values()))}
    return out


# ---------------------------------------------------------------- 실행

def run_set(A, Fy, perms):
    """한 표본(A)에서 두 기간의 해마다 앞으로 굴리기·검정·위약. 반환 {'12': ..., '26': ...}."""
    res = {"행": int(len(A)), "종류별": {k: int(v) for k, v in A["kind"].value_counts().items()}}
    for h in HORIZONS:
        P, ty = walk_forward(A, Fy, h)
        r, ok = evaluate(A, P, ty, h)
        r["등급별"] = band_table(A, Fy, P, ok, h, ty)
        r["점수 있는 행만"] = scored_only(A, Fy, P, ok, h, ty)
        r["검정"] = tests(A, P, ok, h, {int(k): v for k, v in r["연도별"].items()})
        res[str(h)] = r
        print(h, "완료", {k: round(v["Brier"], 5) for k, v in r["전체"].items()}, flush=True)
    items = [(h, n) for h in HORIZONS for n, _, _ in TESTS]               # 홀름 보정: 모든 본 검정(두 기간 x 8가지 비교 = 16개)을 한 묶음으로 (가장 보수적)
    for (h, n), p in zip(items, pm.holm([res[str(h)]["검정"][n]["p"] for h, n in items])):
        res[str(h)]["검정"][n]["p_holm"] = float(p)
        res[str(h)]["검정"][n]["본 검정 수(홀름 묶음)"] = len(items)
    if perms:
        for h in HORIZONS:
            t = res[str(h)]["검정"]
            res[str(h)]["위약"] = placebo(A, Fy, h, perms, {k: t[k]["개선"] for k in ("V1", "V2", "V1 점수만", "V2 점수만")})
            print(h, "위약", res[str(h)]["위약"], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    model = dm.load_model()
    wf = CACHE / "dpf_world.pkl"
    if wf.exists() and not a.refresh:
        W = pd.read_pickle(wf)
    else:
        W = build_world()
        pd.to_pickle(W, wf)
    print("세계:", W.close.shape, {k: sum(v == k for v in W.kind.values()) for k in "SXD"}, "폐지 가격 있음", W.n_priced, "없음(빠짐)", W.n_unpriced, flush=True)
    mk = market_table()
    A = stock_week_table(W, mk, model)
    print("종목-주:", len(A), A["kind"].value_counts().to_dict(), flush=True)
    gf = CACHE / "dpf_grid.pkl"
    if gf.exists() and not a.refresh:
        grid = pd.read_pickle(gf)
    else:
        grid = build_fr_grid(W)
        grid.to_pickle(gf)
    panel = pd.read_pickle(CACHE / "fr_scoring_panel.pkl") if (CACHE / "fr_scoring_panel.pkl").exists() else fpn.build_scoring_panel(verbose=False)
    Fy = {Y: attach_fr(A, grid, panel, Y, W.delist) for Y in TEST_YEARS}
    cov = {str(Y): {"점수 있음": float(Fy[Y]["scored"].mean()), "점수 없음": float(Fy[Y]["fr_na"].mean()), "이미 파산 신청": float(Fy[Y]["fr_bk"].mean()), "중립(자료 모으지 않음)": float(Fy[Y]["neutral"].mean()),
                    "점수표 학습 행": int(Fy[Y]["tr_rows"].iloc[0]), "점수표 학습 실패 행": int(Fy[Y]["tr_fail"].iloc[0])} for Y in TEST_YEARS}
    print("실패 위험 입력 채움:", cov, flush=True)
    res = {"설명": "앱 큰 하락 확률에 실패 위험 점수를 더하면 나아지나 (research/drop_plus_failure_risk.py)", "기준(사전)": CRITERIA, "팔": ARMS,
           "세계": {"열": int(W.close.shape[1]), "종류별": {k: int(sum(v == k for v in W.kind.values())) for k in "SXD"}, "폐지 가격 있음(들어옴)": W.n_priced, "폐지 가격 없음(빠짐)": W.n_unpriced},
           "행": {"종목-주": int(len(A)), "종류별": {k: int(v) for k, v in A["kind"].value_counts().items()}}, "실패 위험 입력 채움": cov}
    sets = {"본 분석(오늘 목록 종목 + 폐지 종목)": ~A["kind"].eq("X").to_numpy(), "민감도: 오늘 목록 종목(S)만": A["kind"].eq("S").to_numpy(),
            "민감도: 낙오 종목(X) 포함(중립)": np.ones(len(A), bool)}
    res["분석"] = {}
    for name, mask in sets.items():
        As = A[mask].reset_index(drop=True)
        Fs = {Y: Fy[Y][mask].reset_index(drop=True) for Y in TEST_YEARS}
        res["분석"][name] = run_set(As, Fs, a.perms if name.startswith("본") else 0)
        res["분석"][name]["판정"] = verdict(res["분석"][name])
    res["판정"] = res["분석"][next(iter(sets))]["판정"]
    res["비교 칸 수"] = {"기간": len(HORIZONS), "시험 연도": len(TEST_YEARS), "팔": len(ARMS) + 1, "분석 세트": len(sets), "본 검정(세트마다 홀름 한 묶음)": len(HORIZONS) * len(TESTS),
                     "위약 반복(본 분석)": a.perms * len(HORIZONS)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
