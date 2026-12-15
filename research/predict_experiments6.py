"""예측력 개선 실험 6차 — (A) 큰 하락 확률을 더 정확하게, (B) 아직 안 해 본 방향 예측 방법들 (앱의 공식은 바꾸지 않는다).

규칙은 1~5차와 같다: 결과가 2022-01-01 전에 끝난 행만으로 맞추고 2022 이후로만 채점, 특성은 그 주 마지막 거래일까지의
정보만, 시도한 비교는 전부 세고(1~5차 516개 + 이번), 겹치는 기간을 묶는 군집 검정, 유료 자료·AI API 없음.
'매년 다시 맞추기'(rolling)는 그 해 시작 전에 결과가 끝난 행만으로 맞춘다.

  A. 큰 하락: 1주 -5% / 4주 -10% / 12주 -20% / 26주 -20% (중간에 한 번이라도, 주간 종가 기준)
     일별 자료(yfinance)로 EWMA·GARCH(1,1)·하방 변동성·Parkinson·최근 낙폭·베타, 시장 위험(VIX·SPY 변동성),
     실적일·레버리지·공매도 잔고를 더하고, 고정(2022 전 한 번) vs 매년 다시 맞추기를 비교.
  B. 방향(SPY 대비 1·4주): 뉴스 유무×방향, 야간/장중 수익, MAX, 주 안 종가 위치, 일간 반전, 업종 제외 반전,
     정보 불연속성(frog in the pan), 애널리스트 등급 변경, 매년 다시 맞추기, 분위수 회귀에서 뽑은 확률.

    python research/data_sources.py daily      # 일별 자료 (한 번, 캐시)
    python research/predict_experiments6.py [--out research/results6.json]
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import equity_history as eh  # noqa: E402
import predict_experiments as px  # noqa: E402
import predict_experiments2 as p2  # noqa: E402
import predict_experiments3 as p3  # noqa: E402
import predict_experiments4 as p4  # noqa: E402
import predict_experiments5 as p5  # noqa: E402

CACHE = HERE / "cache"
DATA = px.DATA
SPLIT = px.SPLIT
VALID_START = pd.Timestamp("2020-01-01")
TEST_YEARS = (2022, 2023, 2024, 2025)          # 2026 은 11개월뿐이라 따로 표시
PRIOR_COMPARISONS = 516                        # 1~5차 합계
TALLY = []
DROP_SPECS = {1: -0.05, 4: -0.10, 12: -0.20, 26: -0.20}
DROP_HORIZONS = (1, 4, 12, 26)
DIR_HORIZONS = (1, 4)
SEED = 0


# ---------------------------------------------------------------- 일별 자료 -> 주간 특성

def load_daily():
    with open(CACHE / "daily.pkl", "rb") as f:
        d = pickle.load(f)
    return {k: v.sort_index().astype("float64") for k, v in d.items() if k != "failed"}


def week_end_dates(index):
    """주(일요일 시작) -> 그 주의 마지막 거래일."""
    wk = pd.Series(index, index=index).groupby(index.to_period("W-SAT").start_time).max()
    return wk


def garch_filter(r, lrv, alpha, beta):
    """GARCH(1,1) 분산 필터. 장기 분산은 직전 1년 분산(그날까지의 정보)으로 고정(분산 표적화), alpha·beta 는 외부에서 정한다.
    반환 s2[t] = t 일 마감 후 본 '다음 날 분산 예측' (T x N). 결측 수익률은 기대값(=직전 예측)으로 메운다."""
    T, N = r.shape
    s2 = np.full((T, N), np.nan)
    cur = np.full(N, np.nan)
    for t in range(T):
        L = lrv[t]
        start = np.isnan(cur) & np.isfinite(L)
        cur = np.where(start, L, cur)
        r2 = r[t] ** 2
        r2 = np.where(np.isfinite(r2), r2, cur)
        new = (1 - alpha - beta) * L + alpha * r2 + beta * cur
        cur = np.where(np.isfinite(L) & np.isfinite(cur), new, cur)
        s2[t] = cur
    return s2


def garch_qlike(r, lrv, alpha, beta, mask_rows):
    s2 = garch_filter(r, lrv, alpha, beta)
    pred, act = s2[:-1], r[1:] ** 2
    ok = np.isfinite(pred) & np.isfinite(act) & (pred > 0) & mask_rows[1:, None]
    return float(np.mean(np.log(pred[ok]) + act[ok] / pred[ok]))


def fit_garch_params(r, lrv, dates, n_sample=300, seed=SEED):
    """2022 전 일별 수익률로만, 종목 300개를 뽑아 QLIKE 가 가장 작은 (alpha, beta)를 격자에서 고른다 (모든 종목에 같은 값)."""
    rng = np.random.default_rng(seed)
    cols = np.where(np.isfinite(r[dates < SPLIT]).sum(0) > 800)[0]
    cols = rng.choice(cols, size=min(n_sample, len(cols)), replace=False)
    rr, ll = r[:, cols], lrv[:, cols]
    mask = np.asarray(dates < SPLIT)
    best = None
    grid = []
    for a in (0.01, 0.02, 0.03, 0.05, 0.08):
        for b in (0.88, 0.92, 0.94, 0.96, 0.97):
            if a + b >= 0.995:
                continue
            q = garch_qlike(rr, ll, a, b, mask)
            grid.append({"alpha": a, "beta": b, "QLIKE": q})
            if best is None or q < best[0]:
                best = (q, a, b)
    return best[1], best[2], grid


def avg_var_ahead(s2, lrv, phi, n):
    """다음 n 거래일 평균 일 분산 예측: 장기분산 + (다음날 예측 - 장기분산) x 지속성(phi) 감쇠 평균."""
    k = (1 - phi ** n) / (n * (1 - phi))
    return lrv + (s2 - lrv) * k


def daily_features():
    """일별 자료로 만든 주간 특성(주 x 종목, 그 주 마지막 거래일 기준) 딕셔너리 + 시장 시계열 + 메타."""
    D = load_daily()
    C, O, H, L, V = (D[k] for k in ("Close", "Open", "High", "Low", "Volume"))
    dates = C.index
    spy_c, vix = C["SPY"], C["^VIX"]
    keep = [c for c in C.columns if c not in ("SPY", "^VIX")]
    C, O, H, L = C[keep], O[keep], H[keep], L[keep]
    r = C.pct_change(fill_method=None)
    r = r.where(r.abs() < 1.0)
    sr = spy_c.pct_change(fill_method=None)
    lrv = r.rolling(252, min_periods=126).var()
    slrv = sr.rolling(252, min_periods=126).var()
    alpha, beta, grid = fit_garch_params(r.to_numpy(), lrv.to_numpy(), np.asarray(dates))
    phi = alpha + beta
    s2 = pd.DataFrame(garch_filter(r.to_numpy(), lrv.to_numpy(), alpha, beta), index=dates, columns=keep)
    ss2 = pd.Series(garch_filter(sr.to_numpy()[:, None], slrv.to_numpy()[:, None], alpha, beta)[:, 0], index=dates)
    out = {}
    lg = lambda x: np.log(x.clip(lower=1e-6))
    out["lg_ewma"] = lg(np.sqrt((r ** 2).ewm(alpha=0.06, min_periods=40).mean()))
    for h in DROP_HORIZONS:
        out[f"lg_garch{h}"] = lg(np.sqrt(avg_var_ahead(s2, lrv, phi, 5 * h)))
    out["lg_rv21"] = lg(r.rolling(21, min_periods=15).std())
    out["lg_rv63"] = lg(r.rolling(63, min_periods=40).std())
    neg = r.clip(upper=0)
    out["lg_semi63"] = lg(np.sqrt((neg ** 2).rolling(63, min_periods=40).mean()))
    out["lg_semi21"] = lg(np.sqrt((neg ** 2).rolling(21, min_periods=15).mean()))
    hl = np.log(H.where(H > 0) / L.where(L > 0)) ** 2 / (4 * np.log(2))
    out["lg_park21"] = lg(np.sqrt(hl.rolling(21, min_periods=15).mean()))
    out["lg_park63"] = lg(np.sqrt(hl.rolling(63, min_periods=40).mean()))
    dd = C / C.rolling(63, min_periods=40).max() - 1
    out["maxdd63"] = dd.rolling(63, min_periods=40).min()
    rs = r.mul(sr, axis=0)
    cov = rs.rolling(252, min_periods=126).mean() - r.rolling(252, min_periods=126).mean().mul(sr.rolling(252, min_periods=126).mean(), axis=0)
    out["beta_d"] = cov.div(sr.rolling(252, min_periods=126).var(ddof=0), axis=0).clip(-1, 4)
    # --- 방향 신호용 (B)
    lo_, lid = np.log(O.where(O > 0) / C.shift(1)), np.log(C / O.where(O > 0))
    for n, tag in ((5, "1"), (20, "4"), (60, "12")):
        out[f"on{tag}"] = lo_.rolling(n, min_periods=int(n * 0.8)).sum()
        out[f"id{tag}"] = lid.rolling(n, min_periods=int(n * 0.8)).sum()
    out["max21"] = r.rolling(21, min_periods=15).max()
    out["min21"] = r.rolling(21, min_periods=15).min()
    for n, tag in ((5, "w"), (20, "m")):
        hi, lo = H.rolling(n, min_periods=n - 1).max(), L.rolling(n, min_periods=n - 1).min()
        out[f"clv_{tag}"] = ((C - lo) / (hi - lo).where(hi > lo)).clip(0, 1)
    out["r1d"] = r
    out["r3d"] = C / C.shift(3) - 1
    pos, negd = (r > 0).astype(float).where(r.notna()), (r < 0).astype(float).where(r.notna())
    ppos = pos.shift(21).rolling(231, min_periods=150).mean()
    pneg = negd.shift(21).rolling(231, min_periods=150).mean()
    pret = C.shift(21) / C.shift(252) - 1
    out["pret"] = pret
    out["frog_id"] = np.sign(pret) * (pneg - ppos)
    # --- 시장 (모든 종목에 같은 값)
    mkt = pd.DataFrame({"vix_d": np.log(vix.clip(lower=5)), "lg_spy_rv21": lg(sr.rolling(21, min_periods=15).std())}, index=dates)
    for h in DROP_HORIZONS:
        mkt[f"lg_spy_garch{h}"] = lg(np.sqrt(avg_var_ahead(ss2, slrv, phi, 5 * h)))
    mkt["vix_rv"] = mkt["vix_d"] - np.log(100 * np.sqrt(252)) - mkt["lg_spy_rv21"]          # 내재(VIX) 대 실현 변동성 비
    last = week_end_dates(dates)
    weekly = {k: v.loc[last.to_numpy()].set_axis(last.index) for k, v in out.items()}
    wmkt = mkt.loc[last.to_numpy()].set_axis(last.index)
    meta = {"garch_alpha": alpha, "garch_beta": beta, "garch_grid": grid, "daily_dates": [str(dates.min().date()), str(dates.max().date())]}
    return weekly, wmkt, meta


# ---------------------------------------------------------------- 실적일·레버리지·업종 제외 수익

def earnings_columns(B, hist=None):
    """점 시점 실적 특성. 그 주 끝까지 알려진 실적일만 쓴다: 다음 실적일 = (1년 전 같은 분기 실적일 + 364일), 없으면 (직전 + 91일).
    earn_in{h} = 다음 실적일 예측이 앞으로 h주 안에 들어오는가, days_since = 직전 실적 후 경과일."""
    if hist is None:
        d = pd.read_csv(DATA / "earnings_results.csv", usecols=["symbol", "report_date"], parse_dates=["report_date"])
        hist = {s: g["report_date"].sort_values().to_numpy("datetime64[D]") for s, g in d.groupby("symbol")}
    nat = np.datetime64("NaT", "D")
    t_end = (B["week"] + pd.Timedelta(days=6)).to_numpy("datetime64[D]")
    nxt = np.full(len(B), np.nan)
    since = np.full(len(B), np.nan)
    for sym, idx in B.groupby("ticker").indices.items():
        D = hist.get(sym)
        if D is None or len(D) < 2:
            continue
        te = t_end[idx]
        k = np.searchsorted(D, te, side="right")                   # te 까지 알려진 실적일 개수
        ok = k >= 1
        last = np.where(ok, D[np.clip(k - 1, 0, None)], nat)
        pred = last + np.timedelta64(91, "D")
        yr = np.where(k >= 4, D[np.clip(k - 4, 0, None)] + np.timedelta64(364, "D"), nat)
        use = np.where(np.isnat(yr), pred, yr)
        for _ in range(3):                                         # 예측이 이미 지났으면 91일씩 뒤로
            late = (~np.isnat(use)) & (use <= te)
            use = np.where(late, use + np.timedelta64(91, "D"), use)
        nxt[idx] = np.where(ok, (use - te).astype("timedelta64[D]").astype(float), np.nan)
        since[idx] = np.where(ok, (te - last).astype("timedelta64[D]").astype(float), np.nan)
    out = pd.DataFrame({"earn_days_next": nxt, "earn_days_since": since}, index=B.index)
    for h in DROP_HORIZONS:
        out[f"earn_in{h}"] = ((nxt > 0) & (nxt <= 7 * h)).astype(float)
    out.loc[np.isnan(nxt), [f"earn_in{h}" for h in DROP_HORIZONS]] = np.nan
    return out


def leverage_column(B):
    """SEC 공시(접수일 기준)의 부채비율 = (자산 - 자기자본) / 자산. 15개월 넘게 묵으면 비움."""
    long = p3.load_fs_long()
    if long is None:
        return pd.Series(np.nan, index=B.index)
    tk = pd.read_csv(CACHE / "tickers.csv").drop_duplicates("ticker")
    f = p3.fs_filings(long).merge(tk, on="cik")
    f["fweek"] = f["filed"].dt.to_period("W-SAT").dt.start_time
    f = f.sort_values("fweek")
    left = B[["week", "ticker"]].reset_index().sort_values("week")
    m = pd.merge_asof(left, f[["ticker", "fweek", "assets", "equity"]], left_on="week", right_on="fweek", by="ticker", direction="backward")
    m = m.set_index("index").sort_index()
    lev = ((m["assets"] - m["equity"]) / m["assets"]).where(m["assets"] > 0)
    lev[(m["week"] - m["fweek"]).dt.days > 450] = np.nan
    return lev.clip(0, 1.5)


def residual_returns(weeks, close, profiles):
    """종목 주간 수익 - 같은 업종(산업 6개 이상이면 산업, 아니면 섹터) 다른 종목 평균. 1주, 4주(합) 반환."""
    ret = close / close.shift(1) - 1
    grp = {}
    for s, p in profiles.items():
        if s in ret.columns:
            grp[s] = (p.industry if p.industry else None, p.sector if p.sector else None)
    ind = pd.Series({s: g[0] for s, g in grp.items()})
    sec = pd.Series({s: g[1] for s, g in grp.items()})
    big = ind.map(ind.value_counts()) >= 6
    key = ind.where(big, sec).dropna()
    res = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    for _, members in key.groupby(key).groups.items():
        cols = list(members)
        if len(cols) < 3:
            continue
        sub = ret[cols]
        n = sub.notna().sum(1).to_numpy()[:, None] - sub.notna().to_numpy()
        tot = sub.fillna(0).sum(1).to_numpy()[:, None] - sub.fillna(0).to_numpy()
        peer = np.where(n > 0, tot / np.maximum(n, 1), np.nan)
        res[cols] = sub.to_numpy() - peer
    return res, res.rolling(4, min_periods=3).sum()


def tail_flag(close, h, cut):
    """h주 안(주간 종가 기준)에 한 번이라도 cut 이하로 떨어졌나 (1/0, 결과가 아직이면 NaN)."""
    path = np.fmin.reduce([(close.shift(-k) / close - 1).to_numpy() for k in range(1, h + 1)])
    flag = (path <= cut).astype(float)
    flag[~np.isfinite(path) | ~np.isfinite(close.shift(-h).to_numpy())] = np.nan
    return pd.DataFrame(flag, index=close.index, columns=close.columns)


def build_panel6(refresh=False):
    """(A = |그 주 변동| >= 3% 종목-주, weeks, meta). 4차 패널 + 일별 특성 + 시장 + 실적 + 레버리지 + 업종 제외 + 새 하락 목표."""
    f = CACHE / "panel6.pkl"
    if f.exists() and not refresh:
        with open(f, "rb") as fh:
            return pickle.load(fh)
    B, mac, fut, weeks = p4.build_panel4()
    A = B[B["move"].abs() >= px.MIN_MOVE].reset_index(drop=True)
    weekly, wmkt, meta = daily_features()
    key = pd.MultiIndex.from_frame(A[["week", "ticker"]])
    new = {}
    for k, m in weekly.items():
        new[k] = m.reindex(weeks).stack(future_stack=True).reindex(key).to_numpy()
    for c in wmkt.columns:
        new[c] = A["week"].map(wmkt[c].reindex(weeks)).to_numpy()
    frame = pd.read_csv(eh.WEEKLY, dtype={"symbol": str}, parse_dates=["session"])
    frame["week"] = frame["session"].dt.to_period("W-SAT").dt.start_time
    close = frame.pivot_table(index="week", columns="symbol", values="close", aggfunc="last").reindex(weeks)
    for h, cut in DROP_SPECS.items():
        new[f"drop{h}"] = tail_flag(close, h, cut).stack(future_stack=True).reindex(key).to_numpy()
    r1, r4 = residual_returns(weeks, close, eh.load_profiles())
    new["res1"] = r1.stack(future_stack=True).reindex(key).to_numpy()
    new["res4"] = r4.stack(future_stack=True).reindex(key).to_numpy()
    A = pd.concat([A, pd.DataFrame(new, index=A.index)], axis=1)
    A = pd.concat([A, earnings_columns(A)], axis=1)
    A["lev"] = leverage_column(A)
    A["sgn"] = np.sign(A["move"])
    out = (A, weeks, meta)
    CACHE.mkdir(exist_ok=True)
    with open(f, "wb") as fh:
        pickle.dump(out, fh)
    return out


# ---------------------------------------------------------------- 공통 도구

def auc(p, y):
    return p2.auc(np.asarray(p, float), np.asarray(y, float))


def t_vs(clusters, diff):
    """군집 평균 diff(<0 이면 개선) 한쪽 검정 -> (평균, SE, 군집 수, p(개선))."""
    return p4.t_p_better(clusters, diff)


def jan1(y):
    return pd.Timestamp(year=int(y), month=1, day=1)


def train_test(A, h, ycol, cut, start, end):
    """학습 = 결과가 cut 전에 끝난 행(2018~), 시험 = start <= 주 < end 이고 결과가 끝난 행."""
    d = A.dropna(subset=[ycol])
    tr = d[(d["week"] + pd.Timedelta(days=7 * h) < cut)]
    te = d[(d["week"] >= start) & (d["week"] < end)]
    return tr, te


def matrix(df, feats, med):
    return df[feats].fillna(med).to_numpy(float)


def fit_predict(kind, feats, tr, te, ycol):
    """로지스틱(표준화+약한 L2, 결측은 학습 중앙값) 또는 GBM(고정 설정). 반환 = te 의 확률."""
    ytr = tr[ycol].to_numpy(float)
    if kind == "logit":
        med = tr[feats].median()
        return px.predict_logit(px.fit_logit(matrix(tr, feats, med), ytr), matrix(te, feats, med))
    m = p2.make_gbm().fit(tr[feats].to_numpy(float), ytr)
    return m.predict_proba(te[feats].to_numpy(float))[:, 1]


def run_windows(A, h, ycol, kind, feats, windows):
    """windows = [(학습 마감, 시험 시작, 시험 끝)]. 시험 행(주 순서 그대로)·예측·기준비율을 이어 붙여 돌려준다."""
    rows, ps, bases = [], [], []
    for cut, a, b in windows:
        tr, te = train_test(A, h, ycol, cut, a, b)
        if len(te) == 0:
            continue
        if kind == "base":
            p = np.full(len(te), float(tr[ycol].mean()))
        else:
            p = fit_predict(kind, feats, tr, te, ycol)
        rows.append(te[["week", ycol]])
        ps.append(p)
        bases.append(np.full(len(te), float(tr[ycol].mean())))
    return pd.concat(rows), np.concatenate(ps), np.concatenate(bases)


FIXED_TEST = lambda: [(SPLIT, SPLIT, jan1(2027))]
ROLL_TEST = lambda: [(jan1(y), jan1(y), jan1(y + 1)) for y in TEST_YEARS + (2026,)]
FIXED_VAL = lambda: [(VALID_START, VALID_START, SPLIT)]
ROLL_VAL = lambda: [(jan1(y), jan1(y), jan1(y + 1)) for y in (2020, 2021)]


# ---------------------------------------------------------------- A. 큰 하락 확률

def year_rows(te, p, y, base):
    rows = []
    for yr, idx in te.groupby(te["week"].dt.year).indices.items():
        pp, yy, bb = p[idx], y[idx], base[idx]
        if len(yy) < 500:
            continue
        rows.append({"연도": int(yr), "건수": int(len(yy)), "실제 비율": float(yy.mean()), "예측 평균": float(pp.mean()),
                     "ECE": p5.ece(pp, yy), "Brier": float(np.mean((pp - yy) ** 2)), "기준선 Brier": float(np.mean((bb - yy) ** 2)),
                     "AUC": auc(pp, yy), "예측 범위 1~99%": [float(np.percentile(pp, 1)), float(np.percentile(pp, 99))]})
    return rows


def range_check(te, p, y, width=0.10, min_cell=300):
    """'20~30%' 처럼 구간으로 보여 주면 맞는가: 예측을 width 폭 구간으로 나눠, (구간, 연도) 칸마다 실제 비율이 구간 안인지 본다.
    반환 = 칸 수 가중 적중 비율(전체 / 연도별 칸)과 구간별 표."""
    b = np.floor(np.asarray(p) / width).astype(int)
    yr = te["week"].dt.year.to_numpy()
    cells, hit_w, tot_w = [], 0, 0
    for k in np.unique(b):
        m = b == k
        if m.sum() < min_cell:
            continue
        lo, hi = k * width, (k + 1) * width
        row = {"구간": f"{lo:.0%}~{hi:.0%}", "건수": int(m.sum()), "예측 평균": float(p[m].mean()), "실제 비율": float(y[m].mean()),
               "전체 안": bool(lo <= y[m].mean() < hi), "연도별": {}}
        for yy in np.unique(yr[m]):
            mm = m & (yr == yy)
            if mm.sum() < min_cell:
                continue
            a = float(y[mm].mean())
            ok = bool(lo <= a < hi)
            row["연도별"][int(yy)] = {"건수": int(mm.sum()), "실제": a, "안": ok}
            hit_w += mm.sum() * ok
            tot_w += mm.sum()
        cells.append(row)
    return {"폭": width, "연도 칸 건수 가중 적중": float(hit_w / tot_w) if tot_w else None,
            "전체 구간 적중 수": int(sum(c["전체 안"] for c in cells)), "전체 구간 수": len(cells), "표": cells}


def summ6(name, h, mode, te, p, y, base, ref=None, tally=True, tag="A"):
    clusters = p3.block_ids(te["week"], h)
    pb = base
    diff = (p - y) ** 2 - (pb - y) ** 2
    m, se, g, pv = t_vs(clusters, diff)
    yrs = year_rows(te, p, y, base)
    out = {"이름": name, "고정/매년": mode, "h": h, "건수": int(len(y)), "시험 실제 비율": float(y.mean()), "예측 평균": float(p.mean()),
           "ECE": p5.ece(p, y), "ECE(0.1 폭)": p5.ece(p, y, mode="fixed"),
           "연도별 ECE 평균(2022~25)": float(np.mean([r["ECE"] for r in yrs if r["연도"] in TEST_YEARS])) if yrs else None,
           "Brier": float(np.mean((p - y) ** 2)), "기준선 Brier": float(np.mean((pb - y) ** 2)), "기준선 대비": m, "SE": se, "군집": g, "p(개선)": pv,
           "AUC": auc(p, y), "확률 범위": {"최소": float(p.min()), "1%": float(np.percentile(p, 1)), "중앙": float(np.median(p)),
                                      "99%": float(np.percentile(p, 99)), "최대": float(p.max())},
           "적중": float(np.mean((p > 0.5) == (y > 0.5))), "기준선 적중": float(np.mean((pb > 0.5) == (y > 0.5))), "연도별": yrs}
    if ref is not None:
        m2, _, _, p2v = t_vs(clusters, (p - y) ** 2 - (ref - y) ** 2)
        out["5차 최고 대비"], out["5차 최고 대비 p(개선)"] = m2, p2v
    if tally:
        TALLY.append(f"{tag}|{name}|{mode}|h{h}")
    return out


def a_specs(h):
    """(종류, 특성). 시장 입력은 서로 겹치는 지표를 다 넣으면 계수가 폭주해서(과적합) 2개(VIX 수준, SPY GARCH 변동성)만 쓴다."""
    r5 = ["lvol", "ivol", "beta", "max4", "low52", "mom"]
    g = f"lg_garch{h}"
    risk = ["lg_ewma", g, "lg_semi63", "lg_park63", "maxdd63", "beta_d"]
    mkt = ["vix_d", f"lg_spy_garch{h}"]
    evt = [f"earn_in{h}", "lg_since"]
    fin = ["lev", "dtc", "si_chg"]
    return {"5차 최고(변동성+5개)": ("logit", r5),
            "EWMA 변동성 1개": ("logit", ["lg_ewma"]),
            "GARCH 변동성 1개": ("logit", [g]),
            "일별 위험 입력 6개": ("logit", risk),
            "일별 위험 6개 + 5차 6개": ("logit", risk + r5),
            "GARCH + 시장 위험 2개(VIX·SPY GARCH)": ("logit", [g] + mkt),
            "일별 위험 6개 + 시장 위험 2개": ("logit", risk + mkt),
            "GARCH + 시장 2개 + 실적일": ("logit", [g] + mkt + evt),
            "GARCH + 시장 2개 + 실적일 + 레버리지·공매도": ("logit", [g] + mkt + evt + fin),
            "GBM(전부, 고정 설정)": ("gbm", risk + r5 + mkt + evt + fin)}


def trailing_recalibrate(A, h, ycol, kind, feats, window_weeks=52):
    """고정(2022 전) 모델의 확률에 '최근 52주(결과가 끝난 행)의 실제 비율'에 맞추는 절편 이동(logit)을 매주 더한다.
    시험 주 t 에서 쓰는 행 = 주 + h주 <= t (결과가 이미 알려진 행) 이므로 미래를 보지 않는다. 이동량은 평균 예측이 그 실제 비율과 같아지는 값."""
    tr, _ = train_test(A, h, ycol, SPLIT, SPLIT, jan1(2027))
    d = A.dropna(subset=[ycol]).reset_index(drop=True)
    if kind == "logit":
        med = tr[feats].median()
        m = px.fit_logit(matrix(tr, feats, med), tr[ycol].to_numpy(float))
        p_all = px.predict_logit(m, matrix(d, feats, med))
    else:
        p_all = fit_predict(kind, feats, tr, d, ycol)
    lg = np.log(np.clip(p_all, 1e-6, 1 - 1e-6) / (1 - np.clip(p_all, 1e-6, 1 - 1e-6)))
    wk = d["week"].to_numpy("datetime64[D]")
    y = d[ycol].to_numpy(float)
    weeks = np.array(sorted(set(wk[wk >= np.datetime64(SPLIT.date())])))
    order = np.argsort(wk, kind="stable")
    wk_s, lg_s, y_s = wk[order], lg[order], y[order]
    shift = {}
    for t in weeks:
        hi = np.searchsorted(wk_s, t - np.timedelta64(7 * h, "D"), side="right")         # 결과가 끝난 행
        lo = np.searchsorted(wk_s, t - np.timedelta64(7 * (h + window_weeks), "D"), side="left")
        if hi - lo < 500:
            shift[t] = 0.0
            continue
        l_, a_ = lg_s[lo:hi], float(y_s[lo:hi].mean())
        a, b = -3.0, 3.0
        for _ in range(30):
            mid = (a + b) / 2
            if float(np.mean(1 / (1 + np.exp(-(l_ + mid))))) > a_:
                b = mid
            else:
                a = mid
        shift[t] = (a + b) / 2
    te = d[(d["week"] >= SPLIT) & (d["week"] < jan1(2027))]
    sh = np.array([shift[t] for t in te["week"].to_numpy("datetime64[D]")])
    lt = np.log(np.clip(p_all[te.index], 1e-6, 1 - 1e-6) / (1 - np.clip(p_all[te.index], 1e-6, 1 - 1e-6)))
    return te[["week", ycol]], 1 / (1 + np.exp(-(lt + sh))), float(tr[ycol].mean())


def run_drop6(A, h):
    ycol = f"drop{h}"
    A = A.dropna(subset=["lvol", "ivol", "beta", "max4", "low52", "mom", "lg_ewma", f"lg_garch{h}", "lg_semi63", "lg_park63", "maxdd63",
                         "beta_d", "vix_d", f"lg_spy_garch{h}"]).reset_index(drop=True)
    specs = a_specs(h)
    te0, p_base, b_base = run_windows(A, h, ycol, "base", None, FIXED_TEST())
    y = te0[ycol].to_numpy(float)
    res = {"h": h, "기준": f"{h}주 안에 {DROP_SPECS[h]:.0%} 이하(주간 종가)", "시험 건수": int(len(te0)), "방법": [], "검증": {}, "범위 검증": {}}
    res["기준비율"] = summ6("기준비율(학습 평균)", h, "고정", te0, p_base, y, b_base)
    te5, p5v, b5 = run_windows(A, h, ycol, *specs["5차 최고(변동성+5개)"], FIXED_TEST())
    ref = p5v
    store = {}
    for name, (kind, feats) in specs.items():
        for mode, wt, wv in (("고정", FIXED_TEST(), FIXED_VAL()), ("매년 다시 맞춤", ROLL_TEST(), ROLL_VAL())):
            te, p, b = run_windows(A, h, ycol, kind, feats, wt)
            assert len(te) == len(te0)
            r = summ6(name, h, mode, te, p, te[ycol].to_numpy(float), b, ref=ref if (name != "5차 최고(변동성+5개)" or mode != "고정") else None)
            vte, vp, vb = run_windows(A, h, ycol, kind, feats, wv)
            vy = vte[ycol].to_numpy(float)
            r["검증 Brier(2020~21)"], r["검증 기준선 Brier"] = float(np.mean((vp - vy) ** 2)), float(np.mean((vb - vy) ** 2))
            res["방법"].append(r)
            store[(name, mode)] = (te, p, b)
    # 최근 52주 실제 비율로 절편을 매주 맞추는 방법 (가장 큰 고정 모델 + 시장 위험 모델에 적용)
    for name in ("일별 위험 입력 6개", "GARCH + 시장 위험 2개(VIX·SPY GARCH)"):
        kind, feats = specs[name]
        te, p, base = trailing_recalibrate(A, h, ycol, kind, feats)
        assert len(te) == len(te0)
        r = summ6(name + " + 최근 52주 절편 보정", h, "고정+매주 절편 보정", te, p, te[ycol].to_numpy(float), np.full(len(te), base), ref=ref)
        res["방법"].append(r)
        store[(name + " + 최근 52주 절편 보정", "고정+매주 절편 보정")] = (te, p, np.full(len(te), base))
    # 새 모델 중 검증(2020~21) Brier 가 가장 낮은 것 = '새 최고(검증 선택)', 시험 Brier 가 가장 낮은 것 = '시험 최고(사후)'
    cand = [r for r in res["방법"] if "검증 Brier(2020~21)" in r and r["이름"] != "5차 최고(변동성+5개)"]
    best_val = min(cand, key=lambda r: r["검증 Brier(2020~21)"])
    best_test = min([r for r in res["방법"] if r["이름"] != "5차 최고(변동성+5개)"], key=lambda r: r["Brier"])
    res["새 최고(검증 선택)"] = [best_val["이름"], best_val["고정/매년"]]
    res["새 최고(시험 사후)"] = [best_test["이름"], best_test["고정/매년"]]
    for label, rr in (("5차 최고", ("5차 최고(변동성+5개)", "고정")), ("새 최고(검증)", tuple(res["새 최고(검증 선택)"])),
                      ("새 최고(사후)", tuple(res["새 최고(시험 사후)"]))):
        te, p, b = store[rr]
        res["범위 검증"][label] = range_check(te, p, te[ycol].to_numpy(float))
        res["범위 검증"][label]["모델"] = list(rr)
        res["범위 검증"][label]["신뢰도표"] = p5.reliability(p, te[ycol].to_numpy(float))
    return res


# ---------------------------------------------------------------- B. 방향 (SPY 대비)

B_SIGNALS = {
    "야간·장중 수익(1주)": ["on1", "id1"],
    "야간·장중 수익(4주·12주)": ["on4", "id4", "on12", "id12"],
    "MAX 효과(21일 최고·최저 일 수익)": ["max21", "min21"],
    "주 안 종가 위치(주·월)": ["clv_w", "clv_m"],
    "일간 단기 반전(마지막 날·3일)": ["r1d", "r3d"],
    "업종 제외 반전(1주)": ["res1"],
    "업종 제외 반전(4주)": ["res4"],
    "업종 제외 반전(1주+4주)": ["res1", "res4"],
    "정보 불연속성(frog in the pan)": ["pret", "frog_id", "pret_x_id"],
    "애널리스트 등급 변경(4주·13주)": ["an_net4", "an_net13", "an_pt4", "an_n13"],
}
COMBO6 = px.MODELS["종합(6개)"]


def analyst_columns(A):
    """등급 변경(올림/내림/목표가 상향/하향) 이력으로 만든 점 시점 특성 (그 주 끝까지의 이벤트만)."""
    f = CACHE / "analyst.csv.gz"
    out = pd.DataFrame(np.nan, index=A.index, columns=["an_net4", "an_net13", "an_pt4", "an_n13"])
    if not f.exists():
        return out, False
    d = pd.read_csv(f, usecols=["ticker", "date", "Action", "priceTargetAction"])
    d["date"] = pd.to_datetime(d["date"], utc=True, errors="coerce").dt.tz_localize(None)
    d = d.dropna(subset=["date"])
    d["week"] = d["date"].dt.to_period("W-SAT").dt.start_time
    act = d["Action"].astype(str).str.lower()
    d["up"], d["dn"] = (act == "up").astype(float), (act == "down").astype(float)
    pt = d["priceTargetAction"].astype(str).str.lower()
    d["ptu"], d["ptd"] = pt.str.startswith("rais").astype(float), pt.str.startswith("low").astype(float)
    g = d.groupby(["week", "ticker"]).agg(up=("up", "sum"), dn=("dn", "sum"), ptu=("ptu", "sum"), ptd=("ptd", "sum"), n=("up", "size")).reset_index()
    weeks = pd.date_range(min(A["week"].min(), g["week"].min()), A["week"].max(), freq="7D")
    piv = lambda c: g.pivot(index="week", columns="ticker", values=c).reindex(weeks).fillna(0)
    net, ptn, cnt = piv("up") - piv("dn"), piv("ptu") - piv("ptd"), piv("n")
    key = pd.MultiIndex.from_frame(A[["week", "ticker"]])
    take = lambda m: m.stack(future_stack=True).reindex(key).to_numpy()
    cover = pd.Series(g["ticker"].unique())
    out["an_net4"], out["an_net13"] = take(net.rolling(4, min_periods=1).sum()), take(net.rolling(13, min_periods=1).sum())
    out["an_pt4"], out["an_n13"] = take(ptn.rolling(4, min_periods=1).sum()), take(cnt.rolling(13, min_periods=1).sum())
    out[~A["ticker"].isin(cover).to_numpy()] = np.nan
    return out, True


def dir_frame(A):
    """방향 특성: 각 특성 f 에 f x sgn(그 주 방향) 을 더한다 (오른 주와 내린 주에서 부호가 다를 수 있으므로)."""
    A = A.copy()
    A["pret_x_id"] = A["pret"] * A["frog_id"]
    cols = {c: A[c] * A["sgn"] for c in sum(B_SIGNALS.values(), []) + COMBO6 if c in A}
    A = pd.concat([A, pd.DataFrame({f"{c}_xs": v for c, v in cols.items()}, index=A.index)], axis=1)
    return A


def dir_feats(feats):
    return list(feats) + [f"{c}_xs" for c in feats] + ["sgn"]


def beat_y(te, h):
    return (te[f"ex{h}"].to_numpy(float) > 0).astype(float)


def run_dir_model(A, h, name, feats, windows, mode, tag="B"):
    ycol = f"ex{h}"
    d = A.dropna(subset=[ycol]).copy()
    d["_y"] = (d[ycol] > 0).astype(float)
    te, p, base = run_windows(d, h, "_y", "logit", feats, windows)
    return summ6(name, h, mode, te, p, te["_y"].to_numpy(float), base, tag=tag)


def run_signals_dir(A, h):
    out = []
    for name, f in B_SIGNALS.items():
        if f[0] in ("an_net4",) and A["an_net4"].notna().sum() == 0:
            continue
        out.append(run_dir_model(A, h, name, dir_feats(f), FIXED_TEST(), "고정"))
    return out


def run_rolling_dir(A, h):
    new = sum(B_SIGNALS.values(), [])
    if A["an_net4"].notna().sum() == 0:
        new = [c for c in new if not c.startswith("an_")]
    combos = {"종합(6개)": COMBO6, "종합 6개 + 새 신호 전부(방향 포함)": None}
    out = []
    for name, f in combos.items():
        feats = list(COMBO6) if f is not None else list(COMBO6) + dir_feats(new)[:]
        for mode, w in (("고정", FIXED_TEST()), ("매년 다시 맞춤", ROLL_TEST())):
            out.append(run_dir_model(A, h, name, feats, w, mode))
    return out


def quantile_prob(P, qs):
    """분위수 예측 P (행 x 분위수) -> P(초과수익 > 0) = 1 - F(0). 행마다 정렬(교차 보정) 뒤 선형 보간, 양끝은 2.5%/97.5%로 자른다."""
    P = np.sort(P, axis=1)
    k = (P <= 0).sum(1)
    n = len(qs)
    F = np.empty(len(P))
    lo_i, hi_i = np.clip(k - 1, 0, n - 1), np.clip(k, 0, n - 1)
    rows = np.arange(len(P))
    lo, hi = P[rows, lo_i], P[rows, hi_i]
    frac = np.where(hi > lo, (0 - lo) / np.where(hi > lo, hi - lo, 1), 0.5)
    F = qs[lo_i] + (qs[hi_i] - qs[lo_i]) * np.clip(frac, 0, 1)
    F = np.where(k == 0, 0.025, np.where(k == n, 0.975, F))
    return 1 - F


QUANTS = np.round(np.arange(0.05, 0.951, 0.05), 2)
QR_FEATS = COMBO6 + ["res1", "res4", "on1", "clv_w", "max21", "lg_ewma"]


def fit_linear_quantiles(Z, y, qs, iters=600, lr=0.02):
    """선형 분위수 회귀(핀볼 손실)를 분위수 전부 한꺼번에 Adam 으로 맞춘다 (전체 표본, 시드 불필요). 반환 W: (특성+1) x 분위수."""
    n, d = Z.shape
    X = np.column_stack([np.ones(n), Z])
    W = np.zeros((d + 1, len(qs)))
    W[0] = np.quantile(y, qs)
    m, v = np.zeros_like(W), np.zeros_like(W)
    sc = float(np.std(y)) or 1.0
    for t in range(1, iters + 1):
        resid = y[:, None] - X @ W
        grad = -(X.T @ (np.where(resid > 0, qs[None, :], qs[None, :] - 1.0))) / n       # 핀볼 손실의 부분기울기
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        W -= lr * sc * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
    return W


IC_SIGNALS = {"야간 수익(1주)": "on1", "장중 수익(1주)": "id1", "야간 수익(4주)": "on4", "장중 수익(4주)": "id4",
              "MAX(21일 중 최고 일 수익)": "max21", "주 안 종가 위치": "clv_w", "마지막 날 수익": "r1d",
              "업종 제외 수익(1주)": "res1", "업종 제외 수익(4주)": "res4", "정보 불연속성 ID": "frog_id",
              "애널리스트 순 상향(13주)": "an_net13", "목표가 순 상향(4주)": "an_pt4"}


def run_rank_ic(A, h):
    """방향 가정 없이 급증 종목(A) 안에서 매주 신호 순위와 h주 초과수익의 Spearman IC (겹치지 않는 h주 간격, 양쪽 검정)와 상위20%-하위20% 차이."""
    y = f"ex{h}"
    d = A[(A["week"] >= SPLIT) & A[y].notna()]
    rows = []
    for name, col in IC_SIGNALS.items():
        if d[col].notna().sum() == 0:
            continue
        ic = p4.period_stats(p2.weekly_rank_ic(d, col, y), h)
        sp = p4.period_stats(p2.quintile_spread(d, col, y), h)
        TALLY.append(f"B|순위 IC|{name}|h{h}")
        if ic and sp:
            rows.append({"신호": name, "h": h, "IC": ic["평균"], "IC t": ic["t"], "IC p": ic["p(양쪽)"], "상−하위 20% 차이": sp["평균"],
                         "차이 t": sp["t"], "차이 p": sp["p(양쪽)"], "독립 기간": ic["독립 기간"]})
    return rows


def run_quantile(A, h):
    """수익 분포(분위수 19개)를 직접 맞춰 P(SPY보다 더 오름)을 뽑고 보정을 본다. 선형 분위수 회귀(핀볼 손실) / 분위수 GBM."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    ycol = f"ex{h}"
    d = A.dropna(subset=[ycol]).copy()
    d["_y"] = (d[ycol] > 0).astype(float)
    tr, te = train_test(d, h, "_y", SPLIT, SPLIT, jan1(2027))
    med = tr[QR_FEATS].median()
    lo_c, hi_c = tr[ycol].quantile([0.01, 0.99])
    ytr = tr[ycol].clip(lo_c, hi_c).to_numpy(float)
    Xtr, Xte = matrix(tr, QR_FEATS, med), matrix(te, QR_FEATS, med)
    lo, hi = np.percentile(Xtr, [1, 99], axis=0)
    mu, sd = np.clip(Xtr, lo, hi).mean(0), np.clip(Xtr, lo, hi).std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Ztr, Zte = (np.clip(Xtr, lo, hi) - mu) / sd, (np.clip(Xte, lo, hi) - mu) / sd
    y = te["_y"].to_numpy(float)
    base = float(tr["_y"].mean())
    res = []
    plin = np.column_stack([np.ones(len(Zte)), Zte]) @ fit_linear_quantiles(Ztr, ytr, QUANTS)
    pgb = np.column_stack([HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=3, learning_rate=0.05, max_iter=100,
                                                         min_samples_leaf=500, early_stopping=False, random_state=0).fit(Xtr, ytr).predict(Xte)
                           for q in QUANTS])
    pl = px.predict_logit(px.fit_logit(Xtr, tr["_y"].to_numpy(float)), Xte)
    for name, P in (("선형 분위수 회귀 → P(초과수익>0)", quantile_prob(plin, QUANTS)), ("분위수 GBM → P(초과수익>0)", quantile_prob(pgb, QUANTS)),
                    ("같은 특성 로지스틱(비교용)", pl)):
        r = summ6(name, h, "고정", te, np.asarray(P, float), y, np.full(len(y), base), tag="B")
        r["예측 중앙 분위수 평균"] = float(np.mean(pgb[:, len(QUANTS) // 2])) if "GBM" in name else None
        res.append(r)
    return res


def run_news(A):
    """뉴스 유무 x 방향. 뉴스 분류는 검색 급증 주(2022~)만 있으므로 이 표본만 따로: 2022~2023 학습, 2024~ 시험.
    Chan(2003): 뉴스 없는 움직임은 되돌림, 뉴스 있는 움직임은 같은 방향으로 이어진다 -> 부호 맞춘 초과수익 sgn x ex_h 가 뉴스 있음 > 뉴스 없음 인가."""
    import news_sentiment_effect as nse
    g = nse.load_groups(None)[["ticker", "week", "grp"]]
    d = A.merge(g, on=["ticker", "week"], how="inner")
    d = d[d["grp"].isin(["긍정", "부정", "중립", "뉴스 없음"])].copy()
    d["news"] = (d["grp"] != "뉴스 없음").astype(float)
    out = {"표본": int(len(d)), "그룹별 건수": {k: int(v) for k, v in d["grp"].value_counts().items()}, "셀": [], "대비": [], "예측": []}
    for h in DIR_HORIZONS:
        x = d.dropna(subset=[f"ex{h}"]).copy()
        x["cont"] = x["sgn"] * x[f"ex{h}"]                       # 방향대로 이어졌으면 +
        for dname, dsel in (("상승 주", x["sgn"] > 0), ("하락 주", x["sgn"] < 0)):
            for grp in ("긍정", "부정", "중립", "뉴스 없음"):
                m = dsel & (x["grp"] == grp)
                if m.sum() == 0:
                    continue
                out["셀"].append({"h": h, "방향": dname, "그룹": grp, "건수": int(m.sum()), "이긴 비율": float((x.loc[m, f"ex{h}"] > 0).mean()),
                                "이어진 평균(부호 맞춘 초과수익)": float(x.loc[m, "cont"].mean()), "이어진 비율": float((x.loc[m, "cont"] > 0).mean())})
        for dname, dsel in (("전체", x["sgn"] != 0), ("상승 주", x["sgn"] > 0), ("하락 주", x["sgn"] < 0)):
            xx = x[dsel]
            nn, nf = xx[xx["news"] == 1], xx[xx["news"] == 0]
            if len(nn) < 30 or len(nf) < 30:
                continue
            # 군집(h주 묶음)별로 두 그룹 평균 차이: 뉴스 있음 - 뉴스 없음 (뉴스 있음이 더 이어지면 +)
            cl = p3.block_ids(xx["week"], h)
            codes, _ = pd.factorize(cl)
            w = np.where(xx["news"].to_numpy() == 1, 1.0 / len(nn), -1.0 / len(nf))
            cont = xx["cont"].to_numpy()
            diff = float((cont * w).sum())
            res = cont - np.where(xx["news"].to_numpy() == 1, nn["cont"].mean(), nf["cont"].mean())      # 그룹 평균을 뺀 잔차로 군집 표준오차
            se = float(np.sqrt(np.sum(np.bincount(codes, weights=res * w) ** 2)))
            gcount = len(np.unique(codes))
            t = diff / se if se > 0 else 0.0
            pv = float(2 * stats.t.sf(abs(t), df=max(gcount - 1, 1)))
            TALLY.append(f"B|뉴스 대비|{dname}|h{h}")
            out["대비"].append({"h": h, "방향": dname, "뉴스 있음 N": int(len(nn)), "뉴스 없음 N": int(len(nf)),
                              "뉴스 있음 이어진 평균": float(nn["cont"].mean()), "뉴스 없음 이어진 평균": float(nf["cont"].mean()),
                              "차이(있음-없음)": diff, "SE": se, "군집": int(gcount), "p(양쪽)": pv})
        # 예측: 방향 x 뉴스 유형 로지스틱 vs 기준비율 (2024-01-01 분할)
        cut = pd.Timestamp("2024-01-01")
        x["_y"] = (x[f"ex{h}"] > 0).astype(float)
        for c in ("긍정", "부정", "중립"):
            x[f"g_{c}"] = (x["grp"] == c).astype(float)
            x[f"g_{c}_xs"] = x[f"g_{c}"] * x["sgn"]
        x["news_xs"] = x["news"] * x["sgn"]
        feats = ["sgn", "news", "news_xs", "g_긍정", "g_부정", "g_긍정_xs", "g_부정_xs"]
        tr, te = train_test(x, h, "_y", cut, pd.Timestamp("2022-01-01"), jan1(2027))
        te = te[te["week"] >= cut]
        if len(tr) > 200 and len(te) > 200:
            p = px.predict_logit(px.fit_logit(tr[feats].to_numpy(float), tr["_y"].to_numpy(float)), te[feats].to_numpy(float))
            out["예측"].append(summ6("뉴스 유무·유형 x 방향 로지스틱", h, "2022~23 학습/2024~ 시험", te, p, te["_y"].to_numpy(float),
                                   np.full(len(te), float(tr["_y"].mean())), tag="B"))
    return out


# ---------------------------------------------------------------- 실행

def run_all():
    A, weeks, meta = build_panel6()
    an, have_an = analyst_columns(A)
    A = pd.concat([A, an], axis=1)
    need = {"week", "ticker", "sgn", "move", "ex1", "ex4", "lg_since"} | {f"drop{h}" for h in DROP_HORIZONS}
    A["lg_since"] = np.log1p(A["earn_days_since"].clip(0, 400))
    for h in DROP_HORIZONS:
        need |= {f"earn_in{h}"} | {c for _, fs in a_specs(h).values() for c in fs}
    need |= set(sum(B_SIGNALS.values(), [])) | set(COMBO6) | set(QR_FEATS) | {"frog_id", "pret"}
    A = A[[c for c in A.columns if c in need]].copy()                 # 메모리를 아끼려고 쓰는 열만
    res = {"universe_spike": int(len(A)), "garch": {"alpha": meta["garch_alpha"], "beta": meta["garch_beta"]},
           "garch_격자(2022 전, QLIKE)": meta["garch_grid"], "일별 자료 기간": meta["daily_dates"], "애널리스트 자료": bool(have_an),
           "A": {}, "B": {}}
    for h in DROP_HORIZONS:
        res["A"][str(h)] = run_drop6(A, h)
        print("A done", h, len(TALLY), flush=True)
    Ad = dir_frame(A)
    res["B"]["신호"], res["B"]["매년 다시 맞춤"], res["B"]["분위수"], res["B"]["순위"] = [], [], [], []
    for h in DIR_HORIZONS:
        res["B"]["순위"] += run_rank_ic(Ad, h)
        res["B"]["신호"] += run_signals_dir(Ad, h)
        res["B"]["매년 다시 맞춤"] += run_rolling_dir(Ad, h)
        res["B"]["분위수"] += run_quantile(Ad, h)
        print("B done", h, len(TALLY), flush=True)
    res["B"]["뉴스"] = run_news(Ad)
    res["B"]["GDELT"] = "건너뜀: 무료 DOC API 가 1건 요청에 429(Too Many Requests)로 막히고, 1,490개 종목 x 수백 주를 받으려면 수십만 건이 필요하며, 회사명 검색이 흔한 단어(예: Target, Ford, Apple)와 섞여 믿을 만하지 않다."
    res["tally6"] = len(TALLY)
    res["tally_total"] = PRIOR_COMPARISONS + len(TALLY)
    res["bonferroni_p"] = 0.05 / res["tally_total"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results6.json"))
    a = ap.parse_args()
    out = run_all()
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; round-6 comparisons", out["tally6"], "total", out["tally_total"])
