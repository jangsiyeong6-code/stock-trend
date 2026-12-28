"""미국 주식(그때 시가총액 3억 달러 이상)이 52주 고점에서 30·50·70% 넘게 빠진 뒤 어떻게 됐나 — 회복·폐지·수익률, 그리고 회복할 종목을 미리 가려내는 규칙이 있나.
(연구만. 앱 화면·모델 파일은 바꾸지 않는다. 규칙 기반, AI/LLM 없음.)   설명: docs/DROP_RECOVERY.md

    python -W ignore research/drop_recovery.py [--refresh] [--no-fr]     -> research/results_drop_recovery.json

설계 (결과를 보기 전에 정했다 — 아래 CRITERIA 와 같다):
  * 종목 목록: 시점 정확 목록(data/pit_universe_spans.csv.gz, docs/POINT_IN_TIME.md). 그 주에 거래소에 상장돼 있었고 그때 시가총액이 3억 달러 이상이던 종목.
    오늘 목록(S) + 그때는 컸던 살아 있는 낙오(X) + 폐지 종목(D, 가격이 있는 것). 가격은 자료 창고(STOCK_DATA_DIR, 읽기만)의 일별 수정종가를 주간(일요일 시작, 마지막 거래일)으로.
    가격이 끝난 폐지 종목은 앞선 연구와 같은 규칙(delisted_measure.with_terminal: 파산 -70%, 요건 미달·기타 -30%, 인수합병 0%)으로 마지막 수익을 붙인다.
    가격이 아예 없는 폐지 종목은 하락 사건을 만들 수 없어 빠진다 -> 회복률은 위쪽으로, 폐지율은 아래쪽으로 기운다. 이 쏠림은 가장 나쁜 경우로 한계를 따로 낸다(bound_unpriced).
  * 하락 사건: 그 주 종가가 직전 52주(그 주 포함) 최고 종가보다 X% 넘게 낮고(X = 30, 50, 70), 바로 전 주에는 그 선 위였던 '새로 넘은 주'. 그 주에 3억 달러 이상 목록에 있어야 한다.
    같은 종목의 다음 사건은 (가) 그 사건의 고점을 되찾았거나 (나) 156주(3년)가 지난 뒤에만 센다 = 종목마다 독립 사건. 기준(30·50·70)마다 따로 센다(30%에 든 종목이 나중에 50%도 되면 두 기준에 각각 한 번).
  * 결과(사건 주 종가 기준, 주간 종가): 1년(52주)·3년(156주) 안에 (가) 직전 고점 회복 (나) 손실의 절반 회복 (다) 폐지(나쁜 폐지 = 파산·요건 미달·기타 / 인수합병) (라) 수익률(폐지는 마지막 값으로).
    1년·3년이 아직 안 지난 사건은 그 기간 표에서 뺀다.
  * 구분: 연도, 크기(사건 주 시가총액), 업종(SIC 에서 만든 큰 분류), 시장 전체 하락(SPY 가 자기 52주 고점에서 -10% 이하) vs 종목만 하락, 실패 위험 등급(failure_risk_score.py 점수표를 그해 전에 결과가 끝난 행으로만 다시 학습, 그 주 시작 전 마지막 월말 값).
  * 규칙 검정(해마다 앞으로 굴리기): 시험 연도 전에 결과가 끝난 사건으로만 학습 -> 그 해 사건 예측. 규칙 = 실패 위험(점수) / 질 / 낮은 변동성 / 시장 하락 vs 종목만. 목표 2개 x 기준 3개 x 규칙 5개 = 30칸에 홀름 보정.
    같은 달 사건을 묶은 덩어리 부트스트랩(2020년 3월 코로나 하락처럼 한꺼번에 몰리는 사건이 많아서).
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import delisted_measure as dmz  # noqa: E402

DATA = ROOT / "data"
CACHE = HERE / "cache"
OUT = HERE / "results_drop_recovery.json"
WAREHOUSE = Path(os.environ.get("STOCK_DATA_DIR", "C:/stock-data"))

THRESHOLDS = (0.30, 0.50, 0.70)
H1, H3 = 52, 156
WIN = 52
MIN_OBS = 40
COOLDOWN = 156
WEEKS_START, LAST_WEEK = pd.Timestamp("2016-01-03"), pd.Timestamp("2026-12-13")
EVENTS_FROM = pd.Timestamp("2017-12-31")       # FINRA 상장 이력이 시작되는 때 (그 전은 '그때 목록'을 모른다)
MARKET_FALL = -0.10                            # SPY 가 52주 고점에서 이만큼 이하면 '시장 전체 하락'
BAD = ("파산", "상장 요건 미달·자진", "기타(사유 불명)")
SEED = 20261227
FR_FIRST_YEAR = 2022                            # 점수표를 그해 전에 결과가 끝난 행으로 학습할 수 있는 첫 해 (앞선 연구와 같은 시험 구간)
TARGETS = {"T1": ("rec_high_3y", "3년 안에 직전 고점 회복", H3), "T2": ("rec_half_1y", "1년 안에 손실의 절반 회복", H1)}
RULES = ("risk", "quality", "lowvol", "market", "combined")
CRITERIA = {                                   # 결과를 보기 전에 정한 기준 ('가려낸다'는 모두 충족)
    "Brier 상대 개선(기준 확률 대비)": 0.01, "AUC 이상": 0.55, "AUC 가 0.5 보다 큰 해 비율": 0.6, "홀름 보정 p 미만": 0.05, "보정 기울기 범위": (0.7, 1.3),
    "제안 가능(종목 화면 확률)": "위 모두 + 해마다 기본 비율 오차 10%p 이하", "시험 학습 최소 사건 수": 150}
SECTORS = ["에너지", "소재", "산업재", "경기소비재", "필수소비재", "헬스케어", "금융", "부동산", "기술", "커뮤니케이션", "유틸리티", "기타·알 수 없음"]


# ---------------------------------------------------------------- 순수 함수 (tests/test_drop_recovery.py)

def sic_sector(sic):
    """SIC 코드(문자열·숫자) -> 큰 업종 이름 (미국 SIC 두 자리·세 자리 기준의 거친 대응. 위에서부터 먼저 맞는 것)."""
    try:
        s = int(float(sic))
    except (TypeError, ValueError):
        return "기타·알 수 없음"
    d2, d3 = s // 100, s // 10
    if s < 100 or s >= 9900:
        return "기타·알 수 없음"
    if s == 6798 or d2 == 65:
        return "부동산"
    if d2 in (13, 29):
        return "에너지"
    if d3 in (283, 384, 383, 385, 512) or d2 == 80:
        return "헬스케어"
    if d3 in (357, 366, 367, 369, 381, 382, 737, 738) or d2 == 73:
        return "기술"
    if d2 in (20, 21, 54) or d3 in (514, 515):
        return "필수소비재"
    if d3 in (371, 399) or d2 in (22, 23, 25, 31, 36, 52, 53, 55, 56, 57, 58, 59, 70, 79):
        return "경기소비재"
    if d2 in (27, 48, 78):
        return "커뮤니케이션"
    if d2 == 49:
        return "유틸리티"
    if 60 <= d2 <= 64 or d2 == 67:
        return "금융"
    if d2 in (10, 12, 14, 24, 26, 28, 30, 32, 33):
        return "소재"
    if d2 in (15, 16, 17, 34, 35, 37, 38, 39, 40, 41, 42, 44, 45, 47, 50, 51, 87):
        return "산업재"
    return "기타·알 수 없음"


def weekly_from_daily(daily):
    """일별 종가 Series(DatetimeIndex) -> 주간(일요일 시작, 그 주 마지막 거래일 값)."""
    w = daily.copy()
    w.index = pd.to_datetime(w.index).to_period("W-SAT").start_time
    return w.groupby(level=0).last()


def drawdown(close, win=WIN, min_obs=MIN_OBS):
    """주간 종가 DataFrame -> (직전 win 주(그 주 포함) 최고 종가, 거기서의 하락률 음수)."""
    hi = close.rolling(win, min_periods=min_obs).max()
    return hi, close / hi - 1.0


def find_events(close, elig, thr, start=EVENTS_FROM, cooldown=COOLDOWN, win=WIN, min_obs=MIN_OBS):
    """하락 사건 표. close, elig: 주 x 종목. 사건 = elig 인 주에 52주 고점 대비 -thr 이하로 '새로 넘은' 주.
    다음 사건은 그 고점을 되찾았거나 cooldown 주가 지난 뒤에만. 반환 DataFrame(col, i(주 번호), week, p0(그 주 종가), hi(직전 52주 고점), dd)."""
    hi, dd = drawdown(close, win, min_obs)
    C, H, D = close.to_numpy(float), hi.to_numpy(float), dd.to_numpy(float)
    E = elig.reindex(index=close.index, columns=close.columns).fillna(False).to_numpy(bool)
    prev = np.vstack([np.full((1, D.shape[1]), np.nan), D[:-1]])
    cand = (D <= -thr) & (prev > -thr) & E & np.isfinite(C) & np.isfinite(H) & (close.index >= start)[:, None]
    rows = []
    for j in np.where(cand.any(axis=0))[0]:
        last_i, last_hi = None, None
        for i in np.where(cand[:, j])[0]:
            if last_i is not None:
                regained = np.nanmax(C[last_i + 1:i, j]) >= last_hi if i > last_i + 1 else False
                if not (regained or i - last_i >= cooldown):
                    continue
            rows.append((close.columns[j], int(i), close.index[i], C[i, j], H[i, j], D[i, j]))
            last_i, last_hi = i, H[i, j]
    return pd.DataFrame(rows, columns=["col", "i", "week", "p0", "hi", "dd"])


def event_outcomes(C, ev, h, last_i):
    """사건마다 h주 안의 결과. C: numpy(주 x 종목, 이미 앞으로 채움). 사건 + h 가 자료 끝을 넘으면 NaN (아직 모른다).
    반환 DataFrame: rec_high, rec_half, ret(h주 뒤 종가 수익률, 가격이 끝났으면 마지막 값), min_ret(그 사이 최저 수익률), known(h주 뒤 값을 아는가)."""
    n = len(ev)
    out = {k: np.full(n, np.nan) for k in ("rec_high", "rec_half", "ret", "min_ret")}
    cols = ev["col"].map({c: k for k, c in enumerate(ev.attrs["columns"])}).to_numpy()
    for k, (j, i, p0, hi) in enumerate(zip(cols, ev["i"].to_numpy(), ev["p0"].to_numpy(), ev["hi"].to_numpy())):
        if i + h > last_i:
            continue
        seg = C[i + 1:i + h + 1, j]
        if not np.isfinite(seg[-1]):                                  # 가격이 중간에 끊긴 살아 있는 종목(자료 오류 등): 모른다고 둔다
            continue
        top = np.nanmax(seg)
        out["rec_high"][k] = float(top >= hi)
        out["rec_half"][k] = float(top >= p0 + 0.5 * (hi - p0))
        out["ret"][k] = seg[-1] / p0 - 1
        out["min_ret"][k] = np.nanmin(seg) / p0 - 1
    return pd.DataFrame(out, index=ev.index)


def summarize(g, hcols=("1y", "3y")):
    """사건 묶음 -> 회복률·폐지율·수익률 분포 요약 dict."""
    out = {"사건": int(len(g)), "종목": int(g["col"].nunique())}
    for h in hcols:
        k = g[f"ret_{h}"].notna()
        s = g[k]
        o = {"사건": int(k.sum())}
        if k.sum() == 0:
            out[h] = o
            continue
        r = s[f"ret_{h}"]
        o.update({"고점 회복": float(s[f"rec_high_{h}"].mean()), "절반 회복": float(s[f"rec_half_{h}"].mean()),
                  "나쁜 폐지": float(s[f"bad_{h}"].mean()), "인수합병 폐지": float(s[f"buyout_{h}"].mean()),
                  "수익률 중앙값": float(r.median()), "평균": float(r.mean()), "10%": float(r.quantile(.1)), "25%": float(r.quantile(.25)),
                  "75%": float(r.quantile(.75)), "90%": float(r.quantile(.9)), "손실 상태(수익률<0)": float((r < 0).mean()),
                  "더 -50% 이상 빠진 적": float((s[f"min_ret_{h}"] <= -0.5).mean())})
        out[h] = o
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - w), float(c + w)]


def cluster_boot_mean(x, cluster, B=1000, seed=SEED):
    """사건별 값 x 의 평균을 '같은 달 사건끼리 묶어서' 뽑는 부트스트랩 95% 구간 (코로나 달처럼 몰린 사건 때문에 사건 수만큼 독립이 아니다)."""
    x = np.asarray(x, float)
    cl = pd.Series(np.asarray(cluster)).astype(str).to_numpy()
    uniq, inv = np.unique(cl, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(uniq))
    n = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    m = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, len(uniq), len(uniq))
        m[b] = s[idx].sum() / n[idx].sum()
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def fit_logit(X, y, lam=1.0, iters=50):
    """릿지 로지스틱 (절편은 벌점 없음). 반환 계수 (절편 먼저)."""
    X1 = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X1.shape[1])
    pen = np.eye(X1.shape[1]) * lam
    pen[0, 0] = 0
    for _ in range(iters):
        q = sigmoid(X1 @ w)
        s = np.clip(q * (1 - q), 1e-6, None)
        step = np.linalg.solve(X1.T @ (X1 * s[:, None]) + pen + 1e-9 * np.eye(len(w)), X1.T @ (y - q) - pen @ w)
        w += np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict_logit(w, X):
    return sigmoid(np.column_stack([np.ones(len(X)), X]) @ w)


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calib_slope(p, y):
    """y 를 sigmoid(a + b*logit(p)) 로 설명할 때 (절편 a, 기울기 b). b=1, a=0 이면 확률이 맞다."""
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p))
    if np.std(z) < 1e-9:
        return float("nan"), float("nan")
    w = fit_logit(z[:, None], np.asarray(y, float), lam=1e-6)
    return float(w[0]), float(w[1])


def ece(p, y, bins=10):
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    if d["p"].nunique() < 2:
        return float(abs(d["p"].mean() - d["y"].mean()))
    d["b"] = pd.qcut(d["p"].rank(method="first"), min(bins, len(d) // 5 or 1), labels=False)
    g = d.groupby("b").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return float((g["n"] * (g["pred"] - g["obs"]).abs()).sum() / g["n"].sum())


def reliability(p, y, bins=5):
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    if d["p"].nunique() < 2:
        return [{"예측 평균": float(d["p"].mean()), "실제": float(d["y"].mean()), "사건": int(len(d))}]
    d["b"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    return [{"예측 평균": float(g["p"].mean()), "실제": float(g["y"].mean()), "사건": int(len(g))} for _, g in d.groupby("b")]


def holm(pvals):
    """홀름 보정: dict 이름 -> p  =>  이름 -> 보정 p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p))
        out[name] = run
    return out


def boot_test(p_rule, p_base, y, cluster, B=1000, seed=SEED):
    """규칙이 기준 확률보다 Brier 가 나은가: 같은 달 묶음 부트스트랩. 반환 (평균 Brier 개선, 95% 구간, 한쪽 p(개선 <= 0), AUC, AUC 구간)."""
    y = np.asarray(y, float)
    d = (np.asarray(p_base) - y) ** 2 - (np.asarray(p_rule) - y) ** 2
    cl = pd.Series(np.asarray(cluster)).astype(str).to_numpy()
    uniq, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    means, aucs, nulls = np.empty(B), np.empty(B), np.empty(B)
    dc = d - d.mean()
    for b in range(B):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        means[b], nulls[b] = d[idx].mean(), dc[idx].mean()
        aucs[b] = auc(p_rule[idx], y[idx])
    p = max(float((nulls >= d.mean()).mean()), 1.0 / B)
    return float(d.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], p, auc(p_rule, y), [float(np.nanpercentile(aucs, 2.5)), float(np.nanpercentile(aucs, 97.5))]


# ---------------------------------------------------------------- 자료 불러오기

def load_prices_long(refresh=False):
    """자료 창고 일별 수정종가 -> (종목 코드, 주, 종가) 긴 표 (2016 이후). 읽기만, 결과는 research/cache 에 둔다."""
    f = CACHE / "dr_weekly_long.pkl"
    if f.exists() and not refresh:
        return pd.read_pickle(f)
    import duckdb
    con = duckdb.connect()
    con.execute("set memory_limit='8GB'")
    a, b = (str(WAREHOUSE / t / "*.parquet").replace("\\", "/") for t in ("us_prices_daily", "us_delisted_prices_daily"))
    q = f"""select ticker, date - to_days(cast(dayofweek(date) as integer)) as week, arg_max(adj_close, date) as close
            from (select ticker, date, adj_close from read_parquet('{a}') where date >= DATE '2016-01-01' and adj_close > 0
                  union all select ticker, date, adj_close from read_parquet('{b}') where date >= DATE '2016-01-01' and adj_close > 0) group by 1, 2"""
    d = con.execute(q).df()
    d["week"] = pd.to_datetime(d["week"])
    CACHE.mkdir(exist_ok=True)
    d.to_pickle(f)
    return d


def load_daily(ticker):
    import duckdb
    p = str(WAREHOUSE / "etf_index_daily" / "*.parquet").replace("\\", "/")
    d = duckdb.connect().execute(f"select date, adj_close from read_parquet('{p}') where ticker = ? and adj_close > 0 order by date", [ticker]).df()
    return pd.Series(d["adj_close"].to_numpy(float), index=pd.to_datetime(d["date"]))


class World:
    pass


World.__module__ = "drop_recovery"           # 직접 실행해도 캐시(pickle)를 다른 곳에서 읽을 수 있게


def build_world(refresh=False):
    """주 x 종목 가격(close), 3억 달러 이상 목록 여부(elig), 종류(S/X/D), D 의 폐지 정보. D 열 이름은 'D<cik>'."""
    import pit_universe as pu
    sp = pd.read_csv(DATA / "pit_universe_spans.csv.gz", parse_dates=["start_week", "end_week"]).dropna(subset=["symbol"])
    sp["symbol"] = sp["symbol"].astype(str)
    sp["reason"] = sp["method_or_reason"].str.split("|").str[0]
    weeks = pd.date_range(WEEKS_START, LAST_WEEK, freq="7D")
    long = load_prices_long(refresh)
    long = long[long["ticker"].isin(set(sp["symbol"]))]
    px = long.pivot_table(index="week", columns="ticker", values="close", aggfunc="last").sort_index().reindex(weeks)
    ev = pu.load_all_events().drop_duplicates("cik").set_index("cik")
    close, elig, kind, cik, delist, reason = {}, {}, {}, {}, {}, {}
    for r in sp[sp["kind"] != "D"].itertuples():
        e = elig.setdefault(r.symbol, pd.Series(False, index=weeks))
        e[(weeks >= r.start_week) & (weeks <= r.end_week)] = True
        kind[r.symbol] = "S" if (kind.get(r.symbol) == "S" or r.kind == "S") else "X"
    for s in list(elig):
        if s in px.columns and px[s].notna().sum() >= 60:
            close[s] = px[s]
        else:
            elig.pop(s), kind.pop(s)
    n_priced, n_unpriced = {}, {}
    d_rows = sp[sp["kind"] == "D"].copy()
    d_rows["cik"] = d_rows["cik"].astype(int)
    for c, g in d_rows.groupby("cik"):
        r0 = g.iloc[0]
        a, b = g["start_week"].min(), g["end_week"].max()
        dl = pd.Timestamp(ev.loc[c, "delist_date"]) if c in ev.index else b + pd.Timedelta(days=3)
        sym = r0["symbol"]
        s = px[sym] if sym in px.columns else pd.Series(np.nan, index=weeks)
        s = s[(weeks >= a - pd.Timedelta(weeks=60)) & (weeks <= b + pd.Timedelta(weeks=26))]
        if s.notna().sum() < 30:
            n_unpriced[r0["reason"]] = n_unpriced.get(r0["reason"], 0) + 1
            continue
        s = dmz.with_terminal(s, dl, r0["reason"])
        name = f"D{c}"
        close[name] = s.reindex(weeks)
        e = pd.Series(False, index=weeks)
        for r in g.itertuples():
            e[(weeks >= r.start_week) & (weeks <= r.end_week)] = True
        elig[name], kind[name], cik[name], delist[name], reason[name] = e, "D", c, dl.to_period("W-SAT").start_time, r0["reason"]
        n_priced[r0["reason"]] = n_priced.get(r0["reason"], 0) + 1
    W = World()
    W.close = pd.DataFrame(close).reindex(weeks)
    W.elig = pd.DataFrame({c: elig[c] for c in W.close.columns}).reindex(weeks).fillna(False).astype(bool)
    W.kind, W.cik, W.delist, W.reason, W.weeks = kind, cik, delist, reason, weeks
    W.n_priced, W.n_unpriced = n_priced, n_unpriced
    spy = weekly_from_daily(load_daily("SPY")).reindex(weeks)
    W.spy = spy
    return W


def filled_matrix(W):
    """사건 결과 계산용 가격 행렬: 살아 있는 종목은 4주까지, 폐지 종목은 끝까지 앞으로 채움 (폐지 뒤 값은 마지막 값 그대로 = 현금화)."""
    C = W.close.copy()
    for c in C.columns:
        C[c] = C[c].ffill() if W.kind[c] == "D" else C[c].ffill(limit=4)
    return C


# ---------------------------------------------------------------- 특성 (사건 주 시작 전에 알 수 있던 값만)

def pre_vol(C, i, j, n=52):
    """사건 주 직전 n 주(사건 주는 빼고)의 주간 수익률 표준편차. 모자라면 NaN."""
    x = C[max(0, i - n):i, j]
    r = np.diff(np.log(x[np.isfinite(x) & (x > 0)]))
    return float(np.std(r)) if len(r) >= 30 else float("nan")


def quality_points(rows):
    """rows: 한 종목의 분기 재무(최근이 마지막, 이미 공개된 것). 점수 0–4: 순이익 4분기 합 > 0, 영업현금흐름 4분기 합 > 0, 부채/자산 < 0.6, 유동비율 >= 1. 4분기가 안 되면 None."""
    if len(rows) < 4:
        return None
    r = rows.iloc[-4:]
    last = r.iloc[-1]
    pts = 0
    pts += int(r["ni"].sum() > 0) if r["ni"].notna().all() else 0
    pts += int(r["cfo"].sum() > 0) if r["cfo"].notna().all() else 0
    pts += int(last["liab"] / last["assets"] < 0.6) if last["assets"] and np.isfinite(last["assets"]) and np.isfinite(last["liab"]) and last["assets"] > 0 else 0
    pts += int(last["ca"] / last["cl"] >= 1.0) if np.isfinite(last["ca"]) and np.isfinite(last["cl"]) and last["cl"] > 0 else 0
    roa = float(r["ni"].sum() / last["assets"]) if r["ni"].notna().all() and np.isfinite(last["assets"]) and last["assets"] > 0 else float("nan")
    return pts, roa


def load_fundamentals():
    """분기 재무(공개일 기준): 살아 있는 종목은 티커, 폐지 종목은 CIK 로 묶은 dict {키: DataFrame(avail 순)}."""
    import duckdb
    con = duckdb.connect()
    cols = "\"end\", avail, ni, cfo, assets, liab, ca, cl"
    a = str(WAREHOUSE / "fundamentals_quarterly" / "*.parquet").replace("\\", "/")
    b = str(WAREHOUSE / "delisted_fundamentals_quarterly" / "*.parquet").replace("\\", "/")
    fa = con.execute(f"select ticker, {cols} from read_parquet('{a}')").df()
    fb = con.execute(f"select cik, {cols} from read_parquet('{b}')").df()
    out = {}
    for df, key, pre in ((fa, "ticker", ""), (fb, "cik", "D")):
        df["avail"], df["end"] = pd.to_datetime(df["avail"]), pd.to_datetime(df["end"])
        for k, g in df.groupby(key):
            out[f"{pre}{int(k) if pre else k}"] = g.sort_values("avail").drop_duplicates("end", keep="last").reset_index(drop=True)
    return out


def quality_for(fund, col, when, max_age=450):
    g = fund.get(col)
    if g is None:
        return None
    g = g[(g["avail"] <= when) & (g["end"] >= when - pd.Timedelta(days=max_age))]
    return quality_points(g.sort_values("end")) if len(g) else None


def size_cap(W, events):
    """사건 주 시가총액 (종가 x 그때 알 수 있던 발행주식수, 분할 보정). 못 구하면 NaN. 폐지 종목은 회사 CIK 로, 나머지는 FINRA 목록의 CIK 로 이은 SEC 표지 발행주식수."""
    import duckdb
    import pit_universe as pu
    lst = pd.read_csv(DATA / "pit_finra_symbols.csv.gz")
    lst = lst[lst["cat"].isin(["S", "X"]) & lst["cik"].notna()].drop_duplicates("symbol").set_index("symbol")["cik"].astype(int)
    p = str(WAREHOUSE / "us_shares_outstanding" / "*.parquet").replace("\\", "/")
    sh = duckdb.connect().execute(f"select cik, cover_date as \"end\", shares as val from read_parquet('{p}') where shares > 0").df()
    sh_by = {int(c): g[["end", "val"]].sort_values("end").drop_duplicates("end", keep="last") for c, g in sh.groupby("cik")}
    cap = pd.Series(np.nan, index=events.index)
    for col, g in events.groupby("col"):
        c = W.cik.get(col) if W.kind[col] == "D" else lst.get(col)
        if c is None or int(c) not in sh_by:
            continue
        m, _ = pu.mcap_series(W.close[col], sh_by[int(c)], None)
        cap.loc[g.index] = m.to_numpy()[g["i"].to_numpy()]
    return cap


# ---------------------------------------------------------------- 사건 표 만들기

def build_events(W, with_features=True, log=print):
    C = filled_matrix(W)
    Cn = C.to_numpy(float)
    last_i = len(W.weeks) - 1
    spy = W.spy
    spy_dd = (spy / spy.rolling(WIN, min_periods=MIN_OBS).max() - 1).to_numpy()
    allev = []
    for thr in THRESHOLDS:
        ev = find_events(C, W.elig, thr)
        ev.attrs["columns"] = list(C.columns)
        ev["thr"] = thr
        for h, tag in ((H1, "1y"), (H3, "3y")):
            o = event_outcomes(Cn, ev, h, last_i)
            for k in ("rec_high", "rec_half", "ret", "min_ret"):
                ev[f"{k}_{tag}"] = o[k].to_numpy()
        allev.append(ev)
        log(f"기준 {thr:.0%}: 사건 {len(ev):,}건 (종목 {ev['col'].nunique():,}), 1년 결과 아는 것 {int(ev['ret_1y'].notna().sum()):,}, 3년 {int(ev['ret_3y'].notna().sum()):,}")
    ev = pd.concat(allev, ignore_index=True)
    ev["kind"] = ev["col"].map(W.kind)
    ev["year"] = ev["week"].dt.year
    ev["month"] = ev["week"].dt.to_period("M").astype(str)
    # 폐지 표시: 사건 뒤 h 주 안에 폐지 주가 들어오고 그 주기 h 안에 있으면
    dl = ev["col"].map(W.delist)
    rs = ev["col"].map(W.reason)
    for h, tag in ((H1, "1y"), (H3, "3y")):
        inside = dl.notna() & (dl > ev["week"]) & (dl <= ev["week"] + pd.Timedelta(weeks=h))
        ev[f"bad_{tag}"] = (inside & rs.isin(BAD)).astype(float)
        ev[f"buyout_{tag}"] = (inside & (rs == "인수합병")).astype(float)
        ev.loc[ev[f"ret_{tag}"].isna(), [f"bad_{tag}", f"buyout_{tag}"]] = np.nan
    ev["delist_reason"] = rs
    ev["market_fall"] = (pd.Series(spy_dd, index=W.weeks).reindex(ev["week"]).to_numpy() <= MARKET_FALL).astype(float)
    ev["mkt_dd"] = pd.Series(spy_dd, index=W.weeks).reindex(ev["week"]).to_numpy()
    j = ev["col"].map({c: k for k, c in enumerate(C.columns)}).to_numpy()
    ev["vol"] = [pre_vol(Cn, i, jj) for i, jj in zip(ev["i"], j)]
    if with_features:
        log("크기·업종·재무 특성 붙이는 중 ...")
        ev["cap"] = size_cap(W, ev)
        ev["sector"] = sector_for(W, ev)
        fund = load_fundamentals()
        q = []
        for col, wk, kd in zip(ev["col"], ev["week"], ev["kind"]):
            key = col if kd == "S" else ("D" + str(W.cik[col]) if kd == "D" else None)
            r = quality_for(fund, key, wk) if key else None
            q.append(r if r else (np.nan, np.nan))
        ev["q_pts"] = [a for a, _ in q]
        ev["roa"] = [b for _, b in q]
    return ev, C


def sector_for(W, ev):
    m = pd.read_parquet(str(WAREHOUSE / "us_master"), columns=["ticker", "sic"]).drop_duplicates("ticker").set_index("ticker")["sic"]
    evd = pd.read_csv(DATA / "delisted_events.csv", dtype={"sic": str}).drop_duplicates("cik").set_index("cik")["sic"]
    out = []
    for col in ev["col"]:
        sic = evd.get(W.cik[col]) if W.kind[col] == "D" else m.get(col)
        out.append(sic_sector(sic))
    return pd.Series(out, index=ev.index)


# ---------------------------------------------------------------- 표 만들기

def size_band(cap):
    return pd.cut(cap, [0, 1e9, 5e9, 2e10, np.inf], labels=["3억–10억 달러", "10억–50억", "50억–200억", "200억 이상"], right=False).astype(object).where(cap.notna(), "알 수 없음")


def group_tables(ev):
    out = {"전체": summarize(ev)}
    ev = ev.copy()
    ev["size"] = size_band(ev["cap"])
    ev["시장"] = np.where(ev["market_fall"] == 1, "시장 전체 하락", "종목만 하락")
    out["종류별"] = {k: summarize(g) for k, g in ev.groupby("kind")}
    for name, col in (("연도별", "year"), ("크기별", "size"), ("업종별", "sector"), ("시장 vs 종목", "시장")):
        out[name] = {str(k): summarize(g) for k, g in ev.groupby(col) if len(g) >= 15}
    for h in ("1y", "3y"):
        k = ev[f"ret_{h}"].notna()
        for tag, c in (("고점 회복", f"rec_high_{h}"), ("절반 회복", f"rec_half_{h}"), ("나쁜 폐지", f"bad_{h}")):
            s = ev.loc[k, c]
            out.setdefault("구간", {})[f"{tag} {h}"] = {"비율": float(s.mean()), "95% 구간(종목 안 같은 달 묶음)": cluster_boot_mean(s, ev.loc[k, "month"]), "사건": int(k.sum())}
    return out


SYNTH_LEAD_WEEKS = 26     # 가격 없는 실패 종목의 하락 사건을 폐지 26주 전에 일어났다고 둔다 (자리 표시: 실제 시점은 모른다)


def unpriced_events(W):
    """가격이 없어 하락 사건을 만들 수 없던 폐지 회사(시점 정확 목록에 들었던 것) 표: cik, reason, delist_week, 목록에 든 첫·끝 주."""
    import pit_universe as pu
    sp = pd.read_csv(DATA / "pit_universe_spans.csv.gz", parse_dates=["start_week", "end_week"])
    sp = sp[sp["kind"] == "D"].copy()
    sp["cik"] = sp["cik"].astype(int)
    sp["reason"] = sp["method_or_reason"].str.split("|").str[0]
    ev = pu.load_all_events().drop_duplicates("cik").set_index("cik")
    g = sp.groupby("cik").agg(reason=("reason", "first"), start=("start_week", "min"), end=("end_week", "max")).reset_index()
    g = g[~g["cik"].isin({int(c) for c in W.cik.values()})]
    g["delist_week"] = [pd.Timestamp(ev.loc[c, "delist_date"]).to_period("W-SAT").start_time if c in ev.index else e for c, e in zip(g["cik"], g["end"])]
    return g.reset_index(drop=True)


def bad_by_reason(g):
    """사건 묶음 -> 1년·3년 안 나쁜 폐지 비율을 사유별로(파산 / 요건 미달·자진 / 기타). 결과를 아는 사건만 분모. 반환 {h: {사유: 비율, '사건': n}}."""
    out = {}
    for h in ("1y", "3y"):
        s = g[g[f"ret_{h}"].notna()]
        o = {"사건": int(len(s))}
        for r in BAD:
            o[r] = float(((s[f"bad_{h}"] == 1) & (s["delist_reason"] == r)).mean()) if len(s) else None
        out[h] = o
    return out


def load_final_values():
    """data/delisted_final_values.csv(research/bankrupt_prices.py) -> {cik: 마지막 값 비율(-1.0 = 주식 소각·0원)}. 확신도 높음·보통인 것만."""
    f = DATA / "delisted_final_values.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    d = d[d["final_value_pct"].notna() & d["confidence"].isin(["높음", "보통"])]
    return {int(c): float(v) for c, v in zip(d["cik"], d["final_value_pct"])}


def final_rule(reason, cik, rule, finals):
    """폐지 때 마지막 값 비율: 서류로 확인된 값(주식 소각 -1.0)이 있으면 그것, 없으면 사유별 규칙."""
    return finals.get(int(cik), rule.get(reason, rule["기타(사유 불명)"])) if finals is not None else rule.get(reason, rule["기타(사유 불명)"])


def synthetic_events(W, thr, rule=None, last_week=LAST_WEEK, finals=None):
    """가격 없는 '나쁜 폐지'(파산·요건 미달·기타) 회사마다 이 기준의 하락 사건이 폐지 26주 전에 한 번 있었다고 두고 만든 사건 행.
    (가정: 3억 달러 이상 회사가 망하기 전에는 보통 고점에서 70% 넘게 빠져 있다. 사실이 아닐 수 있으니 '가격 있는 사건만'과 나란히 보여 준다.)
    결과: 고점·절반 회복 없음, 폐지 규칙 수익(파산 -70% ...; 서류로 주식 소각이 확인된 회사는 -100%), 폐지는 1년·3년 안에 일어난 것으로. 폐지가 자료 끝 3년 안이면 3년 결과는 모른다."""
    rule = rule or dmz.TERMINAL
    u = unpriced_events(W)
    u = u[u["reason"].isin(BAD)]
    rows = []
    for r in u.itertuples():
        wk = min(max(r.delist_week - pd.Timedelta(weeks=SYNTH_LEAD_WEEKS), r.start), r.end)
        if wk < EVENTS_FROM:
            continue
        fv = final_rule(r.reason, r.cik, rule, finals)
        row = {"col": f"U{r.cik}", "i": -1, "week": wk, "p0": np.nan, "hi": np.nan, "dd": -thr, "thr": thr, "kind": "U", "year": wk.year, "month": str(wk.to_period("M")), "delist_reason": r.reason}
        for h, tag in ((H1, "1y"), (H3, "3y")):
            known = wk + pd.Timedelta(weeks=h) <= last_week
            row.update({f"rec_high_{tag}": 0.0 if known else np.nan, f"rec_half_{tag}": 0.0 if known else np.nan, f"ret_{tag}": fv if known else np.nan,
                        f"min_ret_{tag}": fv if known else np.nan, f"bad_{tag}": 1.0 if known else np.nan, f"buyout_{tag}": 0.0 if known else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def confirmed_events(W, thr, rule=None, last_week=LAST_WEEK, finals=None):
    """가격(일봉)은 없지만 SEC 내부자 거래(Form 4) 가격 점이 있는 나쁜 폐지 회사의 '확인된' 하락 사건.
    사건 = 점이 있는 날 기준으로 직전 52주(그 점 포함) 점들의 최고가보다 thr 넘게 낮은 첫 점(2017년 말 이후, 목록에 든 주). 점이 드문드문하니 고점을 놓칠 수 있어 사건 수는 모자라게 잡힌다.
    결과: 폐지가 h주 안이면 마지막 점 가격 x (1 + 마지막 값 비율) / 사건 가격 - 1, 폐지가 더 뒤면 '1년 안 나쁜 폐지 아님'(0)이고 수익률은 모른다(점이 드물어서).
    고점 회복은 그 뒤 점 중 고점 이상이 있으면 1, 폐지가 h주 안인데 없으면 0, 그 밖은 모른다."""
    rule = rule or dmz.TERMINAL
    u = unpriced_events(W)
    u = u[u["reason"].isin(BAD)]
    f4 = pd.read_csv(DATA / "delisted_form4_px_full.csv.gz", parse_dates=["date"])
    f4 = f4[(f4["price"] > 0) & f4["code"].isin(["P", "S", "F"])]     # 시장가: 공개시장 매수·매도, 세금 대납(F). 옵션 행사가(M)·보상(A) 등은 시장 가격이 아니라 뺀다
    rows = []
    for r in u.itertuples():
        g = f4[(f4["cik"] == r.cik)].sort_values("date")
        g = g[g["date"] <= r.delist_week + pd.Timedelta(days=6)]
        if len(g) < 2:
            continue
        dts, px = g["date"].to_numpy("datetime64[D]"), g["price"].to_numpy(float)
        ev_i = None
        for i in range(1, len(px)):
            lo = dts[i] - np.timedelta64(364, "D")
            hi = px[(dts >= lo) & (dts <= dts[i])].max()
            wk = pd.Timestamp(dts[i]).to_period("W-SAT").start_time
            if px[i] / hi - 1 <= -thr and wk >= EVENTS_FROM and r.start <= wk <= r.end:
                ev_i, ev_hi = i, hi
                break
        if ev_i is None:
            continue
        p0, wk = px[ev_i], pd.Timestamp(dts[ev_i]).to_period("W-SAT").start_time
        fv = final_rule(r.reason, r.cik, rule, finals)
        p_final = px[-1] * (1 + fv)
        row = {"col": f"U{r.cik}", "i": -1, "week": wk, "p0": p0, "hi": ev_hi, "dd": p0 / ev_hi - 1, "thr": thr, "kind": "U", "year": wk.year, "month": str(wk.to_period("M")), "delist_reason": r.reason}
        for h, tag in ((H1, "1y"), (H3, "3y")):
            known = wk + pd.Timedelta(weeks=h) <= last_week
            if not known:
                row.update({f"{k}_{tag}": np.nan for k in ("rec_high", "rec_half", "ret", "min_ret", "bad", "buyout")})
                continue
            end = wk + pd.Timedelta(weeks=h)
            inside = r.delist_week <= end
            later = px[(dts > np.datetime64(wk.date())) & (dts <= np.datetime64(end.date()))]
            top = later.max() if len(later) else np.nan
            rec_h = 1.0 if (len(later) and top >= ev_hi) else (0.0 if inside else np.nan)
            rec_f = 1.0 if (len(later) and top >= p0 + 0.5 * (ev_hi - p0)) else (0.0 if inside else np.nan)
            row.update({f"rec_high_{tag}": rec_h, f"rec_half_{tag}": rec_f, f"bad_{tag}": 1.0 if inside else 0.0, f"buyout_{tag}": 0.0,
                        f"ret_{tag}": p_final / p0 - 1 if inside else np.nan,
                        f"min_ret_{tag}": min(p_final, later.min() if len(later) else p_final) / p0 - 1 if inside else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 규칙 검정 (해마다 앞으로 굴리기)

def rule_features(ev, rule):
    """규칙별 입력 행렬과 쓸 수 있는 행. 입력은 사건 주 시작 전에 알 수 있던 값뿐."""
    f = pd.DataFrame(index=ev.index)
    if rule in ("risk", "combined"):
        f["fr"], f["fr_top5"] = ev["fr"], (ev["fr_rank"] < 0.05).astype(float)
    if rule in ("quality", "combined"):
        f["q_pts"], f["roa"] = ev["q_pts"], ev["roa"].clip(-0.5, 0.5)
    if rule in ("lowvol", "combined"):
        f["logvol"] = np.log(ev["vol"])
    if rule in ("market", "combined"):
        f["market_fall"], f["mkt_dd"] = ev["market_fall"], ev["mkt_dd"]
    ok = f.notna().all(axis=1)
    return f, ok


def walk_forward(ev, rule, target, thr, min_train=CRITERIA["시험 학습 최소 사건 수"], years=None):
    """해마다: 시험 연도 1월 전에 결과(그 목표의 기간)가 끝난 사건으로만 학습 -> 그 해 사건 예측. 기준 확률 = 같은 학습 행의 평균.
    반환 DataFrame(idx, year, p_rule, p_base, y) (시험 행만)."""
    col, _, h = TARGETS[target]
    y_all = ev[col]
    f, ok = rule_features(ev, rule)
    end = ev["week"] + pd.Timedelta(weeks=h)
    base = (ev["thr"] == thr) & ok & y_all.notna()
    rows = []
    for Y in sorted(ev.loc[base, "year"].unique()) if years is None else years:
        tr = base & (end < pd.Timestamp(f"{Y}-01-01"))
        te = base & (ev["year"] == Y)
        if tr.sum() < min_train or te.sum() < 20 or y_all[tr].nunique() < 2 or y_all[tr].sum() < 10:
            continue
        mu, sd = f[tr].mean(), f[tr].std().replace(0, 1)
        w = fit_logit(((f[tr] - mu) / sd).to_numpy(), y_all[tr].to_numpy(), lam=5.0)
        p = predict_logit(w, ((f[te] - mu) / sd).to_numpy())
        rows.append(pd.DataFrame({"idx": ev.index[te], "year": Y, "p_rule": p, "p_base": float(y_all[tr].mean()), "y": y_all[te].to_numpy(), "month": ev.loc[te, "month"].to_numpy(), "n_train": int(tr.sum())}))
    return pd.concat(rows, ignore_index=True) if rows else None


def judge(r):
    c = CRITERIA
    ok = (r["Brier 상대 개선"] >= c["Brier 상대 개선(기준 확률 대비)"] and r["AUC"] >= c["AUC 이상"] and r["AUC>0.5 해 비율"] >= c["AUC 가 0.5 보다 큰 해 비율"]
          and r["홀름 p"] < c["홀름 보정 p 미만"] and c["보정 기울기 범위"][0] <= (r["보정 기울기"] if np.isfinite(r["보정 기울기"]) else 0) <= c["보정 기울기 범위"][1])
    return bool(ok)


def run_rule_tests(ev, B=1000, log=print):
    """5 규칙 x 2 목표 x 3 기준 = 30 칸. 홀름 보정은 30 칸 한 묶음."""
    cells, raw = {}, {}
    for thr in THRESHOLDS:
        for tg in TARGETS:
            for rule in RULES:
                key = f"{thr:.0%}|{tg}|{rule}"
                wf = walk_forward(ev, rule, tg, thr)
                if (wf is None or wf["y"].nunique() < 2) and rule == "risk":
                    cell = auc_only_cell(ev, tg, thr, B)
                    if cell:
                        cells[key] = cell
                        raw[key] = cell["p"]
                        continue
                if wf is None or wf["y"].nunique() < 2:
                    cells[key] = {"결과": "시험할 수 없음 (학습 사건 부족)"}
                    continue
                gain, ci, p, a, aci = boot_test(wf["p_rule"].to_numpy(), wf["p_base"].to_numpy(), wf["y"].to_numpy(), wf["month"], B=B)
                bb = brier(wf["p_base"], wf["y"])
                a0, b0 = calib_slope(wf["p_rule"], wf["y"])
                per = [auc(g["p_rule"], g["y"]) for _, g in wf.groupby("year") if g["y"].nunique() == 2 and len(g) >= 30]
                cells[key] = {"시험 사건": int(len(wf)), "시험 연도": sorted(int(v) for v in wf["year"].unique()), "실제 비율": float(wf["y"].mean()), "기준 확률 평균": float(wf["p_base"].mean()),
                              "예측 평균": float(wf["p_rule"].mean()), "Brier 규칙": brier(wf["p_rule"], wf["y"]), "Brier 기준": bb, "Brier 상대 개선": float((bb - brier(wf["p_rule"], wf["y"])) / bb),
                              "개선 95% 구간": ci, "AUC": a, "AUC 95% 구간": aci, "AUC>0.5 해 비율": float(np.mean([v > 0.5 for v in per])) if per else float("nan"), "연도별 AUC": [float(v) for v in per],
                              "보정 절편": a0, "보정 기울기": b0, "ECE": ece(wf["p_rule"], wf["y"]), "신뢰도표": reliability(wf["p_rule"], wf["y"]), "p": p}
                raw[key] = p
    hp = holm(raw)
    for k, v in hp.items():
        cells[k]["홀름 p"] = v
        cells[k]["가려낸다"] = judge(cells[k]) if "Brier 상대 개선" in cells[k] else False
    return cells


def auc_only_cell(ev, target, thr, B=1000):
    """실패 위험 점수는 점수표가 이미 해마다 앞으로 굴려 만든 값이라 따로 학습 없이 점수 자체(낮을수록 회복)의 순위 힘(AUC)만 잴 수 있다: 확률 보정은 시험 못 함.
    p = '순위 힘이 0.5 이하'일 가능성 (같은 달 묶음 부트스트랩)."""
    col, _, h = TARGETS[target]
    d = ev[(ev["thr"] == thr) & ev["fr"].notna() & ev[col].notna() & (ev["year"] >= FR_FIRST_YEAR)]
    if len(d) < 50 or d[col].nunique() < 2 or d[col].sum() < 8 or (1 - d[col]).sum() < 8:
        return None
    score, y = -d["fr"].to_numpy(), d[col].to_numpy()
    cl = d["month"].astype(str).to_numpy()
    uniq, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    aucs = np.empty(B)
    for b in range(B):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        aucs[b] = auc(score[idx], y[idx])
    a = auc(score, y)
    per = [auc(-g["fr"], g[col]) for _, g in d.groupby("year") if g[col].nunique() == 2 and len(g) >= 30]
    cell = {"방식": "AUC만 (점수 자체의 순위 힘; 확률은 만들지 않음)", "시험 사건": int(len(d)), "시험 연도": sorted(int(v) for v in d["year"].unique()), "실제 비율": float(y.mean()), "AUC": a,
            "AUC 95% 구간": [float(np.nanpercentile(aucs, 2.5)), float(np.nanpercentile(aucs, 97.5))], "AUC>0.5 해 비율": float(np.mean([v > 0.5 for v in per])) if per else float("nan"),
            "연도별 AUC": [float(v) for v in per], "p": max(float((aucs - a <= -(a - 0.5)).mean()), 1.0 / B)}
    return cell


def base_rate_by_year(ev, target, thr):
    """'지금까지의 평균 비율'을 그해 예측으로 쓰면 해마다 얼마나 빗나가나 (종목 화면에 기본 비율을 보여줄 때의 정직함)."""
    col, _, h = TARGETS[target]
    e = ev[(ev["thr"] == thr) & ev[col].notna()]
    end = e["week"] + pd.Timedelta(weeks=h)
    rows = []
    for Y in sorted(e["year"].unique()):
        tr = e[end < pd.Timestamp(f"{Y}-01-01")]
        te = e[e["year"] == Y]
        if len(tr) < 50 or len(te) < 10:
            continue
        rows.append({"연도": int(Y), "그때까지 평균": float(tr[col].mean()), "그해 실제": float(te[col].mean()), "차이": float(te[col].mean() - tr[col].mean()), "그해 사건": int(len(te)), "달 수": int(te["month"].nunique())})
    return rows


# ---------------------------------------------------------------- 실패 위험 등급 (그때 알 수 있던 점수)

def attach_failure_risk(W, ev, log=print):
    """drop_plus_failure_risk 의 점수 계산을 그대로 쓴다: 월말 격자에 특성을 붙이고, 해마다 그해 전에 결과가 끝난 행으로만 점수표를 다시 학습.
    낙오 종목 X 는 이 저장소가 공매도·내부자·재무를 모으지 않아 점수 없음 = '오늘 목록에 없다'는 미래 정보라서, X 는 점수가 없는 것으로 두고 규칙 검정에서 뺀다."""
    import drop_plus_failure_risk as dp
    import failure_panel as fpn
    ev = ev.copy()
    ev["fr"] = np.nan
    ev["fr_rank"] = np.nan
    ev["fr_band"] = "점수 없음"
    gf = CACHE / "dr_fr_grid.pkl"
    if gf.exists():
        grid = pd.read_pickle(gf)
    else:
        grid = dp.build_fr_grid(W)
        grid.to_pickle(gf)
    pf = CACHE / "fr_scoring_panel.pkl"
    panel = pd.read_pickle(pf) if pf.exists() else fpn.build_scoring_panel(verbose=False)
    if not pf.exists():
        panel.to_pickle(pf)
    for Y in sorted(ev["year"].unique()):
        if Y < FR_FIRST_YEAR:
            continue
        m = (ev["year"] == Y) & ev["kind"].isin(["S", "D"])
        if not m.any():
            continue
        A = ev.loc[m, ["week", "col", "kind"]]
        F = dp.attach_fr(A.reset_index(drop=True), grid, panel, Y, W.delist)
        F.index = A.index
        z = np.where(F["scored"], F["fr"], np.nan)
        ev.loc[m, "fr"] = z
        ev.loc[m, "fr_rank"] = np.where(F["scored"], F["rank"], np.nan)
        ev.loc[m, "fr_band"] = F["band"].to_numpy()
        log(f"실패 위험 {Y}: 사건 {int(m.sum())}, 점수 {int(F['scored'].sum())}, 학습 행 {int(F['tr_rows'].iloc[0])}, 학습 실패 {int(F['tr_fail'].iloc[0])}")
    return ev


def band_table(ev):
    out = {}
    e = ev[ev["year"] >= 2022]
    for thr in THRESHOLDS:
        d = e[e["thr"] == thr]
        out[f"{thr:.0%}"] = {b: summarize(g) for b, g in d.groupby("fr_band") if len(g) >= 10}
    return out


# ---------------------------------------------------------------- 실행

def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--no-fr", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    wf = CACHE / "dr_world.pkl"
    if wf.exists() and not a.refresh:
        W = pd.read_pickle(wf)
    else:
        W = build_world(a.refresh)
        pd.to_pickle(W, wf)
    print("세계:", W.close.shape, {k: sum(v == k for v in W.kind.values()) for k in "SXD"}, "폐지 가격 있음", W.n_priced, "없음(빠짐)", W.n_unpriced, flush=True)
    ef = CACHE / "dr_events.pkl"
    if ef.exists() and not a.refresh:
        ev = pd.read_pickle(ef)
    else:
        ev, _ = build_events(W)
        ev.to_pickle(ef)
    if not a.no_fr:
        fr_f = CACHE / "dr_events_fr.pkl"
        if fr_f.exists() and not a.refresh:
            ev = pd.read_pickle(fr_f)
        else:
            ev = attach_failure_risk(W, ev)
            ev.to_pickle(fr_f)
    else:
        ev["fr"], ev["fr_rank"], ev["fr_band"] = np.nan, np.nan, "점수 없음"
    res = {"설명": "52주 고점에서 30·50·70% 넘게 빠진 뒤 (research/drop_recovery.py)", "기준(사전)": CRITERIA,
           "세계": {"열": int(W.close.shape[1]), "종류별": {k: int(sum(v == k for v in W.kind.values())) for k in "SXD"}, "폐지 가격 있음(들어옴)": W.n_priced, "폐지 가격 없음(빠짐)": W.n_unpriced}}
    res["표"] = {}
    finals = load_final_values()
    res["마지막 값을 서류로 확인한 회사(주식 소각 등, 확신도 높음·보통)"] = len(finals)
    for thr in THRESHOLDS:
        e = ev[ev["thr"] == thr]
        t = group_tables(e)
        syn = synthetic_events(W, thr, finals=finals)
        conf = confirmed_events(W, thr, finals=finals)
        ec = pd.concat([e, conf], ignore_index=True)
        eb = pd.concat([e, syn], ignore_index=True)
        t["가격 없는 실패 종목을 사건으로 더한 경우"] = {"더한 사건": int(len(syn)), "전체": summarize(eb), "연도별": {str(k): summarize(g) for k, g in eb.groupby("year") if len(g) >= 15}}
        t["내부자 거래 가격으로 확인된 사건만 더한 경우"] = {"더한 사건": int(len(conf)), "더한 회사": int(conf["col"].nunique()) if len(conf) else 0, "전체": summarize(ec)}
        t["나쁜 폐지 사유별 비율"] = {"가격 있는 사건만": bad_by_reason(e), "내부자 거래 가격으로 확인된 사건 더함": bad_by_reason(ec), "가격 없는 실패 종목 모두 더함(가정)": bad_by_reason(eb)}
        first = e.sort_values("week").drop_duplicates("col")
        t["민감도: 종목마다 첫 사건만"] = summarize(first)
        res["표"][f"{thr:.0%}"] = t
    res["실패 위험 등급별(2022년 이후 사건)"] = band_table(ev) if not a.no_fr else {}
    res["규칙 검정"] = run_rule_tests(ev, B=a.boot)
    res["기본 비율 해마다 빗나감"] = {f"{thr:.0%}|{tg}": base_rate_by_year(ev, tg, thr) for thr in THRESHOLDS for tg in TARGETS}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("저장:", OUT)


if __name__ == "__main__":
    import drop_recovery as _self      # 직접 실행해도 World 가 drop_recovery.World 로 저장되게(캐시 pickle 용)
    _self.main()
