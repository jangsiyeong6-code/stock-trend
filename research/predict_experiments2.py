"""예측력 개선 실험 2차 — 더 많은 신호·목표·방법 (앱의 공식은 바꾸지 않는다).

1차(predict_experiments.py)와 같은 규칙: 결과가 2022-01-01 전에 끝난 주만으로 학습/선택, 2022 이후로만 채점,
모든 특성은 그 주 끝에 알 수 있는 값. 이번에 더한 것:
  A. 방향(SPY 대비 / 섹터 대비)을 10개 새 신호 묶음(로지스틱)과 그래디언트 부스팅(고정 설정)으로
  B. 순위 평가: 매주 전 종목을 신호로 줄 세워 rank IC 와 상위20%-하위20% 수익 차이 (1/4/12주)
  C. 큰 하락(4주 안에 -10%, 12주 안에 -20%) 확률
  D. 선택적 예측: 확신이 큰 경우만 예측할 때 적중률 vs 커버리지 (임계값은 2020~2021 검증구간에서만 고름)
  E. 검색 급증 신호(2022 이후 자료뿐이라 2024-01-01 분할)
    python research/predict_experiments2.py [--out research/results2.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import equity_history as eh  # noqa: E402
import predict_experiments as px  # noqa: E402

DATA = ROOT / "data"
SPLIT, TRAIN_START, HORIZONS = px.SPLIT, px.TRAIN_START, px.HORIZONS
VALID_START = pd.Timestamp("2020-01-01")       # 선택적 예측의 임계값 검증 구간 시작
SEARCH_SPLIT = pd.Timestamp("2024-01-01")
N_BOOT = 1000
TALLY = []                                     # 시도한 것들의 목록 (문서에 개수를 적는다)

BASE_FEATS = ["move", "mom", "high52", "volratio", "lvol", "mkt_up", "spy13", "small", "large"]
NEW_FEATS = ["beta", "ivol", "max4", "hvr", "gap", "low52", "ltr", "rsi", "ma_x", "boll", "smom", "mom_rel",
             "tom", "earn_now", "earn_next", "wks_since", "last_surp", "last_react"]
MONTHS = [f"m{i}" for i in range(2, 13)]
GROUPS = {
    "섹터 모멘텀": ["smom", "mom_rel"],
    "특이변동성·베타·MAX(4주 최대 상승)": ["ivol", "beta", "max4"],
    "거래량×수익률·갭": ["hvr", "gap"],
    "52주 저점 근접": ["low52"],
    "장기(3-5년) 반전": ["ltr"],
    "RSI(14주)": ["rsi", "rsi_hi", "rsi_lo"],
    "이동평균 교차(10/40주)": ["ma_x"],
    "볼린저 %b(20주)": ["boll"],
    "달력(월·월말)": ["tom"] + MONTHS,
    "실적(PEAD·시기)": ["earn_now", "earn_next", "wks_since", "last_surp", "last_react"],
}
ALL_GBM = BASE_FEATS + NEW_FEATS + ["month"]
RANK_SIGNALS = ["move", "mom", "high52", "volratio", "lvol", "beta", "ivol", "max4", "hvr", "gap", "low52", "ltr", "rsi",
                "ma_x", "boll", "smom", "mom_rel", "last_surp", "last_react"]


# ---------------------------------------------------------------- 특성

def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan)).fillna(np.inf)


def make_features2(close, openp, volume, spy, sector):
    """주 x 종목 특성 (전부 그 주 끝까지의 정보). sector = 종목 -> 섹터 Series."""
    feats, ret = px.make_features(close, volume, spy)
    sret = spy / spy.shift(1) - 1
    var_s = sret.rolling(52, min_periods=40).var()
    beta = ret.rolling(52, min_periods=40).cov(sret).div(var_s, axis=0)
    idio = (ret.rolling(52, min_periods=40).var() - beta ** 2 * var_s.to_numpy()[:, None]).clip(lower=1e-8)
    feats["beta"], feats["ivol"] = beta, np.log(np.sqrt(idio))
    feats["max4"] = ret.rolling(4, min_periods=3).max()
    feats["hvr"] = ret * feats["volratio"].clip(0, 3)
    feats["gap"] = openp / close.shift(1) - 1
    feats["low52"] = close / close.rolling(52, min_periods=40).min() - 1
    feats["ltr"] = close.shift(52) / close.shift(156) - 1
    feats["rsi"] = rsi(close)
    feats["ma_x"] = close.rolling(10, min_periods=8).mean() / close.rolling(40, min_periods=32).mean() - 1
    std20 = close.rolling(20, min_periods=16).std()
    feats["boll"] = (close - close.rolling(20, min_periods=16).mean()) / (2 * std20)
    sec = sector.reindex(close.columns)
    feats["smom"] = feats["mom"].T.groupby(sec).transform("mean").T
    feats["mom_rel"] = feats["mom"] - feats["smom"]
    return feats, ret


def calendar_columns(weeks):
    """주(일요일 시작)별 달력 특성. 금요일 기준 월말 5일·월초 3일이면 tom=1."""
    fri = pd.DatetimeIndex(weeks) + pd.Timedelta(days=5)
    out = {"tom": ((fri.day >= 26) | (fri.day <= 3)).astype(float), "month": fri.month.astype(float)}
    for i in range(2, 13):
        out[f"m{i}"] = (fri.month == i).astype(float)
    return pd.DataFrame(out, index=weeks)


def earnings_features(df, events):
    """직전 실적 반응(그 주 포함)과 다음 주 실적 예정 여부. df: week, ticker. events: ticker, evweek, surprise, react."""
    left = df[["week", "ticker"]].reset_index().sort_values("week")
    ev = events.sort_values("evweek")
    back = pd.merge_asof(left, ev.rename(columns={"evweek": "last_week"}), left_on="week", right_on="last_week",
                         by="ticker", direction="backward").set_index("index").sort_index()
    nxt = pd.merge_asof(left, ev[["ticker", "evweek"]].rename(columns={"evweek": "next_week"}), left_on="week",
                        right_on="next_week", by="ticker", direction="forward", allow_exact_matches=False)
    nxt = nxt.set_index("index").sort_index()
    since = ((back["week"] - back["last_week"]).dt.days / 7)
    return pd.DataFrame({"earn_now": (since == 0).astype(float), "wks_since": since.clip(upper=14).fillna(14),
                         "last_surp": back["surprise"].clip(-50, 50).fillna(0), "last_react": back["react"].fillna(0),
                         "earn_next": ((nxt["next_week"] - nxt["week"]).dt.days == 7).astype(float)}, index=back.index)


def load_earnings():
    e = pd.read_csv(DATA / "earnings_results.csv", encoding="utf-8-sig").dropna(subset=["reaction_date"])
    day = pd.to_datetime(e["reaction_date"])
    return pd.DataFrame({"ticker": e["symbol"], "evweek": day.dt.to_period("W-SAT").dt.start_time,
                         "surprise": e["surprise_pct"], "react": e["close_pct"]}).drop_duplicates(["ticker", "evweek"])


def forward_targets(close, spy, sector):
    """h주 뒤: 원수익 fret, SPY 대비 ex, 그 주 전체 중앙값 대비 xs, 섹터 평균 대비 sec. + 큰 하락 표시."""
    out = {}
    sec = sector.reindex(close.columns)
    for h in HORIZONS:
        fret = close.shift(-h) / close - 1
        out[f"fret{h}"] = fret
        out[f"ex{h}"] = fret.sub(spy.shift(-h) / spy - 1, axis=0)
        out[f"xs{h}"] = fret.sub(fret.median(axis=1), axis=0)
        out[f"sec{h}"] = fret - fret.T.groupby(sec).transform("mean").T
    for h, cut, name in ((4, -0.10, "tail4"), (12, -0.20, "tail12")):
        path = np.fmin.reduce([(close.shift(-k) / close - 1).to_numpy() for k in range(1, h + 1)])
        flag = (path <= cut).astype(float)
        flag[~np.isfinite(path) | ~np.isfinite((close.shift(-h)).to_numpy())] = np.nan
        out[name] = pd.DataFrame(flag, index=close.index, columns=close.columns)
    return out


def build_universe(profiles=None):
    """B = 모든 종목-주(2018~), A = 그 중 |그 주 변동| >= 3%."""
    frame = pd.read_csv(eh.WEEKLY, dtype={"symbol": str}, parse_dates=["session"])
    frame["week"] = frame["session"].dt.to_period("W-SAT").dt.start_time
    piv = lambda c: frame.pivot_table(index="week", columns="symbol", values=c, aggfunc="last")
    close, openp, volume = piv("close"), piv("open"), piv("volume")
    spy = pd.read_csv(DATA / "spy_weekly.csv", parse_dates=["session"])
    spy = spy.set_index(spy["session"].dt.to_period("W-SAT").dt.start_time)["close"]
    weeks = pd.date_range(close.index.min(), close.index.max(), freq="7D")
    close, openp, volume, spy = close.reindex(weeks), openp.reindex(weeks), volume.reindex(weeks), spy.reindex(weeks)
    profiles = eh.load_profiles() if profiles is None else profiles
    sector = pd.Series({s: p.sector or np.nan for s, p in profiles.items()})
    feats, _ = make_features2(close, openp, volume, spy, sector)
    cols = {k: v.stack(future_stack=True) for k, v in feats.items()}
    for k, v in forward_targets(close, spy, sector).items():
        cols[k] = v.stack(future_stack=True)
    df = pd.DataFrame(cols)
    df.index.names = ["week", "ticker"]
    df = df.reset_index()
    df = df[df["week"] >= TRAIN_START].dropna(subset=["move", "mom", "high52", "volratio", "lvol", "mkt_up", "spy13"])
    df = df.reset_index(drop=True)
    band = {s: p.size for s, p in profiles.items()}
    df["small"] = (df["ticker"].map(band) == "소형").astype(float)
    df["large"] = (df["ticker"].map(band) == "대형").astype(float)
    df["rsi_hi"], df["rsi_lo"] = (df["rsi"] > 70).astype(float), (df["rsi"] < 30).astype(float)
    df = df.join(calendar_columns(pd.DatetimeIndex(sorted(df["week"].unique()))), on="week")
    df = df.join(earnings_features(df, load_earnings()))
    return df


# ---------------------------------------------------------------- 통계 도우미

def week_ci(weeks, a, b=None, n_boot=N_BOOT, seed=0):
    """행별 값 a(-b)의 평균 차이에 대한 주 단위 부트스트랩 95% 구간."""
    codes, _ = pd.factorize(weeks)
    k = codes.max() + 1
    v = a if b is None else a - b
    s = np.bincount(codes, weights=v, minlength=k)
    n = np.bincount(codes, minlength=k).astype(float)
    idx = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    est = s[idx].sum(1) / n[idx].sum(1)
    return tuple(map(float, np.percentile(est, [2.5, 97.5])))


def auc(p, y):
    """순위 합 방식의 AUC."""
    r = pd.Series(p).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y > 0.5].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def make_gbm():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=500,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def compare(train, test, ycol, feats, kind, h, tally_name):
    """모델 하나를 기준선과 같은 시험 행에서 비교. kind = 'logit' | 'gbm'. y = ycol > 0 (tail* 는 이미 0/1)."""
    tr = train.dropna(subset=feats) if kind == "logit" else train
    te = test.dropna(subset=feats) if kind == "logit" else test
    ytr, yte = tr[ycol].to_numpy(float), te[ycol].to_numpy(float)
    if not ycol.startswith("tail"):
        ytr, yte = (ytr > 0).astype(float), (yte > 0).astype(float)
    if len(tr) < 2000 or len(te) < 2000:
        return None
    base = float(ytr.mean())
    pb = np.full(len(yte), base)
    if kind == "logit":
        p = px.predict_logit(px.fit_logit(tr[feats].to_numpy(float), ytr), te[feats].to_numpy(float))
    else:
        p = make_gbm().fit(tr[feats].to_numpy(float), ytr).predict_proba(te[feats].to_numpy(float))[:, 1]
    TALLY.append(tally_name)
    wk = te["week"].to_numpy()
    sm, sb = px.score(p, yte), px.score(pb, yte, base_pick=base > 0.5)
    brier = (p - yte) ** 2 - (pb - yte) ** 2
    out = {"이름": tally_name, "h": h, "목표": ycol, "건수": int(len(te)), "시험 비율": float(yte.mean()),
           "기준선 적중": sb["hit"], "기준선 Brier": sb["brier"], "모델 적중": sm["hit"], "모델 Brier": sm["brier"],
           "Brier 차이": float(brier.mean()), "Brier 구간": week_ci(wk, brier), "AUC": auc(p, yte)}
    if ycol.startswith("tail"):
        edges = (0, 0.1, 0.2, 0.3, 1.0001)
        out["보정"] = px.calibration(p, yte, edges=edges)
        band = np.where(te["small"].to_numpy() > 0, "소형", np.where(te["large"].to_numpy() > 0, "대형", "중형"))
        out["구간별"] = [{"구간": b, "건수": int((band == b).sum()), "시험 비율": float(yte[band == b].mean()),
                       "모델 Brier": float(((p - yte) ** 2)[band == b].mean()),
                       "기준선 Brier": float(((pb - yte) ** 2)[band == b].mean())} for b in px.BANDS if (band == b).any()]
    else:
        hitd = ((p > 0.5) == (yte > 0.5)).astype(float) - ((pb > 0.5) == (yte > 0.5))
        out["적중 차이"], out["적중 구간"] = float(hitd.mean()), week_ci(wk, hitd.astype(float))
    return out


# ---------------------------------------------------------------- B. 순위 평가

def weekly_rank_ic(d, score, y):
    """주마다 점수와 결과의 Spearman 상관. 값이 없는 행은 뺀다."""
    r = d[["week", score, y]].dropna()
    rk = r.groupby("week")[[score, y]].rank()
    rk["week"] = r["week"].to_numpy()
    xs = rk[score] - rk.groupby("week")[score].transform("mean")
    ys = rk[y] - rk.groupby("week")[y].transform("mean")
    g = pd.DataFrame({"week": rk["week"], "xy": xs * ys, "xx": xs ** 2, "yy": ys ** 2}).groupby("week").sum()
    return (g["xy"] / np.sqrt(g["xx"] * g["yy"])).dropna()


def quintile_spread(d, score, y, q=0.2):
    """주마다 점수 상위 20% 평균 결과 - 하위 20% 평균 결과."""
    r = d[["week", score, y]].dropna()
    pct = r.groupby("week")[score].rank(pct=True)
    top = r[pct > 1 - q].groupby("week")[y].mean()
    bot = r[pct <= q].groupby("week")[y].mean()
    return (top - bot).dropna()


def series_stats(s, step, n_boot=2000, seed=0):
    """주별 값 s 를 step 주 간격으로 겹치지 않게 뽑아 평균·95% 구간·t."""
    v = s.iloc[::step].to_numpy()
    if len(v) < 8:
        return None
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    se = v.std(ddof=1) / np.sqrt(len(v))
    return {"평균": float(v.mean()), "구간": tuple(map(float, np.percentile(boots, [2.5, 97.5]))),
            "t": float(v.mean() / se) if se > 0 else np.nan, "주 수": int(len(v))}


def run_ranking(B, h):
    """신호별로 (학습에서 정한 방향으로) 2022+ 순위 IC·상하위 20% 차이. 신호 = 단일 특성 + 로지스틱·GBM 점수."""
    y = f"fret{h}"
    train, test = px.split_xy(B, None, h)
    train, test = train.copy(), test.copy()
    # 종합 점수 (학습은 xs>0 인지 맞히기)
    combo = ["mkt_up", "mom", "move", "high52", "volratio", "lvol", "beta", "ivol", "max4", "low52", "ma_x", "smom"]
    full_tr = train.dropna(subset=[f"xs{h}"])
    m = px.fit_logit(full_tr[combo].fillna(0).to_numpy(float), (full_tr[f"xs{h}"] > 0).to_numpy(float))
    test["종합로지스틱"] = px.predict_logit(m, test[combo].fillna(0).to_numpy(float))
    train["종합로지스틱"] = px.predict_logit(m, train[combo].fillna(0).to_numpy(float))
    g = make_gbm().fit(full_tr[ALL_GBM].to_numpy(float), (full_tr[f"xs{h}"] > 0).to_numpy(float))
    test["GBM"] = g.predict_proba(test[ALL_GBM].to_numpy(float))[:, 1]
    train["GBM"] = g.predict_proba(train[ALL_GBM].to_numpy(float))[:, 1]       # (학습 안의 IC: 방향 확인용일 뿐)
    rows = []
    for s in RANK_SIGNALS + ["종합로지스틱", "GBM"]:
        ic_tr = weekly_rank_ic(train, s, y)
        sign = 1.0 if ic_tr.mean() >= 0 else -1.0
        test["_s"] = sign * test[s]
        ic = series_stats(weekly_rank_ic(test, "_s", y), h)
        sp = series_stats(quintile_spread(test, "_s", y), h)
        TALLY.append(f"순위:{s}:{h}주")
        if ic and sp:
            rows.append({"신호": s, "방향(학습)": "+" if sign > 0 else "-", "학습 IC": float(ic_tr.mean()),
                         "IC": ic["평균"], "IC 구간": ic["구간"], "IC t": ic["t"], "상하위 차이": sp["평균"],
                         "차이 구간": sp["구간"], "차이 t": sp["t"], "주 수": ic["주 수"]})
    return {"h": h, "rows": rows}


# ---------------------------------------------------------------- D. 선택적 예측

def choose_coverage(rows, min_gap=0.01):
    """검증 구간(2020~2021)에서 적중이 기준선보다 min_gap 이상 높은 커버리지 중 격차가 가장 큰 것. 없으면 None."""
    gaps = [r["검증 적중"] - r["검증 기준선 적중"] for r in rows]
    best = int(np.argmax(gaps))
    return rows[best]["커버리지(검증)"] if gaps[best] >= min_gap else None


def run_selective(A, h, ycol, coverages=(0.5, 0.2, 0.1, 0.05)):
    """GBM 확률 p 에서 '학습 비율 대비 얼마나 확신하는가' |p-base| 가 큰 경우만 예측.
    임계값은 (2018~2019 학습 -> 2020~2021 검증)에서만 정하고, 2022+ 에서 한 번만 채점한다."""
    train_all, test = px.split_xy(A, None, h)
    train_all = train_all.dropna(subset=[ycol])
    early = train_all[train_all["week"] + pd.Timedelta(days=7 * h) < VALID_START]
    valid = train_all[train_all["week"] >= VALID_START]
    if len(early) < 5000 or len(valid) < 5000:
        return None
    def fit(d):
        y = (d[ycol] > 0).to_numpy(float)
        return make_gbm().fit(d[ALL_GBM].to_numpy(float), y), float(y.mean())
    g1, b1 = fit(early)
    pv = g1.predict_proba(valid[ALL_GBM].to_numpy(float))[:, 1]
    yv = (valid[ycol] > 0).to_numpy(float)
    conf_v = np.abs(pv - b1)
    g2, b2 = fit(train_all)
    pt = g2.predict_proba(test[ALL_GBM].to_numpy(float))[:, 1]
    yt = (test[ycol] > 0).to_numpy(float)
    conf_t, wk = np.abs(pt - b2), test["week"].to_numpy()
    rows = []
    for c in coverages:
        thr = float(np.quantile(conf_v, 1 - c))
        mv = conf_v >= thr
        mt = conf_t >= thr
        hit_v = float(((pv[mv] > b1) == (yv[mv] > 0.5)).mean())
        base_v = float(((b1 > 0.5) == (yv[mv] > 0.5)).mean())
        hit_t = ((pt[mt] > b2) == (yt[mt] > 0.5)).astype(float)
        base_t = ((b2 > 0.5) == (yt[mt] > 0.5)).astype(float)
        rows.append({"커버리지(검증)": c, "임계값": thr, "검증 적중": hit_v, "검증 기준선 적중": base_v,
                     "시험 커버리지": float(mt.mean()), "시험 건수": int(mt.sum()),
                     "시험 적중": float(hit_t.mean()) if mt.any() else None,
                     "시험 기준선 적중": float(base_t.mean()) if mt.any() else None,
                     "차이 구간": week_ci(wk[mt], hit_t, base_t) if mt.sum() > 500 else None})
    TALLY.append(f"선택적:{ycol}")
    return {"h": h, "목표": ycol, "rows": rows, "선택": choose_coverage(rows)}


# ---------------------------------------------------------------- E. 검색 급증

def run_search(A, h):
    frames = []
    for name in ("new_spikes_v5", "new_spikes_v4", "new_spikes_v3"):
        d = pd.read_csv(DATA / f"{name}.csv", encoding="utf-8-sig")
        frames.append(pd.DataFrame({"ticker": d["종목"], "week": pd.to_datetime(d["급증한 주"]),
                                    "sratio": np.log(d["검색량"] / d["기준선"].clip(lower=1))}))
    s = pd.concat(frames).drop_duplicates(["ticker", "week"])
    d = A.merge(s, on=["ticker", "week"])
    d = d.dropna(subset=[f"ex{h}"])
    end = d["week"] + pd.Timedelta(days=7 * h)
    return compare(d[end < SEARCH_SPLIT], d[d["week"] >= SEARCH_SPLIT], f"ex{h}", ["sratio"], "logit", h, f"검색급증:{h}주")


# ---------------------------------------------------------------- 실행

def run_all():
    B = build_universe()
    A = B[B["move"].abs() >= px.MIN_MOVE].reset_index(drop=True)
    res = {"universe_all": int(len(B)), "universe_spike": int(len(A)), "direction": [], "tail": [], "ranking": [],
           "selective": [], "search": []}
    for h in HORIZONS:
        for target in ("ex", "sec"):
            y = f"{target}{h}"
            train, test = px.split_xy(A.dropna(subset=[y]), None, h)
            for name, feats in GROUPS.items():
                r = compare(train, test, y, feats, "logit", h, f"{name}|{y}")
                if r:
                    res["direction"].append(r)
            r = compare(train, test, y, ALL_GBM, "gbm", h, f"GBM|{y}")
            if r:
                res["direction"].append(r)
    for y, h in (("tail4", 4), ("tail12", 12)):
        train, test = px.split_xy(A.dropna(subset=[y]), None, h)
        sets = {"변동성만": (["lvol"], "logit"), "변동성+특이변동성·베타·MAX·52주저점·모멘텀": (["lvol", "ivol", "beta", "max4", "low52", "mom"], "logit"),
                "GBM": (ALL_GBM, "gbm")}
        for name, (f, k) in sets.items():
            r = compare(train, test, y, f, k, h, f"{name}|{y}")
            if r:
                res["tail"].append(r)
    for h in HORIZONS:
        res["ranking"].append(run_ranking(B, h))
    for h in HORIZONS:
        for y in (f"ex{h}", f"sec{h}"):
            r = run_selective(A, h, y)
            if r:
                res["selective"].append(r)
    for h in (1, 4):
        r = run_search(A, h)
        if r:
            res["search"].append(r)
    res["tally"] = len(TALLY)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "research" / "results2.json"))
    a = ap.parse_args()
    out = run_all()
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; tried", out["tally"], "comparisons")
