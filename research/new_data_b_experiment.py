"""새 자료 B(공매도 · 내부자 거래 · 기관 보유)가 예측을 좋게 하는가? — 앱의 공식은 바꾸지 않고 연구만 한다.

비교 대상 (이미 main 에 있는 연구와 같은 틀):
  * 큰 하락 확률 4개(1주 -5% / 1개월 -10% / 12주 -20% / 6개월 -20%): drop_model.py 의 '2단계 모델'(1단계 시장 확률 -> 2단계 종목 로지스틱).
  * 오를 확률 3개(1개월 / 6개월 / 1년 뒤 종가가 지금보다 높은가): 같은 종목·시장 특성의 로지스틱.
  각각에 새 특성 묶음을 더한 모델과 '같은 행'에서 비교한다 (새 특성이 있는 행만 남겨 두 모델이 같은 행으로 학습·시험).
규칙: 2022-01-01 전에 결과가 끝난 행으로만 학습, 2022+ 로 시험 (research/predict_experiments*.py 와 같은 분할).
      새 특성은 전부 '공개 가능 시점'(collect_short_insider_13f.py) 기준이고, 그 주 끝에서 알 수 있는 것만 쓴다 (일별 공매도 거래량은 한 주 늦춰 쓴다).
      비교는 전부 센다(변형 x 목표). p 는 h주 덩어리 군집 단측 t 검정(Brier 차이), 본페로니로 비교 수만큼 곱한다. 아무것도 안 좋아지면 그렇게 쓴다.
한계: 가격 자료(data/weekly_prices.csv.gz)가 2016-12 부터라 특성이 만들어지는 학습 구간은 2018~2021(길어야 4년)이고, FINRA 공매도 무료 이력도 2018 에 시작한다.
      종목은 지금 가격 표에 있는 것들(생존 편향). 1년 목표는 학습 행이 2018~2020 시작뿐이다.

    python research/new_data_b_experiment.py            # 결과: research/results_new_data_b.json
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
import drop_model as dm  # noqa: E402
import equity_history as eh  # noqa: E402
import predict_experiments3 as p3  # noqa: E402
import predict_experiments4 as p4  # noqa: E402
import predict_experiments5 as p5  # noqa: E402
import predict_experiments6 as p6  # noqa: E402
import collect_short_insider_13f as cs  # noqa: E402

DATA = ROOT / "data"
CACHE = HERE / "cache" / "b"
OUT = HERE / "results_new_data_b.json"
SPLIT = pd.Timestamp("2022-01-01")
TRAIN_START = pd.Timestamp("2018-01-01")          # 공매도 무료 이력의 시작 (학습 행의 시작을 같게)
DROP = {1: -0.05, 4: -0.10, 12: -0.20, 26: -0.20}
MKT_CUT = {1: -0.03, 4: -0.06, 12: -0.10, 26: -0.12}
UP_H = (4, 26, 52)
MIN_MOVE = eh.MIN_MOVE
STOCK_COLS = dm.STOCK_FEATURES
MKT_COLS = dm.MARKET_FEATURES_NO_CREDIT            # 신용 스프레드(FRED)는 쓰지 않는다 (앱도 못 받으면 같은 모델로 계산)
STALE_WEEKS = {"si": 6, "f13": 60, "shares": 80}

GROUPS = {
    "공매도 잔고": ["si_pct", "si_dtc", "si_chg"],
    "공매도 거래량": ["sv4", "sv_dev"],
    "공매도 전체": ["si_pct", "si_dtc", "si_chg", "sv4", "sv_dev"],
    "내부자 거래": ["ins_nb30", "ins_cluster", "ins_net13", "ins_ns13"],
    "기관 보유(13F)": ["inst_holders", "inst_chg", "inst_pct"],
    "전부": ["si_pct", "si_dtc", "si_chg", "sv4", "sv_dev", "ins_nb30", "ins_cluster", "ins_net13", "ins_ns13",
             "inst_holders", "inst_chg", "inst_pct"],
}
PRIOR_COMPARISONS = 0          # 이 자료 묶음의 연구가 처음이므로 0 (1~9차 연구는 다른 자료·다른 질문이라 합치지 않는다)


# ---------------------------------------------------------------- 가격·시장 자료

def yf_daily(sym, name):
    f = CACHE / f"{name}.csv"
    if not f.exists():
        import yfinance as yf
        d = yf.download(sym, start="1999-01-01", auto_adjust=True, progress=False)
        c = d["Close"]
        c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
        CACHE.mkdir(parents=True, exist_ok=True)
        c.dropna().rename("close").to_csv(f)
    s = pd.read_csv(f, index_col=0, parse_dates=True)["close"]
    return s.sort_index()


def weekly_matrix():
    w = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol", "session", "close"], dtype={"symbol": str}, parse_dates=["session"])
    w["week"] = w["session"].dt.to_period("W-SAT").dt.start_time
    close = w.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
    return close.reindex(pd.date_range(close.index.min(), close.index.max(), freq="7D"))


def fwd_min(cw, h):
    """다음 h주 주간 종가의 최저 / 지금 종가 - 1 (h주가 다 지나지 않았으면 NaN)."""
    fut = pd.concat([cw.shift(-k) for k in range(1, h + 1)], keys=range(h)).groupby(level=1).min()
    full = cw.shift(-h).notna()
    return (fut.reindex(cw.index) / cw - 1).where(full)


def stock_frame(cw, spy):
    """drop_model.stock_features 와 같은 정의를 행렬로 (모든 종목 한 번에)."""
    ret = cw / cw.shift(1) - 1
    sret = spy / spy.shift(1) - 1
    var_s = sret.rolling(52, min_periods=40).var()
    beta = ret.rolling(52, min_periods=40).cov(sret).div(var_s, axis=0)
    idio = (ret.rolling(52, min_periods=40).var() - beta ** 2 * var_s.to_numpy()[:, None]).clip(lower=1e-8)
    return {"move": ret, "lvol": np.log(ret.rolling(26, min_periods=20).std().clip(lower=1e-4)), "beta": beta,
            "ivol": np.log(np.sqrt(idio)), "max4": ret.rolling(4, min_periods=3).max(),
            "low52": cw / cw.rolling(52, min_periods=40).min() - 1, "mom": cw.shift(4) / cw.shift(52) - 1}


def market_probability(mk, h):
    """1단계: 시장(SPY)이 h주 안에 MKT_CUT[h] 넘게 빠질 확률. 2022 전에 결과가 끝난 주로만 맞춘다(drop_model.fit_logit, 앱과 같은 방식)."""
    spy_w = mk["spy"]
    y = (fwd_min(spy_w.to_frame("s"), h)["s"] <= MKT_CUT[h]).astype(float).where(fwd_min(spy_w.to_frame("s"), h)["s"].notna())
    X = mk[MKT_COLS]
    ok = X.notna().all(axis=1) & y.notna() & (X.index + pd.Timedelta(days=7 * h) < SPLIT)
    m = dm.fit_logit(X[ok].to_numpy(float), y[ok].to_numpy(float), lam=10.0)
    okx = X.notna().all(axis=1)
    p = pd.Series(np.nan, index=X.index)
    p[okx] = dm.predict_logit(m, X[okx].to_numpy(float))
    return p


# ---------------------------------------------------------------- 새 특성 (공개 가능 시점 기준, 행렬 = 주 x 종목)

def asof_by_week(table, value_cols, avail_col, weeks, stale_weeks):
    """종목별로 '그 주 끝에서 알 수 있는 가장 최근 값'을 주 x 종목 행렬로. avail 이 속한 주부터 쓸 수 있다. stale_weeks 보다 오래된 값은 버린다."""
    t = table[["ticker", avail_col, *value_cols]].copy()
    t["wk"] = pd.to_datetime(t[avail_col]).dt.to_period("W-SAT").dt.start_time
    t = t.sort_values("wk").drop_duplicates(["ticker", "wk"], keep="last")
    out = {}
    for c in value_cols:
        m = t.pivot(index="wk", columns="ticker", values=c)
        idx = weeks.union(m.index)
        m = m.reindex(idx)
        day = idx.to_numpy().astype("datetime64[D]").astype("int64").astype(float)[:, None]
        seen_day = pd.DataFrame(np.where(m.notna().to_numpy(), day, np.nan), index=idx, columns=m.columns).ffill()
        age = day - seen_day.to_numpy()
        out[c] = m.ffill().mask(age > 7 * stale_weeks).reindex(weeks)
    return out


def new_features(weeks, tickers):
    """주 x 종목 행렬들의 dict. 파일이 없으면 그 묶음은 건너뛴다."""
    F = {}
    shares = pd.read_csv(DATA / "shares_outstanding.csv.gz", parse_dates=["avail"])
    sh = asof_by_week(shares, ["shares"], "avail", weeks, STALE_WEEKS["shares"])["shares"]
    si = cs.read_yearly("short_interest", parse_dates=["settle", "avail"])
    if len(si):
        si["chg"] = (si["short"] / si["prev_short"].replace(0, np.nan) - 1).clip(-1, 3)
        a = asof_by_week(si, ["short", "dtc", "chg"], "avail", weeks, STALE_WEEKS["si"])
        F["si_pct"] = np.log1p((a["short"] / sh).clip(0, 2) * 100)         # % 단위, 로그
        F["si_dtc"] = np.log1p(a["dtc"].clip(0, 100))
        F["si_chg"] = a["chg"]
    sv = cs.read_yearly("short_volume_weekly", parse_dates=["week"])
    if len(sv):
        sv["short_k"] = sv["short_ratio"] * sv["total_k"]
        s = sv.pivot(index="week", columns="ticker", values="short_k").reindex(weeks)
        t = sv.pivot(index="week", columns="ticker", values="total_k").reindex(weeks)
        r4 = s.rolling(4, min_periods=3).sum() / t.rolling(4, min_periods=3).sum()
        r26 = s.rolling(26, min_periods=13).sum() / t.rolling(26, min_periods=13).sum()
        F["sv4"] = r4.shift(1)                                                # 한 주 늦춰 쓴다
        F["sv_dev"] = (r4 - r26).shift(1)
    f = DATA / "insider_weekly.csv.gz"
    if f.exists():
        ins = pd.read_csv(f, parse_dates=["week"])
        piv = lambda c: ins.pivot_table(index="week", columns="ticker", values=c, aggfunc="sum").reindex(weeks).fillna(0)   # noqa: E731
        F["ins_nb30"] = np.log1p(piv("nb30"))
        F["ins_cluster"] = piv("cluster").clip(0, 1)
        net = piv("net_value").rolling(13, min_periods=1).sum()
        F["ins_net13"] = np.sign(net) * np.log1p(net.abs())
        F["ins_ns13"] = np.log1p(piv("ns").rolling(13, min_periods=1).sum())
        late = weeks > ins["week"].max() + pd.Timedelta(days=28)        # SEC 분기 자료가 아직 없는 최근 주는 '거래 없음(0)'이 아니라 '모름'
        for k in ("ins_nb30", "ins_cluster", "ins_net13", "ins_ns13"):
            F[k] = F[k].mask(pd.Series(late, index=weeks), axis=0)
    f = DATA / "inst13f_quarterly.csv.gz"
    if f.exists():
        q = pd.read_csv(f, parse_dates=["period", "avail"])
        a = asof_by_week(q, ["holders", "shares", "holders_chg"], "avail", weeks, STALE_WEEKS["f13"])
        F["inst_holders"] = np.log1p(a["holders"])
        base = a["holders"] - a["holders_chg"]
        F["inst_chg"] = (a["holders_chg"] / base.replace(0, np.nan)).clip(-1, 1)
        F["inst_pct"] = (a["shares"] / sh).clip(0, 1.5)
    return {k: v.reindex(columns=tickers) for k, v in F.items()}


# ---------------------------------------------------------------- 패널

def build_panel():
    cw = weekly_matrix()
    weeks = cw.index
    spy_d, vix_d = yf_daily("SPY", "spy_d"), yf_daily("^VIX", "vix_d")
    mk = dm.market_features(spy_d, vix_d, None)
    mk["spy"] = dm.weekly_close(spy_d)
    mk = mk.reindex(pd.date_range(mk.index.min(), weeks.max(), freq="7D"))
    spy = mk["spy"].reindex(weeks)
    feats = stock_frame(cw, spy)
    cols = {k: v.stack(future_stack=True) for k, v in feats.items()}
    for h, cut in DROP.items():
        mn = fwd_min(cw, h)
        cols[f"drop{h}"] = (mn <= cut).astype(float).where(mn.notna()).stack(future_stack=True)
    for h in UP_H:
        r = cw.shift(-h) / cw - 1
        cols[f"up{h}"] = (r > 0).astype(float).where(r.notna()).stack(future_stack=True)
    nf = new_features(weeks, list(cw.columns))
    for k, v in nf.items():
        cols[k] = v.stack(future_stack=True)
    A = pd.DataFrame(cols)
    A.index.names = ["week", "ticker"]
    A = A.reset_index()
    A = A[(A["move"].abs() >= MIN_MOVE) & (A["week"] >= TRAIN_START)]
    A = A.dropna(subset=STOCK_COLS).reset_index(drop=True)
    for c in MKT_COLS:
        A[c] = A["week"].map(mk[c])
    for h in DROP:
        A[f"pm{h}"] = A["week"].map(market_probability(mk, h))
    return A


# ---------------------------------------------------------------- 모델·평가

def design(A, h, kind, extra):
    """kind='drop' 이면 2단계 입력(drop_model.stock_matrix) + 추가 특성, 'up' 이면 종목·시장 특성 + 추가 특성."""
    if kind == "drop":
        lp = dm.logit(A[f"pm{h}"].to_numpy(float))
        X = dm.stock_matrix(lp, {c: A[c].to_numpy(float) for c in STOCK_COLS})
    else:
        X = A[STOCK_COLS + MKT_COLS].to_numpy(float)
    if extra:
        X = np.column_stack([X, A[extra].to_numpy(float)])
    return X


def loss_metrics(p, y, years):
    per = {int(yr): float(p5.ece(p[years == yr], y[years == yr])) for yr in sorted(set(years)) if (years == yr).sum() > 300}
    return {"건수": int(len(y)), "Brier": float(np.mean((p - y) ** 2)), "AUC": float(p6.auc(p, y)), "ECE": float(p5.ece(p, y)),
            "연도별 ECE": per, "최악 연도 ECE": max(per.values()) if per else None, "예측 평균": float(p.mean()), "실제": float(y.mean())}


def run_one(A, kind, h, name, extra, tally):
    ycol = f"drop{h}" if kind == "drop" else f"up{h}"
    need = [ycol, *extra] + ([f"pm{h}"] if kind == "drop" else MKT_COLS)
    R = A.dropna(subset=need).reset_index(drop=True)
    R = R[np.isfinite(R[need].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    end = R["week"] + pd.to_timedelta(7 * h, unit="D")
    tr, te = (end <= SPLIT).to_numpy(), (R["week"] >= SPLIT).to_numpy()
    if tr.sum() < 3000 or te.sum() < 3000:
        return {"변형": name, "목표": f"{kind}{h}", "건수": {"학습": int(tr.sum()), "시험": int(te.sum())}, "계산": "표본 부족"}
    y = R[ycol].to_numpy(float)
    Xb, Xn = design(R, h, kind, []), design(R, h, kind, extra)
    fits = {}
    for key, X in (("기준", Xb), ("새 특성", Xn)):
        m = dm.fit_logit(X[tr], y[tr], lam=1.0)
        fits[key] = dm.predict_logit(m, X[te])
    yt, yrs, wk = y[te], R["week"][te].dt.year.to_numpy(), R["week"][te]
    base = float(y[tr].mean())
    res = {"변형": name, "목표": f"{kind}{h}", "건수": {"학습": int(tr.sum()), "시험": int(te.sum())},
           "학습 기간": [str(R["week"][tr].min().date()), str(R["week"][tr].max().date())],
           "기준비율": base, "기준(새 특성 없음)": loss_metrics(fits["기준"], yt, yrs), "새 특성 있음": loss_metrics(fits["새 특성"], yt, yrs)}
    diff = (fits["새 특성"] - yt) ** 2 - (fits["기준"] - yt) ** 2          # 음수 = 개선
    m_, se, g, p = p4.t_p_better(p3.block_ids(wk, h), diff)
    res["Brier 차이(새-기준)"] = float(m_)
    res["p(개선)"] = float(p)
    res["AUC 차이"] = res["새 특성 있음"]["AUC"] - res["기준(새 특성 없음)"]["AUC"]
    res["ECE 차이"] = res["새 특성 있음"]["ECE"] - res["기준(새 특성 없음)"]["ECE"]
    tally.append((kind, h, name))
    return res


def coverage():
    """data/ 의 새 표마다 종목 수·기간·행 수 (결과 JSON 과 문서에 그대로 옮긴다)."""
    spec = {"short_interest": ("settle", "공매도 잔고(FINRA 격주)"), "short_volume_weekly": ("week", "공매도 거래량(FINRA 일별->주별)"),
            "insider_weekly.csv.gz": ("week", "내부자 거래(Form 4)"), "inst13f_quarterly.csv.gz": ("period", "기관 보유(13F)"),
            "shares_outstanding.csv.gz": ("cover_date", "발행주식수(SEC)")}
    out = {}
    for f, (col, label) in spec.items():
        if f.endswith(".gz"):
            p = DATA / f
            if not p.exists():
                continue
            d, mb = pd.read_csv(p, parse_dates=[col]), p.stat().st_size / 1e6
        else:
            d = cs.read_yearly(f, parse_dates=[col])
            if d.empty:
                continue
            mb = sum(x.stat().st_size for x in DATA.glob(f"{f}_*.csv.gz")) / 1e6
        out[f] = {"설명": label, "행": int(len(d)), "종목": int(d["ticker"].nunique()), "처음": str(d[col].min().date()),
                  "마지막": str(d[col].max().date()), "연도": sorted(d[col].dt.year.unique().tolist()), "MB": round(mb, 1)}
    return out


def run_all(path=OUT):
    A = build_panel()
    avail = {g: all(c in A.columns for c in cols) for g, cols in GROUPS.items()}
    results, tally = [], []
    targets = [("drop", h) for h in DROP] + [("up", h) for h in UP_H]
    reference = [run_one(A, kind, h, "기준 전체 표본(새 특성 없음)", [], []) for kind, h in targets]       # 참고: 비교 수에 넣지 않음
    for g, cols in GROUPS.items():
        if not avail[g]:
            continue
        for kind, h in targets:
            results.append(run_one(A, kind, h, g, cols, tally))
            r = results[-1]
            if "p(개선)" in r:
                print(f"{g:10s} {kind}{h:<3d} Brier {r['기준(새 특성 없음)']['Brier']:.5f} -> {r['새 특성 있음']['Brier']:.5f}  "
                      f"AUC {r['기준(새 특성 없음)']['AUC']:.3f} -> {r['새 특성 있음']['AUC']:.3f}  p {r['p(개선)']:.3f}", flush=True)
    n = len(tally)
    for r in results:
        if "p(개선)" in r:
            r["p 본페로니"] = min(1.0, r["p(개선)"] * n)
    cover = {c: float(A[c].notna().mean()) for c in sorted({c for cols in GROUPS.values() for c in cols} & set(A.columns))}
    out = {"설명": __doc__.split("\n")[0], "분할": f"학습 = 결과가 {SPLIT.date()} 전에 끝난 행, 시험 = {SPLIT.date()}+ 시작 행", "비교 수": n,
           "본페로니 기준 p": 0.05 / max(n, 1), "특성 채워진 비율(패널 전체)": cover, "기준 전체 표본": reference, "자료 범위": coverage(), "패널 행": int(len(A)), "결과": results}
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    run_all(ap.parse_args().out)
