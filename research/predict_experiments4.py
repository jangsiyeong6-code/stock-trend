"""예측력 개선 실험 4차 — 기간을 1주가 아니라 1개월(4주)·6개월(26주)·1년(52주)로.

규칙은 1~3차와 같다: 결과가 2022-01-01 전에 끝난 행으로만 학습, 2022+ 시작 행으로만 채점(결과가 이미 끝난 것만),
특성은 그 주 끝에 알 수 있는 값만. 기간이 길수록 겹치는 창이 많아 '독립된 기간 수'가 적다 — 오차는 h주씩 묶은 군집으로
계산하고(t 분포, 자유도 = 군집 수 − 1) 군집 수를 항상 같이 적는다.

목표: ① SPY보다 더 올랐나(앱이 말하는 상승)  ② 그냥 올랐나  ③ 큰 하락(4주 -10%, 26주 -20%, 52주 -30% 를 중간에라도 찍었나)
방법: (1) 앱 공식(old TIERS)을 같은 매칭으로 긴 기간에 확장, (2) 장기에 알려진 신호(모멘텀·가치·수익성·저변동·52주 고점·장기반전·내부자)
      + 순위 평균(적합 없음), (3) SPX 자체의 거시·추세.
    python research/predict_experiments4.py   # (research/cache 에 3차 자료가 있어야 함)  -> research/results4.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import equity_history as eh  # noqa: E402
import prediction_eval as pe  # noqa: E402
import predict_experiments as px  # noqa: E402
import predict_experiments2 as p2  # noqa: E402
import predict_experiments3 as p3  # noqa: E402

SPLIT = px.SPLIT
HORIZONS = (4, 26, 52)
DROP_CUT = {4: -0.10, 26: -0.20, 52: -0.30}
PRIOR_COMPARISONS = 308               # 1~3차 합계
TALLY = []
OLD_W = {t: w for t, (_, w) in eh.TIERS.items()}

# 장기에 알려진 신호와 문헌상의 방향(+1 이면 클수록 오른다). 방향은 미리 정했고 데이터로 고르지 않았다.
SIGNALS = {"모멘텀(12-1개월)": ("mom", +1), "가치: 장부/시총": ("bm", +1), "가치: 이익/시총": ("ep", +1),
           "총이익/자산": ("gp_assets", +1), "저변동(26주 변동성)": ("lvol", -1), "저베타": ("beta", -1),
           "52주 고점 근접": ("high52", +1), "3~5년 장기반전": ("ltr", -1), "내부자 순매수": ("ins_net_pct", +1)}
EW_SIGNALS = ["mom", "bm", "ep", "gp_assets", "lvol", "beta", "high52", "ltr", "ins_net_pct"]


# ---------------------------------------------------------------- 통계

def t_p_better(clusters, v):
    """군집 평균 v 가 0 보다 작은지(개선) 한쪽 t검정. 반환: (평균, SE, 군집 수, p)."""
    m, se, z = p3.cluster_z(clusters, v)
    g = len(np.unique(clusters))
    if g < 2 or se == 0:
        return m, se, g, 0.5
    return m, se, g, float(stats.t.cdf(z, df=g - 1))


def period_stats(s, h):
    """주별 값 s 를 h주 간격(겹치지 않게)으로 뽑아 평균·t·p(양쪽)·독립 기간 수."""
    v = s.iloc[::h].dropna().to_numpy()
    n = len(v)
    if n < 2:
        return None
    m = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(n))
    t = m / se if se > 0 else 0.0
    return {"평균": m, "t": float(t), "p(양쪽)": float(2 * stats.t.sf(abs(t), df=n - 1)), "독립 기간": n}


def future_targets(close, spy, sector=None):
    """h = 4/26/52 주 뒤: fret(원 수익), ex(SPY 대비), tail(중간에 한 번이라도 DROP_CUT 이하)."""
    out = {}
    for h in HORIZONS:
        fret = close.shift(-h) / close - 1
        out[f"fret{h}"] = fret
        out[f"ex{h}"] = fret.sub(spy.shift(-h) / spy - 1, axis=0)
        path = np.fmin.reduce([(close.shift(-k) / close - 1).to_numpy() for k in range(1, h + 1)])
        flag = (path <= DROP_CUT[h]).astype(float)
        flag[~np.isfinite(path) | ~np.isfinite(close.shift(-h).to_numpy())] = np.nan
        out[f"tail{h}"] = pd.DataFrame(flag, index=close.index, columns=close.columns)
    return out


# ---------------------------------------------------------------- 1. 앱 공식 확장

def _events(symbol, ret, outcomes):
    """(종목, 주) 사례들: 변동, 주 번호, 티어, 결과 3종(SPY 대비·그냥 상승·큰 하락), 연속 구간 첫 주 표시. pe._events 와 같은 구조."""
    peers = pe.peers_of(symbol)
    members = [(symbol, 1)] + [(s, t) for t in (2, 3) for s in peers[t]]
    members = [(s, t) for s, t in members if s in ret.columns]
    vals = np.column_stack([ret[s].to_numpy() for s, _ in members])
    mats = {k: np.column_stack([m[s].to_numpy() for s, _ in members]) for k, m in outcomes.items()}
    ok = np.isfinite(vals) & np.isfinite(mats["beat"]) & np.isfinite(mats["up"]) & np.isfinite(mats["drop"])
    wk, mem = np.nonzero(ok)
    order = np.lexsort((wk, mem))
    wk, mem = wk[order], mem[order]
    prev_same = np.zeros(len(wk), bool)
    prev_same[1:] = (mem[1:] == mem[:-1]) & (wk[1:] == wk[:-1] + 1)
    ev = {"v": vals[wk, mem], "w": wk, "tier": np.array([t for _, t in members])[mem], "prev_same": prev_same}
    for k, m in mats.items():
        ev[k] = m[wk, mem] > 0.5
    return ev


def _match(ev, cur, tw, h):
    """pe._match 와 같은 매칭인데, 사례의 결과(h주 뒤)가 그 주 끝까지 끝난 것만 (ev.w <= t - h)."""
    v, cv = ev["v"][None, :], cur[:, None]
    mag, cmag = np.abs(v), np.abs(cv)
    similar = (v * cv > 0) & (mag >= eh.MIN_MOVE) & (((mag >= cmag * eh.SIZE_RATIO[0]) & (mag <= cmag * eh.SIZE_RATIO[1]))
                                                    | (np.abs(v - cv) <= eh.SIZE_ABS))
    similar &= ev["w"][None, :] <= (tw[:, None] - h)
    start = similar.copy()
    start[:, 1:] &= ~(similar[:, :-1] & ev["prev_same"][None, 1:])
    return start


def formula_frame(symbol, h, ret, outcomes, weeks, start="2018-01-01"):
    """앱 공식(old TIERS 가중 3/2/1)을 h주 결과로. p_beat / p_up / p_drop = 비슷한 과거 사례 중 비율(가중), n = 사례 수."""
    if symbol not in ret.columns:
        return pd.DataFrame()
    cur_all = ret[symbol].to_numpy()
    keep = np.isfinite(cur_all) & (weeks >= pd.Timestamp(start)) & (np.abs(np.nan_to_num(cur_all)) >= eh.MIN_MOVE)
    tw = np.nonzero(keep)[0]
    if len(tw) == 0:
        return pd.DataFrame()
    ev = _events(symbol, ret, outcomes)
    first = _match(ev, cur_all[tw], tw, h).astype(np.float32)
    w = np.array([0.0, OLD_W[1], OLD_W[2], OLD_W[3]])[ev["tier"]].astype(np.float32)
    den = first @ w
    out = pd.DataFrame({"ticker": symbol, "week": weeks[tw], "n": first.sum(1)})
    with np.errstate(invalid="ignore", divide="ignore"):
        for name in ("beat", "up", "drop"):
            out[f"p_{name}"] = np.where(den > 0, (first @ (w * ev[name]).astype(np.float32)) / den, np.nan)
    return out


def all_formula(h, ret, outcomes_h, weeks):
    frames = [formula_frame(s, h, ret, outcomes_h, weeks) for s in ret.columns]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 2. 비교

def evaluate(yte, p, base, clusters, name, h, target, extra=None):
    """p 와 기준선(학습 비율)을 같은 행에서 비교. 적중률(p>0.5), Brier, t검정, 군집 수."""
    pb = np.full(len(yte), base)
    diff = (p - yte) ** 2 - (pb - yte) ** 2
    m, se, g, pv = t_p_better(clusters, diff)
    lo, hi = (m - stats.t.ppf(0.975, max(g - 1, 1)) * se, m + stats.t.ppf(0.975, max(g - 1, 1)) * se)
    res = {"이름": name, "h": h, "목표": target, "건수": int(len(yte)), "독립 기간(군집)": g, "시험 비율": float(yte.mean()),
           "모델 Brier": float(np.mean((p - yte) ** 2)), "기준선 Brier": float(np.mean((pb - yte) ** 2)),
           "Brier 차이": m, "SE": se, "Brier 구간": (float(lo), float(hi)), "p(개선)": pv, "AUC": p2.auc(p, yte)}
    if target != "drop":
        res["모델 적중"], res["기준선 적중"] = float(np.mean((p > 0.5) == (yte > 0.5))), float(np.mean((pb > 0.5) == (yte > 0.5)))
    if extra:
        res.update(extra)
    TALLY.append(name)
    return res


def target_cols(h):
    return {"beat": (f"ex{h}", True), "up": (f"fret{h}", True), "drop": (f"tail{h}", False)}


def y_of(df, target, h):
    col, thresh = target_cols(h)[target]
    v = df[col].to_numpy(float)
    return (v > 0).astype(float) if thresh else v


def split_h(A, h):
    d = A.dropna(subset=[f"ex{h}", f"fret{h}", f"tail{h}"])
    end = d["week"] + pd.Timedelta(days=7 * h)
    return d[end < SPLIT], d[d["week"] >= SPLIT]


def run_formula(A, h, ret, outcomes_h, weeks):
    fr = all_formula(h, ret, outcomes_h, weeks)
    train, test = split_h(A, h)
    te = test.merge(fr, on=["ticker", "week"], how="inner")
    res, details = [], {}
    for target in ("beat", "up", "drop"):
        sub = te.dropna(subset=[f"p_{target}"])
        y = y_of(sub, target, h)
        base = float(y_of(train, target, h).mean())
        if len(sub) < 1000:
            continue
        r = evaluate(y, sub[f"p_{target}"].to_numpy(), base, p3.block_ids(sub["week"], h), f"앱 공식(old TIERS)|{target}{h}", h, target,
                     {"평균 사례 수": float(sub["n"].mean())})
        res.append(r)
        if target == "beat":
            p = sub["p_beat"].to_numpy()
            details["보정"] = px.calibration(p, y, edges=(0, 0.4, 0.45, 0.5, 0.55, 0.6, 1.0001))
            band = sub["ticker"].map({s: pr.size for s, pr in eh.load_profiles().items()}).to_numpy()
            rows = []
            for b in px.BANDS:
                m = band == b
                if m.sum() > 500:
                    rows.append({"구간": b, "건수": int(m.sum()), "모델 적중": float(((p[m] > 0.5) == (y[m] > 0.5)).mean()),
                                 "기준선 적중": float(((base > 0.5) == (y[m] > 0.5)).mean()),
                                 "모델 Brier": float(((p[m] - y[m]) ** 2).mean()), "기준선 Brier": float(((base - y[m]) ** 2).mean())})
            details["구간별"] = rows
    return res, details


def run_signals(A, h):
    """신호 하나씩 로지스틱(2022 전 학습)으로 3개 목표를 채점. 신호 방향은 학습으로 정하지 않아도 로지스틱이 부호를 배운다."""
    train, test = split_h(A, h)
    out = []
    for name, (col, _sign) in SIGNALS.items():
        tr, te = train.dropna(subset=[col]), test.dropna(subset=[col])
        if len(tr) < 3000 or len(te) < 3000:
            continue
        for target in ("beat", "up", "drop"):
            ytr, yte = y_of(tr, target, h), y_of(te, target, h)
            if ytr.min() == ytr.max():
                continue
            p = px.predict_logit(px.fit_logit(tr[[col]].to_numpy(float), ytr), te[[col]].to_numpy(float))
            out.append(evaluate(yte, p, float(ytr.mean()), p3.block_ids(te["week"], h), f"{name}|{target}{h}", h, target))
    return out


def rank_average(df, signals, signs):
    """매주 종목들을 신호별 백분위로 바꾸고(방향 반영) 평균 — 적합 없음."""
    ranks = []
    for col, sgn in zip(signals, signs):
        r = df.groupby("week")[col].rank(pct=True)
        ranks.append(r if sgn > 0 else 1 - r)
    return pd.concat(ranks, axis=1).mean(axis=1, skipna=True)


def run_rank_average(A, B, h):
    """순위 평균 점수 -> (2022 전에 1차원 로지스틱으로 눈금만 맞춤) -> 채점. 신호 방향은 문헌 값."""
    sig_cols = EW_SIGNALS
    signs = [dict((c, s) for c, s in SIGNALS.values())[c] for c in sig_cols]
    A = A.copy()
    A["ew"] = rank_average(A, sig_cols, signs)
    train, test = split_h(A.dropna(subset=["ew"]), h)
    out = []
    for target in ("beat", "up", "drop"):
        ytr, yte = y_of(train, target, h), y_of(test, target, h)
        p = px.predict_logit(px.fit_logit(train[["ew"]].to_numpy(float), ytr), test[["ew"]].to_numpy(float))
        out.append(evaluate(yte, p, float(ytr.mean()), p3.block_ids(test["week"], h), f"순위 평균(9개 신호, 적합 없음)|{target}{h}", h, target))
    return out


def run_ranking(B, h):
    """B(모든 종목-주)에서 신호 순위 IC 와 상위20%-하위20% 수익 차이. 방향은 문헌 값, 겹치지 않는 h주 간격."""
    y = f"fret{h}"
    d = B.dropna(subset=[y])
    test = d[(d["week"] >= SPLIT)].copy()
    rows = []
    items = list(SIGNALS.items()) + [("순위 평균(9개)", ("ew", +1))]
    test["ew"] = rank_average(test, EW_SIGNALS, [dict((c, s) for c, s in SIGNALS.values())[c] for c in EW_SIGNALS])
    for name, (col, sign) in items:
        test["_s"] = sign * test[col]
        ic = period_stats(p2.weekly_rank_ic(test, "_s", y), h)
        sp = period_stats(p2.quintile_spread(test, "_s", y), h)
        TALLY.append(f"순위4:{name}:{h}주")
        if ic and sp:
            rows.append({"신호": name, "h": h, "IC": ic["평균"], "IC t": ic["t"], "IC p": ic["p(양쪽)"],
                         "상−하위 20% 차이": sp["평균"], "차이 t": sp["t"], "차이 p": sp["p(양쪽)"], "독립 기간": ic["독립 기간"]})
    return rows


def run_market(mac):
    """SPX 자체: 거시/추세로 다음 h주 상승 여부. 2003~ 학습(결과 2022 전), 2022+ 시험. 독립 기간이 아주 적다."""
    spx = mac["spx"].dropna()
    d = mac.loc[spx.index].copy()
    d["spx_above40"] = (spx > spx.rolling(40).mean()).astype(float)
    d["spx13"] = spx / spx.shift(13) - 1
    d["rv13"] = np.log(spx / spx.shift(1)).rolling(13).std()
    macro = ["vix", "vix_chg4", "yc", "credit", "credit_chg4", "dxy13", "oil13"]
    trend = ["spx_above40", "spx13", "rv13"]
    out = []
    for h in HORIZONS:
        d["y"] = (spx.shift(-h) / spx - 1)
        d["week"] = d.index
        dd = d.dropna(subset=["y"] + macro + trend)
        dd = dd[dd["week"] >= "2003-01-01"]
        tr, te = dd[dd["week"] + pd.Timedelta(days=7 * h) < SPLIT], dd[dd["week"] >= SPLIT]
        for name, feats in (("거시", macro), ("추세", trend), ("거시+추세", macro + trend)):
            ytr, yte = (tr["y"] > 0).astype(float).to_numpy(), (te["y"] > 0).astype(float).to_numpy()
            p = px.predict_logit(px.fit_logit(tr[feats].to_numpy(float), ytr), te[feats].to_numpy(float))
            r = evaluate(yte, p, float(ytr.mean()), p3.block_ids(te["week"], h), f"SPX {name}|up{h}", h, "up",
                         {"학습 독립 기간": int(len(range(0, len(tr), h))), "시험 독립 기간": int(len(range(0, len(te), h)))})
            out.append(r)
    return out


# ---------------------------------------------------------------- 실행

def build_panel4():
    B, mac = p3.build_panel3()
    frame = pd.read_csv(eh.WEEKLY, dtype={"symbol": str}, parse_dates=["session"])
    frame["week"] = frame["session"].dt.to_period("W-SAT").dt.start_time
    close = frame.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
    spy = pd.read_csv(p3.DATA / "spy_weekly.csv", parse_dates=["session"])
    spy = spy.set_index(spy["session"].dt.to_period("W-SAT").dt.start_time)["close"]
    weeks = pd.date_range(close.index.min(), close.index.max(), freq="7D")
    close, spy = close.reindex(weeks), spy.reindex(weeks)
    fut = future_targets(close, spy)
    key = pd.MultiIndex.from_frame(B[["week", "ticker"]])
    for k, m in fut.items():
        B[k] = pd.Series(m.stack(future_stack=True).reindex(key).to_numpy(), index=B.index)
    return B, mac, fut, weeks


def run_all():
    B, mac, fut, weeks = build_panel4()
    A = B[B["move"].abs() >= px.MIN_MOVE].reset_index(drop=True)
    ret = pe.panel()["ret"]
    pweeks = pe.panel()["weeks"]
    res = {"universe_spike": int(len(A)), "formula": [], "formula_detail": {}, "signals": [], "rank_avg": [], "ranking": [],
           "market": [], "independent_periods": {}}
    for h in HORIZONS:
        test_weeks = pd.DatetimeIndex(sorted(A.loc[(A["week"] >= SPLIT) & A[f"ex{h}"].notna(), "week"].unique()))
        train_weeks = pd.DatetimeIndex(sorted(A.loc[(A["week"] + pd.Timedelta(days=7 * h) < SPLIT), "week"].unique()))
        res["independent_periods"][str(h)] = {"시험 주 수": int(len(test_weeks)), "시험 독립 기간": int(len(range(0, len(test_weeks), h))),
                                              "학습 주 수": int(len(train_weeks)), "학습 독립 기간": int(len(range(0, len(train_weeks), h)))}
        outcomes_h = {"beat": (fut[f"ex{h}"] > 0).astype(float).where(fut[f"ex{h}"].notna()),
                      "up": (fut[f"fret{h}"] > 0).astype(float).where(fut[f"fret{h}"].notna()),
                      "drop": fut[f"tail{h}"]}
        r, det = run_formula(A, h, ret, outcomes_h, pweeks)
        res["formula"] += r
        res["formula_detail"][str(h)] = det
        res["signals"] += run_signals(A, h)
        res["rank_avg"] += run_rank_average(A, B, h)
        res["ranking"] += run_ranking(B, h)
    res["market"] = run_market(mac)
    res["tally4"] = len(TALLY)
    res["tally_total"] = PRIOR_COMPARISONS + len(TALLY)
    res["bonferroni_p"] = 0.05 / res["tally_total"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results4.json"))
    a = ap.parse_args()
    out = run_all()
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; round-4 comparisons", out["tally4"], "total", out["tally_total"])
