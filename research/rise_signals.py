"""간단한 규칙 신호로 '앞으로 1개월·6개월·1년 오를 종목'을 가려낼 수 있는지 시험한다. 규칙 기반, AI 호출 없음. 앱·모델 파일은 바꾸지 않는다(연구만).
결과: research/results_rise_signals.json, 설명: docs/RISE_SIGNALS.md

    python research/rise_signals.py [--out research/results_rise_signals.json] [--no-cache]

종목 목록: 그 주에 시가총액 3억 달러 이상이던 종목(오늘 목록 + 오늘은 작아진 살아 있는 종목 + 상장폐지 종목, docs/POINT_IN_TIME.md 와 같은 세계,
research/check_rise_calibration.py 의 build_world 를 그대로 쓴다). 폐지 종목은 실제 결과로 센다(가격이 있으면 가격, 없으면 규칙값).

결과를 보기 전에 정해 둔 것 (아래 상수와 docs/RISE_SIGNALS.md 2번):
  신호 6개 + 같은 비중 합성 1개 + 걸어가며 고르는 합성 1개, 방향은 미리 고정(높을수록 오를 것으로 예상).
  성공 기준: 모든 기준을 동시에 만족해야 '안정적으로 동전 던지기를 이긴다'.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

OUT = HERE / "results_rise_signals.json"
CACHE = HERE / "cache" / "rise_signals_world.pkl"
HORIZONS = (4, 26, 52)                         # 1개월, 6개월, 1년 (주)
LABEL = {4: "1개월", 26: "6개월", 52: "1년"}
EVAL_START = pd.Timestamp("2017-12-03")         # 52주 특성이 갖춰지는 첫 주 (앞선 연구와 같다)
DEV_END = pd.Timestamp("2022-01-01")            # 이 전 = 개발 구간, 이후 = 시험 구간 (앞선 연구와 같은 2022-01-01)
SIGNALS = ["momentum", "reversal", "lowvol", "size", "quality", "value"]
SIGNAL_KO = {"momentum": "12-1개월 모멘텀", "reversal": "1개월 반전", "lowvol": "낮은 변동성", "size": "작은 크기",
             "quality": "수익성(퀄리티)", "value": "값쌈(이익·장부 수익률)", "combo": "같은 비중 합성", "adaptive": "걸어가며 고른 합성"}
ALL = SIGNALS + ["combo", "adaptive"]
COMBO_MIN = 4                                   # 합성은 신호 6개 중 4개 이상 있는 종목만
QUINTILE = 0.2
# 거래비용 (한쪽, 시가총액 칸별). 앞선 연구의 0.15% 는 큰 종목에는 맞지만 작은 종목에는 낙관적이라 칸별로 둔다.
COST_BY_SIZE = [(1e10, 0.0010), (1e9, 0.0025), (0.0, 0.0060)]   # 100억 달러 이상 0.10%, 10–100억 0.25%, 10억 미만(와 크기 모름) 0.60%
BORROW_YEAR = 0.02                              # 공매도 쪽 대여 수수료 연 2% (매수-매도 차이에만)
SIZE_EDGES = [3e8, 1e9, 5e9, 2e10]
SIZE_LABELS = ["3억–10억 달러", "10억–50억 달러", "50억–200억 달러", "200억 달러 이상"]
MIN_NAMES_WEEK = 60                             # 한 주에 종목이 이만큼은 있어야 그 주를 센다
MIN_YEAR_WEEKS = 20                             # 연도별 표에 쓰려면 결과가 끝난 주가 이만큼
BOOT = 2000
# ---- 성공 기준 (결과를 보기 전에 고정) ----
CRIT_MIN_LIFT = 0.010                           # AUC 가 0.5 보다 평균 0.01 이상 높아야 (효과 크기)
CRIT_ALPHA = 0.05                               # Holm 보정 뒤 p
CRIT_YEAR_SHARE = 0.65                          # 결과가 있는 해 중 AUC>0.5 인 해가 65% 이상
CRIT_SPLIT_BOTH = True                          # 개발 구간(2017-12 – 2021)과 시험 구간(2022 –) 모두 AUC>0.5
CRIT_NET_POSITIVE = True                        # 상위 5분의 1 – 하위 5분의 1 평균 수익이 비용 뒤에도 0 보다 커야


# ---------------------------------------------------------------- 순수 함수 (시험 대상)

def holm(pvals):
    """Holm 보정. dict 이름->p 를 받아 dict 이름->보정 p 를 낸다."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def weekly_auc(score, rose, valid):
    """주(행)마다 점수가 '오름(1)/안 오름(0)'을 얼마나 구별하나(AUC, 동점은 평균 순위). score·rose·valid: 같은 모양 배열. 반환 (AUC Series 식 배열, 올랐던 수, 안 오른 수)."""
    s = score.where(valid)
    r = s.rank(axis=1, method="average")
    pos = (rose.where(valid) == 1.0)
    P = pos.sum(axis=1).astype(float)
    n = s.notna().sum(axis=1).astype(float)
    N = n - P
    rp = r.where(pos).sum(axis=1)
    auc = (rp - P * (P + 1) / 2) / (P * N).replace(0, np.nan)
    return auc, P, N


def pct_rank(score, valid):
    """주마다 유효한 종목 안에서 0–1 순위(높을수록 큰 값)."""
    s = score.where(valid)
    return s.rank(axis=1, pct=True)


def size_cost(mcap):
    """시가총액(달러) 배열 -> 한쪽 거래비용 배열. 모르면 가장 비싼 칸."""
    m = np.asarray(mcap, float)
    out = np.full(m.shape, COST_BY_SIZE[-1][1])
    for lo, c in COST_BY_SIZE[:-1]:
        out = np.where(np.isfinite(m) & (m >= lo), np.minimum(out, c), out)
    return out


def boot_mean(x, block, B=BOOT, seed=0):
    """주별 값 x 의 평균에 대한 순환 덩어리 부트스트랩(덩어리 길이 block). 반환 평균, 95% 구간, 양쪽 p(0 이라는 가설, 최소 1/(B+1))."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 * block:
        return {"mean": float(x.mean()) if n else float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": int(n)}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = x[idx.reshape(B, -1)[:, :n]].mean(axis=1)
    m = float(x.mean())
    cen = means - m
    p = (1 + np.sum(np.abs(cen) >= abs(m) - 1e-15)) / (B + 1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": m, "lo": float(lo), "hi": float(hi), "p": float(p), "n": int(n)}


def quintile_masks(pr, valid, q=QUINTILE):
    """순위(0–1)에서 상위·하위 5분의 1 마스크(bool 배열 두 개)."""
    top = (pr > 1 - q) & valid
    bot = (pr <= q) & valid
    return top, bot


def leg_return_cost(member, prev_member, fwd, cost):
    """한 다리(상위 또는 하위 5분의 1)의 주별 평균 수익(총)과 거래비용 비율.
    비용 = 새로 담은 종목(h주 전 같은 다리에 없던 것)의 한쪽 비용 평균 x 2 (살 때와 팔 때)."""
    K = member.sum(axis=1).replace(0, np.nan)
    gross = fwd.where(member).sum(axis=1) / K
    new = member & ~prev_member
    c = cost.where(new).sum(axis=1) / K * 2
    return gross, c


def ols_walk_select(auc_by_week, h, years, min_weeks=52):
    """걸어가며 고르기: 각 해 1월 1일 전에 결과가 끝난 주(시작 주 + h주 <= 1월 1일)의 평균 AUC 가 0.5 를 넘는 신호만 고른다.
    auc_by_week: {신호: Series(index=주)}. 반환 {연도: [신호...]} (고른 신호가 없거나 과거가 52주 안 되면 빈 목록)."""
    out = {}
    for y in years:
        cut = pd.Timestamp(f"{y}-01-01")
        chosen = []
        for s, a in auc_by_week.items():
            if s in ("combo", "adaptive"):
                continue
            past = a[(a.index + pd.Timedelta(weeks=h)) <= cut].dropna()
            if len(past) >= min_weeks and past.mean() > 0.5:
                chosen.append(s)
        out[int(y)] = chosen
    return out


def asof_snapshots(rows, week_index, max_age_days=460, lag_days=7):
    """분기 재무 행(key,end,avail, 값 열들)에서 '그 주 시작일 - lag_days 전까지 공시된' 가장 최근 값을 주 x 종목으로 만든다(미래 정보 없음).
    TTM(최근 4분기 합) 값은 4분기 중 가장 늦은 공시일부터 보인다. 반환 {열 이름: DataFrame(주 x key)}, 'end': 기준일."""
    rows = rows.dropna(subset=["end", "avail"]).copy()
    rows["end"], rows["avail"] = rows["end"].astype("datetime64[ns]"), rows["avail"].astype("datetime64[ns]")
    rows = rows.sort_values(["key", "end"])
    rows["avail"] = rows["avail"].where(rows["avail"] >= rows["end"], rows["end"])
    g = rows.groupby("key", sort=False)
    for c in ("ni", "opinc"):
        rows["ttm_" + c] = g[c].transform(lambda s: s.rolling(4, min_periods=4).sum())
    rows["span"] = (rows["end"] - g["end"].shift(3)).dt.days
    bad = ~(rows["span"] <= 380)
    rows.loc[bad, ["ttm_ni", "ttm_opinc"]] = np.nan
    av = rows["avail"].astype("datetime64[ns]")
    snap_av = av.copy()
    for j in (1, 2, 3):
        snap_av = snap_av.combine(av.groupby(rows["key"]).shift(j), lambda a, b: a if pd.isna(b) or a >= b else b)
    rows["avail_snap"] = snap_av
    snap = rows[["key", "end", "avail_snap", "ttm_ni", "ttm_opinc", "assets", "equity"]].sort_values(["key", "avail_snap", "end"])
    snap["cm"] = snap.groupby("key")["end"].cummax()
    snap = snap[snap["end"] >= snap["cm"]].drop(columns="cm")                # 더 옛 기준일 값이 나중에 공시되면 버린다
    snap = snap.sort_values("avail_snap")
    keys = sorted(snap["key"].unique())
    left = pd.DataFrame({"week": np.repeat(week_index.values, len(keys)), "key": np.tile(np.array(keys, dtype=object), len(week_index))})
    left["week"] = left["week"].astype("datetime64[ns]")
    left["t"] = left["week"] - pd.Timedelta(days=lag_days)
    left = left.sort_values("t")
    m = pd.merge_asof(left, snap, left_on="t", right_on="avail_snap", by="key", direction="backward")
    m.loc[(m["week"] - m["end"]).dt.days > max_age_days, ["ttm_ni", "ttm_opinc", "assets", "equity"]] = np.nan
    out = {}
    for c in ("ttm_ni", "ttm_opinc", "assets", "equity", "end"):
        out[c] = m.pivot(index="week", columns="key", values=c).reindex(week_index)
    return out


# ---------------------------------------------------------------- 세계 만들기 (앞선 연구와 같은 목록)

def build_cache(path=CACHE, use_cache=True):
    if use_cache and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    import check_rise_calibration as crc
    import delisted_measure as dmz
    W = crc.build_world()
    mcap = crc.build_mcap(W)
    out = {"close": W.close, "cff": W.cff, "tmask": W.tmask, "elig": W.elig, "kind": dict(W.kind), "cik": dict(W.cik), "mcap": mcap,
           "weeks": W.weeks, "fail_cnt": {}, "merge_cnt": {}, "merger_rate": {}, "priced_merger_rows": {}, "terminal": dict(dmz.TERMINAL)}
    merger_cols = {f"D:{c}" for c in W.ev.loc[W.ev["reason"].isin(dmz.MERGE), "cik"]}
    for h in HORIZONS:
        _, rise, _ = dmz.outcomes(W, h, 0.2)
        sel = [c for c in rise.columns if c in merger_cols]
        v = rise[sel].where(W.elig[sel]).stack()
        out["merger_rate"][h] = float(v.mean()) if len(v) else 0.5
        out["priced_merger_rows"][h] = int(len(v))
        out["fail_cnt"][h] = dmz.synth_weight(W, h, dmz.FAIL)
        out["merge_cnt"][h] = dmz.synth_weight(W, h, dmz.MERGE)
    sy = W.synth
    out["synth_reason"] = sy["reason"].value_counts().to_dict()
    out["ev_reason"] = W.ev["reason"].value_counts().to_dict()
    out["n_priced"] = int(len(W.priced_src))
    out["priced_src"] = pd.Series(W.priced_src).value_counts().to_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def fundamentals_matrices(cols, kind, cik, weeks, mcap):
    """열(주식)마다 그 주에 알 수 있던 TTM 순이익·영업이익·자산·자기자본. 오늘 상장 종목은 티커로, 폐지 종목은 CIK 로 붙인다(자료 창고, 읽기만)."""
    from data_warehouse.loader import load
    f = load("fundamentals_quarterly", columns=["ticker", "end", "avail", "ni", "opinc", "assets", "equity"])
    f["key"] = f["ticker"]
    d = load("delisted_fundamentals_quarterly", columns=["cik", "end", "avail", "ni", "opinc", "assets", "equity"])
    d["key"] = "D:" + d["cik"].astype("Int64").astype(str)
    rows = pd.concat([f.drop(columns=["ticker"]), d.drop(columns=["cik"])], ignore_index=True)
    for c in ("end", "avail"):
        rows[c] = pd.to_datetime(rows[c])
    mats = asof_snapshots(rows, weeks)
    out = {c: pd.DataFrame(np.nan, index=weeks, columns=cols) for c in ("ttm_ni", "ttm_opinc", "assets", "equity")}
    for col in cols:
        k = col if kind[col] == "D" else col[2:]
        for c in out:
            if k in mats[c].columns:
                out[c][col] = mats[c][k].to_numpy()
    return out


def build_signals(C):
    """주 x 종목 신호 행렬 (높을수록 오를 것으로 예상하는 방향으로 고정)."""
    close, mcap, cols, weeks = C["close"], C["mcap"], C["close"].columns, C["weeks"]
    ret = close / close.shift(1) - 1
    sig = {"momentum": close.shift(4) / close.shift(52) - 1,
           "reversal": -(close / close.shift(4) - 1),
           "lowvol": -ret.rolling(52, min_periods=40).std(),
           "size": -np.log(mcap.where(mcap > 0))}
    fu = fundamentals_matrices(list(cols), C["kind"], C["cik"], weeks, mcap)
    A, E = fu["assets"].where(fu["assets"] > 0), fu["equity"]
    roa = fu["ttm_ni"] / A
    opa = fu["ttm_opinc"] / A
    ey = fu["ttm_ni"] / mcap.where(mcap > 0)
    by = E / mcap.where(mcap > 0)
    return sig, {"roa": roa, "op_assets": opa, "earn_yield": ey, "book_yield": by}


def combine(sig, parts, valid):
    """퀄리티·값쌈은 부분 지표의 순위 평균, 합성은 신호 순위 평균(6개 중 COMBO_MIN 개 이상)."""
    ranks = {k: pct_rank(v, valid) for k, v in sig.items()}
    qs = [pct_rank(parts["roa"], valid), pct_rank(parts["op_assets"], valid)]
    vs = [pct_rank(parts["earn_yield"], valid), pct_rank(parts["book_yield"], valid)]
    ranks["quality"] = sum(x.fillna(0) for x in qs) / sum(x.notna().astype(float) for x in qs).replace(0, np.nan)
    ranks["value"] = sum(x.fillna(0) for x in vs) / sum(x.notna().astype(float) for x in vs).replace(0, np.nan)
    return ranks


def make_combo(ranks, names, valid, min_n=COMBO_MIN):
    st = sum(ranks[k].fillna(0) for k in names)
    n = sum(ranks[k].notna().astype(float) for k in names)
    sc = (st / n.replace(0, np.nan)).where(n >= min_n)
    return sc.where(valid)


# ---------------------------------------------------------------- 평가

def evaluate(C, ranks, h):
    """한 구간 h 의 모든 신호. 반환 (결과 dict, 주별 AUC dict)."""
    close, cff, tmask, elig, mcap, weeks = C["close"], C["cff"], C["tmask"], C["elig"], C["mcap"], C["weeks"]
    fwd = (cff.shift(-h) / cff - 1)
    ok = tmask & fwd.notna() & elig
    ok.loc[ok.index < EVAL_START] = False
    ok.loc[ok.index > weeks[-1] - pd.Timedelta(weeks=h)] = False
    fwd = fwd.where(ok)
    rose = (fwd > 0).astype(float).where(ok)
    cost = pd.DataFrame(size_cost(mcap.to_numpy()), index=mcap.index, columns=mcap.columns)
    # 신호별 점수
    scores = {k: ranks[k].where(ok) for k in SIGNALS}
    scores["combo"] = make_combo(ranks, SIGNALS, ok)
    auc_week, res = {}, {}
    for k in SIGNALS + ["combo"]:
        a, _, _ = weekly_auc(scores[k], rose, scores[k].notna())
        auc_week[k] = a
    # 걸어가며 고른 합성: 해마다 그 전에 끝난 주의 평균 AUC 가 0.5 를 넘은 신호만
    years = range(2019, int(weeks[-1].year) + 1)
    chosen = ols_walk_select(auc_week, h, years)
    ad = pd.DataFrame(np.nan, index=weeks, columns=close.columns)
    for y, names in chosen.items():
        if len(names) >= 1:
            mask = (weeks.year == y)
            sc = make_combo(ranks, names, ok, min_n=min(COMBO_MIN, len(names)))
            ad.loc[mask] = sc.loc[mask].to_numpy()
    scores["adaptive"] = ad
    a, _, _ = weekly_auc(ad, rose, ad.notna())
    auc_week["adaptive"] = a
    ok_week = (ok.sum(axis=1) >= MIN_NAMES_WEEK)
    for k in ALL:
        s = scores[k]
        valid = s.notna() & ok
        pr = pct_rank(s, valid)
        top, bot = quintile_masks(pr, valid)
        prev_top, prev_bot = top.shift(h, fill_value=False), bot.shift(h, fill_value=False)
        gt, ct = leg_return_cost(top, prev_top, fwd, cost)
        gb, cb = leg_return_cost(bot, prev_bot, fwd, cost)
        nm = valid.sum(axis=1)
        good = (nm >= MIN_NAMES_WEEK) & ok_week & auc_week[k].notna() & gt.notna() & gb.notna()
        borrow = BORROW_YEAR * h / 52
        df = pd.DataFrame({"auc": auc_week[k], "top_g": gt, "top_c": ct, "bot_g": gb, "bot_c": cb, "n": nm, "mkt": fwd.where(valid).mean(axis=1)})[good]
        df["top_med"] = fwd.where(top).median(axis=1)[good]
        df["bot_med"] = fwd.where(bot).median(axis=1)[good]
        df["top_net"] = df["top_g"] - df["top_c"]
        df["bot_net"] = df["bot_g"] - df["bot_c"]
        df["ls_net"] = df["top_g"] - df["bot_g"] - df["top_c"] - df["bot_c"] - borrow
        df["ls_gross"] = df["top_g"] - df["bot_g"]
        df["top_vs_mkt"] = df["top_net"] - df["mkt"]
        res[k] = df
    return res, scores, fwd, rose, ok, cost, chosen


def summarize_signal(df, h):
    blk = max(h, 8)
    a = boot_mean((df["auc"] - 0.5).to_numpy(), blk, seed=11)
    ls = boot_mean(df["ls_net"].to_numpy(), blk, seed=12)
    return {"주 수": int(len(df)), "평균 종목 수": float(df["n"].mean()),
            "AUC": 0.5 + a["mean"], "AUC 95% 구간": [0.5 + a["lo"], 0.5 + a["hi"]], "AUC p(보정 전)": a["p"],
            "상위 5분의 1 평균 수익(비용 뒤)": float(df["top_net"].mean()), "하위 5분의 1 평균 수익(비용 뒤)": float(df["bot_net"].mean()),
            "전체 평균 수익": float(df["mkt"].mean()),
            "상위-하위(비용 전)": float(df["ls_gross"].mean()),
            "상위-하위 중앙값 수익 차이(비용 전)": float((df["top_med"] - df["bot_med"]).mean()), "상위-하위(비용·대여료 뒤)": ls["mean"],
            "상위-하위(비용 뒤) 95% 구간": [ls["lo"], ls["hi"]], "상위-하위 p(보정 전)": ls["p"],
            "상위-전체 평균(비용 뒤)": float(df["top_vs_mkt"].mean()),
            "평균 거래비용(상위 다리, 한 번 갈아탈 때)": float(df["top_c"].mean())}


def by_year(df):
    out = {}
    for y, g in df.groupby(df.index.year):
        if len(g) >= MIN_YEAR_WEEKS:
            out[int(y)] = {"주 수": int(len(g)), "AUC": float(g["auc"].mean()), "상위-하위(비용 뒤)": float(g["ls_net"].mean()),
                           "상위(비용 뒤)": float(g["top_net"].mean()), "전체 평균": float(g["mkt"].mean())}
    return out


def by_split(df):
    out = {}
    for name, g in (("개발 구간 2017-12 – 2021", df[df.index < DEV_END]), ("시험 구간 2022 –", df[df.index >= DEV_END])):
        if len(g) >= MIN_YEAR_WEEKS:
            out[name] = {"주 수": int(len(g)), "AUC": float(g["auc"].mean()), "상위-하위(비용 뒤)": float(g["ls_net"].mean())}
    return out


def by_size(scores, rose, fwd, ok, cost, mcap, h, k):
    """크기 칸 안에서 따로 순위를 매긴 평균 AUC 와 상위-하위(비용 전·후)."""
    out = {}
    s = scores[k]
    for i, lab in enumerate(SIZE_LABELS):
        lo = SIZE_EDGES[i]
        hi = SIZE_EDGES[i + 1] if i + 1 < len(SIZE_EDGES) else np.inf
        m = ((mcap >= lo) & (mcap < hi)) & ok & s.notna()
        sc = s.where(m)
        a, _, _ = weekly_auc(sc, rose, m)
        pr = pct_rank(sc, m)
        top, bot = quintile_masks(pr, m)
        gt, ct = leg_return_cost(top, top.shift(h, fill_value=False), fwd, cost)
        gb, cb = leg_return_cost(bot, bot.shift(h, fill_value=False), fwd, cost)
        good = (m.sum(axis=1) >= 40) & a.notna() & gt.notna() & gb.notna()
        if good.sum() < MIN_YEAR_WEEKS:
            continue
        ls = (gt - gb - ct - cb - BORROW_YEAR * h / 52)[good]
        out[lab] = {"주 수": int(good.sum()), "평균 종목 수": float(m.sum(axis=1)[good].mean()), "AUC": float(a[good].mean()),
                    "상위-하위(비용 뒤)": float(ls.mean()), "상위-하위(비용 전)": float((gt - gb)[good].mean())}
    return out


def common_sample_auc(scores, rose, ok, h):
    """6개 신호가 모두 있는 종목-주만 남기고 다시 잰 AUC (커버리지 차이 때문에 신호끼리 비교가 틀어지는 것을 점검)."""
    allok = ok.copy()
    for k in SIGNALS:
        allok &= scores[k].notna()
    out = {}
    for k in SIGNALS + ["combo"]:
        sc = scores[k].where(allok)
        a, _, _ = weekly_auc(sc, rose, allok)
        a = a[allok.sum(axis=1) >= 40].dropna()
        out[k] = {"주 수": int(len(a)), "AUC": float(a.mean()) if len(a) else float("nan")}
    out["평균 종목 수"] = float(allok.sum(axis=1)[allok.sum(axis=1) >= 40].mean())
    return out


def dilute(df, C, h, cover_frac):
    """가격이 없는 폐지 종목(규칙값 행)을 '신호를 못 매기니 무작위 순위'로 끼워 넣었을 때. 분석식(무작위 순위의 기댓값)으로 AUC·상위-하위를 계산한다.
    실패는 안 오름, 수익은 규칙값. 인수합병은 가격 있는 인수 사례의 오른 비율 m, 수익 0%. cover_frac = 그 주 신호가 있는 종목 / 그 주 3억 이상 종목(신호 없는 종목 비율만큼만 끼움)."""
    fc = C["fail_cnt"][h].reindex(df.index).fillna(0.0) * cover_frac.reindex(df.index)
    mc = C["merge_cnt"][h].reindex(df.index).fillna(0.0) * cover_frac.reindex(df.index)
    m = C["merger_rate"][h]
    rf = C["terminal"]
    # 실패 이유별 평균 규칙 수익은 비율을 모르므로 '파산 -70%, 요건미달·기타 -30%' 의 사건 수 가중 평균을 쓴다
    r_cnt = C["synth_reason"]
    num = sum(r_cnt.get(k, 0) * v for k, v in rf.items() if k != "인수합병")
    den = sum(r_cnt.get(k, 0) for k in rf if k != "인수합병")
    r_fail = num / den if den else -0.5
    n = df["n"]
    s_tot = fc + mc
    # 실제 행의 올라간 수는 df 에 없으므로 평균 오른 비율을 df['rose_rate'] 로 받는다
    rr = df["rose_rate"]
    P = n * rr
    N = n - P
    sp, sn = m * mc, fc + (1 - m) * mc
    auc_d = (P * N * df["auc"] + 0.5 * (P * sn + sp * N + sp * sn)) / ((P + sp) * (N + sn))
    w = n / (n + s_tot)
    r_syn = (fc * r_fail + mc * 0.0) / s_tot.replace(0, np.nan)
    ls_d = w * df["ls_net"]
    top_d = (n * df["top_net"] + s_tot * (r_syn.fillna(0))) / (n + s_tot)      # 상위 5분의 1 에 s/5 개가 같은 비율로 끼므로 평균이 이렇게 된다
    mkt_d = (n * df["mkt"] + s_tot * r_syn.fillna(0)) / (n + s_tot)
    return auc_d, ls_d, top_d, mkt_d, float(r_fail)


# ---------------------------------------------------------------- 전체 실행

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    C = build_cache(use_cache=not a.no_cache)
    sig, parts = build_signals(C)
    res = {"기준": {"구간": {LABEL[h]: h for h in HORIZONS}, "평가 시작": str(EVAL_START.date()), "개발/시험 경계": str(DEV_END.date()),
                  "비용(한쪽)": COST_BY_SIZE, "대여료 연": BORROW_YEAR, "합성 최소 신호 수": COMBO_MIN,
                  "성공 기준": {"AUC 최소 상승": CRIT_MIN_LIFT, "Holm 보정 p": CRIT_ALPHA, "AUC>0.5 인 해 비율": CRIT_YEAR_SHARE,
                            "개발·시험 구간 모두 AUC>0.5": CRIT_SPLIT_BOTH, "비용 뒤 상위-하위>0": CRIT_NET_POSITIVE}},
           "종류별 주당 평균 종목 수": {}, "구간": {}}
    kinds = pd.Series(C["kind"])
    for h in HORIZONS:
        # 1차: 신호 순위를 '그 주 3억 이상 + 신호 있음' 안에서 매긴다. 순위 기준 집합은 구간과 무관하게 elig & tmask.
        base = C["elig"] & C["tmask"]
        base.loc[base.index < EVAL_START] = False
        ranks = combine(sig, parts, base)
        R, scores, fwd, rose, ok, cost, chosen = evaluate(C, ranks, h)
        cover = (scores["combo"].notna() & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
        out_h = {"신호": {}, "걸어가며 고른 신호": chosen}
        pvals_auc, pvals_ls = {}, {}
        for k in ALL:
            df = R[k]
            df["rose_rate"] = (rose.where(scores[k].notna() & ok).sum(axis=1) / (scores[k].notna() & ok).sum(axis=1).replace(0, np.nan)).reindex(df.index)
            s = summarize_signal(df, h)
            s["연도별"] = by_year(df)
            s["구간별"] = by_split(df)
            s["연도 중 AUC>0.5 비율"] = float(np.mean([v["AUC"] > 0.5 for v in s["연도별"].values()])) if s["연도별"] else float("nan")
            s["연도 중 상위-하위>0 비율(적중률)"] = float(np.mean([v["상위-하위(비용 뒤)"] > 0 for v in s["연도별"].values()])) if s["연도별"] else float("nan")
            s["크기별"] = by_size(scores, rose, fwd, ok, cost, C["mcap"], h, k)
            frac = (scores[k].notna() & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
            ad, lsd, topd, mktd, rfail = dilute(df, C, h, frac)
            s["가격 없는 폐지 종목 끼워 넣기(무작위 순위)"] = {"AUC": float(ad.mean()), "상위-하위(비용 뒤)": float(lsd.mean()), "상위(비용 뒤)": float(topd.mean()),
                                                  "전체 평균": float(mktd.mean()), "실패 규칙 평균 수익": rfail}
            out_h["신호"][k] = s
            pvals_auc[k] = s["AUC p(보정 전)"]
            pvals_ls[k] = s["상위-하위 p(보정 전)"]
        ha, hl = holm(pvals_auc), holm(pvals_ls)
        for k in ALL:
            out_h["신호"][k]["AUC p(구간 안 Holm)"] = ha[k]
            out_h["신호"][k]["상위-하위 p(구간 안 Holm)"] = hl[k]
        notD = ok & pd.DataFrame({c: C["kind"][c] != "D" for c in ok.columns}, index=ok.index)
        nd = {}
        for k in ALL:
            sc = scores[k].where(notD)
            a_, _, _ = weekly_auc(sc, rose, sc.notna())
            a_ = a_[(sc.notna().sum(axis=1) >= MIN_NAMES_WEEK)].dropna()
            nd[k] = float(a_.mean())
        out_h["폐지 종목을 빼면 AUC"] = nd
        cov = {}
        for kd in ("S", "X", "D"):
            cc = [c for c in ok.columns if C["kind"][c] == kd]
            tot = float(ok[cc].sum().sum())
            cov[kd] = {k: float((scores[k][cc].notna() & ok[cc]).sum().sum() / tot) for k in ALL if k != "adaptive"}
        out_h["종류별 신호 있는 비율"] = cov
        out_h["공통 표본 AUC"] = common_sample_auc(scores, rose, ok, h)
        out_h["가격 있는 인수합병 사례 오른 비율"] = C["merger_rate"][h]
        out_h["종류별 평균 종목 수"] = {kd: float((ok.loc[:, [c for c in ok.columns if C["kind"][c] == kd]]).sum(axis=1).mean()) for kd in ("S", "X", "D")}
        out_h["신호 있는 비율"] = {k: float(((scores[k].notna() & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)).mean()) for k in ALL}
        res["구간"][LABEL[h]] = out_h
        print(f"{LABEL[h]}:", {k: round(out_h["신호"][k]["AUC"], 4) for k in ALL}, flush=True)
    # 구간 전체에서 Holm (신호 8 x 구간 3 = 24개)
    allp = {f"{LABEL[h]}|{k}": res["구간"][LABEL[h]]["신호"][k]["AUC p(보정 전)"] for h in HORIZONS for k in ALL}
    allh = holm(allp)
    allp_ls = {f"{LABEL[h]}|{k}": res["구간"][LABEL[h]]["신호"][k]["상위-하위 p(보정 전)"] for h in HORIZONS for k in ALL}
    allh_ls = holm(allp_ls)
    verdict = {}
    for h in HORIZONS:
        for k in ALL:
            s = res["구간"][LABEL[h]]["신호"][k]
            s["AUC p(24개 Holm)"] = allh[f"{LABEL[h]}|{k}"]
            s["상위-하위 p(24개 Holm)"] = allh_ls[f"{LABEL[h]}|{k}"]
            spl = s["구간별"]
            both = all(v["AUC"] > 0.5 for v in spl.values()) and len(spl) == 2
            crit = {"AUC 상승 >= 0.01": s["AUC"] - 0.5 >= CRIT_MIN_LIFT, "Holm p < 0.05": s["AUC p(24개 Holm)"] < CRIT_ALPHA,
                    "AUC>0.5 인 해 >= 65%": s["연도 중 AUC>0.5 비율"] >= CRIT_YEAR_SHARE, "개발·시험 모두 AUC>0.5": both,
                    "비용 뒤 상위-하위 > 0": s["상위-하위(비용·대여료 뒤)"] > 0}
            s["기준 충족"] = crit
            rank_keys = [k2 for k2 in crit if k2 != "비용 뒤 상위-하위 > 0"]
            s["순위 기준 충족(앞 4개: 구별력만)"] = bool(all(crit[k2] for k2 in rank_keys))
            s["안정적으로 동전 던지기를 이김"] = bool(all(crit.values()))
            verdict[f"{LABEL[h]}|{k}"] = s["안정적으로 동전 던지기를 이김"]
    res["판정"] = verdict
    c = {k: v for k, v in C["terminal"].items()}
    res["폐지 규칙값"] = c
    res["폐지"] = {"사건 사유": C["ev_reason"], "가격 없는 사건 사유": C["synth_reason"], "가격 있는 사건": C["n_priced"], "가격 출처": C["priced_src"],
                 "가격 있는 인수 사례 행": C["priced_merger_rows"]}
    res["순위 기준만 충족"] = {f"{LABEL[h]}|{k}": res["구간"][LABEL[h]]["신호"][k]["순위 기준 충족(앞 4개: 구별력만)"] for h in HORIZONS for k in ALL}
    print("판정(전부):", {k: v for k, v in verdict.items() if v})
    print("순위 기준만:", [k for k, v in res["순위 기준만 충족"].items() if v])
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float, allow_nan=True), encoding="utf-8")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
