"""예측력 개선 실험 3차 — 새 자료(SEC 재무제표·내부자 거래, FINRA 공매도, 거시지표)와 새 모델 종류.

규칙은 1·2차와 같다: 결과가 2022-01-01 전에 끝난 주로만 학습·선택, 2022+ 만 채점, 특성은 그 주 끝에 공개된 값만
(공시는 '접수일' 기준, 공매도는 정산일+10일 뒤). 비교 횟수 전부 세고(1·2차 175개 + 이번), 시험 오차는 같은 주(h주 묶음)끼리
묶는 군집 방식으로 구하며, 다중비교 보정(본페로니) 기준을 함께 낸다.
    python research/data_sources.py           # 자료 내려받기 (SEC User-Agent 는 환경변수 STOCK_TREND_SEC_USER_AGENT)
    python research/predict_experiments3.py   # 결과: research/results3.json
"""

import argparse
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import equity_history as eh  # noqa: E402
import predict_experiments as px  # noqa: E402
import predict_experiments2 as p2  # noqa: E402

CACHE = HERE / "cache"
DATA = HERE.parent / "data"
SPLIT, VALID_START, HORIZONS = px.SPLIT, p2.VALID_START, px.HORIZONS
PRIOR_COMPARISONS = 175                 # 1차 32 + 2차 143
TALLY = []
FLOW = {"ni": ["NetIncomeLoss"], "gp": ["GrossProfit"], "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
        "rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
        "ocf": ["NetCashProvidedByUsedInOperatingActivities"],
        "wsh": ["WeightedAverageNumberOfDilutedSharesOutstanding"]}     # 표지 주식 수(dei)는 자료에 거의 없어 가중평균 희석주식수로 시총 계산
INST = {"assets": ["Assets"], "equity": ["StockholdersEquity"], "ca": ["AssetsCurrent"], "cl": ["LiabilitiesCurrent"],
        "ltd": ["LongTermDebtNoncurrent", "LongTermDebt"]}
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]
PATH_COLS = [f"kz{i}" for i in range(8)]
KEY = ["cik", "form", "fp", "period", "filed"]

GROUPS3 = {
    "가치(이익/시총, 장부/시총)": ["ep", "bm"],
    "총이익/자산(Novy-Marx)": ["gp_assets"],
    "발생액(Sloan)": ["accruals"],
    "자산 증가율": ["asset_growth"],
    "Piotroski F-score": ["fscore"],
    "이익 서프라이즈(전년 같은 분기 대비)": ["eps_surp"],
    "내부자 매수(13주)": ["ins_net_pct", "nbuy13", "ins_cluster"],
    "공매도(잔고일수·변화)": ["dtc", "si_chg"],
    "거시(VIX·금리차·신용스프레드·달러·유가)": ["vix", "vix_chg4", "yc", "credit", "credit_chg4", "dxy13", "oil13"],
    "리드-래그(대형주·섹터 지난주)": ["lead_rel", "sec_rel"],
    "같은 달 계절성(Heston-Sadka)": ["seas"],
    "HMM 고변동 국면 확률": ["p_hi"],
}
NEW_FEATS3 = sorted({f for g in GROUPS3.values() for f in g})
RANK_SIGNALS3 = ["ep", "bm", "gp_assets", "accruals", "asset_growth", "fscore", "eps_surp", "ins_net_pct", "nbuy13", "dtc",
                 "si_chg", "seas", "lead_rel", "sec_rel"]
MARKET_WIDE = {"mkt_up", "spy13", "tom", "vix", "vix_chg4", "yc", "credit", "credit_chg4", "dxy13", "oil13", "p_hi"} | {f"m{i}" for i in range(2, 13)}
BASE6 = ["mkt_up", "mom", "move", "high52", "volratio", "lvol"]


# ---------------------------------------------------------------- 통계 도우미 (군집·다중비교)

def norm_cdf(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def block_ids(weeks, h):
    """h주 길이로 이어진 주를 한 덩어리로 묶는 군집 번호 (겹치는 h주 결과가 서로 닮은 것을 반영)."""
    idx = (pd.DatetimeIndex(weeks) - pd.Timestamp("2000-01-02")).days.to_numpy() // 7
    return idx // max(h, 1)


def cluster_z(clusters, v):
    """평균과 군집 표준오차 -> (평균, SE, z)."""
    codes, _ = pd.factorize(clusters)
    n = len(v)
    m = float(np.mean(v))
    dev = np.bincount(codes, weights=v - m)
    se = float(np.sqrt(np.sum(dev ** 2)) / n)
    return m, se, (m / se if se > 0 else 0.0)


# ---------------------------------------------------------------- 자료 -> 특성

def load_fs_long():
    parts = [pd.read_csv(f, parse_dates=["period", "filed"]) for f in sorted(CACHE.glob("fs_*.csv.gz"))]
    return pd.concat(parts, ignore_index=True) if parts else None


def _coalesce(df, mapping):
    """태그 우선순위대로 한 공시·시점당 값 하나로 합쳐 넓은 표로. mapping: 이름 -> 태그 목록."""
    rows = []
    for name, tags in mapping.items():
        d = df[df["tag"].isin(tags)].copy()
        d["rank"] = d["tag"].map({t: i for i, t in enumerate(tags)})
        d["name"] = name
        rows.append(d)
    long = pd.concat(rows).sort_values(KEY + ["name", "prior", "rank"]).drop_duplicates(KEY + ["name", "prior"])
    long["col"] = np.where(long["prior"], long["name"] + "_p", long["name"])
    return long.pivot(index=KEY, columns="col", values="value")


def fs_filings(long):
    """공시(10-K/10-Q)마다 TTM 이익·현금흐름, 자산, 발생액 등 + F-score. 접수일(filed) 기준이라 미래 정보 없음."""
    long = long.copy()
    q = long["fp"].map({"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4})
    long["target_q"] = np.where(long["form"] == "10-K", 4, q)
    flow = long[long["tag"].isin(sum(FLOW.values(), [])) & (long["qtrs"] == long["target_q"])]
    inst = long[long["tag"].isin(sum(INST.values(), [])) & (long["qtrs"] == 0)]
    epsq = long[long["tag"].isin(EPS_TAGS) & (long["qtrs"] == 1) & (long["form"] == "10-Q")]
    wf, wi, we = _coalesce(flow, FLOW), _coalesce(inst, INST), _coalesce(epsq, {"eps": EPS_TAGS})
    w = pd.concat([wf, wi, we], axis=1).reset_index().sort_values(["cik", "filed"]).reset_index(drop=True)
    for c in ["ni", "gp", "cogs", "rev", "ocf", "assets", "equity", "ca", "cl", "ltd", "eps", "wsh",
              "ni_p", "gp_p", "cogs_p", "rev_p", "ocf_p", "assets_p", "equity_p", "ca_p", "cl_p", "ltd_p", "eps_p"]:
        if c not in w:
            w[c] = np.nan
    w["gp"] = w["gp"].fillna(w["rev"] - w["cogs"])
    w["gp_p"] = w["gp_p"].fillna(w["rev_p"] - w["cogs_p"])
    ttm = {k: np.full(len(w), np.nan) for k in ("ni", "gp", "ocf", "rev")}
    last = {}                                             # cik -> (결산일, {항목: 직전 10-K 연간 값})
    cik, form, per = w["cik"].to_numpy(), w["form"].to_numpy(), w["period"].to_numpy("datetime64[D]")
    cur = {k: w[k].to_numpy() for k in ttm}
    pri = {k: w[k + "_p"].to_numpy() for k in ttm}
    for i in range(len(w)):
        if form[i] == "10-K":
            for k in ttm:
                ttm[k][i] = cur[k][i]
            last[cik[i]] = (per[i], {k: cur[k][i] for k in ttm})
        elif cik[i] in last:
            lp, ann = last[cik[i]]
            gap = (per[i] - lp).astype(int)
            if 60 <= gap <= 300:                          # 직전 사업연도 말 이후 1~3분기째 공시
                for k in ttm:
                    ttm[k][i] = ann[k] + cur[k][i] - pri[k][i]
    out = pd.DataFrame({"cik": w["cik"], "filed": w["filed"], "form": w["form"], "assets": w["assets"],
                        "equity": w["equity"], "shares": w["wsh"], "eps_diff": w["eps"] - w["eps_p"]})
    for k in ttm:
        out[k + "_ttm"] = ttm[k]
    out["accruals"] = (out["ni_ttm"] - out["ocf_ttm"]) / out["assets"]
    out["gp_assets"] = out["gp_ttm"] / out["assets"]
    out["asset_growth"] = w["assets"] / w["assets_p"] - 1
    sig = pd.DataFrame({"a": w["ni"] / w["assets"] > 0, "b": w["ocf"] > 0,
                        "c": w["ni"] / w["assets"] > w["ni_p"] / w["assets_p"], "d": w["ocf"] > w["ni"],
                        "e": w["ltd"].fillna(0) / w["assets"] < w["ltd_p"].fillna(0) / w["assets_p"],
                        "f": w["ca"] / w["cl"] > w["ca_p"] / w["cl_p"],
                        "g": w["gp"] / w["rev"] > w["gp_p"] / w["rev_p"], "h": w["rev"] / w["assets"] > w["rev_p"] / w["assets_p"]})
    need = {"a": ["ni", "assets"], "b": ["ocf"], "c": ["ni", "assets", "ni_p", "assets_p"], "d": ["ocf", "ni"],
            "e": ["assets", "assets_p"], "f": ["ca", "cl", "ca_p", "cl_p"], "g": ["gp", "rev", "gp_p", "rev_p"],
            "h": ["rev", "assets", "rev_p", "assets_p"]}
    known = pd.DataFrame({k: w[cols].notna().all(axis=1) for k, cols in need.items()})
    score = sig.where(known).astype(float).sum(axis=1)
    out["fscore"] = np.where((known.sum(axis=1) >= 6) & (w["form"] == "10-K"), score, np.nan)
    out["fscore"] = out.groupby("cik")["fscore"].ffill()
    return out


def fundamentals_weekly(B, close, long):
    """B(주, 종목)에 그 주까지 접수된 가장 최근 공시의 특성을 붙인다. 공시가 15개월 넘게 묵으면 비움."""
    tk = pd.read_csv(CACHE / "tickers.csv").drop_duplicates("ticker")
    filings = fs_filings(long).merge(tk, on="cik")
    filings["fweek"] = filings["filed"].dt.to_period("W-SAT").dt.start_time
    filings = filings.sort_values("fweek")
    left = B[["week", "ticker"]].reset_index().sort_values("week")
    cols = ["ticker", "fweek", "ni_ttm", "equity", "shares", "accruals", "gp_assets", "asset_growth", "fscore", "eps_diff"]
    m = pd.merge_asof(left, filings[cols], left_on="week", right_on="fweek", by="ticker", direction="backward")
    m = m.set_index("index").sort_index()
    stale = (m["week"] - m["fweek"]).dt.days > 450
    m.loc[stale, cols[2:]] = np.nan
    key = pd.MultiIndex.from_frame(B[["week", "ticker"]])
    price = pd.Series(close.stack(future_stack=True).reindex(key).to_numpy(), index=B.index)
    cap = m["shares"] * price
    out = pd.DataFrame({"ep": m["ni_ttm"] / cap, "bm": m["equity"] / cap, "gp_assets": m["gp_assets"], "accruals": m["accruals"],
                        "asset_growth": m["asset_growth"], "fscore": m["fscore"], "eps_surp": m["eps_diff"] / price,
                        "mktcap": cap})
    return out.replace([np.inf, -np.inf], np.nan)


def insider_weekly(B, weeks, cap):
    files = sorted(CACHE.glob("ins_*.csv.gz"))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f, parse_dates=["filed"]) for f in files])
    d["week"] = d["filed"].dt.to_period("W-SAT").dt.start_time
    d["buy"] = np.where(d["sign"] > 0, d["value"], 0.0)
    d["net"] = d["sign"] * d["value"]
    wk = d.groupby(["week", "ticker"]).agg(net=("net", "sum")).reset_index()
    buyers = d[d["sign"] > 0].groupby(["week", "ticker"])["owner"].nunique().rename("nb").reset_index()
    wk = wk.merge(buyers, on=["week", "ticker"], how="left").fillna({"nb": 0})

    def roll(c):
        return wk.pivot(index="week", columns="ticker", values=c).reindex(weeks).fillna(0).rolling(13, min_periods=1).sum().stack()

    key = pd.MultiIndex.from_frame(B[["week", "ticker"]])
    net = pd.Series(roll("net").reindex(key).fillna(0).to_numpy(), index=B.index)
    nb = pd.Series(roll("nb").reindex(key).fillna(0).to_numpy(), index=B.index)
    return pd.DataFrame({"ins_net_pct": net / cap, "nbuy13": nb, "ins_cluster": (nb >= 3).astype(float)}).replace([np.inf, -np.inf], np.nan)


def short_weekly(B):
    f = CACHE / "short_interest.csv.gz"
    if not f.exists():
        return None
    d = pd.read_csv(f, parse_dates=["settlementDate"])
    d["avail"] = (d["settlementDate"] + pd.Timedelta(days=10)).dt.to_period("W-SAT").dt.start_time    # 공표 지연 반영
    d["dtc"] = d["daysToCoverQuantity"]
    d["si_chg"] = (d["currentShortPositionQuantity"] / d["previousShortPositionQuantity"].replace(0, np.nan) - 1).clip(-1, 3)
    d = d.rename(columns={"symbolCode": "ticker"}).sort_values("avail")
    left = B[["week", "ticker"]].reset_index().sort_values("week")
    m = pd.merge_asof(left, d[["ticker", "avail", "dtc", "si_chg"]], left_on="week", right_on="avail", by="ticker")
    m = m.set_index("index").sort_index()
    m.loc[(m["week"] - m["avail"]).dt.days > 45, ["dtc", "si_chg"]] = np.nan
    return m[["dtc", "si_chg"]]


def macro_weekly():
    """주간(그 주 마지막 관측) 거시지표와 파생 특성. 인덱스 = 일요일 시작 주."""
    d = pd.read_csv(CACHE / "macro_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    wk = d.groupby(d.index.to_period("W-SAT").start_time).last()
    return pd.DataFrame({"vix": wk["vix"], "vix_chg4": wk["vix"] / wk["vix"].shift(4) - 1, "yc": wk["tnx"] - wk["irx"],
                         "credit": wk["credit"], "credit_chg4": wk["credit"] - wk["credit"].shift(4),
                         "dxy13": wk["dxy"] / wk["dxy"].shift(13) - 1, "oil13": wk["oil"] / wk["oil"].shift(13) - 1,
                         "spx": wk["spx"]})


def fit_hmm2(r, iters=60):
    """2상태 가우시안 HMM (Baum-Welch). 상태 1 = 변동성이 큰 쪽이 되도록 정렬해서 돌려준다."""
    r = np.asarray(r, float)
    mu, sd = np.array([r.mean(), r.mean()]), np.array([r.std() * 0.6, r.std() * 1.6])
    A, pi = np.array([[0.95, 0.05], [0.1, 0.9]]), np.array([0.5, 0.5])
    for _ in range(iters):
        Bm = np.exp(-0.5 * ((r[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        al, c = np.zeros_like(Bm), np.zeros(len(r))
        al[0] = pi * Bm[0]
        c[0] = al[0].sum()
        al[0] /= c[0]
        for t in range(1, len(r)):
            al[t] = (al[t - 1] @ A) * Bm[t]
            c[t] = al[t].sum()
            al[t] /= c[t]
        be = np.ones_like(Bm)
        for t in range(len(r) - 2, -1, -1):
            be[t] = (A @ (Bm[t + 1] * be[t + 1])) / c[t + 1]
        g = al * be
        xi = (al[:-1, :, None] * A[None] * (Bm[1:] * be[1:])[:, None, :] / c[1:, None, None]).sum(0)
        A = xi / xi.sum(1, keepdims=True)
        pi = g[0]
        mu = (g * r[:, None]).sum(0) / g.sum(0)
        sd = np.sqrt((g * (r[:, None] - mu) ** 2).sum(0) / g.sum(0)).clip(1e-4)
    o = np.argsort(sd)
    return {"mu": mu[o], "sd": sd[o], "A": A[np.ix_(o, o)], "pi": pi[o]}


def filter_hmm2(par, r):
    """과거만 쓰는 필터링 확률 P(고변동 상태 | 그 주까지의 수익률)."""
    r = np.asarray(r, float)
    p, out = par["pi"].copy(), np.zeros(len(r))
    for t in range(len(r)):
        b = np.exp(-0.5 * ((r[t] - par["mu"]) / par["sd"]) ** 2) / par["sd"]
        p = (p @ par["A"] if t else p) * b
        p /= p.sum()
        out[t] = p[1]
    return out


def seasonality(close, spy, weeks):
    """같은 달 계절성: 그 종목의 (SPY 대비) 월 수익을 과거 같은 달들로 평균 (현재 연도 이전만, 2개 이상일 때).
    주 t 의 값 = 다음 주가 속한 달의 과거 평균."""
    fri = pd.DatetimeIndex(weeks) + pd.Timedelta(days=5)
    mon = pd.PeriodIndex(fri, freq="M")
    mclose = close.groupby(mon).last()
    mspy = spy.groupby(mon).last()
    mret = (mclose / mclose.shift(1) - 1).sub(mspy / mspy.shift(1) - 1, axis=0)
    months = mret.index.month
    out = pd.DataFrame(np.nan, index=mret.index, columns=mret.columns)
    for m in range(1, 13):
        sel = mret[months == m]
        cs = sel.fillna(0).cumsum().shift(1)
        cn = sel.notna().astype(float).cumsum().shift(1)
        out.loc[sel.index] = (cs / cn.where(cn >= 2)).to_numpy()
    nxt = pd.PeriodIndex(fri + pd.Timedelta(days=7), freq="M")
    res = out.reindex(nxt)
    res.index = weeks
    return res


def leadlag(ret, spy_ret, sector, mcap, n_lead=5):
    """같은 섹터 대형주(시총 상위 n_lead)의 그 주 평균 수익 - SPY, 그리고 섹터 전체 평균 - SPY. 대형주 자신의 값은 NaN."""
    lead = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    sec_all = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    for _, names in sector.groupby(sector).groups.items():
        cols = [c for c in names if c in ret.columns]
        if len(cols) < 8:
            continue
        top = sorted(cols, key=lambda c: -(mcap.get(c) or 0))[:n_lead]
        lead_r, sec_r = ret[top].mean(axis=1), ret[cols].mean(axis=1)
        for c in cols:
            lead[c], sec_all[c] = lead_r, sec_r
        lead[top] = np.nan
    return lead.sub(spy_ret, axis=0), sec_all.sub(spy_ret, axis=0)


# ---------------------------------------------------------------- 패널 만들기

def build_panel3():
    B = p2.build_universe()
    frame = pd.read_csv(eh.WEEKLY, dtype={"symbol": str}, parse_dates=["session"])
    frame["week"] = frame["session"].dt.to_period("W-SAT").dt.start_time
    close = frame.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
    spy = pd.read_csv(DATA / "spy_weekly.csv", parse_dates=["session"])
    spy = spy.set_index(spy["session"].dt.to_period("W-SAT").dt.start_time)["close"]
    weeks = pd.date_range(close.index.min(), close.index.max(), freq="7D")
    close, spy = close.reindex(weeks), spy.reindex(weeks)
    ret, spy_ret = close / close.shift(1) - 1, spy / spy.shift(1) - 1
    profiles = eh.load_profiles()
    sector = pd.Series({s: p.sector for s, p in profiles.items() if p.sector})
    mcap = {s: p.market_cap for s, p in profiles.items()}
    key = pd.MultiIndex.from_frame(B[["week", "ticker"]])

    def take(df):
        return pd.Series(df.stack(future_stack=True).reindex(key).to_numpy(), index=B.index)

    lead, secr = leadlag(ret, spy_ret, sector, mcap)
    B["lead_rel"], B["sec_rel"] = take(lead), take(secr)
    B["seas"] = take(seasonality(close, spy, weeks))
    z = (ret / ret.rolling(26, min_periods=20).std().clip(lower=1e-4)).clip(-5, 5)
    for i in range(8):
        B[f"kz{i}"] = take(z.shift(i))
    long = load_fs_long()
    if long is not None:
        B = B.join(fundamentals_weekly(B, close, long))
    else:
        for c in ("ep", "bm", "gp_assets", "accruals", "asset_growth", "fscore", "eps_surp", "mktcap"):
            B[c] = np.nan
    ins = insider_weekly(B, weeks, B["mktcap"])
    for c in ("ins_net_pct", "nbuy13", "ins_cluster"):
        B[c] = ins[c] if ins is not None else np.nan
    sh = short_weekly(B)
    for c in ("dtc", "si_chg"):
        B[c] = sh[c] if sh is not None else np.nan
    mac = macro_weekly()
    for c in ("vix", "vix_chg4", "yc", "credit", "credit_chg4", "dxy13", "oil13"):
        B[c] = B["week"].map(mac[c])
    spx = mac["spx"].dropna()
    r = np.log(spx / spx.shift(1)).dropna()
    par = fit_hmm2(r[r.index < SPLIT].to_numpy())
    B["p_hi"] = B["week"].map(pd.Series(filter_hmm2(par, r.to_numpy()), index=r.index))
    return B, mac


# ---------------------------------------------------------------- 비교

def evaluate_p(yte, p, base, clusters, name, h, ycol, ref=None):
    """모델 확률 p 를 기준 비율(과 선택적으로 참조 모델)과 같은 행에서 비교. 군집 SE 로 z·p."""
    pb = np.full(len(yte), base)
    brier = (p - yte) ** 2 - (pb - yte) ** 2
    m, se, z = cluster_z(clusters, brier)
    out = {"이름": name, "h": h, "목표": ycol, "건수": int(len(yte)), "시험 비율": float(yte.mean()),
           "기준선 Brier": float(np.mean((pb - yte) ** 2)), "모델 Brier": float(np.mean((p - yte) ** 2)),
           "Brier 차이": m, "SE": se, "p(개선)": norm_cdf(z), "Brier 구간": p2.week_ci(clusters, brier),
           "AUC": p2.auc(p, yte)}
    if not ycol.startswith("tail"):
        out["모델 적중"], out["기준선 적중"] = float(np.mean((p > 0.5) == (yte > 0.5))), float(np.mean((pb > 0.5) == (yte > 0.5)))
    if ref is not None:
        m2, _, z2 = cluster_z(clusters, (p - yte) ** 2 - (ref - yte) ** 2)
        out["참조 대비 차이"], out["참조 p(개선)"] = m2, norm_cdf(z2)
    return out


def make_logreg(kind, C):
    """L1/L2 로지스틱. scikit-learn 1.10+ 는 penalty 대신 l1_ratio 를 쓰므로 둘 다 지원."""
    import inspect
    import warnings

    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings("ignore", category=FutureWarning)
    solver = "liblinear" if kind == "l1" else "lbfgs"
    if "penalty" in inspect.signature(LogisticRegression.__init__).parameters:
        return LogisticRegression(penalty=kind, C=C, solver=solver, max_iter=300)
    return LogisticRegression(l1_ratio=1.0 if kind == "l1" else 0.0, C=C, solver=solver, max_iter=300)


def run_model(train, test, ycol, feats, kind, h, name, ref_series=None, count=True, min_rows=3000, **kw):
    """kind: logit | gbm | l1 | l2 | knn | split. 반환: (결과 dict, 확률 Series(시험 행 인덱스))."""
    fill = kind in ("gbm", "l1", "l2", "knn", "split")
    tr, te = (train, test) if fill else (train.dropna(subset=feats), test.dropna(subset=feats))
    ytr, yte = tr[ycol].to_numpy(float), te[ycol].to_numpy(float)
    if not ycol.startswith("tail"):
        ytr, yte = (ytr > 0).astype(float), (yte > 0).astype(float)
    if len(tr) < min_rows or len(te) < min_rows or ytr.min() == ytr.max():
        return None, None
    Xtr, Xte = tr[feats].to_numpy(float), te[feats].to_numpy(float)
    if kind in ("l1", "l2", "knn", "split"):
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    if kind == "logit":
        p = px.predict_logit(px.fit_logit(Xtr, ytr), Xte)
    elif kind == "gbm":
        g = p2.make_gbm()
        if "leaf" in kw:
            g.set_params(min_samples_leaf=kw["leaf"])
        p = g.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    elif kind in ("l1", "l2"):
        lo, hi = np.percentile(Xtr, [1, 99], axis=0)
        mu, sd = np.clip(Xtr, lo, hi).mean(0), np.clip(Xtr, lo, hi).std(0) + 1e-9

        def f(X):
            return (np.clip(X, lo, hi) - mu) / sd

        mdl = make_logreg(kind, kw["C"])
        p = mdl.fit(f(Xtr), ytr).predict_proba(f(Xte))[:, 1]
    elif kind == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        p = KNeighborsClassifier(n_neighbors=kw["k"], algorithm="kd_tree", n_jobs=-1).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    else:                                                  # split: HMM 고변동 확률 > 0.5 인지로 나눠 따로 학습
        reg_tr, reg_te = tr["p_hi"].to_numpy() > 0.5, te["p_hi"].to_numpy() > 0.5
        p = np.full(len(te), ytr.mean())
        for r in (False, True):
            a, b = reg_tr == r, reg_te == r
            if a.sum() > 2000 and b.any() and ytr[a].min() != ytr[a].max():
                p[b] = px.predict_logit(px.fit_logit(Xtr[a], ytr[a]), Xte[b])
    if count:
        TALLY.append(name)
    ref = None
    if ref_series is not None:
        ref = ref_series.reindex(te.index).to_numpy()
        ref = None if np.isnan(ref).any() else ref
    return evaluate_p(yte, p, float(ytr.mean()), block_ids(te["week"], h), name, h, ycol, ref), pd.Series(p, index=te.index)


def choose_by_validation(train_all, ycol, feats, kind, h, grid_key, grid):
    """2018~19(결과 2020 전) 학습 → 2020~21 검증 Brier 가 가장 낮은 값을 고른다. 시험 자료는 보지 않는다."""
    early = train_all[train_all["week"] + pd.Timedelta(days=7 * h) < VALID_START]
    valid = train_all[train_all["week"] >= VALID_START]
    best, best_b = grid[0], np.inf
    for g in grid:
        r, _ = run_model(early, valid, ycol, feats, kind, h, "_val", count=False, **{grid_key: g})
        if r is not None and r["모델 Brier"] < best_b:
            best, best_b = g, r["모델 Brier"]
    return best


# ---------------------------------------------------------------- 시장(SPX) 타이밍

def run_market_timing(mac):
    """SPX 방향 (다음 h주 상승?) vs 학습 비율. 거시 / 추세 / 둘 다(+GBM). 2003~2021 학습, 2022+ 시험."""
    spx = mac["spx"].dropna()
    d = mac.loc[spx.index].copy()
    d["spx_above40"] = (spx > spx.rolling(40).mean()).astype(float)
    d["spx13"] = spx / spx.shift(13) - 1
    d["rv13"] = np.log(spx / spx.shift(1)).rolling(13).std()
    macro = ["vix", "vix_chg4", "yc", "credit", "credit_chg4", "dxy13", "oil13"]
    trend = ["spx_above40", "spx13", "rv13"]
    sets = [("거시", macro, "logit"), ("추세", trend, "logit"), ("거시+추세", macro + trend, "logit"), ("거시+추세", macro + trend, "gbm")]
    out = []
    for h in HORIZONS:
        d["y"] = spx.shift(-h) / spx - 1
        d["week"] = d.index
        dd = d.dropna(subset=["y"] + macro + trend)
        dd = dd[dd["week"] >= "2003-01-01"]
        tr, te = dd[dd["week"] + pd.Timedelta(days=7 * h) < SPLIT], dd[dd["week"] >= SPLIT]
        for name, feats, kind in sets:
            r, _ = run_model(tr, te, "y", feats, kind, h, f"시장타이밍:{name}:{kind}:{h}주", min_rows=100, leaf=40)
            if r:
                out.append(r)
    return out


# ---------------------------------------------------------------- 순위 평가 (새 신호)

def run_ranking3(B):
    res = []
    for h in HORIZONS:
        y = f"fret{h}"
        train, test = px.split_xy(B, None, h)
        test = test.copy()
        for s in RANK_SIGNALS3:
            ic_tr = p2.weekly_rank_ic(train, s, y)
            if len(ic_tr) < 20:
                continue
            sign = 1.0 if ic_tr.mean() >= 0 else -1.0
            test["_s"] = sign * test[s]
            ic = p2.series_stats(p2.weekly_rank_ic(test, "_s", y), h)
            sp = p2.series_stats(p2.quintile_spread(test, "_s", y), h)
            TALLY.append(f"순위3:{s}:{h}주")
            if ic and sp:
                res.append({"h": h, "신호": s, "방향(학습)": "+" if sign > 0 else "-", "학습 IC": float(ic_tr.mean()),
                            "IC": ic["평균"], "IC 구간": ic["구간"], "IC t": ic["t"], "상하위 차이": sp["평균"],
                            "차이 구간": sp["구간"], "차이 t": sp["t"], "주 수": ic["주 수"]})
    return res


# ---------------------------------------------------------------- 실행

def run_direction(A, res):
    for h in HORIZONS:
        y = f"ex{h}"
        train, test = px.split_xy(A.dropna(subset=[y]), None, h)
        for name, feats in GROUPS3.items():
            r, _ = run_model(train, test, y, feats, "logit", h, f"{name}|{y}")
            if r:
                res["groups"].append(r)
        allf = [f for f in p2.ALL_GBM + NEW_FEATS3 if f != "month"]
        r, _ = run_model(train, test, y, allf, "gbm", h, f"GBM(새 특성 포함)|{y}")
        if r:
            res["models"].append(r)
        for kind in ("l1", "l2"):
            C = choose_by_validation(train, y, allf, kind, h, "C", (0.003, 0.03, 0.3))
            r, _ = run_model(train, test, y, allf, kind, h, f"{kind.upper()} 로지스틱(C={C})|{y}", C=C)
            if r:
                res["models"].append(r)
        stock = [f for f in allf if f not in MARKET_WIDE]
        r, _ = run_model(train, test, y, stock, "gbm", h, f"GBM(종목 특성만)|{y}")
        if r:
            res["models"].append(r)
        for kind in ("l1", "l2"):
            C = choose_by_validation(train, y, stock, kind, h, "C", (0.003, 0.03, 0.3))
            r, _ = run_model(train, test, y, stock, kind, h, f"{kind.upper()} 로지스틱(종목 특성만, C={C})|{y}", C=C)
            if r:
                res["models"].append(r)
        k = choose_by_validation(train, y, PATH_COLS, "knn", h, "k", (100, 500))
        r, _ = run_model(train, test, y, PATH_COLS, "knn", h, f"kNN 경로모양(k={k})|{y}", k=k)
        if r:
            res["models"].append(r)
        r1, p1 = run_model(train, test, y, BASE6 + ["p_hi"], "logit", h, f"단일 로지스틱(6+국면확률)|{y}")
        r2, _ = run_model(train, test, y, BASE6 + ["p_hi"], "split", h, f"국면별 로지스틱(HMM)|{y}", ref_series=p1)
        res["models"].extend(r for r in (r1, r2) if r)
        # 앙상블: 검증(2020~21)에서 Brier 가 가장 낮았던 3개 신호 묶음의 확률 평균
        early = train[train["week"] + pd.Timedelta(days=7 * h) < VALID_START]
        valid = train[train["week"] >= VALID_START]
        pool = {**GROUPS3, **{f"R2:{k2}": v for k2, v in p2.GROUPS.items()}}
        scored = []
        for name, feats in pool.items():
            if train[feats].notna().all(axis=1).mean() < 0.6:
                continue
            r, _ = run_model(early, valid, y, feats, "logit", h, "_val", count=False)
            if r is not None:
                scored.append((r["Brier 차이"], name, feats))
        top = sorted(scored, key=lambda t: t[0])[:3]
        ps = [run_model(train, test, y, f, "logit", h, "_member", count=False)[1] for _, _, f in top]
        if len(top) == 3 and all(p is not None for p in ps):
            idx = ps[0].index.intersection(ps[1].index).intersection(ps[2].index)
            avg = (ps[0].reindex(idx) + ps[1].reindex(idx) + ps[2].reindex(idx)) / 3
            yte = (test.loc[idx, y] > 0).to_numpy(float)
            e = evaluate_p(yte, avg.to_numpy(), float((train[y] > 0).mean()), block_ids(test.loc[idx, "week"], h),
                           f"앙상블(검증 상위3: {', '.join(n for _, n, _ in top)})|{y}", h, y)
            TALLY.append(e["이름"])
            res["models"].append(e)


def run_tail(A, res):
    ref_feats = ["lvol", "ivol", "beta", "max4", "low52", "mom"]
    extra = {"참조+가치·수익성·발생액·F-score": ["bm", "ep", "gp_assets", "accruals", "fscore"],
             "참조+내부자 매수": ["ins_net_pct", "nbuy13", "ins_cluster"], "참조+공매도": ["dtc", "si_chg"],
             "참조+거시": ["vix", "vix_chg4", "yc", "credit", "credit_chg4"]}
    for y, h in (("tail4", 4), ("tail12", 12)):
        train, test = px.split_xy(A.dropna(subset=[y]), None, h)
        rr, ref_p = run_model(train, test, y, ref_feats, "logit", h, f"큰하락 참조(변동성+5)|{y}")
        if rr:
            res["tail"].append(rr)
        for name, add in extra.items():
            r, _ = run_model(train, test, y, ref_feats + add, "logit", h, f"{name}|{y}", ref_series=ref_p)
            if r:
                res["tail"].append(r)
        r, _ = run_model(train, test, y, [f for f in p2.ALL_GBM + NEW_FEATS3 if f != "month"], "gbm", h, f"GBM(전체)|{y}", ref_series=ref_p)
        if r:
            res["tail"].append(r)
        if h == 4:
            k = choose_by_validation(train, y, PATH_COLS, "knn", h, "k", (100, 500))
            r, _ = run_model(train, test, y, PATH_COLS, "knn", h, f"kNN 경로모양(k={k})|{y}", k=k, ref_series=ref_p)
            if r:
                res["tail"].append(r)


def run_all():
    B, mac = build_panel3()
    A = B[B["move"].abs() >= px.MIN_MOVE].reset_index(drop=True)
    res = {"universe_all": int(len(B)), "universe_spike": int(len(A)),
           "coverage": {c: float(A[c].notna().mean()) for c in NEW_FEATS3},
           "groups": [], "models": [], "tail": [], "market": [], "ranking": []}
    run_direction(A, res)
    run_tail(A, res)
    res["market"] = run_market_timing(mac)
    res["ranking"] = run_ranking3(B)
    res["tally3"] = len(TALLY)
    res["tally_total"] = PRIOR_COMPARISONS + len(TALLY)
    res["bonferroni_p"] = 0.05 / res["tally_total"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results3.json"))
    a = ap.parse_args()
    out = run_all()
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; round-3 comparisons", out["tally3"], "total", out["tally_total"])
