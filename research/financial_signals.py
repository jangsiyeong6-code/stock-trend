"""과거 재무제표의 흐름(증가·감소)이 나온 뒤 주가가 어떻게 움직였는가? (연구만. 앱 화면·주간 갱신은 바꾸지 않는다. 규칙 기반, AI/LLM 없음.)
설명: docs/FINANCIAL_SIGNALS.md

    python -W ignore research/financial_signals.py [--out research/results_financial_signals.json]

설계 (결과를 보기 전에 정했다):
  * 사건 = 회사가 정기보고서(10-Q·10-K·20-F·40-F)를 처음 낸 날(공시일, 정정본 아님). 그날까지 알려진 값만 쓴다: 1년 전 같은 분기 값은 '공시일 이전에 나온 가장 최근 버전'이다
    (나중에 재작성된 값은 쓰지 않는다). 같은 공시일에 분기 줄과 연간 줄이 같이 있으면 분기 줄, 분기 줄이 없는 회사(외국 회사 등)는 연간 줄.
  * 신호는 모두 '클수록 좋다'로 방향을 맞춘다 (빚 증가·주식 수 증가·발생액 큼은 부호를 뒤집는다).
  * 수익률 = 공시일 '다음 거래일' 종가에 사서(공시 당일 반응은 놓친다고 본다) 30일·182일·365일 뒤(그날 이전 마지막 거래일) 종가. 수정종가 기준.
    비교: SPY 같은 기간 수익률(초과 = 종목 − SPY), 같은 달 공시된 전체 종목 평균(동일가중 시장).
  * 상장폐지: 보유 기간 끝이 폐지 뒤면 마지막 가격(인수합병) 또는 자료 창고 delisted_final_values 의 마지막 값(파산 등: 보통 −100%)을 쓴다.
    값을 모르는 나쁜 폐지(파산·요건 미달·기타)는 마지막 가격 그대로(본 분석)와 −100%(비관적 민감도)를 둘 다 낸다.
  * 표본: 공시일 원래 종가 x 발행주식수(그날까지 공시된 표지 주식 수) 로 본 시가총액이 3억 달러 이상. 외국 회사 포함('전체')과 제외('외국 제외') 둘 다.
  * 구간(5분위)은 같은 달에 공시한 종목끼리 순위로 나눈다 (시장 분위기 차이를 없앰). 월별 IC(순위상관)의 평균과 t 값, 해마다 위-아래 차이의 부호를 본다.
"""
import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

DATA = ROOT / "data"
OUT = HERE / "results_financial_signals.json"

MAIN_FORMS = ("10-Q", "10-K", "20-F", "40-F")
HORIZON_DAYS = {"1개월": 30, "6개월": 182, "1년": 365}
MIN_MCAP = 300e6
LARGE_MCAP, SMALL_MCAP = 10e9, 2e9
FIRST_FILED = "2010-01-01"
MIN_CELL = 30                       # 같은 달·같은 집단에서 구간을 나누려면 최소 이만큼
MIN_YEAR_N = 100                    # 해마다 표에 넣으려면 위·아래 구간에 합쳐 이만큼
PRICE_GAP_DAYS = 7
DELIST_GAP_DAYS = 120
WIN = (0.01, 0.99)
BAD_REASONS = ("파산", "상장 요건 미달·자진", "기타(사유 불명)")
COST_ROUNDTRIP = 0.01               # 오고 가는 비용 가정 (1%p, 작은 종목 기준. 큰 종목은 더 낮다)

# 신호: 이름 -> (한글 설명, 구간 수). 구간 수 5 = 5분위, 나머지는 값으로 나눈 칸
SIGNALS = {
    "rev_yoy": ("매출 성장률(1년 전 같은 분기 대비)", 5),
    "rev_accel": ("매출 성장 가속(이번 성장률 − 직전 분기 성장률)", 5),
    "ni_growth": ("순이익 성장률(1년 전 순이익이 흑자인 회사만)", 5),
    "ni_chg_assets": ("순이익 변화 ÷ 총자산", 5),
    "eps_surprise": ("EPS 변화 ÷ 주가(같은 분기 1년 전 대비 '서프라이즈')", 5),
    "op_margin_chg": ("영업이익률 변화(1년 전 같은 분기 대비)", 5),
    "net_margin_chg": ("순이익률 변화(1년 전 같은 분기 대비)", 5),
    "cfo_vs_ni": ("영업현금흐름 − 순이익 (÷ 총자산, 클수록 이익의 질이 좋음)", 5),
    "fcf_pos": ("잉여현금흐름이 플러스인가", 2),
    "fcf_chg": ("잉여현금흐름 변화 ÷ 총자산", 5),
    "debt_chg": ("빚 감소 ÷ 총자산 (빚이 줄수록 큼)", 5),
    "cash_chg": ("현금 변화 ÷ 총자산", 5),
    "share_chg": ("주식 수 감소율 (자사주 매입 +, 희석 −)", 5),
    "growth_streak": ("매출이 연속으로 늘어난 분기 수 (0 / 1–2 / 3–4 / 5 이상)", 4),
    "fscore": ("피오트로스키식 재무 점수(9점 만점으로 환산, 0–3 / 4–5 / 6–7 / 8–9)", 4),
}
FSCORE_BINS = (3.5, 5.5, 7.5)
STREAK_BINS = (0.5, 2.5, 4.5)
CONTROLS = ("log_mcap", "vol60", "mom126")


# ---------------------------------------------------------------- 순수 함수 (tests/test_financial_signals.py)

def safe_div(a, b):
    """a / b, b 가 0 이거나 없으면 NaN."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return np.where((b == 0) | ~np.isfinite(out), np.nan, out)


def growth(cur, prior):
    """성장률 = 이번 / 1년 전 − 1. 1년 전이 0 이하이면 정의할 수 없어 NaN."""
    cur, prior = np.asarray(cur, float), np.asarray(prior, float)
    return np.where(prior > 0, safe_div(cur, prior) - 1.0, np.nan)


def prior_year_version(events, rows, days=365, tol=20, fields=()):
    """사건마다 '1년 전 같은 기간'의 값을 붙인다 (열 이름 끝에 _py). 사건의 공시일 이전(같은 날 포함)에 공시된 가장 최근 버전만 쓴다 = 나중 재작성값은 보지 않는다.
    events: cik, ptype, period_end, filed, eid 열. rows: 모든 공시 버전 줄(cik, ptype, period_end, filed + fields)."""
    per = rows[["cik", "ptype", "period_end"]].drop_duplicates().rename(columns={"period_end": "pe_prior"}).sort_values("pe_prior")
    per["target"] = per["pe_prior"]
    e = events[["eid", "cik", "ptype", "period_end", "filed"]].copy()
    e["target"] = e["period_end"] - pd.Timedelta(days=days)
    e = pd.merge_asof(e.sort_values("target"), per, on="target", by=["cik", "ptype"], direction="nearest", tolerance=pd.Timedelta(days=tol))
    e = e.dropna(subset=["pe_prior"]).sort_values("filed")
    r = rows[["cik", "ptype", "period_end", "filed", *fields]].rename(columns={"period_end": "pe_prior", **{f: f + "_py" for f in fields}})
    r = r.sort_values("filed")
    m = pd.merge_asof(e[["eid", "cik", "ptype", "pe_prior", "filed"]], r, on="filed", by=["cik", "ptype", "pe_prior"], direction="backward")
    return m.drop(columns=["cik", "ptype", "filed"]).rename(columns={"pe_prior": "period_end_py"})


def consecutive_streak(pos, gap_ok, cik):
    """연속으로 pos 가 참인 횟수(행은 cik·기간 순서). gap_ok 가 거짓(앞 사건과 기간이 끊김)이면 새로 센다. pos 가 아니면 0."""
    pos = np.asarray(pos, bool)
    gap_ok = np.asarray(gap_ok, bool)
    s = pd.DataFrame({"pos": pos, "brk": (~pos) | (~gap_ok), "cik": np.asarray(cik)})
    s["blk"] = s.groupby("cik")["brk"].cumsum()
    return s.groupby(["cik", "blk"])["pos"].cumsum().to_numpy().astype(int)


def fscore(d):
    """피오트로스키식 9점 중 계산 가능한 항목의 비율 x 9. 항목: 이익 흑자, 영업현금흐름 흑자, 총자산이익률 개선, 현금흐름 > 순이익, 부채 비율 하락,
    유동비율 개선, 주식 수 안 늘어남(0.5% 이내), 매출총이익률 개선, 총자산회전율 개선. 5개 미만만 계산되면 NaN. d 는 현재(열)와 1년 전(열_py) 값."""
    items = []

    def add(cond, ok):
        items.append(np.where(ok, np.asarray(cond).astype(float), np.nan))

    def col(name):
        return np.asarray(d[name], float)

    roa, roa_py = safe_div(col("net_income"), col("total_assets")), safe_div(col("net_income_py"), col("total_assets_py"))
    add(col("net_income") > 0, np.isfinite(col("net_income")))
    add(col("cfo") > 0, np.isfinite(col("cfo")))
    add(roa > roa_py, np.isfinite(roa) & np.isfinite(roa_py))
    add(col("cfo") > col("net_income"), np.isfinite(col("cfo")) & np.isfinite(col("net_income")))
    lev, lev_py = safe_div(col("total_liabilities"), col("total_assets")), safe_div(col("total_liabilities_py"), col("total_assets_py"))
    add(lev < lev_py, np.isfinite(lev) & np.isfinite(lev_py))
    cr, cr_py = safe_div(col("current_assets"), col("current_liabilities")), safe_div(col("current_assets_py"), col("current_liabilities_py"))
    add(cr > cr_py, np.isfinite(cr) & np.isfinite(cr_py))
    shg = safe_div(col("shares_diluted"), col("shares_diluted_py")) - 1.0
    add(shg <= 0.005, np.isfinite(shg))
    gm, gm_py = safe_div(col("gross_profit"), col("revenue")), safe_div(col("gross_profit_py"), col("revenue_py"))
    add(gm > gm_py, np.isfinite(gm) & np.isfinite(gm_py))
    at, at_py = safe_div(col("revenue"), col("total_assets")), safe_div(col("revenue_py"), col("total_assets_py"))
    add(at > at_py, np.isfinite(at) & np.isfinite(at_py))
    m = np.vstack(items)
    n = np.isfinite(m).sum(0)
    score = np.nansum(m, 0) / np.where(n > 0, n, np.nan) * 9.0
    return np.where(n >= 5, score, np.nan)


def assign_buckets(df, signal, k, group_cols, min_cell=MIN_CELL):
    """같은 그룹(달 등) 안에서 신호를 구간 0..k-1 로 나눈다. k=5 는 순위 5분위. 그룹에 신호가 있는 표본이 min_cell 미만이거나 신호가 NaN 이면 -1.
    fscore·growth_streak·fcf_pos 는 정해진 값 경계로 나눈다(같은 경계를 모든 달에 쓴다)."""
    v = df[signal].to_numpy(float)
    ok = np.isfinite(v)
    if signal == "fscore":
        b = np.searchsorted(np.asarray(FSCORE_BINS), v, side="right")
    elif signal == "growth_streak":
        b = np.searchsorted(np.asarray(STREAK_BINS), v, side="right")
    elif signal == "fcf_pos":
        b = (v > 0.5).astype(int)
    else:
        tmp = df[list(group_cols)].copy()
        tmp["_v"] = np.where(ok, v, np.nan)
        gr = tmp.groupby(list(group_cols))["_v"]
        pct = ((gr.rank(method="average") - 0.5) / gr.transform("count")).to_numpy()          # 순위 1..n -> (r − 0.5)/n: 구간마다 같은 수
        b = np.where(np.isfinite(pct), np.minimum(np.nan_to_num(pct) * k, k - 1e-9).astype(int), -1)
    cnt = pd.Series(ok, index=df.index).groupby([df[c] for c in group_cols]).transform("sum").to_numpy()
    return np.where(ok & (cnt >= min_cell) & (np.asarray(b) >= 0), b, -1)


def group_spearman(df, group_cols, x, y, min_n=MIN_CELL):
    """그룹별 스피어만 순위상관 -> Series(그룹 색인). 표본이 min_n 미만이면 제외."""
    g = list(group_cols)
    d = df[g + [x, y]].dropna().copy()
    d["rx"] = d.groupby(g)[x].rank()
    d["ry"] = d.groupby(g)[y].rank()
    d["dx"] = d["rx"] - d.groupby(g)["rx"].transform("mean")
    d["dy"] = d["ry"] - d.groupby(g)["ry"].transform("mean")
    d["a"], d["bx"], d["by"] = d["dx"] * d["dy"], d["dx"] ** 2, d["dy"] ** 2
    s = d.groupby(g)[["a", "bx", "by"]].sum()
    cnt = d.groupby(g).size()
    ic = s["a"] / np.sqrt(s["bx"] * s["by"]).replace(0, np.nan)
    return ic[cnt >= min_n]


def mean_t(x):
    """평균, t 값(평균 / (표준편차 / 루트 n)), n."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan"), float("nan"), len(x)
    sd = x.std(ddof=1)
    return float(x.mean()), (float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else float("nan")), len(x)


def winsorize(x, lo=WIN[0], hi=WIN[1]):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 20:
        return x
    a, b = np.nanquantile(x[ok], [lo, hi])
    return np.clip(x, a, b)


def forward_return(dates, px, entry_day, horizon_days, terminal=None, max_gap=PRICE_GAP_DAYS):
    """한 종목의 가격열(dates: 정렬된 일수 정수, px)에서 entry_day(공시일, 일수 정수) 다음 거래일 종가에 사서 horizon_days 뒤(그날 이전 마지막 거래일) 종가까지 수익률.
    반환 (수익률, 진입일). 진입가가 없으면(다음 거래일이 공시일에서 max_gap 일 넘게 떨어짐) (NaN, NaN).
    끝 날짜가 가격열 끝을 넘으면: terminal(폐지 종목: 마지막 가격에 곱할 값)이 있으면 마지막 가격 x terminal 로, 없으면 NaN (아직 끝나지 않은 상장 종목)."""
    i0 = int(np.searchsorted(dates, entry_day, side="right"))
    if i0 >= len(dates) or dates[i0] - entry_day > max_gap:
        return np.nan, np.nan
    p0 = px[i0]
    if not (p0 > 0):
        return np.nan, np.nan
    target = dates[i0] + horizon_days
    if target <= dates[-1]:
        j = int(np.searchsorted(dates, target, side="right")) - 1
        if j <= i0 or target - dates[j] > max_gap:
            return np.nan, float(dates[i0])
        return float(px[j] / p0 - 1.0), float(dates[i0])
    if terminal is None:
        return np.nan, float(dates[i0])
    return float(px[-1] * terminal / p0 - 1.0), float(dates[i0])


def fama_macbeth(df, group_cols, y, x_cols, min_n=60):
    """그룹(달)마다 y 를 x_cols 에 회귀(상수 포함)해 계수의 평균과 t. 반환 DataFrame(index=계수 이름; 평균, t, 달)."""
    betas = []
    for _, g in df[list(group_cols) + [y] + list(x_cols)].dropna().groupby(list(group_cols)):
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy(float) for c in x_cols])
        b, *_ = np.linalg.lstsq(X, g[y].to_numpy(float), rcond=None)
        betas.append(b[1:])
    if len(betas) < 3:
        return pd.DataFrame({"평균": np.nan, "t": np.nan, "달": len(betas)}, index=list(x_cols))
    B = np.vstack(betas)
    mean, sd = B.mean(0), B.std(0, ddof=1)
    return pd.DataFrame({"평균": mean, "t": mean / (sd / math.sqrt(len(B))), "달": len(B)}, index=list(x_cols))


def centered_rank(df, group_cols, col):
    """그룹 안 순위를 −0.5 ~ +0.5 로 (가장 낮음 −0.5, 가장 높음 +0.5). 회귀 계수 = 맨 위와 맨 아래의 수익률 차이."""
    g = list(group_cols)
    r = df.groupby(g)[col].rank(method="average")
    n = df.groupby(g)[col].transform("count")
    return ((r - 1) / (n - 1).replace(0, np.nan)) - 0.5


# ---------------------------------------------------------------- 1. 재무 -> 사건·신호

FIN_COLS = ["cik", "ptype", "period_end", "filed", "form", "accn", "taxonomy", "currency", "revenue", "gross_profit", "operating_income", "net_income",
            "eps_diluted", "shares_diluted", "total_assets", "total_liabilities", "cash", "current_assets", "current_liabilities", "cfo", "fcf", "debt"]
PRIOR_FIELDS = ["revenue", "gross_profit", "operating_income", "net_income", "eps_diluted", "shares_diluted", "total_assets", "total_liabilities",
                "cash", "current_assets", "current_liabilities", "cfo", "fcf", "debt"]


def load_financials():
    from data_warehouse import load
    f = load("financials", columns=FIN_COLS)
    f = f.dropna(subset=["cik", "period_end", "filed"]).copy()
    f["cik"] = f["cik"].astype(int)
    # 4분기 줄은 주식 수를 만들지 않는다: 같은 보고서(accn)의 연간 줄 값으로 채운다
    y = f.loc[f["ptype"] == "Y"].dropna(subset=["shares_diluted"]).drop_duplicates("accn").set_index("accn")["shares_diluted"]
    miss = (f["ptype"] == "Q") & f["shares_diluted"].isna()
    f.loc[miss, "shares_diluted"] = f.loc[miss, "accn"].map(y)
    return f


def build_events(f):
    """재무 줄 전체 -> 사건 표(공시일·신호). 시점 정확."""
    main = f[f["form"].isin(MAIN_FORMS)]
    first = main.sort_values("filed").drop_duplicates(["cik", "ptype", "period_end"], keep="first")
    first = first.assign(_q=(first["ptype"] == "Q").astype(int)).sort_values(["cik", "filed", "_q"], ascending=[True, True, False])
    ev = first.drop_duplicates(["cik", "filed"], keep="first").drop(columns="_q")
    ev = ev[ev["filed"] >= pd.Timestamp(FIRST_FILED)].reset_index(drop=True)
    ev["eid"] = np.arange(len(ev))
    ev = ev.merge(prior_year_version(ev, f, fields=PRIOR_FIELDS), on="eid", how="left")
    return add_signals(ev)


def add_signals(ev):
    """사건 표(현재 값 + _py 값)에 신호 열을 만든다. 행 순서를 (cik, ptype, period_end) 로 정렬해 돌려준다."""
    e = ev.sort_values(["cik", "ptype", "period_end"]).reset_index(drop=True)
    A = e["total_assets"]
    e["rev_yoy"] = growth(e["revenue"], e["revenue_py"])
    prev_same = ((e["cik"] == e["cik"].shift(1)) & (e["ptype"] == e["ptype"].shift(1))).to_numpy()
    step = (e["period_end"] - e["period_end"].shift(1)).dt.days
    gap_ok = np.where(e["ptype"] == "Y", prev_same & step.between(300, 430).to_numpy(), prev_same & step.between(60, 125).to_numpy())
    e["rev_accel"] = np.where(gap_ok, e["rev_yoy"] - e["rev_yoy"].shift(1), np.nan)
    e["ni_growth"] = growth(e["net_income"], e["net_income_py"])
    e["ni_chg_assets"] = safe_div(e["net_income"] - e["net_income_py"], A)
    e["eps_surprise"] = np.nan          # 공시일 원래 종가가 필요해 수익률 단계에서 채운다
    e["op_margin_chg"] = safe_div(e["operating_income"], e["revenue"]) - safe_div(e["operating_income_py"], e["revenue_py"])
    e["net_margin_chg"] = safe_div(e["net_income"], e["revenue"]) - safe_div(e["net_income_py"], e["revenue_py"])
    e["cfo_vs_ni"] = safe_div(e["cfo"] - e["net_income"], A)
    e["fcf_pos"] = np.where(e["fcf"].notna(), (e["fcf"] > 0).astype(float), np.nan)
    e["fcf_chg"] = safe_div(e["fcf"] - e["fcf_py"], A)
    e["debt_chg"] = -safe_div(e["debt"] - e["debt_py"], A)
    e["cash_chg"] = safe_div(e["cash"] - e["cash_py"], A)
    e["share_chg"] = -(safe_div(e["shares_diluted"], e["shares_diluted_py"]) - 1.0)
    pos = (e["rev_yoy"] > 0).to_numpy()
    e["growth_streak"] = np.where(e["rev_yoy"].notna(), consecutive_streak(pos, gap_ok, e["cik"]), np.nan)
    e["fscore"] = fscore(e)
    e["foreign"] = e["form"].isin(("20-F", "40-F")) | (e["taxonomy"] == "ifrs-full") | (e["currency"] != "USD")
    return e


# ---------------------------------------------------------------- 2. 가격·수익률

def _days(ts):
    return np.asarray(ts, dtype="datetime64[D]").astype(np.int64)


def load_prices(ciks):
    """cik -> (티커, 날짜 일수, 수정종가, 원래종가, 폐지일, 폐지 사유, 상태). 티커가 여럿이면 가격 줄이 많은 쪽. 티커를 다른 회사가 다시 쓴 경우는 경계일로 자른다."""
    import duckdb
    con = duckdb.connect(str(Path(os.environ.get("STOCK_DATA_DIR", r"C:\stock-data")) / "warehouse.duckdb"), read_only=True)
    m = con.execute("select cik, yahoo_ticker as t, status, delist_date, delist_reason from us_master "
                    "where cik is not null and yahoo_ticker is not null and not coalesce(is_etf, false)").df()
    m["cik"] = m["cik"].astype(int)
    m = m[m["cik"].isin({int(c) for c in ciks})]
    tick = pd.DataFrame({"t": m["t"].unique()})
    con.register("tick", tick)
    px = con.execute("select p.ticker as t, p.date as d, p.adj_close as a, p.close as c from us_prices_daily p join tick on tick.t = p.ticker "
                     "where p.date >= '2008-06-01' and p.adj_close > 0").df()
    have = set(px["t"].unique())
    px2 = con.execute("select p.ticker as t, p.date as d, p.adj_close as a, p.close as c from us_delisted_prices_daily p join tick on tick.t = p.ticker "
                      "where p.date >= '2008-06-01' and p.adj_close > 0").df()
    px = pd.concat([px, px2[~px2["t"].isin(have)]], ignore_index=True)
    spy = con.execute("select date as d, adj_close as a from etf_index_daily where ticker = 'SPY' order by date").df()
    con.close()
    px["d"] = _days(px["d"].to_numpy())
    px = px.sort_values(["t", "d"])
    series = {t: (g["d"].to_numpy(), g["a"].to_numpy(float), g["c"].to_numpy(float)) for t, g in px.groupby("t", sort=False)}
    reuse = pd.read_csv(DATA / "ticker_reuse.csv")
    reuse = reuse[reuse["verdict"] == "different"]
    old_end = {(r.ticker, int(r.cik)): pd.Timestamp(r.delist_date) for r in reuse.itertuples()}
    new_start = {(r.ticker, int(r.last_holder_cik)): pd.Timestamp(r.delist_date) for r in reuse.itertuples() if pd.notna(r.last_holder_cik)}
    out = {}
    for r in m.itertuples():
        if r.t not in series:
            continue
        d, a, c = series[r.t]
        dd = pd.Timestamp(r.delist_date) if pd.notna(r.delist_date) else None
        key = (r.t, r.cik)
        lo = new_start.get(key)
        hi = old_end.get(key)
        if dd is not None:
            hi = dd if hi is None else min(hi, dd)
        if lo is not None or hi is not None:
            keep = np.ones(len(d), bool)
            if lo is not None:
                keep &= d > int(_days([lo])[0])
            if hi is not None:
                keep &= d <= int(_days([hi])[0]) + 5
            d, a, c = d[keep], a[keep], c[keep]
        if len(d) < 20:
            continue
        if r.cik not in out or len(d) > len(out[r.cik][1]):
            out[r.cik] = (r.t, d, a, c, dd, r.delist_reason, r.status)
    return out, (_days(spy["d"].to_numpy()), spy["a"].to_numpy(float))


def load_cover_shares():
    from data_warehouse import load
    s = load("us_shares_outstanding", columns=["cik", "filed", "shares"])
    s = s.dropna(subset=["cik", "filed", "shares"])
    s = s[s["cik"] > 0].copy()
    s["cik"] = s["cik"].astype(int)
    s["filed"] = pd.to_datetime(s["filed"]).dt.normalize()
    return s.rename(columns={"filed": "filed_sh", "shares": "shares_cover"}).sort_values("filed_sh")


def compute_event_returns(e, prices, spy):
    """사건 표에 공시일 종가·시가총액·수익률(본 분석·비관적)·변동성·모멘텀·SPY 수익률을 붙인다."""
    fv = pd.read_csv(DATA / "delisted_final_values.csv")
    fvpct = {int(r.cik): r.final_value_pct for r in fv.itertuples() if pd.notna(r.final_value_pct)}
    spy_d, spy_a = spy
    e = e.sort_values("filed")
    e = pd.merge_asof(e, load_cover_shares(), left_on="filed", right_on="filed_sh", by="cik", direction="backward")
    e = e.sort_values(["cik", "filed"]).reset_index(drop=True)
    n = len(e)
    nan = lambda: np.full(n, np.nan)  # noqa: E731
    cols = {"px_raw": nan(), "vol60": nan(), "mom126": nan(), "entry_day": nan()}
    for h in HORIZON_DAYS:
        for k in ("ret_", "pess_", "spy_"):
            cols[k + h] = nan()
    delisted = np.zeros(n, bool)
    filed_day = _days(e["filed"].to_numpy())
    ciks = e["cik"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(ciks)) + 1, n]
    for s0, s1 in zip(starts[:-1], starts[1:]):
        c = int(ciks[s0])
        if c not in prices:
            continue
        t, d, a, raw, dd, reason, status = prices[c]
        is_del = status == "delisted" and dd is not None
        bad = is_del and reason in BAD_REASONS
        near = is_del and (int(_days([dd])[0]) - d[-1] <= DELIST_GAP_DAYS)       # 가격이 폐지 근처까지 있을 때만 끝을 '폐지 값'으로 본다
        term = pess = None
        if near:
            term = (1.0 + fvpct[c]) if (bad and c in fvpct) else 1.0
            pess = 0.0 if bad else 1.0
        for i in range(s0, s1):
            fd = filed_day[i]
            j = int(np.searchsorted(d, fd, side="right")) - 1            # 공시일 당일 또는 그 전 마지막 거래일
            if j >= 0 and fd - d[j] <= PRICE_GAP_DAYS:
                cols["px_raw"][i] = raw[j]
                if j >= 60:
                    cols["vol60"][i] = np.diff(np.log(a[j - 60:j + 1])).std(ddof=1) * math.sqrt(252)
                if j >= 126:
                    cols["mom126"][i] = a[j] / a[j - 126] - 1.0
            delisted[i] = is_del
            for h, days in HORIZON_DAYS.items():
                r0, ent = forward_return(d, a, fd, days, term)
                if not np.isfinite(r0):
                    continue
                tgt = ent + days
                cols["ret_" + h][i] = r0
                cols["pess_" + h][i] = forward_return(d, a, fd, days, pess)[0] if tgt > d[-1] else r0
                cols["entry_day"][i] = ent
                if tgt <= spy_d[-1]:
                    k0 = int(np.searchsorted(spy_d, ent, side="right")) - 1
                    k1 = int(np.searchsorted(spy_d, tgt, side="right")) - 1
                    if k0 >= 0:
                        cols["spy_" + h][i] = spy_a[k1] / spy_a[k0] - 1.0
    for k, v in cols.items():
        e[k] = v
    e["delisted"] = delisted
    e["entry"] = pd.to_datetime(e["entry_day"], unit="D")
    shares = e["shares_cover"].fillna(e["shares_diluted"])
    e["mcap"] = e["px_raw"] * shares
    usd = (e["currency"] == "USD") & (e["px_raw"] > 0)
    e["eps_surprise"] = np.where(usd, safe_div(e["eps_diluted"] - e["eps_diluted_py"], e["px_raw"]), np.nan)
    return e


# ---------------------------------------------------------------- 3. 집계

def prepare_sample(e, horizon):
    """한 보유 기간의 표본: 수익률이 있는 사건 중 시가총액 3억 달러 이상. 초과수익(SPY·같은 달 평균)을 붙인다. 수익률은 양 끝 1%씩 잘라 쓴다(이상치 방지)."""
    d = e[e["ret_" + horizon].notna() & e["spy_" + horizon].notna() & (e["mcap"] >= MIN_MCAP)].copy()
    d["month"] = d["entry"].dt.to_period("M").astype(str)
    d["r"] = winsorize(d["ret_" + horizon].to_numpy())
    d["r_pess"] = winsorize(d["pess_" + horizon].to_numpy())
    d["ex_spy"] = d["r"] - d["spy_" + horizon]
    d["ex_spy_pess"] = d["r_pess"] - d["spy_" + horizon]
    d["ex_ew"] = d["r"] - d.groupby("month")["r"].transform("mean")
    d["beat"] = (d["ret_" + horizon] > d["spy_" + horizon]).astype(float)
    return d


def summarize(ev, signal, k, horizon, group_cols=("month",), min_cell=MIN_CELL):
    """신호 하나·보유 기간 하나의 결과. 반환 (요약 dict, 구간표, 해마다 표) 또는 None."""
    g = list(group_cols)
    d = ev[ev[signal].notna()].copy()
    d["b"] = assign_buckets(d, signal, k, g, min_cell)
    d = d[d["b"] >= 0]
    if d.empty or d["b"].nunique() < 2:
        return None
    bt = d.groupby("b").agg(n=("r", "size"), 평균=("r", "mean"), 중앙값=("r", "median"), 초과SPY평균=("ex_spy", "mean"), 초과SPY중앙값=("ex_spy", "median"),
                            이긴비율=("beat", "mean"), 폐지비율=("delisted", "mean"), 비관적_초과=("ex_spy_pess", "mean"))
    top, bot = bt.index.max(), bt.index.min()
    m = d[d["b"].isin([top, bot])].groupby(g + ["b"])["ex_spy"].mean().unstack("b").dropna()
    sp = (m[top] - m[bot]) if len(m) else pd.Series(dtype=float)
    sp_mean, sp_t, n_m = mean_t(sp.to_numpy())
    ic = group_spearman(d, g, signal, "ex_ew")
    ic_mean, ic_t, _ = mean_t(ic.to_numpy())
    d["year"] = d["entry"].dt.year
    yr = d[d["b"].isin([top, bot])].groupby(["year", "b"])["ex_spy"].agg(["mean", "size"]).unstack("b")
    yrs = []
    for y, row in yr.iterrows():
        nn = row[("size", top)] + row[("size", bot)]
        if nn >= MIN_YEAR_N and np.isfinite(row[("mean", top)]) and np.isfinite(row[("mean", bot)]):
            yrs.append({"연도": int(y), "위_아래_차이": float(row[("mean", top)] - row[("mean", bot)]), "표본": int(nn)})
    ydf = pd.DataFrame(yrs, columns=["연도", "위_아래_차이", "표본"])
    res = {"신호": signal, "기간": horizon, "표본": int(len(d)), "달 수": int(n_m),
           "위_평균": float(bt.loc[top, "평균"]), "아래_평균": float(bt.loc[bot, "평균"]),
           "위_중앙값": float(bt.loc[top, "중앙값"]), "아래_중앙값": float(bt.loc[bot, "중앙값"]),
           "위_초과SPY": float(bt.loc[top, "초과SPY평균"]), "아래_초과SPY": float(bt.loc[bot, "초과SPY평균"]),
           "위_이긴비율": float(bt.loc[top, "이긴비율"]), "아래_이긴비율": float(bt.loc[bot, "이긴비율"]),
           "위_아래_차이": sp_mean, "차이_t": sp_t,
           "비관적_위_아래_차이": float(bt.loc[top, "비관적_초과"] - bt.loc[bot, "비관적_초과"]),
           "IC": ic_mean, "IC_t": ic_t, "IC_양수_달비율": float((ic > 0).mean()) if len(ic) else float("nan"),
           "차이_양수_연도": int((ydf["위_아래_차이"] > 0).sum()), "연도 수": int(len(ydf))}
    return res, bt.reset_index(), ydf


def overlap_table(d, signal, horizon):
    """같은 달 안에서: 신호와 크기·변동성·모멘텀의 순위상관, 달마다 회귀한 신호 계수(맨 아래→맨 위 종목의 수익률 차이)를 혼자일 때와 통제 후로 비교."""
    x = d[d[signal].notna()].copy()
    x["log_mcap"] = np.log(x["mcap"])
    x["_s"] = centered_rank(x, ["month"], signal)
    for c in CONTROLS:
        x["_" + c] = centered_rank(x, ["month"], c)
    out = {"신호": signal, "기간": horizon}
    for c in CONTROLS:
        cc = group_spearman(x, ["month"], signal, c)
        out["상관_" + c] = float(cc.mean()) if len(cc) else float("nan")
    alone = fama_macbeth(x, ["month"], "ex_ew", ["_s"])
    full = fama_macbeth(x, ["month"], "ex_ew", ["_s"] + ["_" + c for c in CONTROLS])
    out["혼자_계수"], out["혼자_t"] = float(alone.loc["_s", "평균"]), float(alone.loc["_s", "t"])
    out["통제후_계수"], out["통제후_t"] = float(full.loc["_s", "평균"]), float(full.loc["_s", "t"])
    return out


def bad_delist_profile(e, dl):
    """가격이 없어 수익률을 못 낸 '나쁜 폐지'(파산 등) 회사도 마지막 재무는 있다. 폐지 전 마지막 보고서의 신호가 낮은 칸에 몰려 있었나를 본다(수익률 없이 '경고 신호'로서만).
    비교 기준 = 전체 사건의 같은 칸 비율. 반환 {신호: {폐지 전 마지막 보고서 비율, 전체 비율, 표본}}"""
    dl = dl.dropna(subset=["delist_date"]).copy()
    dl["delist_date"] = pd.to_datetime(dl["delist_date"])
    last = e.merge(dl[["cik", "delist_date"]], on="cik")
    last = last[last["filed"] < last["delist_date"]].sort_values("filed").groupby("cik").tail(1)
    out = {}
    tests = {"fcf_pos": lambda x: x == 0, "fscore": lambda x: x <= FSCORE_BINS[0], "share_chg": lambda x: x < -0.02, "cfo_vs_ni": None,
             "ni_chg_assets": lambda x: x < 0, "growth_streak": lambda x: x == 0}
    for sig, fn in tests.items():
        if fn is None:
            continue
        a, b = last[sig].dropna(), e[sig].dropna()
        out[sig] = {"폐지 전 마지막 보고서 비율": float(fn(a).mean()), "전체 사건 비율": float(fn(b).mean()), "표본": int(len(a))}
    return out


def run_all(e):
    rows, buckets, years, overlaps = [], [], [], []
    variants = {"전체": lambda d: d, "외국 제외": lambda d: d[~d["foreign"]],
                "큰 종목(100억 달러 이상)": lambda d: d[d["mcap"] >= LARGE_MCAP], "작은 종목(3억–20억 달러)": lambda d: d[d["mcap"] < SMALL_MCAP]}
    for h in HORIZON_DAYS:
        base = prepare_sample(e, h)
        for vname, fn in variants.items():
            d = fn(base)
            for sig, (desc, k) in SIGNALS.items():
                out = summarize(d, sig, k, h)
                if out is None:
                    continue
                res, bt, yd = out
                res["집단"] = vname
                rows.append(res)
                if vname == "전체":
                    bt.insert(0, "기간", h)
                    bt.insert(0, "신호", sig)
                    buckets.append(bt)
                    yd.insert(0, "기간", h)
                    yd.insert(0, "신호", sig)
                    years.append(yd)
            print(h, vname, len(d), flush=True)
        for sig in SIGNALS:
            overlaps.append(overlap_table(base, sig, h))
    return pd.DataFrame(rows), pd.concat(buckets), pd.concat(years), pd.DataFrame(overlaps)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    f = load_financials()
    e = build_events(f)
    print("사건", len(e), "회사", e["cik"].nunique(), flush=True)
    prices, spy = load_prices(e["cik"].unique())
    print("가격 있는 회사", len(prices), flush=True)
    e = compute_event_returns(e, prices, spy)
    cover = {"공시 사건": int(len(e)), "가격 있는 사건": int(e["px_raw"].notna().sum()), "시가총액 3억 달러 이상 사건": int((e["mcap"] >= MIN_MCAP).sum()),
             "그중 상장폐지 회사": int(((e["mcap"] >= MIN_MCAP) & e["delisted"]).sum()), "그중 외국 회사": int(((e["mcap"] >= MIN_MCAP) & e["foreign"]).sum())}
    fin_ciks = set(e["cik"])
    dl = pd.read_csv(DATA / "delisted_final_values.csv")
    cover["나쁜 폐지 188곳 중 재무 있는 곳"] = int(dl["cik"].isin(fin_ciks).sum())
    cover["나쁜 폐지 188곳 중 사건에 가격이 붙은 곳"] = int(dl["cik"].isin(set(e.loc[e["px_raw"].notna(), "cik"])).sum())
    cover["나쁜 폐지 경고 신호"] = bad_delist_profile(e, dl)
    res, bt, yd, ov = run_all(e)
    res.to_csv(DATA / "financial_signals_summary.csv", index=False, encoding="utf-8-sig", float_format="%.5g")
    bt.to_csv(DATA / "financial_signals_buckets.csv", index=False, encoding="utf-8-sig", float_format="%.5g")
    yd.to_csv(DATA / "financial_signals_yearly.csv", index=False, encoding="utf-8-sig", float_format="%.5g")
    ov.to_csv(DATA / "financial_signals_overlap.csv", index=False, encoding="utf-8-sig", float_format="%.5g")
    Path(args.out).write_text(json.dumps({"표본": cover, "비용 가정(왕복)": COST_ROUNDTRIP, "신호": {k: v[0] for k, v in SIGNALS.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(cover, ensure_ascii=False))


if __name__ == "__main__":
    main()
