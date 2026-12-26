"""거시·시장 지표로 '미국 시장 전체가 앞으로 6개월·1년 안에 10%·20% 이상 빠질 확률'을 정직하게 말할 수 있는지 시험한다.
규칙 기반, AI 호출 없음. 앱·모델 파일은 바꾸지 않는다(연구만). 설명: docs/MARKET_DROP_RISK.md, 결과: research/results_market_drop_risk.json

    python research/market_drop_risk.py [--out research/results_market_drop_risk.json] [--no-cache] [--boot 1000]

무엇을 맞히나
  지수 2개: S&P 500(가격 지수, ^GSPC 1928–) 과 '같은 비중 지수'(미국 거래소 일반 종목 일봉 평균 수익률, 직전 종가 3달러 이상, 장외(OTC) 제외, 1987–, 상장폐지 가격이 남은 종목 포함).
  사건: 매주 금요일(그 주 마지막 거래일) 종가 기준으로, 앞으로 H주(26 또는 52) 안에 일별 종가가 그 종가보다 X%(10 또는 20) 이상 낮아진 적이 있나.
  → 지수 2 × 기간 2 × 폭 2 = 목표 8개. 지수 값은 '그 날 종가에서 최저 종가까지의 낙폭'으로 센다(끝점 비교가 아님).

결과를 보기 전에 정해 둔 것 (아래 상수. 값을 보고 바꾸지 않았다):
  지표 규칙 12개(고정 문턱값, 방향은 '높을수록 위험'으로 고정), 걸어가며 학습하는 로지스틱 1개, 비교 기준 = 같은 학습 구간의 단순 기본 비율.
  걸어가기: 시험 연도 Y 마다 Y-01-01 이전에 '결과가 이미 끝난' 주만으로 확률을 추정한다(겹침 누수 차단: 주 t 의 결과는 t+H주에 끝난다).
  다중비교: 목표 8 × 규칙 13 개를 한꺼번에 Holm 보정. 불확실성: 겹치는 주를 독립으로 세지 않는 순환 덩어리 부트스트랩(덩어리 = 2H주).
  성공 기준 CRIT_* 를 모두 만족해야 '기본 비율을 안정적으로 이긴다'.
"""
import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

OUT = HERE / "results_market_drop_risk.json"
CACHE = HERE / "cache" / "market_drop_risk" / "inputs.pkl"
HORIZONS = (26, 52)                             # 6개월, 1년 (주)
DROPS = (0.10, 0.20)
MIN_TRAIN_WEEKS = 520                           # 학습 구간 최소 10년(주)
PRIOR_WEEKS = 20                                # 상태별 확률을 기본 비율 쪽으로 당기는 가짜 관측 수(작은 칸이 0 이나 1 로 튀는 것 방지)
ERAS = (("2004년까지", 0, 2004), ("2005–2014", 2005, 2014), ("2015–", 2015, 9999))
EPISODE_GAP = 26                                # 사건 주(결과=1)가 이보다 짧은 틈으로 이어지면 같은 폭락 '한 번'
ALARM_GAP = 8                                   # 경보 주가 이보다 짧은 틈으로 이어지면 같은 경보 '한 번'
EW_MIN_STOCKS = 500
BOOT = 1000
# ---- 규칙의 고정 문턱값 (교과서 값; 이 자료로 조정하지 않음) ----
VIX_HIGH = 25.0
CREDIT_JUMP_13W = 0.50                          # Baa-10년 스프레드가 13주에 0.5%p 이상 벌어짐
SAHM_TRIGGER = 0.50
BREADTH_LOW = 0.40
PCT_HIGH = 0.80                                 # 확장 구간 백분위 80 이상
DD_TRIGGER = 0.10
VOTES_MIN = 3
LOGIT_C = 0.1
LOGIT_ALARM_X = 2.0                             # 로지스틱 경보 = 예측 확률이 학습 기본 비율의 2배 이상
# ---- 성공 기준 (결과를 보기 전에 고정) ----
CRIT_ALPHA = 0.05                               # C1: 브라이어 개선(기본 비율 대비) Holm 보정 뒤 한쪽 p
CRIT_AUC = 0.60                                 # C2: AUC 0.60 이상이고 부트스트랩 하한이 0.5 초과
CRIT_ERA_MIN = 2                                # C3: 폭락 사건이 있는 시대 중 개선이 양수여야 하며, 그런 시대가 2개 이상
CRIT_LOO = True                                 # C4: 폭락 사건 하나를 빼도 개선이 양수
CRIT_CATCH = 0.60                               # C5(경보선으로 쓰려면): 폭락 사건의 60% 이상 포착
CRIT_FALSE_PER_CATCH = 3.0                      #   포착한 폭락 하나당 헛경보 3번 이하

RULES = ["curve_inv", "credit_wide", "credit_jump", "sahm", "vix_high", "vix_back", "below_ma40", "breadth_low",
         "rv_high", "dd10", "votes3", "logit"]
RULE_KO = {
    "curve_inv": "수익률 곡선 역전(10년-3개월 < 0)",
    "credit_wide": "신용 스프레드 높음(Baa-10년, 과거 80% 이상)",
    "credit_jump": "신용 스프레드 급확대(13주 +0.5%p)",
    "sahm": "실업 Sahm 규칙(3개월 평균이 12개월 최저보다 0.5%p 이상)",
    "vix_high": "VIX 25 이상",
    "vix_back": "VIX 기간구조 역전(VIX ≥ VIX3M)",
    "below_ma40": "지수가 40주 이동평균 아래",
    "breadth_low": "넓이 낮음(40주선 위 종목 40% 미만)",
    "rv_high": "실현변동성 높음(과거 80% 이상, VIX 이전 시기까지 가능)",
    "dd10": "이미 52주 고점보다 10% 이상 아래",
    "votes3": "위 신호 6개 중 3개 이상 동시",
    "logit": "걸어가며 학습한 로지스틱(7개 지표 합침)",
}
TARGETS = [(ix, h, x) for ix in ("sp500", "ew") for h in HORIZONS for x in DROPS]


# ---------------------------------------------------------------- 순수 함수 (시험 대상)

def holm(pvals):
    """Holm 보정. dict 이름->p 를 받아 dict 이름->보정 p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def forward_drawdown(dates, level, week_dates, horizon_weeks):
    """각 week_dates(결정 시점)에서 이후 horizon_weeks*7일 안의 일별 종가 최저치 / 그 날 종가 - 1. 자료가 그 기간을 다 덮지 못하면 NaN.
    dates: 정렬된 일자(numpy datetime64), level: 같은 길이 값."""
    dates = np.asarray(dates, "datetime64[D]")
    level = np.asarray(level, float)
    wd = np.asarray(week_dates, "datetime64[D]")
    out = np.full(len(wd), np.nan)
    last = dates[-1]
    for i, d in enumerate(wd):
        end = d + np.timedelta64(7 * horizon_weeks, "D")
        if end > last:
            continue
        a = np.searchsorted(dates, d, side="right")
        b = np.searchsorted(dates, end, side="right")
        j0 = a - 1
        if b <= a or j0 < 0 or not np.isfinite(level[j0]):
            continue
        out[i] = np.nanmin(level[a:b]) / level[j0] - 1.0
    return out


def sahm_gap(unrate_monthly):
    """월별 실업률(Series, 월초 날짜 색인) -> Sahm 간격 = 3개월 평균 - 직전 12개월 3개월평균의 최저."""
    a3 = unrate_monthly.rolling(3).mean()
    mn = a3.shift(1).rolling(12).min()
    return a3 - mn


def expanding_pct(x):
    """각 시점에서 '그때까지(자신 포함)의 값 중 자신 이하인 비율'. 미래 값은 쓰지 않는다. NaN 은 건너뛴다."""
    v = np.asarray(x, float)
    out = np.full(len(v), np.nan)
    seen = []
    import bisect
    for i, val in enumerate(v):
        if not np.isfinite(val):
            continue
        bisect.insort(seen, val)
        out[i] = bisect.bisect_right(seen, val) / len(seen)
    return out


def auc_score(score, y):
    """AUC(점수가 높을수록 y=1). 동점 평균 순위. 한쪽이 없으면 NaN."""
    s = np.asarray(score, float)
    y = np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    P = int(y.sum())
    N = len(y) - P
    if P == 0 or N == 0:
        return float("nan")
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - P * (P + 1) / 2) / (P * N))


def episodes(flags, gap):
    """bool 배열에서 True 가 gap 주보다 짧은 틈으로 이어진 묶음을 [(시작, 끝), ...] 인덱스로."""
    idx = np.flatnonzero(np.asarray(flags, bool))
    out = []
    for i in idx:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [tuple(e) for e in out]


def alarm_stats(alarm, y, gap_ep=EPISODE_GAP, gap_alarm=ALARM_GAP):
    """경보(bool)와 결과(0/1)가 같은 순서의 주별 배열일 때:
    폭락 사건 수, 포착한 사건 수(그 사건 안의 어느 주에 경보가 켜져 있었다), 경보 묶음 수, 헛경보 묶음 수(묶음 안에 결과=1 인 주가 하나도 없음),
    포착당 헛경보."""
    alarm = np.asarray(alarm, bool)
    y = np.asarray(y, int) == 1
    crashes = episodes(y, gap_ep)
    caught = sum(1 for a, b in crashes if alarm[a:b + 1].any())
    # 사건 구간 [a,b] 는 결과=1 인 주들의 범위. 경보가 그 안(= 폭락이 앞으로 H주 안에 오는 주)에 있었다는 뜻이다.
    al = episodes(alarm, gap_alarm)
    false_eps = sum(1 for a, b in al if not y[a:b + 1].any())
    prec = float(y[alarm].mean()) if alarm.any() else float("nan")
    return {"crash_episodes": len(crashes), "caught": caught, "false_per_crash": (false_eps / len(crashes)) if crashes else float("nan"), "alarm_episodes": len(al), "false_alarm_episodes": false_eps,
            "false_per_caught": (false_eps / caught) if caught else float("nan"),
            "alarm_weeks": int(alarm.sum()), "precision": prec}


def brier(p, y):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def logloss(p, y, eps=1e-3):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def block_indices(n, block, rng):
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=nb)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.reshape(-1)[:n]


def boot_brier_skill(p_rule, p_base, y, block, B=BOOT, seed=0):
    """주별 손실차 d = (기본-정답)^2 - (규칙-정답)^2 의 평균(양수 = 규칙이 낫다)을 순환 덩어리 부트스트랩.
    반환 {mean, lo, hi, p(한쪽: 평균<=0 일 확률), bss}. bss = 1 - Brier(규칙)/Brier(기본)."""
    y = np.asarray(y, float)
    d = (np.asarray(p_base, float) - y) ** 2 - (np.asarray(p_rule, float) - y) ** 2
    n = len(d)
    bb = float(np.mean((np.asarray(p_base, float) - y) ** 2))
    bss = float(d.mean() / bb) if bb > 0 else float("nan")
    if n < 2 * block:
        return {"mean": float(d.mean()), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "bss": bss}
    rng = np.random.default_rng(seed)
    means = np.array([d[block_indices(n, block, rng)].mean() for _ in range(B)])
    cen = means - d.mean()
    p = (1 + np.sum(cen >= d.mean() - 1e-15)) / (B + 1)       # 귀무: 평균 0. 한쪽(규칙이 낫다) p
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(p), "bss": bss}


def boot_auc(score, y, block, B=BOOT, seed=0):
    s = np.asarray(score, float)
    y = np.asarray(y, int)
    n = len(s)
    a = auc_score(s, y)
    if n < 2 * block or not np.isfinite(a):
        return {"auc": a, "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        ix = block_indices(n, block, rng)
        vals.append(auc_score(s[ix], y[ix]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) else (float("nan"), float("nan"))
    return {"auc": a, "lo": float(lo), "hi": float(hi)}


def base_rate_ci(y, block, B=BOOT, seed=1):
    """기본 비율의 95% 구간(순환 덩어리 부트스트랩, 덩어리 = 2H주). 겹치는 주를 독립으로 세지 않는다."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 2 * block:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.array([y[block_indices(n, block, rng)].mean() for _ in range(B)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def state_probs(state_train, y_train, state_test, prior=PRIOR_WEEKS):
    """상태(정수) 별 학습 구간 사건 비율(기본 비율 쪽으로 prior 주 만큼 당김) 로 시험 구간 확률을 낸다. 반환 (시험 확률, 학습 기본 비율)."""
    base = float(np.mean(y_train))
    tab = {}
    for s in np.unique(state_train):
        m = state_train == s
        tab[s] = (y_train[m].sum() + prior * base) / (m.sum() + prior)
    return np.array([tab.get(s, base) for s in state_test]), base


# ---------------------------------------------------------------- 자료

def week_key(d):
    """날짜 -> 그 주 월요일."""
    d = pd.to_datetime(d)
    return (d - pd.to_timedelta(d.dt.day_of_week, unit="D")).dt.normalize()


def load_inputs(use_cache=True):
    """창고(읽기 전용)에서 필요한 것만 꺼낸다. 결과는 research/cache 에 저장(git 제외)."""
    if use_cache and CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    import duckdb
    from data_warehouse.config import root
    con = duckdb.connect(str(root() / "warehouse.duckdb"), read_only=True)
    con.execute("set threads=4")
    out = {}
    px = con.execute("select ticker, date, close from etf_index_daily where ticker in ('^GSPC','^VIX','^VIX3M') order by date").df()
    out["sp500"] = px[px.ticker == "^GSPC"].set_index("date")["close"].astype(float)
    out["vix"] = px[px.ticker == "^VIX"].set_index("date")["close"].astype(float)
    out["vix3m"] = px[px.ticker == "^VIX3M"].set_index("date")["close"].astype(float)
    fr = con.execute("select series_id, date, value from fred_series where series_id in ('T10Y3M','BAA10Y','UNRATE') and value is not null").df()
    out["fred"] = {k: g.set_index("date")["value"].astype(float).sort_index() for k, g in fr.groupby("series_id")}
    base = """with p as (select u.ticker,u.date,u.adj_close c,u.close raw from us_prices_daily u join us_master m on m.yahoo_ticker=u.ticker
        where not coalesce(m.is_etf,false) and coalesce(m.exchange,'') <> 'OTC' and u.date>='1984-01-01' and u.adj_close>0 and u.close>0)"""
    out["ew_daily"] = con.execute(base + """, r as (select date, c/lag(c) over w - 1 ret, lag(raw) over w praw, date-lag(date) over w gap
        from p window w as (partition by ticker order by date))
        select date, avg(ret) ew, count(*) n from r where ret is not null and praw>=3 and gap<=5 and abs(ret)<=0.5 group by 1 order by 1""").df()
    out["breadth"] = con.execute(base + """, w as (select ticker, date_trunc('week', date) wk, arg_max(c, date) c, arg_max(raw, date) raw from p group by 1, 2),
        m as (select wk, c, raw, avg(c) over q sma, count(*) over q k, date_diff('day', lag(wk, 39) over (partition by ticker order by wk), wk) span
              from w window q as (partition by ticker order by wk rows between 39 preceding and current row))
        select wk, avg((c > sma)::int) breadth, count(*) n from m where k = 40 and span <= 287 and raw >= 3 group by 1 order by 1""").df()
    ff = con.execute("""select date, avg(value)/100 r from fama_french where file='49_Industry_Portfolios_daily' and block=1 and value > -99 group by 1 order by 1""").df()
    out["french_ew"] = ff.set_index("date")["r"].astype(float)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(out, f)
    return out


def ew_level(ew_daily, min_stocks=EW_MIN_STOCKS):
    d = ew_daily[ew_daily.n >= min_stocks].copy()
    d["date"] = pd.to_datetime(d["date"])
    lvl = (1.0 + d.set_index("date")["ew"]).cumprod()
    return lvl


def asof_series(s, when, lag_days):
    """s(날짜 색인 Series)의 '날짜+lag_days <= when' 인 가장 최근 값을 when 각각에 맞춘다."""
    s = s.dropna().sort_index()
    left = pd.DataFrame({"when": pd.to_datetime(when)}).sort_values("when")
    right = pd.DataFrame({"avail": s.index + pd.Timedelta(days=lag_days), "v": s.values}).sort_values("avail")
    m = pd.merge_asof(left, right, left_on="when", right_on="avail", direction="backward")
    return pd.Series(m["v"].to_numpy(), index=left["when"].to_numpy()).reindex(pd.to_datetime(when)).to_numpy()


def build_panel(inp, unrate_lag=35):
    """주별 표(결정일 = 그 주 S&P 마지막 거래일): 지표와 두 지수 수준. 모든 지표는 그 날 종가 시점에 알 수 있던 값만."""
    sp = inp["sp500"].copy()
    sp.index = pd.to_datetime(sp.index)
    sp = sp.dropna()
    wk = week_key(pd.Series(sp.index))
    lastday = pd.Series(sp.index, index=wk.to_numpy()).groupby(level=0).max()
    wdates = pd.DatetimeIndex(lastday.to_numpy())
    P = pd.DataFrame(index=pd.DatetimeIndex(lastday.index))
    P.index.name = "week"
    P["date"] = wdates
    P["sp_close"] = sp.reindex(wdates).to_numpy()
    wk_close = pd.Series(P["sp_close"].to_numpy(), index=P.index)
    P["ma40_dist"] = wk_close / wk_close.rolling(40).mean() - 1
    ret = np.log(sp).diff()
    rv = ret.rolling(21).std() * np.sqrt(252)
    P["rv21"] = rv.reindex(wdates).to_numpy()
    P["dd252"] = (sp / sp.rolling(252, min_periods=200).max() - 1).reindex(wdates).to_numpy()
    vix = inp["vix"].copy()
    vix.index = pd.to_datetime(vix.index)
    P["vix"] = asof_series(vix, wdates, 0)
    v3 = inp["vix3m"].copy()
    v3.index = pd.to_datetime(v3.index)
    P["vix3m"] = asof_series(v3, wdates, 0)
    P["vix_term"] = P["vix"] / P["vix3m"]
    f = inp["fred"]
    P["curve"] = asof_series(f["T10Y3M"], wdates, 1)             # 시장 금리: 전날까지의 값(보수적)
    P["credit"] = asof_series(f["BAA10Y"], wdates, 1)
    P["credit_chg13"] = P["credit"] - P["credit"].shift(13)
    un = f["UNRATE"].copy()
    un.index = pd.to_datetime(un.index)
    sg = sahm_gap(un)
    P["sahm"] = asof_series(sg, wdates, unrate_lag)               # 월 값은 월초 + 35일 뒤에야 쓴다(보수적)
    br = inp["breadth"].copy()
    br["wk"] = pd.to_datetime(br["wk"])
    P["breadth"] = br.set_index("wk")["breadth"].reindex(P.index).to_numpy()
    P["breadth_n"] = br.set_index("wk")["n"].reindex(P.index).to_numpy()
    P.loc[P["breadth_n"] < 300, "breadth"] = np.nan
    ew = ew_level(inp["ew_daily"])
    # 같은 비중 지수 자체의 추세 지표 (S&P 대신 그 지수의 값으로)
    ew_w = ew.reindex(wdates, method="ffill")
    ew_w = pd.Series(ew_w.to_numpy(), index=P.index)
    ew_w[ew.index.min() > wdates] = np.nan
    P["ew_close"] = ew_w
    P["ew_ma40_dist"] = ew_w / ew_w.rolling(40).mean() - 1
    ewr = np.log(ew).diff()
    P["ew_rv21"] = (ewr.rolling(21).std() * np.sqrt(252)).reindex(wdates, method="ffill").to_numpy()
    P["ew_dd252"] = (ew / ew.rolling(252, min_periods=200).max() - 1).reindex(wdates, method="ffill").to_numpy()
    P.loc[P["ew_close"].isna(), ["ew_ma40_dist", "ew_rv21", "ew_dd252"]] = np.nan
    return P, sp, ew


def add_targets(P, sp, ew, french=None):
    """목표 열: y_{지수}_{H}_{X} (0/1/NaN) 와 낙폭 dd_{지수}_{H}."""
    for ix, lvl, col in (("sp500", sp, "sp_close"), ("ew", ew, "ew_close")):
        for h in HORIZONS:
            dd = forward_drawdown(lvl.index.values, lvl.to_numpy(), P["date"].values, h)
            dd = np.where(P[col].isna().to_numpy(), np.nan, dd)
            P[f"dd_{ix}_{h}"] = dd
            for x in DROPS:
                P[f"y_{ix}_{h}_{int(x * 100)}"] = np.where(np.isnan(dd), np.nan, (dd <= -x).astype(float))
    if french is not None:
        fl = (1.0 + french).cumprod()
        fl.index = pd.to_datetime(fl.index)
        P["fr_close"] = fl.reindex(P["date"], method="ffill").to_numpy()
        for h in HORIZONS:
            dd = forward_drawdown(fl.index.values, fl.to_numpy(), P["date"].values, h)
            for x in DROPS:
                P[f"y_fr_{h}_{int(x * 100)}"] = np.where(np.isnan(dd), np.nan, (dd <= -x).astype(float))
    return P


# ---------------------------------------------------------------- 규칙

def rule_columns(P, ix):
    """지수 ix 에 대해 규칙별 (상태 정수 배열, 점수 배열[높을수록 위험]) 을 낸다. 자료가 없으면 상태 -1."""
    own = {"sp500": ("ma40_dist", "rv21", "dd252"), "ew": ("ew_ma40_dist", "ew_rv21", "ew_dd252")}[ix]
    ma, rv, dd = (P[c].to_numpy() for c in own)
    out = {}

    def binary(cond, valid):
        st = np.where(valid, cond.astype(int), -1)
        return st

    curve, credit, cj, sahm, vix, term, br = (P[c].to_numpy() for c in
                                              ("curve", "credit", "credit_chg13", "sahm", "vix", "vix_term", "breadth"))
    out["curve_inv"] = (binary(curve < 0, np.isfinite(curve)), -curve)
    cp = expanding_pct(credit)
    out["credit_wide"] = (binary(cp >= PCT_HIGH, np.isfinite(cp)), credit)
    out["credit_jump"] = (binary(cj >= CREDIT_JUMP_13W, np.isfinite(cj)), cj)
    out["sahm"] = (binary(sahm >= SAHM_TRIGGER, np.isfinite(sahm)), sahm)
    out["vix_high"] = (binary(vix >= VIX_HIGH, np.isfinite(vix)), vix)
    out["vix_back"] = (binary(term >= 1.0, np.isfinite(term)), term)
    out["below_ma40"] = (binary(ma < 0, np.isfinite(ma)), -ma)
    out["breadth_low"] = (binary(br < BREADTH_LOW, np.isfinite(br)), -br)
    rp = expanding_pct(rv)
    out["rv_high"] = (binary(rp >= PCT_HIGH, np.isfinite(rp)), rv)
    out["dd10"] = (binary(dd <= -DD_TRIGGER, np.isfinite(dd)), -dd)
    six = [out[k][0] for k in ("curve_inv", "credit_wide", "sahm", "vix_high", "below_ma40", "breadth_low")]
    ok = np.all([s >= 0 for s in six], axis=0)
    votes = np.sum([np.maximum(s, 0) for s in six], axis=0)
    out["votes3"] = (np.where(ok, np.minimum(votes, VOTES_MIN), -1), np.where(ok, votes, np.nan))
    return out


def logit_features(P, ix):
    own = {"sp500": "ma40_dist", "ew": "ew_ma40_dist"}[ix]
    X = np.column_stack([P["curve"], P["credit"], P["credit_chg13"], P["sahm"], np.log(P["vix"]), P[own], P["breadth"]])
    return X


def alarm_from(rule, state, score, p, base_p):
    if rule == "logit":
        return np.isfinite(p) & (p >= LOGIT_ALARM_X * base_p)
    if rule == "votes3":
        return state >= VOTES_MIN
    return state == 1


def walk_forward(P, ix, h, x, rule, cols, years=None):
    """걸어가며 확률 예측. 반환 DataFrame(주별: week, year, y, p_rule, p_base, score, alarm) — 시험 구간만."""
    ycol = f"y_{ix}_{h}_{int(x * 100)}"
    y = P[ycol].to_numpy()
    dates = P["date"].to_numpy()
    yr = P["date"].dt.year.to_numpy()
    outcome_end = dates + np.timedelta64(7 * h, "D")             # 주 t 의 결과가 끝나는 날
    if rule == "logit":
        X = logit_features(P, ix)
        avail = np.isfinite(X).all(axis=1) & np.isfinite(y)
        state = np.where(avail, 0, -1)
        score = np.full(len(P), np.nan)
    else:
        state, score = cols[rule]
        avail = (state >= 0) & np.isfinite(y)
    recs = []
    first_year = int(yr[avail].min()) if avail.any() else None
    if first_year is None:
        return pd.DataFrame()
    from sklearn.linear_model import LogisticRegression
    for Y in range(first_year, int(yr.max()) + 1):
        start = np.datetime64(f"{Y}-01-01")
        te = avail & (yr == Y)
        if not te.any():
            continue
        tr = avail & (outcome_end <= start)                        # 결과가 시험 연도 시작 전에 끝난 주만
        if tr.sum() < MIN_TRAIN_WEEKS:
            continue
        ytr = y[tr]
        if rule == "logit":
            if ytr.min() == ytr.max():
                pr, base = np.full(te.sum(), ytr.mean()), float(ytr.mean())
            else:
                mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-9
                clf = LogisticRegression(C=LOGIT_C, max_iter=500).fit((X[tr] - mu) / sd, ytr)
                pr = clf.predict_proba((X[te] - mu) / sd)[:, 1]
                base = float(ytr.mean())
            pb = np.full(te.sum(), base)
            sc = pr
        else:
            pr, base = state_probs(state[tr], ytr, state[te])
            pb = np.full(te.sum(), base)
            sc = score[te]
        df = pd.DataFrame({"week": P.index[te], "year": Y, "y": y[te], "p_rule": pr, "p_base": pb, "score": sc, "state": state[te]})
        recs.append(df)
    if not recs:
        return pd.DataFrame()
    r = pd.concat(recs, ignore_index=True)
    r["alarm"] = alarm_from(rule, r["state"].to_numpy(), r["score"].to_numpy(), r["p_rule"].to_numpy(), r["p_base"].to_numpy())
    return r


def era_of(year):
    for name, a, b in ERAS:
        if a <= year <= b:
            return name
    return ERAS[-1][0]


def evaluate(df, h, B=BOOT):
    """walk_forward 결과 한 개 -> 지표 모음."""
    y = df["y"].to_numpy()
    n = len(df)
    block = 2 * h
    bs = boot_brier_skill(df["p_rule"].to_numpy(), df["p_base"].to_numpy(), y, block, B)
    score = df["p_rule"].to_numpy() if df["score"].isna().all() or df["score"].nunique() <= 1 else df["score"].to_numpy()
    # 규칙은 점수(연속)로, 로지스틱은 예측 확률로 AUC. 점수가 동점 많은 상태 규칙은 확률로도 따로 본다.
    ba = boot_auc(score, y, block, B)
    out = {"weeks": int(n), "first_week": str(df["week"].min().date()), "last_week": str(df["week"].max().date()),
           "base_rate": float(y.mean()),
           "brier_rule": brier(df["p_rule"], y), "brier_base": brier(df["p_base"], y),
           "logloss_rule": logloss(df["p_rule"], y), "logloss_base": logloss(df["p_base"], y),
           "bss": bs["bss"], "bss_p": bs["p"], "bss_diff_lo": bs["lo"], "bss_diff_hi": bs["hi"],
           "auc": ba["auc"], "auc_lo": ba["lo"], "auc_hi": ba["hi"]}
    out["alarm"] = alarm_stats(df["alarm"].to_numpy(), y)
    # 시대별
    eras = {}
    for name, a, b in ERAS:
        m = df["year"].between(a, b).to_numpy()
        if m.sum() < 52:
            continue
        ye = y[m]
        nep = len(episodes(ye == 1, EPISODE_GAP))
        b0 = brier(df["p_base"].to_numpy()[m], ye)
        b1 = brier(df["p_rule"].to_numpy()[m], ye)
        eras[name] = {"weeks": int(m.sum()), "crash_episodes": nep, "bss": (1 - b1 / b0) if b0 > 0 else float("nan"),
                      "actual_rate": float(ye.mean()), "p_base_mean": float(df["p_base"].to_numpy()[m].mean()),
                      "p_rule_mean": float(df["p_rule"].to_numpy()[m].mean())}
    out["eras"] = eras
    # 폭락 사건 하나씩 빼기
    eps = episodes(y == 1, EPISODE_GAP)
    loo = []
    for a, b in eps:
        keep = np.ones(n, bool)
        keep[max(0, a - h):b + h + 1] = False                       # 그 사건과 겹치는 주를 모두 뺀다
        if keep.sum() < 52:
            continue
        b0 = brier(df["p_base"].to_numpy()[keep], y[keep])
        b1 = brier(df["p_rule"].to_numpy()[keep], y[keep])
        loo.append({"episode_start": str(df["week"].iloc[a].date()), "bss_without": (1 - b1 / b0) if b0 > 0 else float("nan")})
    out["leave_one_episode_out"] = loo
    # 보정표 (예측 확률 구간별 실제 비율)
    p = df["p_rule"].to_numpy()
    qs = np.unique(np.round(np.quantile(p, [0, .5, .8, .95, 1.0]), 6))
    cal = []
    if len(qs) > 1:
        bins = np.digitize(p, qs[1:-1], right=True)
        for k in np.unique(bins):
            m = bins == k
            cal.append({"pred_mean": float(p[m].mean()), "actual": float(y[m].mean()), "weeks": int(m.sum())})
    out["calibration"] = cal
    return out


def verdict(res, holm_p):
    """미리 정한 기준 판정. res: evaluate 결과, holm_p: 보정 p."""
    c1 = bool(np.isfinite(holm_p) and holm_p < CRIT_ALPHA and res["bss"] > 0)
    c2 = bool(np.isfinite(res["auc"]) and res["auc"] >= CRIT_AUC and np.isfinite(res["auc_lo"]) and res["auc_lo"] > 0.5)
    ev = [e for e in res["eras"].values() if e["crash_episodes"] >= 1]
    c3 = bool(len(ev) >= CRIT_ERA_MIN and all(e["bss"] > 0 for e in ev))
    c4 = bool(res["leave_one_episode_out"] and all(l["bss_without"] > 0 for l in res["leave_one_episode_out"]))
    a = res["alarm"]
    c5 = bool(a["crash_episodes"] > 0 and a["caught"] / a["crash_episodes"] >= CRIT_CATCH
              and np.isfinite(a["false_per_caught"]) and a["false_per_caught"] <= CRIT_FALSE_PER_CATCH)
    return {"C1_brier_holm": c1, "C2_auc": c2, "C3_eras": c3, "C4_leave_one_out": c4, "C5_alarm_usable": c5,
            "beats_base_rate_stably": bool(c1 and c2 and c3 and c4), "usable_as_risk_line": bool(c1 and c2 and c3 and c4 and c5)}


def crash_episode_table(P, ix, h, x):
    """전체 역사(걸어가기와 무관)에서 폭락 사건 목록: 결과=1 인 주 묶음의 처음·끝, 그 사건 최대 낙폭."""
    ycol = f"y_{ix}_{h}_{int(x * 100)}"
    y = P[ycol].to_numpy()
    eps = episodes(y == 1, EPISODE_GAP)
    dd = P[f"dd_{ix}_{h}"].to_numpy()
    rows = []
    for a, b in eps:
        rows.append({"first_week": str(P.index[a].date()), "last_week": str(P.index[b].date()), "worst_drop": float(np.nanmin(dd[a:b + 1]))})
    return rows


def run(use_cache=True, B=BOOT, out_path=OUT, log=print):
    inp = load_inputs(use_cache)
    P, sp, ew = build_panel(inp)
    P = add_targets(P, sp, ew, inp.get("french_ew"))
    results, rows = {}, []
    for (ix, h, x) in TARGETS:
        key = f"{ix}_{h}_{int(x * 100)}"
        cols = rule_columns(P, ix)
        wf = {}
        for rule in RULES:
            df = walk_forward(P, ix, h, x, rule, cols)
            if len(df) < 104:
                continue
            wf[rule] = df
        # 기준과 같은 주 위에서 평가 (규칙마다 자기 가능한 구간)
        yy = P[f"y_{ix}_{h}_{int(x * 100)}"]
        y90 = yy[P["date"] >= "1990-01-01"].dropna()
        t = {"episodes_all_history": crash_episode_table(P, ix, h, x),
             "base_rate_since_1990": float(y90.mean()) if len(y90) else float("nan"),
             "episodes_since_1990": len(episodes(y90.to_numpy() == 1, EPISODE_GAP)),
             "base_rate_since_1990_ci": base_rate_ci(y90.to_numpy(), 2 * h, B),
             "base_rate_all_history": float(np.nanmean(P[f"y_{ix}_{h}_{int(x * 100)}"])),
             "weeks_all_history": int(P[f"y_{ix}_{h}_{int(x * 100)}"].notna().sum()), "rules": {}}
        for rule, df in wf.items():
            res = evaluate(df, h, B)
            t["rules"][rule] = res
            rows.append((key, rule, res["bss_p"]))
        results[key] = t
        log(f"  {key}: {len(t['rules'])} rules")
    hp = holm({f"{k}|{r}": (p if np.isfinite(p) else 1.0) for k, r, p in rows})
    for key, t in results.items():
        for rule, res in t["rules"].items():
            res["bss_p_holm"] = hp[f"{key}|{rule}"]
            res["verdict"] = verdict(res, res["bss_p_holm"])
    out = {"meta": {"n_tests": len(rows), "horizons": HORIZONS, "drops": DROPS, "data_end": str(P["date"].max().date()),
                    "ew_first_date": str(ew.index.min().date()), "unrate_lag_days": 35}, "targets": results}
    out["sensitivity"] = sensitivity(inp, P, B, log)
    out["current_readings"] = current_readings(P)
    Path(out_path).write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def clean(o):
    """JSON 저장용: numpy 값을 파이썬 값으로, NaN 은 null 로."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if o != o else float(o)
    return o


def current_readings(P):
    """가장 최근 주의 지표 값과, 규칙이 켜져 있는지, 그리고 '지금까지 결과가 끝난 모든 주'로 낸 조건부 확률(참고용; 위 걸어가기 검증을 통과한 예측이 아님)."""
    last = P.index[-1]
    row = P.iloc[-1]
    out = {"week": str(last.date()), "date": str(row["date"].date()),
           "values": {k: (None if not np.isfinite(row[k]) else float(row[k])) for k in
                      ("sp_close", "curve", "credit", "credit_chg13", "sahm", "vix", "vix_term", "ma40_dist", "ew_ma40_dist",
                       "breadth", "rv21", "dd252")}, "targets": {}}
    for ix in ("sp500", "ew"):
        cols = rule_columns(P, ix)
        for h in HORIZONS:
            for x in DROPS:
                y = P[f"y_{ix}_{h}_{int(x * 100)}"].to_numpy()
                dates = P["date"].to_numpy()
                done = np.isfinite(y) & (dates + np.timedelta64(7 * h, "D") <= dates[-1])
                rec = {"base_all": float(np.mean(y[done])), "rules": {}}
                for rule in RULES:
                    if rule == "logit":
                        continue
                    st, _ = cols[rule]
                    if st[-1] < 0:
                        continue
                    tr = done & (st >= 0)
                    pr, base = state_probs(st[tr], y[tr], np.array([st[-1]]))
                    rec["rules"][rule] = {"on": bool(alarm_from(rule, st[-1], None, None, None)), "p": float(pr[0]), "base": base}
                out["targets"][f"{ix}_{h}_{int(x * 100)}"] = rec
    return out


def sensitivity(inp, P, B, log=print):
    """(1) Sahm 공개 지연 35일 → 70일, (2) 같은 비중 지수를 French 49개 업종 동일가중(상장폐지 포함 CRSP 계열) 로 바꿨을 때 폭락 사건 수 비교."""
    out = {}
    P2, _, _ = build_panel(inp, unrate_lag=70)
    for c in [c for c in P.columns if c.startswith(("y_", "dd_"))]:
        P2[c] = P[c]
    cols_a = rule_columns(P, "sp500")
    cols_b = rule_columns(P2, "sp500")
    sens = {}
    for (ix, h, x) in [("sp500", 52, 0.10), ("sp500", 52, 0.20), ("sp500", 26, 0.10)]:
        a = walk_forward(P, ix, h, x, "sahm", cols_a)
        b = walk_forward(P2, ix, h, x, "sahm", cols_b)
        if len(a) and len(b):
            sens[f"{ix}_{h}_{int(x * 100)}"] = {"bss_lag35": evaluate(a, h, 200)["bss"], "bss_lag70": evaluate(b, h, 200)["bss"]}
    out["sahm_lag"] = sens
    surv = {}
    fe = P.dropna(subset=["ew_close"]).index.min()
    for h in HORIZONS:
        for x in DROPS:
            c = f"y_fr_{h}_{int(x * 100)}"
            if c not in P.columns:
                continue
            m = (P.index >= fe)
            u = P.loc[m, f"y_ew_{h}_{int(x * 100)}"]
            f = P.loc[m, c]
            ok = u.notna() & f.notna()
            surv[f"{h}w_{int(x * 100)}pct"] = {
                "weeks": int(ok.sum()), "rate_universe_ew": float(u[ok].mean()), "rate_french_ew": float(f[ok].mean()),
                "episodes_universe_ew": len(episodes(u[ok].to_numpy() == 1, EPISODE_GAP)),
                "episodes_french_ew": len(episodes(f[ok].to_numpy() == 1, EPISODE_GAP)),
                "agree_share": float((u[ok] == f[ok]).mean())}
    out["survivorship_check_vs_french_ew"] = surv
    return out


TARGET_KO = {"sp500": "S&P 500", "ew": "같은 비중 지수"}


def tname(key):
    ix, h, x = key.split("_")
    return f"{TARGET_KO[ix]} · {'6개월' if h == '26' else '1년'} 안에 {x}% 이상 하락"


def pct(v, d=0):
    return "–" if v is None or v != v else f"{100 * v:.{d}f}%"


def markdown_tables(out):
    """문서에 넣을 표(한국어). 결과 json 에서만 만든다."""
    L = []
    t = out["targets"]
    L.append("### 표 A. 기본 비율과 폭락 사건 수 (겹치는 주를 한 번으로 묶은 '독립 사건')")
    L.append("")
    L.append("| 목표 | 전체 기간 기본 비율 | 1990년 이후 기본 비율 (95% 구간) | 독립 폭락 사건(전체) | 독립 폭락 사건(1990 이후) |")
    L.append("|---|---|---|---|---|")
    for k, v in t.items():
        L.append(f"| {tname(k)} | {pct(v['base_rate_all_history'], 1)} | {pct(v['base_rate_since_1990'], 1)} ({pct(v['base_rate_since_1990_ci'][0])}–{pct(v['base_rate_since_1990_ci'][1])}) | {len(v['episodes_all_history'])} | {v['episodes_since_1990']} |")
    L.append("")
    L.append("### 표 B. 규칙별 걸어가기 시험 결과 (모든 목표, 모든 규칙)")
    L.append("")
    L.append("읽는 법: **개선** = 1 – (규칙의 브라이어 / 기본 비율의 브라이어), 양수면 규칙이 기본 비율보다 낫다. **p(Holm)** = 96개를 함께 보정한 한쪽 p. "
             "**AUC** = 구별력(0.5 = 동전 던지기), 괄호는 95% 구간. **경보 켜진 주** = 시험 구간 중 경보가 켜져 있던 비율. "
             "**적중** = 경보가 켜진 주 중 실제로 폭락이 뒤따른 비율(그 구간의 기본 비율과 비교). "
             "**포착** = 폭락 사건 중 사건 구간 안에 경보가 한 번이라도 켜져 있던 수 / 사건 수. **헛경보/폭락** = 폭락이 없었던 경보 묶음 수 ÷ 폭락 사건 수.")
    for k, v in t.items():
        L.append("")
        L.append(f"**{tname(k)}**")
        L.append("")
        L.append("| 규칙 | 시험 구간 | 기본 비율 | 개선 | p(Holm) | AUC | 경보 켜진 주 | 적중 | 포착 | 헛경보/폭락 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for rule, x in v["rules"].items():
            a = x["alarm"]
            auc = "–" if x["auc"] != x["auc"] else f"{x['auc']:.2f} ({x['auc_lo']:.2f}–{x['auc_hi']:.2f})"
            fpc = "–" if a["false_per_crash"] != a["false_per_crash"] else f"{a['false_per_crash']:.1f}"
            L.append(f"| {RULE_KO[rule]} | {x['first_week'][:4]}–{x['last_week'][:4]} | {pct(x['base_rate'])} | {100 * x['bss']:+.1f}% | {x['bss_p_holm']:.2f} | {auc} | "
                     f"{pct(a['alarm_weeks'] / x['weeks'])} | {pct(a['precision'])} | {a['caught']}/{a['crash_episodes']} | {fpc} |")
    L.append("")
    L.append("### 표 C. 시대별 개선 (규칙이 기본 비율을 이긴 시대가 늘 같은가) — 원시 p가 0.10 아래인 것만")
    L.append("")
    L.append("| 목표 | 규칙 | 시대 | 폭락 사건 수 | 그 시대 실제 비율 | 기본 비율 예측 평균 | 규칙 예측 평균 | 개선 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, v in t.items():
        for rule, x in v["rules"].items():
            if x["bss_p"] < 0.10 and x["bss"] > 0:
                for en, e in x["eras"].items():
                    L.append(f"| {tname(k)} | {RULE_KO[rule]} | {en} | {e['crash_episodes']} | {pct(e['actual_rate'], 1)} | {pct(e['p_base_mean'], 1)} | {pct(e['p_rule_mean'], 1)} | {100 * e['bss']:+.1f}% |")
    L.append("")
    L.append("### 표 D. 폭락 사건 하나씩 빼도 개선이 남는가 (원시 p가 0.10 아래인 것만)")
    L.append("")
    L.append("| 목표 | 규칙 | 개선(전체) | 하나 뺀 개선의 최소 | 하나 뺀 개선의 최대 | 하나 빼면 개선이 음수가 되는 사건 수 |")
    L.append("|---|---|---|---|---|---|")
    for k, v in t.items():
        for rule, x in v["rules"].items():
            if x["bss_p"] < 0.10 and x["bss"] > 0 and x["leave_one_episode_out"]:
                ws = [l["bss_without"] for l in x["leave_one_episode_out"]]
                L.append(f"| {tname(k)} | {RULE_KO[rule]} | {100 * x['bss']:+.1f}% | {100 * min(ws):+.1f}% | {100 * max(ws):+.1f}% | {sum(1 for w in ws if w <= 0)} / {len(ws)} |")
    L.append("")
    L.append("### 표 E. 보정(예측 확률 구간별 실제 비율) — 개선이 가장 큰 규칙과 기본 비율")
    L.append("")
    L.append("| 목표 | 규칙 | 예측 확률 평균 | 실제 비율 | 주 수 |")
    L.append("|---|---|---|---|---|")
    for k, v in t.items():
        best = max(v["rules"].items(), key=lambda kv: kv[1]["bss"])
        rule, x = best
        for c in x["calibration"]:
            L.append(f"| {tname(k)} | {RULE_KO[rule]} | {pct(c['pred_mean'], 1)} | {pct(c['actual'], 1)} | {c['weeks']} |")
    L.append("")
    cr = out["current_readings"]
    L.append(f"### 표 F. 가장 최근 주({cr['date']}) 지표 값 — 참고용(검증을 통과한 예측이 아님)")
    L.append("")
    names = {"curve": "수익률 곡선 10년-3개월(%p)", "credit": "Baa-10년 스프레드(%p)", "credit_chg13": "스프레드 13주 변화(%p)", "sahm": "Sahm 간격(%p)",
             "vix": "VIX", "vix_term": "VIX/VIX3M", "ma40_dist": "S&P 500 – 40주선 거리", "ew_ma40_dist": "같은 비중 지수 – 40주선 거리",
             "breadth": "40주선 위 종목 비율", "rv21": "S&P 21일 실현변동성(연율)", "dd252": "S&P 52주 고점 대비"}
    L.append("| 지표 | 값 |")
    L.append("|---|---|")
    for k, nm in names.items():
        v = cr["values"].get(k)
        if v is None:
            L.append(f"| {nm} | – |")
        elif k in ("ma40_dist", "ew_ma40_dist", "breadth", "rv21", "dd252"):
            L.append(f"| {nm} | {100 * v:.1f}% |")
        else:
            L.append(f"| {nm} | {v:.2f} |")
    L.append("")
    return "\n".join(L)


def update_doc(out, path):
    path = Path(path)
    txt = path.read_text(encoding="utf-8")
    a, b = "<!-- TABLES -->", "<!-- /TABLES -->"
    if a not in txt or b not in txt:
        raise SystemExit("문서에 표 표지(TABLES)가 없음")
    head, rest = txt.split(a, 1)
    _, tail = rest.split(b, 1)
    path.write_text(head + a + "\n" + markdown_tables(out) + "\n" + b + tail, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--update-doc", default=None, help="docs/MARKET_DROP_RISK.md 의 표 구간(<!-- TABLES -->)을 결과로 다시 쓴다")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = run(use_cache=not a.no_cache, B=a.boot, out_path=a.out)
    if a.update_doc:
        update_doc(out, a.update_doc)
    print(json.dumps(out["meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
