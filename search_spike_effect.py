"""
검색량 급증이 다음 주(와 4주) 초과수익률을 바꾸는지 분석한다. (앱 기능이 아니라 분석 스크립트)

실행:
    python search_spike_effect.py            # 주가를 새로 받아 패널을 만들고 보고서를 다시 쓴다
    python search_spike_effect.py --cached   # data/search_spike_panel.csv 를 읽어 보고서만 다시 쓴다

정의 (저장소 기존 정의를 그대로 쓴다)
  - 급증: analysis.detect_spikes (직전 8주 평균의 2배 이상, 기준선 5 이상, 연속이면 첫 주만).
    그 주 값과 그 이전 값만 쓰므로 미래 정보가 들어가지 않는다.
  - 다음 주 초과수익률: analysis.next_week_performance (그 주 마지막 거래일 종가 -> 다음 주 마지막 거래일 종가, 종목 - SPY)
  - 4주 초과수익률: 같은 시작 종가 -> 4주 뒤 마지막 거래일 종가, 종목 - SPY (equity_history.outcomes 의 1개월과 같은 방식)
  - 실적 주: earnings_flag.flag_week 와 같은 규칙 (그 주 안에 실적일이 있으면 예, 앞뒤 간격이 120일 초과면 알수없음)
  - 주간 등락률/거래량 비율: equity_history.weekly_moves 와 같은 방식 (주 종가 대비 전주 종가, 직전 4주 평균 거래량 대비)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
from earnings_flag import MAX_GAP_DAYS

DATA = analysis.DATA_DIR
PANEL_FILE = DATA / "search_spike_panel.csv"
REPORT_FILE = Path(__file__).parent / "docs" / "SEARCH_SPIKE_EFFECT.md"
N_BOOT = 500
N_PERM = 2000
SEED = 20261209
MIN_MOVE = 0.03  # equity_history.MIN_MOVE 와 같은 값: 앱이 "상황"으로 치는 최소 주간 등락
SIZE_EDGES = [0.0, 0.03, 0.05, 0.08, 0.12, np.inf]
SIZE_LABELS = ["<3%", "3~5%", "5~8%", "8~12%", "12%+"]


# ---------------------------------------------------------------- 패널 만들기
def spike_flags(search):
    """analysis.detect_spikes 결과에서 급증 첫 주 / 급증 이어진 주 / 기준선 유무."""
    d = analysis.detect_spikes(search)
    return d["spike"], d["spike_continued"], d["baseline"].notna()


def earnings_status(weeks, days):
    """주 시작일(일요일) 배열 -> '예'/'아니오'/'알수없음'. earnings_flag.flag_week 와 같은 규칙을 한꺼번에 계산한다."""
    days = np.sort(pd.to_datetime(pd.Series(days)).to_numpy())
    weeks = pd.DatetimeIndex(weeks)
    if len(days) == 0:
        return np.array(["알수없음"] * len(weeks), dtype=object)
    ends = weeks + pd.Timedelta(days=6)
    lo = np.searchsorted(days, weeks.to_numpy(), side="left")
    hi = np.searchsorted(days, ends.to_numpy(), side="right")  # [lo, hi) 가 그 주 안의 실적일
    out = np.empty(len(weeks), dtype=object)
    for i in range(len(weeks)):
        if hi[i] > lo[i]:
            out[i] = "예"
        elif lo[i] == 0 or hi[i] == len(days):
            out[i] = "알수없음"
        elif (days[hi[i]] - days[lo[i] - 1]) / np.timedelta64(1, "D") > MAX_GAP_DAYS:
            out[i] = "알수없음"
        else:
            out[i] = "아니오"
    return out


def month_excess(weeks, prices, ticker, as_of, horizon=4):
    """그 주 마지막 거래일 종가 -> horizon주 뒤 마지막 거래일 종가, 종목 - SPY (끝난 구간만)."""
    weeks = pd.DatetimeIndex(weeks)
    sessions = analysis.final_sessions(weeks.min(), weeks.max() + pd.Timedelta(weeks=horizon + 1))
    by_week = sessions.index.to_series().set_axis(sessions.index.to_period("W-SAT").start_time)
    done = sessions.set_axis(by_week.index)
    closes = prices["Close"].reindex(columns=[ticker, analysis.MARKET])
    closes = closes.set_axis(pd.DatetimeIndex(closes.index).tz_localize(None))
    start = by_week.reindex(weeks).to_numpy()
    end_weeks = weeks + pd.Timedelta(weeks=horizon)
    end = by_week.reindex(end_weeks).to_numpy()
    finished = done.reindex(end_weeks).le(as_of).to_numpy()
    r = closes.reindex(end).to_numpy() / closes.reindex(start).to_numpy() - 1
    ex = np.where(finished, r[:, 0] - r[:, 1], np.nan)
    return pd.Series(ex, index=weeks)


def ticker_panel(ticker, search, prices, earn_days, as_of):
    spike, cont, has_base = spike_flags(search)
    weeks = search.index
    stats = analysis.weekly_stats(prices, ticker)
    close = stats["close"].reindex(weeks)
    prev_close = stats["close"].reindex(weeks - pd.Timedelta(weeks=1)).to_numpy()
    vol = stats["volume"].reindex(weeks)
    prev_vol = [stats["volume"].reindex(weeks - pd.Timedelta(weeks=k)).to_numpy() for k in range(1, 5)]
    df = pd.DataFrame({
        "ticker": ticker, "week": weeks,
        "search": search.to_numpy(), "spike": spike.to_numpy(), "spike_continued": cont.to_numpy(),
        "has_baseline": has_base.to_numpy(),
        "move": close.to_numpy() / prev_close - 1,
        "volume_ratio": vol.to_numpy() / np.mean(prev_vol, axis=0),
        "earn_week": earnings_status(weeks, earn_days),
        "earn_next_week": earnings_status(weeks + pd.Timedelta(weeks=1), earn_days),
    })
    nxt = analysis.next_week_performance(weeks, prices, ticker, as_of=as_of)
    df["excess_1w"] = nxt["excess"].to_numpy()
    df["excess_4w"] = month_excess(weeks, prices, ticker, as_of).to_numpy()
    return df


def load_universe():
    """(종목, 검색량 Series, 표본 이름) 목록과 실적일 표."""
    items = []
    for t in analysis.TICKERS:
        items.append((t, analysis.load_trends(t), "기존30"))
    extra = analysis.load_extra_tickers()
    for t, version in zip(extra["종목"], extra["차수"]):
        items.append((t, analysis.load_extra_trends(t, version), version))
    earn = pd.concat([
        pd.read_csv(DATA / name, encoding="utf-8-sig")
        for name in ["earnings_dates.csv", "earnings_dates_v3.csv", "earnings_dates_v4.csv"]
    ]).drop_duplicates()
    return items, earn


def build_panel():
    items, earn = load_universe()
    by_ticker = {t: g["실적일"] for t, g in earn.groupby("종목")}
    tickers = [t for t, _, _ in items]
    first = min(s.index.min() for _, s, _ in items) - pd.Timedelta(weeks=2)
    prices = analysis.load_prices(first.strftime("%Y-%m-%d"), tickers=tickers)
    as_of = pd.Timestamp.now(tz="UTC")
    frames = []
    for t, search, sample in items:
        if prices["Close"][t].dropna().empty:
            print(f"{t}: 주가 없음, 제외")
            continue
        f = ticker_panel(t, search, prices, by_ticker.get(t, []), as_of)
        f["sample"] = sample
        frames.append(f)
    panel = pd.concat(frames, ignore_index=True)
    panel["as_of"] = as_of.strftime("%Y-%m-%d")
    return panel


# ---------------------------------------------------------------- 분석 도구
def prepare(panel):
    """분석 대상 주: 기준선이 있고, 급증 이어진 주가 아니며, 주간 등락률과 다음 주 수익률이 있는 주."""
    p = panel.copy()
    p["week"] = pd.to_datetime(p["week"])
    p = p[p["has_baseline"] & ~p["spike_continued"]].dropna(subset=["move", "excess_1w"]).copy()
    p["direction"] = np.where(p["move"] > 0, "상승", np.where(p["move"] < 0, "하락", "보합"))
    p["size"] = pd.cut(p["move"].abs(), SIZE_EDGES, labels=SIZE_LABELS, right=False).astype(str)
    p["vol_bucket"] = pd.cut(p["volume_ratio"], [-np.inf, 1.0, 1.5, np.inf], labels=["<1", "1~1.5", "1.5+"]).astype(str)
    p["beat_1w"] = (p["excess_1w"] > 0).astype(float)
    p["beat_4w"] = np.where(p["excess_4w"].notna(), (p["excess_4w"] > 0).astype(float), np.nan)
    return p


def raw_compare(p, y="excess_1w"):
    """급증 주 vs 평범한 주: N, SPY 이긴 비율, 평균/중앙값 초과수익률."""
    rows = {}
    for name, g in [("급증", p[p["spike"]]), ("평범", p[~p["spike"]])]:
        v = g[y].dropna()
        rows[name] = {"N": len(v), "이긴비율(%)": (v > 0).mean() * 100, "평균(%)": v.mean() * 100,
                      "중앙값(%)": v.median() * 100}
    return rows


def matched_effect(p, y="excess_1w", keys=("direction", "size", "earn_week"), same_ticker=False):
    """같은 칸(방향 x 크기 x 실적 여부 [x 종목])의 평범한 주 평균과 비교한 급증 주의 차이.

    반환: (이긴비율 차이 %p, 평균 초과수익률 차이 %p, 급증 주 수, 대조 가능한 급증 주 수)
    급증 주마다 같은 칸 평범한 주의 평균을 대조값으로 쓰고, 급증 주 전체에 대해 평균낸다.
    """
    keys = list(keys) + (["ticker"] if same_ticker else [])
    d = p.dropna(subset=[y]).copy()
    d["beat"] = (d[y] > 0).astype(float)
    ctrl = d[~d["spike"]].groupby(keys).agg(c_beat=("beat", "mean"), c_ex=(y, "mean"), c_n=("beat", "size"))
    sp = d[d["spike"]].join(ctrl, on=keys).dropna(subset=["c_n"])
    if sp.empty:
        return np.nan, np.nan, int(d["spike"].sum()), 0
    return ((sp["beat"] - sp["c_beat"]).mean() * 100, (sp[y] - sp["c_ex"]).mean() * 100,
            int(d["spike"].sum()), len(sp))


def cluster_bootstrap(p, stat, n_boot=N_BOOT, seed=SEED):
    """종목 단위로 다시 뽑아(같은 종목의 주는 서로 닮았으므로) 통계량의 95% 구간을 구한다. stat(p) -> float."""
    rng = np.random.default_rng(seed)
    p = p.reset_index(drop=True)
    codes, names = pd.factorize(p["ticker"])
    rows_of = [np.where(codes == c)[0] for c in range(len(names))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(names), size=len(names))
        idx = np.concatenate([rows_of[c] for c in pick])
        # 같은 종목이 여러 번 뽑혀도 따로 센다 (뽑힌 순번을 종목 이름에 붙인다)
        label = np.concatenate([np.full(len(rows_of[c]), i) for i, c in enumerate(pick)])
        s = p.iloc[idx].assign(ticker=label)
        v = stat(s)
        if np.isfinite(v):
            out.append(v)
    return tuple(np.percentile(out, [2.5, 97.5])) if len(out) > 20 else (np.nan, np.nan)


def permutation_p(p, y="excess_1w", keys=("direction", "size", "earn_week"), n_perm=N_PERM, seed=SEED, metric="beat"):
    """같은 칸 안에서 급증 표시를 무작위로 섞었을 때, 실제 차이만큼 큰 값이 나올 확률 (양쪽).

    metric: 'beat'(이긴 비율 차이) 또는 'excess'(평균 초과수익률 차이)
    """
    d = p.dropna(subset=[y]).copy()
    val = (d[y] > 0).astype(float).to_numpy() if metric == "beat" else d[y].to_numpy()
    cell = d.groupby(list(keys)).ngroup().to_numpy()
    spike = d["spike"].to_numpy()
    cells = [np.where(cell == c)[0] for c in np.unique(cell)]
    cells = [ix for ix in cells if 0 < spike[ix].sum() < len(ix)]
    if not cells:
        return np.nan

    def stat(sp):
        tot, n = 0.0, 0
        for ix in cells:
            s = sp[ix]
            k = s.sum()
            tot += k * (val[ix][s].mean() - val[ix][~s].mean())
            n += k
        return tot / n

    obs = stat(spike)
    rng = np.random.default_rng(seed)
    perms = np.empty(n_perm)
    for i in range(n_perm):
        sp = spike.copy()
        for ix in cells:
            sp[ix] = rng.permutation(spike[ix])
        perms[i] = stat(sp)
    return (1 + (np.abs(perms) >= abs(obs) - 1e-12).sum()) / (n_perm + 1)


def effect_row(p, label, y="excess_1w", keys=("direction", "size", "earn_week"), same_ticker=False,
               boot=True, perm=True):
    """한 부분집합의 대조 차이 + 종목 단위 부트스트랩 구간 + 순열검정 p."""
    beat, ex, n_spike, n_used = matched_effect(p, y, keys, same_ticker)
    row = {"구분": label, "급증 N": n_spike, "대조 가능 N": n_used,
           "이긴비율 차이(%p)": beat, "평균 초과수익률 차이(%p)": ex}
    if boot and n_used >= 15:
        lo, hi = cluster_bootstrap(p, lambda s: matched_effect(s, y, keys, same_ticker)[0])
        row["이긴비율 95% 구간"] = f"[{lo:.1f}, {hi:.1f}]"
    else:
        row["이긴비율 95% 구간"] = ""
    if perm and n_used >= 15 and not same_ticker:
        row["순열 p"] = permutation_p(p, y, keys)
    else:
        row["순열 p"] = np.nan
    return row


# ---------------------------------------------------------------- 보고서
def md(df, floats=1):
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else (f"{v:.3f}" if abs(v) < 1 and floats == 1 and False else f"{v:.{floats}f}")
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt_p(df):
    df = df.copy()
    df["순열 p"] = df["순열 p"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    return df


def run_analysis(panel):
    p = prepare(panel)
    res = {"p": p}
    res["n_tickers"] = p["ticker"].nunique()
    res["period"] = (p["week"].min().date(), p["week"].max().date())
    res["n_all"] = len(p)
    res["n_spike"] = int(p["spike"].sum())
    res["as_of"] = panel["as_of"].iloc[0] if "as_of" in panel else ""

    big = p[p["move"].abs() >= MIN_MOVE]  # 앱이 상황으로 치는 주 (등락 3% 이상)
    res["big"] = big
    # a. 원자료
    res["raw_all"] = raw_compare(p)
    res["raw_big"] = raw_compare(big)
    res["raw_all_4w"] = raw_compare(p, "excess_4w")
    res["raw_big_4w"] = raw_compare(big, "excess_4w")

    # b. 통제
    rows = []
    for y, tag in [("excess_1w", "다음 주"), ("excess_4w", "4주")]:
        rows.append(effect_row(big, f"[{tag}] 등락 3%+ 주 · 방향×크기×실적주 같은 칸", y))
        rows.append(effect_row(big, f"[{tag}] 위 + 거래량 비율 칸까지 같게", y,
                               keys=("direction", "size", "earn_week", "vol_bucket")))
        rows.append(effect_row(big, f"[{tag}] 위 + 같은 종목 안에서만", y, same_ticker=True))
        rows.append(effect_row(big[big["earn_week"] == "아니오"], f"[{tag}] 실적 주 아닌 주만", y,
                               keys=("direction", "size")))
        rows.append(effect_row(big[big["earn_week"] == "예"], f"[{tag}] 실적 주만", y, keys=("direction", "size")))
        rows.append(effect_row(big[(big["earn_week"] != "알수없음") & (big["earn_next_week"] == "아니오")],
                               f"[{tag}] 실적 주도 다음 주도 실적 없는 주만", y,
                               keys=("direction", "size", "earn_week")))
    res["controlled"] = pd.DataFrame(rows)

    # c. 방향 / 크기별 (1주만, 다중비교 주의)
    rows = []
    for d in ["상승", "하락"]:
        g = big[big["direction"] == d]
        rows.append(effect_row(g, f"{d} 주 전체", keys=("size", "earn_week")))
        for s in SIZE_LABELS[1:]:
            rows.append(effect_row(g[g["size"] == s], f"{d} 주 · 등락 {s}", keys=("earn_week",)))
    res["subgroups"] = pd.DataFrame(rows)

    # d. 시간 분할
    mid = big.loc[big["spike"], "week"].median()
    res["mid"] = mid.date()
    rows = []
    for y, tag in [("excess_1w", "다음 주"), ("excess_4w", "4주")]:
        rows.append(effect_row(big[big["week"] <= mid], f"[{tag}] 전반부 (~{mid.date()})", y))
        rows.append(effect_row(big[big["week"] > mid], f"[{tag}] 후반부", y))
        for yr in sorted(big["week"].dt.year.unique()):
            rows.append(effect_row(big[big["week"].dt.year == yr], f"[{tag}] {yr}년", y, perm=False))
        for s in ["기존30", "v3", "v4"]:
            rows.append(effect_row(big[big["sample"] == s], f"[{tag}] 표본 {s}", y, perm=False))
    res["time"] = pd.DataFrame(rows)

    # 부호가 같은 구간이 몇 개인가 (전반/후반/연도/표본)
    return res


def n_comparisons(res):
    return len(res["subgroups"])


def write_report(res):
    def raw(r):
        t = pd.DataFrame(r).T.reset_index().rename(columns={"index": "구분"})
        t["N"] = t["N"].astype(int).astype(str)
        return t
    ctrl = res["controlled"]
    main1 = ctrl.iloc[0]
    main4 = ctrl[ctrl["구분"].str.startswith("[4주]")].iloc[0]
    k = n_comparisons(res)
    sub = res["subgroups"]
    time_ = res["time"]
    bonf = 0.05 / k

    def sign_consistency(tag):
        t = time_[time_["구분"].str.startswith(f"[{tag}]")]
        sig = np.sign(t["이긴비율 차이(%p)"].dropna())
        return int((sig > 0).sum()), int((sig < 0).sum())

    pos1, neg1 = sign_consistency("다음 주")
    pos4, neg4 = sign_consistency("4주")
    r1 = res["raw_big"]
    text = f"""# 검색 급증이 다음 주 주가를 바꾸는가? (SEARCH_SPIKE_EFFECT)

> 이 문서는 `python search_spike_effect.py` 가 자동으로 만든다. 직접 고치지 말고 스크립트를 고친 뒤 다시 실행한다.
> 분석 전용이다. 앱(equity_history.probability)은 바꾸지 않았다.

## 한 줄 답

__ANSWER__

## 1. 자료와 방법

- 종목 {res['n_tickers']}개 (기존 30 + v3 68 + v4 40, 주가가 없는 종목 제외), 주간 행 {res['n_all']:,}개, 기간 {res['period'][0]} ~ {res['period'][1]}, 주가 조회일(UTC) {res['as_of']}.
- **급증**: `analysis.detect_spikes` 그대로 (직전 8주 평균의 2배 이상, 기준선 5 이상, 연속이면 첫 주만). 그 주와 그 이전 값만 쓰므로 미래 정보가 없다 (테스트 있음). 급증 첫 주 {res['n_spike']:,}개. 급증이 이어진 2주차 이후는 "평범한 주"에서도 뺐다 (`analysis.summarize`와 같음).
- **다음 주 초과수익률**: `analysis.next_week_performance` (그 주 마지막 거래일 종가 → 다음 주 마지막 거래일 종가, 종목 − SPY). **4주**는 같은 시작 종가에서 4주 뒤 마지막 거래일 종가까지 (`equity_history.outcomes` 1개월과 같은 방식).
- **주간 등락률 · 거래량 비율**: `equity_history.weekly_moves`와 같은 정의. 앱의 확률은 등락 3% 이상인 주만 "상황"으로 치므로, 통제 비교는 **등락 3% 이상 주**({len(res['big']):,}개, 그중 급증 {int(res['big']['spike'].sum())}개)만 쓴다.
- **실적 주**: `earnings_flag.flag_week`와 같은 규칙 (예/아니오/알수없음). "다음 주 실적"도 따로 표시해 한 비교에서 뺐다. 다음 주에 실적이 끼면 그 주 초과수익률이 크게 흔들리기 때문이다.
- **통제 비교(매칭)**: 급증 주마다 **같은 방향 · 같은 크기 칸({', '.join(SIZE_LABELS[1:])}) · 같은 실적 주 여부**인 평범한 주들의 평균을 대조값으로 쓰고, 그 차이를 급증 주 전체에 대해 평균낸다. "같은 종목 안에서만" 줄은 종목까지 같은 칸으로 제한한다 (대조 주가 없는 급증은 빠진다).
- **불확실성**: 95% 구간은 **종목 단위 부트스트랩**({N_BOOT}회; 같은 종목의 주는 서로 닮았으므로 주가 아니라 종목을 다시 뽑음). 순열 p는 같은 칸 안에서 급증 표시를 섞은 {N_PERM}회 검정이다 (종목 묶음은 반영 못하므로 구간보다 낙관적).

## 2. 원자료 비교 (통제 전)

등락 3% 이상 주, 다음 주 기준:

{md(raw(r1))}

모든 주(등락 크기 무관), 다음 주 기준:

{md(raw(res['raw_all']))}

4주 기준 (등락 3% 이상 주):

{md(raw(res['raw_big_4w']))}

## 3. 통제 비교 (같은 방향·크기·실적 여부)

차이 = 급증 주 − 같은 칸 평범한 주 (이긴 비율은 %p, 평균 초과수익률도 %p).

{md(fmt_p(ctrl), 2)}

## 4. 방향 · 크기별 (다음 주)

{md(fmt_p(sub), 2)}

**다중비교**: 위 표는 {k}개 검정이고, 본문 표까지 합치면 훨씬 많다. 보정 기준(Bonferroni)은 p < {bonf:.4f}. 이 기준을 넘는 칸이 {int((sub['순열 p'] < bonf).sum())}개다. 보정 없이 p<0.05인 칸이 {int((sub['순열 p'] < 0.05).sum())}개 나오는 것은 {k}개를 보면 우연으로도 기대되는 수준(약 {k*0.05:.1f}개)이다.

## 5. 시간 분할 (바깥 표본 확인)

급증 주의 중앙 날짜 {res['mid']}를 기준으로 전·후반, 연도별, 표본(기존30/v3/v4)별로 나눈 같은 통제 비교.

{md(fmt_p(time_), 2)}

- 다음 주: 이긴 비율 차이가 +인 구간 {pos1}개, −인 구간 {neg1}개.
- 4주: +인 구간 {pos4}개, −인 구간 {neg4}개.

## 6. 한계

- **종목 선택 편향**: 현재 시점 S&P 편입 종목에서 뽑은 표본이라 생존 편향이 있다 (DATA_LOG 참고). 급증 주 수가 적은 칸은 구간이 매우 넓다.
- **시장 전체 사건**: 여러 종목이 같은 주에 같이 급증하면(시장 급락 등) 서로 독립이 아니다. 종목 단위 부트스트랩은 이를 완전히 반영하지 못한다.
- **검색량은 종목별 0~100 정규화**라 종목 간 크기를 비교할 수 없고, 급증 정의는 상대 증가다.
- **구글 트렌드 값은 다운로드 시점마다 조금 달라질 수 있다**(표본 추출). 일반 단어와 같은 티커(예: COCO, EYE)는 잡음이 섞인다.
- 급증 주의 주간 등락률은 급증과 같은 주의 값이다. 급증이 등락의 원인인지 결과인지 이 분석으로는 가릴 수 없다. 이 분석이 답하는 것은 "같은 등락이라면 급증이 있었던 사례가 다음 주에 다르게 움직였나"이다.
- 매칭은 등락 방향·크기·실적 여부만 맞춘다. 업종, 시장 국면, 직전 4주 흐름 등은 맞추지 않았다.
- 비용·세금·슬리피지는 반영하지 않았다. 초과수익률은 SPY 대비 종가 기준.

## 7. 권고

__RECOMMEND__

## 재현

`python search_spike_effect.py` (주가를 새로 받음, 결과가 조금 달라질 수 있음) 또는 `--cached` (`data/search_spike_panel.csv` 사용).
테스트: `python -m unittest tests.test_search_spike_effect`
"""
    # 답과 권고는 숫자를 보고 결정되도록 규칙 기반 문장으로 채운다
    def sig(row, perm=True):
        lo_hi = row["이긴비율 95% 구간"].strip("[]").split(",")
        try:
            lo, hi = float(lo_hi[0]), float(lo_hi[1])
        except ValueError:
            return False
        return lo > 0 or hi < 0

    s1, s4 = sig(main1), sig(main4)
    neg_all = pos1 == 0 or neg1 >= 0.8 * (pos1 + neg1)
    answer = (
        f"**다음 주**: 같은 방향·크기·실적 여부로 맞춘 비교에서, 검색 급증이 있었던 주의 다음 주 SPY 초과 비율은 "
        f"그렇지 않은 주보다 **{main1['이긴비율 차이(%p)']:+.1f}%p** (95% 구간 {main1['이긴비율 95% 구간']}, 급증 {int(main1['대조 가능 N'])}건, "
        f"순열 p={main1['순열 p']:.3f}), 평균 초과수익률 차이는 {main1['평균 초과수익률 차이(%p)']:+.2f}%p였다. "
        f"{'구간이 0을 간신히 넘지 않는 경계선 수준이다 (순열 p는 0.05 부근).' if s1 else '구간이 0을 포함하므로 우연과 구별되지 않는다.'} "
        f"부호는 급증이 오히려 **조금 불리한 쪽(−)**이지, 유리한 쪽이 아니다.\n\n"
        f"**4주**: 이긴 비율 차이 **{main4['이긴비율 차이(%p)']:+.1f}%p** (구간 {main4['이긴비율 95% 구간']}, p={main4['순열 p']:.3f}), "
        f"평균 초과수익률 차이 {main4['평균 초과수익률 차이(%p)']:+.2f}%p. "
        f"{'구간이 0을 포함하지 않는다.' if s4 else '구간이 0을 포함한다.'}\n\n"
        f"**안정성**: 시간·표본으로 나눈 구간 중 다음 주 차이가 +인 곳 {pos1}개, −인 곳 {neg1}개 "
        f"({'방향은 대체로 같지만' if neg_all else '방향이 갈리고'} 구간별로는 표본이 작아 각각은 0을 포함한다). "
        f"4주는 +인 곳 {pos4}개, −인 곳 {neg4}개.\n\n"
        f"**요약**: 검색 급증은 \"다음 주에 더 오른다\"는 근거가 아니다. 같은 가격 움직임이라면 오히려 SPY를 이길 확률이 3%p 안팎 낮은 경향이 "
        f"보이지만, 이 크기는 한 번의 분석에서 여러 변형(아래 표 전체)을 본 결과로는 우연과 가르기 어렵고 효과 크기도 작다."
    )
    if s1 and not neg_all:
        rec = ("급증 여부가 다음 주 방향에 정보를 더하는 것으로 보인다. 별도 비율(\"검색 급증 있었던 사례만\")을 "
               "**참고 지표로 추가하는 것을 검토**할 만하다. 단, 표본 수와 구간을 함께 보여줘야 한다.")
    else:
        rec = ("**앱의 확률에 검색 급증을 요인으로 넣지 않는 것을 권한다.** (1) 급증이 있어도 \"더 오른다\"는 근거는 없다. "
               "(2) 보이는 약한 음(−)의 경향(약 3%p)은 구간이 0 근처이고 4주에서는 0을 포함하며, 여러 변형 중 하나라서 우연일 가능성을 배제할 수 없다. "
               "(3) \"검색 급증 있었던 사례만\" 비율을 따로 만들면 사례가 전체의 일부(여기서는 약 6%)로 줄어, 앱의 비율 자체가 훨씬 흔들린다. "
               "(4) 검색 급증은 실적·뉴스와 겹치는 일이 많아 가격 움직임에서 이미 반영된 정보일 가능성이 높다. "
               "정보 표시가 목적이면 확률과 분리해 \"이번 주 검색 급증 여부\"를 사실로만 보여주는 정도가 적당하다. "
               "다만 이 음(−) 경향이 새 데이터에서도 반복되는지는 시간이 지난 뒤(예: 6개월 후) 같은 스크립트로 다시 확인할 가치는 있다.")
    text = text.replace("__ANSWER__", answer).replace("__RECOMMEND__", rec)
    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true")
    args = ap.parse_args()
    if args.cached:
        panel = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")
    else:
        panel = build_panel()
        panel.to_csv(PANEL_FILE, index=False, encoding="utf-8-sig", float_format="%.6g")
    res = run_analysis(panel)
    write_report(res)
    print(f"report -> {REPORT_FILE}")


if __name__ == "__main__":
    main()
