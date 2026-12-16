"""단타(짧게 사고파는) 전략 과거 시험 — 미국 일봉 / 미국 분중 / 코인 분중. 실제 주문·증권사·거래소 연결·API 키 없음 (공개 시세로 계산만).

정직한 시험 규칙 (결과를 보기 전에 research/holdout_lock_daytrade.json 에 고정했다):
  - 신호는 판단 시점까지의 자료만 쓰고, 체결은 '다음 봉 시가' (달력 규칙은 정한 종가). 예외는 갭 전략(시가를 본 뒤 시가에 체결 → 낙관적)과
    전일 고가 돌파(역지정가로 전일 고가에 체결 가정)이며 결과표에 표시한다.
  - 훈련/홀드아웃: 미국 일봉 ~2014 / 2015~, 코인 ~2022 / 2023~, 분중 미국은 앞 70% / 뒤 30% 거래일. 홀드아웃은 변형 선택에 쓰지 않는다.
  - 시도한 모든 변형(자산 x 파라미터)을 센다. 훈련 구간 통계 p값에 본페로니·홀름 보정.
  - 비용: 한쪽 0 / 2 / 5 / 10 / 25bp (미국), 0 / 5 / 7 / 12 / 25bp (코인). 판정 기준 비용은 미국 10bp, 코인 12bp.
  - 통계량: (순수익 일수익률 − 평균 보유비중 × 사고 보유 일수익률) 의 HAC t값. '그냥 들고 있기'보다 나은 시점 선택인지 본다.

    python research/backtest_daytrade.py [--out research/results_daytrade.json] [--skip-crypto]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daytrade_data as dd  # noqa: E402

LOCK = json.loads((HERE / "holdout_lock_daytrade.json").read_text(encoding="utf-8"))
US_COSTS = [0, 2, 5, 10, 25]
CRYPTO_COSTS = [0, 5, 7, 12, 25]
PRIMARY = {"us": 10, "crypto": 12}
TAX_RATE, TAX_FREE_KRW = 0.22, 2_500_000      # 미국주식 양도세 22%(지방세 포함), 연 250만원 기본공제 — 확인 필요
HAC_LAG = 5


# ───────────────────────── 엔진 ─────────────────────────
class Legs:
    """구간(leg) 수익률 묶음. r: 구간 수익률, day: 구간이 속한 날(정수 YYYYMMDD), dur: 구간 길이(시간 가중, 시장 체류 비율용)."""

    def __init__(self, r, day, dur, start=None, end=None, ppy=252.0, bh=None):
        self.r = np.nan_to_num(np.asarray(r, float))
        self.bh = self.r if bh is None else np.nan_to_num(np.asarray(bh, float))    # 사고 보유(비교) 수익률. 체결가를 덮어쓴 전략은 원래 값을 따로 둔다
        self.day = np.asarray(day)
        self.dur = np.asarray(dur, float)
        self.start = np.zeros(len(self.r), bool) if start is None else np.asarray(start, bool)   # 세션 첫 구간 (직전 포지션 0 취급)
        self.end = np.zeros(len(self.r), bool) if end is None else np.asarray(end, bool)         # 세션 마지막 구간 (끝에서 청산)
        self.ppy = ppy

    def __len__(self):
        return len(self.r)


def daily_legs(df):
    """일봉 → 밤새(전일 종가→시가) / 장중(시가→종가) 구간을 번갈아 늘어놓는다. 반환: Legs, 날짜 목록."""
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    r_on = np.r_[0.0, o[1:] / c[:-1] - 1]
    r_id = c / o - 1
    n = len(df)
    r = np.empty(2 * n)
    r[0::2], r[1::2] = r_on, r_id
    day = np.repeat(df.index.strftime("%Y%m%d").astype(int).to_numpy(), 2)
    dur = np.tile([17.5, 6.5], n)
    return Legs(r, day, dur, ppy=252.0)


def from_next_open(s):
    """종가에서 정한 상태 s[d] 를 다음 날 시가에 체결: 시가→다음 시가를 s[d-1] 로 보유. 반환 (pos_on, pos_id)."""
    s = np.asarray(s, float)
    pos_id = np.r_[0.0, s[:-1]]
    pos_on = np.r_[0.0, 0.0, s[:-2]] if len(s) > 1 else np.zeros(len(s))
    return pos_on, pos_id


def from_close(s):
    """상태 s[d] 가 달력·고정 규칙이라 종가에 체결 가능: d+1 날 밤새·장중 모두 s[d] 보유."""
    p = np.r_[0.0, np.asarray(s, float)[:-1]]
    return p.copy(), p.copy()


def interleave(pos_on, pos_id):
    p = np.empty(2 * len(pos_on))
    p[0::2], p[1::2] = pos_on, pos_id
    return p


def state_machine(el, xl, es=None, xs=None, max_hold=None):
    """봉마다 (진입·청산) 조건 → 보유 상태 s (+1/0/-1). s[i] 는 봉 i 종가에서 정한 상태. 청산 후 같은 봉에 반대 진입 가능."""
    n = len(el)
    s = np.zeros(n)
    cur, held = 0, 0
    for i in range(n):
        if cur == 1 and (xl[i] or (max_hold is not None and held >= max_hold)):
            cur = 0
        elif cur == -1 and xs is not None and (xs[i] or (max_hold is not None and held >= max_hold)):
            cur = 0
        if cur == 0:
            if el[i]:
                cur, held = 1, 0
            elif es is not None and es[i]:
                cur, held = -1, 0
        if cur != 0:
            held += 1
        s[i] = cur
    return s


def simulate(legs, pos, cost_bps, fund=None):
    """구간별 순수익 = 보유 x 수익률 (+ 펀딩) − 매매량 x 비용. 반환 (순수익, 매매량 배열, 총수익(비용 전) 배열)."""
    pos = np.asarray(pos, float)
    prev = np.r_[0.0, pos[:-1]]
    prev = np.where(legs.start, 0.0, prev)
    turn = np.abs(pos - prev) + np.abs(pos) * legs.end
    gross = pos * legs.r
    if fund is not None:
        held_through = (prev != 0) & (pos != 0)
        gross = gross - prev * fund * held_through
    return gross - turn * cost_bps / 1e4, turn, gross


def segments(pos, start):
    """연속 보유 묶음(= 한 번의 매매) 번호. 보유 안 하는 구간은 -1."""
    prev = np.r_[0.0, pos[:-1]]
    new = (pos != 0) & ((prev != pos) | start)
    gid = np.cumsum(new) - 1
    return np.where(pos != 0, gid, -1)


def trade_stats(legs, pos, gross, cost_bps):
    """매매 단위 통계: 횟수, 승률(순), 평균 총이익·순이익(bp)."""
    gid = segments(pos, legs.start)
    m = gid >= 0
    if not m.any():
        return {"n_trades": 0, "win": None, "avg_gross_bps": None, "avg_net_bps": None}
    g = np.log1p(np.clip(gross[m], -0.99, None))
    tot = np.bincount(gid[m], weights=g)
    tot = tot[np.bincount(gid[m]) > 0]
    gr = np.expm1(tot)
    sz = np.abs(np.bincount(gid[m], weights=np.abs(pos[m]))) / np.maximum(np.bincount(gid[m]), 1)
    sz = sz[np.bincount(gid[m]) > 0]
    net = gr - 2 * sz * cost_bps / 1e4
    return {"n_trades": int(len(gr)), "win": float((net > 0).mean()), "avg_gross_bps": float(gr.mean() * 1e4),
            "avg_net_bps": float(net.mean() * 1e4)}


def daily_series(legs, x):
    """구간 값 x(수익률)을 날짜별로 복리 합산."""
    codes = np.unique(legs.day, return_inverse=True)[1]
    d = np.expm1(np.bincount(codes, weights=np.log1p(np.clip(x, -0.99, None))))
    days = np.unique(legs.day)
    return pd.Series(d, index=pd.to_datetime(days.astype(str), format="%Y%m%d"))


def max_dd(d):
    eq = np.cumprod(1 + d.to_numpy())
    return float((eq / np.maximum.accumulate(eq) - 1).min()) if len(eq) else 0.0


def cagr_of(d):
    if len(d) < 2:
        return None
    yrs = max((d.index[-1] - d.index[0]).days / 365.25, 1e-9)
    eq = float(np.prod(1 + d.to_numpy()))
    return float(eq ** (1 / yrs) - 1) if eq > 0 else -1.0


def sharpe_of(d, ppy):
    sd = d.std()
    return float(d.mean() / sd * math.sqrt(ppy)) if len(d) > 2 and sd > 0 else None


def hac_t(x, lag=HAC_LAG):
    """평균의 HAC(뉴이-웨스트) t값과 한쪽 p값(평균>0)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 30 or x.std() == 0:
        return 0.0, 1.0
    xc = x - x.mean()
    v = float(xc @ xc) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / n
    se = math.sqrt(max(v, 1e-30) / n)
    t = float(x.mean() / se)
    return t, 0.5 * math.erfc(t / math.sqrt(2))


def holm(pvals):
    """홀름 보정 p값 (원래 순서로)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def evaluate(legs, pos, masks, costs, primary, fund=None):
    """한 변형을 구간(전체/훈련/홀드아웃) x 비용 으로 평가."""
    out = {"avg_exp": float(np.average(pos, weights=legs.dur)), "tim": float(np.average(pos != 0, weights=legs.dur))}
    bh_all = {}
    for pname, mk in masks.items():
        sub = Legs(legs.r[mk], legs.day[mk], legs.dur[mk], legs.start[mk], legs.end[mk], legs.ppy, legs.bh[mk])
        sub.start[:1] = True
        p = np.asarray(pos)[mk]
        f = None if fund is None else fund[mk]
        bh = daily_series(sub, sub.bh)
        bh_all[pname] = {"cagr": cagr_of(bh), "sharpe": sharpe_of(bh, legs.ppy), "mdd": max_dd(bh)}
        per = {}
        for c in costs:
            net, turn, gross = simulate(sub, p, c, f)
            d = daily_series(sub, net)
            ts = trade_stats(sub, p, gross, c)
            rec = {"cagr": cagr_of(d), "sharpe": sharpe_of(d, legs.ppy), "mdd": max_dd(d),
                   "total": float(np.prod(1 + d.to_numpy()) - 1), **ts}
            if c == primary:
                exp = float(np.average(p, weights=sub.dur))
                ex = d.to_numpy() - exp * bh.to_numpy()
                rec["t"], rec["p"] = hac_t(ex)
                rec["excess_ann"] = float(ex.mean() * legs.ppy)
                rec["yearly"] = {int(y): float(v) for y, v in (1 + d).groupby(d.index.year).prod().sub(1).items()}
            if c == 0:
                rec["breakeven_bps"] = float(gross.sum() / turn.sum() * 1e4) if turn.sum() > 0 else None
            per[str(c)] = rec
        per["bh"] = bh_all[pname]
        out[pname] = per
    return out


def make_masks(legs, kind):
    day = legs.day
    if kind == "intraday":
        days = np.unique(day)
        cut = days[int(len(days) * LOCK["intraday_us"]["train_fraction"])]
        tr = day < cut
    else:
        key = "us_daily" if kind == "us" else "crypto"
        tr = day <= int(LOCK[key]["train_end"].replace("-", ""))
    return {"full": np.ones(len(day), bool), "train": tr, "holdout": ~tr}


# ───────────────────────── 미국 일봉 전략 ─────────────────────────
def rsi(close, n):
    d = close.diff()
    au = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=3 * n).mean()
    ad = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=3 * n).mean()
    return 100 - 100 / (1 + au / ad)


def us_daily_variants(sym, df):
    """(이름, 가족, 설명, pos, r_id 덮어쓰기, 비고) 를 차례로 내놓는다."""
    legs = daily_legs(df)
    c, o, h, lo = df["close"], df["open"], df["high"], df["low"]
    n = len(df)
    sma200, sma5 = c.rolling(200).mean(), c.rolling(5).mean()
    yield_list = []

    def add(fam, desc, pos, note="", legs_=None):
        yield_list.append((f"{fam}|{sym}|{desc}", fam, sym, desc, pos, note, legs_ if legs_ is not None else legs))

    # 1) RSI(2)
    r2 = rsi(c, 2)
    for thr in (5, 10):
        for ex in ("SMA5위", "RSI70"):
            for filt in (True, False):
                el = (r2 < thr) & ((c > sma200) if filt else True)
                xl = (c > sma5) if ex == "SMA5위" else (r2 > 70)
                s = state_machine(el.to_numpy(), xl.to_numpy(), max_hold=10)
                add("RSI2", f"RSI(2)<{thr}, 청산 {ex}, 200일선필터={'예' if filt else '아니오'}", interleave(*from_next_open(s)))
    # 2) N일 신저가 (200일선 위)
    for N in (5, 7, 10):
        el = (c <= c.rolling(N).min()) & (c > sma200)
        s = state_machine(el.to_numpy(), (c > sma5).to_numpy(), max_hold=10)
        add("N일신저가", f"{N}일 신저가 & 200일선 위, 청산 SMA5 위", interleave(*from_next_open(s)))
    # 3) 밤새/장중 분리
    z, one = np.zeros(n), np.ones(n)
    for desc, on, idp in (("밤새만 매수(종가매수→시가매도)", one, z), ("장중만 매수(시가매수→종가매도)", z, one),
                          ("장중만 공매도", z, -one), ("밤새만 공매도", -one, z)):
        add("밤새vs장중", desc, interleave(on, idp), "종가/시가 체결")
    # 4) 갭
    gap = (o / c.shift(1) - 1).to_numpy()
    for g in (0.005, 0.01):
        dn, up = gap < -g, gap > g
        kinds = {"갭하락 매수(되돌림)": np.where(dn, 1, 0), "갭하락 공매도(추세)": np.where(dn, -1, 0),
                 "갭상승 공매도(되돌림)": np.where(up, -1, 0), "갭상승 매수(추세)": np.where(up, 1, 0),
                 "갭 되돌림 양방향": np.where(dn, 1, 0) + np.where(up, -1, 0), "갭 추세 양방향": np.where(dn, -1, 0) + np.where(up, 1, 0)}
        for k, v in kinds.items():
            add("갭", f"{k}, 갭 {g * 100:.1f}% 이상, 시가진입→종가청산", interleave(z, v.astype(float)), "시가를 본 뒤 시가 체결(낙관적)")
    # 5) 월초월말
    ym = pd.Series(df.index.year * 100 + df.index.month, index=df.index)
    pos_in_m = ym.groupby(ym).cumcount().to_numpy()
    size_m = ym.groupby(ym).transform("size").to_numpy()
    from_end = size_m - pos_in_m              # 1 = 달의 마지막 거래일
    nxt_start = pos_in_m + 1                  # 1 = 달의 첫 거래일
    ymv = ym.to_numpy()
    from_end = np.where(ymv == ymv[-1], 99, from_end)       # 자료가 끝난 (덜 찬) 마지막 달, 시작한 (덜 찬) 첫 달은 제외
    nxt_start = np.where(ymv == ymv[0], 99, nxt_start)
    for n_in in (1, 3):
        for m_out in (3, 5):
            s = (from_end <= n_in).astype(float) + (nxt_start < m_out).astype(float)
            add("월초월말", f"월말 {n_in}번째 마지막 거래일 종가 매수 → 다음달 {m_out}번째 거래일 종가 매도", interleave(*from_close(np.clip(s, 0, 1))), "종가 체결")
    # 6) 요일
    wd = df.index.dayofweek.to_numpy()
    for w, name in enumerate(["월", "화", "수", "목", "금"]):
        s = np.r_[(wd[1:] == w).astype(float), 0.0]       # s[d]=다음 거래일이 w 요일이면 보유 (d 종가 매수 → 그날 종가 매도)
        on = np.r_[0.0, s[:-1]]
        idp = on.copy()
        add("요일", f"{name}요일만 보유 (전일 종가 매수→{name}요일 종가 매도)", interleave(on, idp), "종가 체결")
    # 7) 전일 고가/저가 돌파 (역지정가)
    rng = (h - lo)
    nr7 = (rng <= rng.rolling(7).min()).shift(1).fillna(False).to_numpy(bool)
    ph, pl = h.shift(1).to_numpy(), lo.shift(1).to_numpy()
    on = o.to_numpy()
    for side in ("long", "short"):
        for nr in (False, True):
            if side == "long":
                trig = (h.to_numpy() >= ph) & (nr7 if nr else True)
                entry = np.maximum(on, ph)
                pos = np.where(trig, 1.0, 0.0)
            else:
                trig = (lo.to_numpy() <= pl) & (nr7 if nr else True)
                entry = np.minimum(on, pl)
                pos = np.where(trig, -1.0, 0.0)
            pos = np.where(np.isnan(entry), 0.0, pos)
            lg = Legs(legs.r.copy(), legs.day, legs.dur, ppy=252.0, bh=legs.r)
            r_id = np.where(np.isnan(entry), 0.0, c.to_numpy() / np.where(np.isnan(entry), 1, entry) - 1)
            lg.r[1::2] = r_id
            add("전일고저돌파", f"전일 {'고가 위 돌파 매수' if side == 'long' else '저가 아래 돌파 공매도'}{', 전일 폭 7일 최소(NR7)만' if nr else ''}, 종가 청산",
                interleave(z, pos), "역지정가가 돌파가격에 체결된다고 가정", lg)
    return yield_list


def reversal_portfolio(prices_o, prices_c, L, hold, k, long_short):
    """대형주 단기 반전 바구니. 반환: (일수익률 Series, 벤치마크 동일가중 Series, 보유비중 평균, 매매량 Series).
    규칙: 리밸런스 날 d 의 시가에 체결, 순위는 d-1 종가까지의 L일 수익률(아래 k종목 매수, long_short 면 위 k종목 공매도)."""
    idx = prices_o.index
    ret_o = prices_o.shift(-1) / prices_o - 1               # d 시가 → d+1 시가
    lookback = prices_c.shift(1) / prices_c.shift(1 + L) - 1  # d-1 종가 기준 L일 수익률
    W = pd.DataFrame(0.0, index=idx, columns=prices_o.columns)
    cur = pd.Series(0.0, index=prices_o.columns)
    for i, d in enumerate(idx):
        if i % hold == 0:
            sc = lookback.loc[d].where(prices_o.loc[d].notna() & ret_o.loc[d].notna())
            cur = pd.Series(0.0, index=prices_o.columns)
            sc = sc.dropna()
            if len(sc) >= 2 * k:
                cur[sc.nsmallest(k).index] = 1.0 / k
                if long_short:
                    cur[sc.nlargest(k).index] = -1.0 / k
        W.loc[d] = cur.to_numpy()
    r = (W * ret_o.fillna(0)).sum(axis=1)
    turn = W.diff().abs().sum(axis=1)
    turn.iloc[0] = W.iloc[0].abs().sum()
    bench = ret_o.mean(axis=1, skipna=True).fillna(0)
    return r.iloc[:-1], bench.iloc[:-1], float(W.sum(axis=1).mean()), turn.iloc[:-1]


def evaluate_portfolio(r, bench, avg_exp, turn, costs, primary, masks_cut):
    """일 단위 포트폴리오 수익률을 evaluate 와 같은 형식으로 평가. masks_cut: 훈련 마지막 날(정수)."""
    day = r.index.strftime("%Y%m%d").astype(int).to_numpy()
    out = {"avg_exp": avg_exp, "tim": 1.0}
    for pname, mk in {"full": np.ones(len(r), bool), "train": day <= masks_cut, "holdout": day > masks_cut}.items():
        rr, bb, tt = r[mk], bench[mk], turn[mk]
        per = {"bh": {"cagr": cagr_of(bb), "sharpe": sharpe_of(bb, 252), "mdd": max_dd(bb)}}
        for c in costs:
            d = rr - tt * c / 1e4
            rec = {"cagr": cagr_of(d), "sharpe": sharpe_of(d, 252), "mdd": max_dd(d), "total": float(np.prod(1 + d.to_numpy()) - 1)}
            reb = tt > 0
            rec["n_trades"] = int(reb.sum())
            rec["win"] = float((d[reb] > 0).mean()) if reb.any() else None
            rec["avg_gross_bps"] = float(rr[reb].mean() * 1e4) if reb.any() else None
            rec["avg_net_bps"] = float(d[reb].mean() * 1e4) if reb.any() else None
            if c == primary:
                ex = d.to_numpy() - avg_exp * bb.to_numpy()
                rec["t"], rec["p"] = hac_t(ex)
                rec["excess_ann"] = float(ex.mean() * 252)
                rec["yearly"] = {int(y): float(v) for y, v in (1 + d).groupby(d.index.year).prod().sub(1).items()}
            if c == 0:
                rec["breakeven_bps"] = float(rr.sum() / tt.sum() * 1e4) if tt.sum() > 0 else None
            per[str(c)] = rec
        out[pname] = per
    return out


# ───────────────────────── 미국 분중 전략 ─────────────────────────
def intraday_legs(df):
    """분중 봉 → 봉 시가에서 (같은 날 다음 봉 시가 | 마지막 봉이면 종가) 까지의 수익률. 세션 경계 표시."""
    d = df.index.strftime("%Y%m%d").astype(int).to_numpy()
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    last = np.r_[d[1:] != d[:-1], True]
    first = np.r_[True, d[1:] != d[:-1]]
    nxt = np.where(last, c, np.r_[o[1:], c[-1]])
    mins = np.diff(df.index.values).astype("timedelta64[m]").astype(float)
    dur = np.r_[mins, mins[-1] if len(mins) else 60.0]
    dur = np.where(last, np.minimum(dur, 60.0), np.minimum(dur, 60.0))
    return Legs(nxt / o - 1, d, dur, first, last, ppy=252.0), d


def sessions(d):
    """날짜 배열 → [(시작, 끝(미포함))] 목록."""
    edges = np.flatnonzero(np.r_[True, d[1:] != d[:-1], True])
    return list(zip(edges[:-1], edges[1:]))


def shift_state(s):
    """봉 i 종가에서 정한 상태 → 봉 i+1 에서 보유."""
    return np.r_[0.0, s[:-1]]


def orb_state(df, d, k, long_short, stop, n_expected):
    h, lo, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    s = np.zeros(len(df))
    for a, b in sessions(d):
        if b - a < n_expected:
            continue
        hi_or, lo_or = h[a:a + k].max(), lo[a:a + k].min()
        cur, taken = 0, False
        for i in range(a + k, b - 1):
            if cur == 0 and not taken:
                if c[i] > hi_or:
                    cur, taken = 1, True
                elif long_short and c[i] < lo_or:
                    cur, taken = -1, True
            elif stop and ((cur == 1 and c[i] < lo_or) or (cur == -1 and c[i] > hi_or)):
                cur = 0
            s[i] = cur
    return s


def vwap_state(df, d, th, long_short, n_expected):
    h, lo, c, v = (df[x].to_numpy() for x in ("high", "low", "close", "volume"))
    tp = (h + lo + c) / 3
    s = np.zeros(len(df))
    for a, b in sessions(d):
        if b - a < n_expected:
            continue
        cv = np.cumsum(tp[a:b] * v[a:b])
        vv = np.cumsum(v[a:b])
        vwap = np.where(vv > 0, cv / np.maximum(vv, 1), c[a:b])
        dev = c[a:b] / vwap - 1
        cur = 0
        for j in range(1, b - a - 1):
            if cur == 0:
                if dev[j] < -th:
                    cur = 1
                elif long_short and dev[j] > th:
                    cur = -1
            elif (cur == 1 and dev[j] >= 0) or (cur == -1 and dev[j] <= 0):
                cur = 0
            s[a + j] = cur
    return s


def momentum_state(df, d, sig_idx_from_start, sig_idx_from_end, direction, n_expected):
    """sig_idx_from_start: 첫 시간대 신호(시가→그 봉 종가) 를 쓰면 시작 기준 봉 번호, 아니면 None. sig_idx_from_end: 끝 기준."""
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    s = np.zeros(len(df))
    for a, b in sessions(d):
        if b - a < n_expected:
            continue
        i = a + sig_idx_from_start if sig_idx_from_start is not None else b - 1 - sig_idx_from_end
        sg = np.sign(c[i] / o[a] - 1)
        s[i:b - 1] = sg * direction
    return s


def intraday_variants(sym, df, tf):
    legs, d = intraday_legs(df)
    n_exp = {"15m": 26, "1h": 7}[tf]
    out = []

    def add(fam, desc, s):
        out.append((f"{fam}|{tf}|{sym}|{desc}", fam, f"{sym} {tf}", desc, shift_state(s), "", legs))

    for k in ({"15m": (1, 2, 4), "1h": (1,)}[tf]):
        mins = k * (15 if tf == "15m" else 60)
        for ls in (False, True):
            for stop in (False, True):
                add("시가범위돌파", f"처음 {mins}분 범위 돌파 {'매수·공매도' if ls else '매수만'}{', 반대쪽 이탈시 손절' if stop else ', 종가청산'}",
                    orb_state(df, d, k, ls, stop, n_exp))
    for th in ({"15m": (0.002, 0.004), "1h": (0.003, 0.006)}[tf]):
        for ls in (False, True):
            add("VWAP되돌림", f"VWAP 대비 {th * 100:.1f}% 이탈시 {'양방향' if ls else '매수만'} 진입, VWAP 복귀시 청산", vwap_state(df, d, th, ls, n_exp))
    first_idx = {"15m": 3, "1h": 0}[tf]       # 10:30 에 닫히는 봉
    last_from_end = {"15m": 4, "1h": 1}[tf]   # 15:00(15분) / 15:30(1시간) 직전 봉
    for dirn, name in ((1, "추종"), (-1, "역방향")):
        add("첫1시간모멘텀", f"첫 1시간 방향 {name} (10:30 진입→종가)", momentum_state(df, d, first_idx, None, dirn, n_exp))
        add("마지막모멘텀", f"종가 {'1시간' if tf == '15m' else '30분'} 전까지의 당일 방향 {name}", momentum_state(df, d, None, last_from_end, dirn, n_exp))
    return out


# ───────────────────────── 코인 전략 ─────────────────────────
def crypto_legs(df, ppy=365.0):
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    nxt = np.r_[o[1:], c[-1]]
    step = np.median(np.diff(df.index.values).astype("timedelta64[m]").astype(float))
    return Legs(nxt / o - 1, df.index.strftime("%Y%m%d").astype(int).to_numpy(), np.full(len(df), step), ppy=ppy), step


def crypto_variants(sym, df, tf, fund=None):
    legs, step = crypto_legs(df)
    bph = int(round(60 / step))
    c, h, lo = df["close"], df["high"], df["low"]
    hours = df.index.hour.to_numpy()
    wd = df.index.dayofweek.to_numpy()
    out = []

    def add(fam, desc, pos, note="", fnd=None):
        out.append((f"{fam}|{tf}|{sym}|{desc}", fam, f"{sym} {tf}", desc, pos, note, legs, fnd))

    for N in (24, 72, 168):
        nb = N * bph
        hi, low_ = h.rolling(nb).max().shift(1), lo.rolling(nb).min().shift(1)
        hi2, lo2 = h.rolling(nb // 2).max().shift(1), lo.rolling(nb // 2).min().shift(1)
        for ls in (False, True):
            el, xl = (c > hi).to_numpy(), (c < lo2).to_numpy()
            es, xs = ((c < low_).to_numpy(), (c > hi2).to_numpy()) if ls else (None, None)
            add("돌파", f"{N}시간 고가 돌파 매수{'·저가 이탈 공매도' if ls else ''} (청산: 반대 {N // 2}시간 극값)", shift_state(state_machine(el, xl, es, xs)))
    for w in (24, 72):
        nb = w * bph
        z = ((c - c.rolling(nb).mean()) / c.rolling(nb).std()).to_numpy()
        for zt in (2.0, 2.5):
            for ls in (False, True):
                el, xl = z < -zt, z > 0
                es, xs = (z > zt, z < 0) if ls else (None, None)
                add("평균회귀", f"{w}시간 볼린저 z<-{zt} 매수{'·z>+%s 공매도' % zt if ls else ''}, 평균 복귀시 청산", shift_state(state_machine(el, xl, es, xs)))
    if tf == "1h" and sym in ("BTCUSDT", "ETHUSDT"):
        for start in range(0, 24, 4):
            blk = ((hours - start) % 24) < 8
            for sgn, nm in ((1, "매수"), (-1, "공매도")):
                add("시간대", f"UTC {start:02d}~{(start + 8) % 24:02d}시 {nm}", np.where(blk, sgn, 0.0), "달력 규칙(시가 체결)")
        for sgn, nm in ((1, "매수"), (-1, "공매도")):
            add("주말", f"토·일(UTC) {nm}", np.where(wd >= 5, sgn, 0.0), "달력 규칙")
        for w, nm in enumerate(["월", "화", "수", "목", "금", "토", "일"]):
            add("요일", f"{nm}요일(UTC)만 매수", np.where(wd == w, 1.0, 0.0), "달력 규칙")
        if fund is not None:
            f = fund.reindex(df.index).fillna(0.0)
            f_at = f.to_numpy()
            for H in (8, 24):
                for rule, thr in (("고펀딩 공매도", 0.0003), ("저펀딩 매수", 0.0)):
                    sg = np.zeros(len(df))
                    for i in np.flatnonzero(f_at != 0):
                        # 펀딩 시각 i 의 값은 i 시각에 알려짐 → 봉 i 시가에 체결(상태는 i-1 종가 기준)
                        trig = f_at[i] >= thr if rule.startswith("고") else f_at[i] <= thr
                        if trig:
                            sg[max(i - 1, 0):i - 1 + H] = -1.0 if rule.startswith("고") else 1.0
                    add("펀딩비", f"{rule} (펀딩 {'≥0.03%' if rule.startswith('고') else '≤0%'}), {H}시간 보유", shift_state(sg), "펀딩 현금흐름 포함", f_at)
    return out


# ───────────────────────── 보고용 보조 ─────────────────────────
def tax_after_cagr(yearly, start_krw=30_000_000, rate=TAX_RATE, free=TAX_FREE_KRW, deferred=False):
    """해마다 실현한다고 가정: 연 이익이 공제(250만원) 넘으면 22% 세금을 내고 복리. deferred=True 면 마지막에 한 번만. 확인 필요."""
    cap = start_krw
    ys = [yearly[k] for k in sorted(yearly)]
    if deferred:
        cap = start_krw * float(np.prod([1 + y for y in ys]))
        gain = cap - start_krw
        cap -= rate * max(0.0, gain - free)
    else:
        for y in ys:
            gain = cap * y
            cap += gain - rate * max(0.0, gain - free)
    return float((cap / start_krw) ** (1 / len(ys)) - 1) if ys and cap > 0 else None


def ma200_reference(df, costs, primary, masks):
    """참고용 '낙폭 줄이기' 규칙: 종가가 200일선 위면 보유, 아니면 현금 (다음 날 시가 체결). 기존 시장 스위치(확률모형) 와 같은 목적의 단순 대용품."""
    legs = daily_legs(df)
    ma = df["close"].rolling(200).mean()
    s = (df["close"] > ma).astype(float).to_numpy()
    return evaluate(legs, interleave(*from_next_open(s)), masks, costs, primary)


def run(out_path, skip_crypto=False, log=print):
    results, ref = [], {}
    # 미국 일봉
    log("미국 일봉")
    masks_cache = {}
    for sym in dd.ETFS:
        df = dd.daily(sym)
        legs = daily_legs(df)
        masks = make_masks(legs, "us")
        for name, fam, asset, desc, pos, note, lg in us_daily_variants(sym, df):
            m = masks if lg is legs else make_masks(lg, "us")
            rec = evaluate(lg, pos, m, US_COSTS, PRIMARY["us"])
            results.append({"id": name, "family": fam, "asset": asset, "desc": desc, "kind": "us", "note": note, **rec})
        ref[f"MA200|{sym}"] = ma200_reference(df, US_COSTS, PRIMARY["us"], masks)
        masks_cache[sym] = masks
    # 대형주 바구니
    log("대형주 반전 바구니")
    o = pd.DataFrame({t: dd.daily(t)["open"] for t in dd.LARGE_CAPS})
    cl = pd.DataFrame({t: dd.daily(t)["close"] for t in dd.LARGE_CAPS})
    o, cl = o.loc["2000-01-01":], cl.loc["2000-01-01":]
    cut = int(LOCK["us_daily"]["train_end"].replace("-", ""))
    for (L, hold) in ((1, 1), (5, 5), (1, 5), (5, 1)):
        for ls in (False, True):
            r, b, ex, tu = reversal_portfolio(o, cl, L, hold, 5, ls)
            rec = evaluate_portfolio(r, b, ex, tu, US_COSTS, PRIMARY["us"], cut)
            results.append({"id": f"대형주반전|40종목|L{L}H{hold}{'LS' if ls else 'L'}", "family": "대형주반전", "asset": "대형주 40종목(생존편향)",
                            "desc": f"{L}일 수익률 하위 5종목 매수{'·상위 5종목 공매도' if ls else ''}, {hold}거래일마다 교체", "kind": "us",
                            "note": "오늘 기준 생존 대형주 → 생존편향", **rec})
    # 미국 분중
    log("미국 분중")
    for sym in dd.INTRADAY_US:
        for tf, iv in (("1h", "1h"), ("15m", "15m")):
            df = dd.intraday(sym, iv)
            for name, fam, asset, desc, pos, note, lg in intraday_variants(sym, df, tf):
                rec = evaluate(lg, pos, make_masks(lg, "intraday"), US_COSTS, PRIMARY["us"])
                results.append({"id": name, "family": fam, "asset": asset, "desc": desc, "kind": "intraday", "note": note, **rec})
    # 코인
    if not skip_crypto:
        log("코인")
        for sym, st in dd.CRYPTO_1H.items():
            df = dd.crypto(sym, "1h", st)
            fd = dd.funding(sym) if sym in dd.FUNDING else None
            for name, fam, asset, desc, pos, note, lg, *fnd in crypto_variants(sym, df, "1h", fd):
                rec = evaluate(lg, pos, make_masks(lg, "crypto"), CRYPTO_COSTS, PRIMARY["crypto"], fnd[0] if fnd else None)
                results.append({"id": name, "family": fam, "asset": asset, "desc": desc, "kind": "crypto", "note": note, **rec})
        for sym, st in dd.CRYPTO_15M.items():
            df = dd.crypto(sym, "15m", st)
            for name, fam, asset, desc, pos, note, lg, *fnd in crypto_variants(sym, df, "15m"):
                rec = evaluate(lg, pos, make_masks(lg, "crypto"), CRYPTO_COSTS, PRIMARY["crypto"])
                results.append({"id": name, "family": fam, "asset": asset, "desc": desc, "kind": "crypto", "note": note, **rec})
    return finalize(results, ref)


def finalize(results, ref):
    """보정 p값 + 생존 판정."""
    N = len(results)
    pt = np.array([r["train"][str(PRIMARY["crypto" if r["kind"] == "crypto" else "us"])].get("p", 1.0) for r in results])
    hp = holm(pt)
    for r, p, h in zip(results, pt, hp):
        key = str(PRIMARY["crypto" if r["kind"] == "crypto" else "us"])
        tr, ho = r["train"][key], r["holdout"][key]
        r["stat"] = {"primary_cost_bps": int(key), "t_train": tr.get("t"), "p_train": float(p), "p_bonferroni": float(min(1.0, p * N)),
                     "p_holm": float(h), "t_holdout": ho.get("t"), "p_holdout": ho.get("p")}
        tier_a = (tr["n_trades"] or 0) >= LOCK["survival_rule"]["min_trades_train"] and min(1.0, p * N) < 0.05 and (ho.get("p") or 1) < 0.05 \
            and (ho.get("t") or 0) > 0 and (ho["total"] or -1) > 0
        tier_b = (tr["n_trades"] or 0) >= LOCK["survival_rule"]["min_trades_train"] and p < 0.05 and (ho.get("p") or 1) < 0.05 \
            and (ho.get("t") or 0) > 0 and (ho["total"] or -1) > 0
        r["verdict"] = "A" if tier_a else ("B" if tier_b else "-")
    return {"n_variants": N, "variants": results, "references": ref, "lock": LOCK}


def summary_markdown(res):
    """results_daytrade.json 에서 문서용 표 (가족별 요약, 가장 가까웠던 후보, 홀드아웃 상위, 참고 규칙)를 만든다."""
    V = res["variants"]
    pc = lambda v: str(PRIMARY["crypto" if v["kind"] == "crypto" else "us"])  # noqa: E731
    fmt = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"  # noqa: E731
    pct = lambda x: "-" if x is None else f"{x * 100:.1f}%"  # noqa: E731
    out = [f"변형 총 {res['n_variants']}개", "", "## 가족별 요약 (판정 비용: 미국 한쪽 10bp, 코인 12bp)", "",
           "| 시장 | 전략 | 변형 수 | 비용 0에서 이익인 변형 | 판정 비용에서 이익인 변형 | 최대 손익분기 비용(bp/한쪽) | 중앙값 |", "|---|---|---|---|---|---|---|"]
    fam = {}
    for v in V:
        fam.setdefault((v["kind"], v["family"]), []).append(v)
    for (k, f), vs in fam.items():
        be = sorted((v["full"]["0"].get("breakeven_bps") or -99) for v in vs)
        out.append(f"| {k} | {f} | {len(vs)} | {sum((v['full']['0']['cagr'] or 0) > 0 for v in vs)} | "
                   f"{sum(v['full'][pc(v)]['total'] > 0 for v in vs)} | {fmt(be[-1])} | {fmt(be[len(be) // 2])} |")
    out += ["", "## 가장 가까웠던 후보 (훈련 t값 순 상위 10)", "",
            "| 변형 | 매매 수 | 승률 | 평균 총이익(bp) | 손익분기(bp) | 순CAGR | 사고보유 CAGR | 훈련 t | 훈련 보정p | 홀드아웃 t |", "|---|---|---|---|---|---|---|---|---|---|"]
    for v in sorted(V, key=lambda v: -(v["train"][pc(v)].get("t") or -99))[:10]:
        f = v["full"][pc(v)]
        out.append(f"| {v['id'].replace('|', ' · ')} | {f['n_trades']} | {pct(f['win'])} | {fmt(f['avg_gross_bps'])} | {fmt(v['full']['0'].get('breakeven_bps'))} | "
                   f"{pct(f['cagr'])} | {pct(v['full']['bh']['cagr'])} | {fmt(v['stat']['t_train'], 2)} | {fmt(v['stat']['p_bonferroni'], 3)} | {fmt(v['stat']['t_holdout'], 2)} |")
    out += ["", "## 홀드아웃 t값 순 상위 10", "", "| 변형 | 훈련 t | 홀드아웃 t | 홀드아웃 순수익(판정비용) |", "|---|---|---|---|"]
    for v in sorted(V, key=lambda v: -(v["holdout"][pc(v)].get("t") or -99))[:10]:
        out.append(f"| {v['id'].replace('|', ' · ')} | {fmt(v['stat']['t_train'], 2)} | {fmt(v['stat']['t_holdout'], 2)} | {pct(v['holdout'][pc(v)]['total'])} |")
    out += ["", "## 참고: 200일선 낙폭 줄이기 규칙 (다음날 시가 체결, 한쪽 10bp)", "",
            "| 지수 | 규칙 CAGR | 규칙 최대낙폭 | 규칙 샤프 | 사고보유 CAGR | 사고보유 최대낙폭 | 사고보유 샤프 |", "|---|---|---|---|---|---|---|"]
    for k, x in res["references"].items():
        f = x["full"]
        out.append(f"| {k.split('|')[1]} | {pct(f['10']['cagr'])} | {pct(f['10']['mdd'])} | {fmt(f['10']['sharpe'], 2)} | "
                   f"{pct(f['bh']['cagr'])} | {pct(f['bh']['mdd'])} | {fmt(f['bh']['sharpe'], 2)} |")
    return chr(10).join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_daytrade.json"))
    ap.add_argument("--skip-crypto", action="store_true")
    ap.add_argument("--summary", action="store_true", help="저장된 결과 JSON 에서 문서용 표만 출력")
    a = ap.parse_args()
    if a.summary:
        print(summary_markdown(json.loads(Path(a.out).read_text(encoding="utf-8"))))
        return
    res = run(a.out, a.skip_crypto)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    n = res["n_variants"]
    print(f"변형 {n}개; A(보정 후 생존) {sum(v['verdict'] == 'A' for v in res['variants'])}, B(보정 전만 통과) {sum(v['verdict'] == 'B' for v in res['variants'])}")


if __name__ == "__main__":
    main()
