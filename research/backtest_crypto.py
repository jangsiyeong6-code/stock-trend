"""코인 매매 전략 과거 시험 (롱 전용 + 공매도) — 실제 주문·거래소 계정·API 키 없이, 공개 과거 시세로만 '그 규칙을 따랐다면' 을 계산한다.

미리 정한 규칙 (결과를 보기 전에 고정. 변형 목록은 variants() 가 전부이며 실행 때 results_crypto.json 의 'variants' 에 그대로 남는다):
  판단: 그날(UTC 일봉) 종가까지의 자료로 판단하고, **다음 날 종가**에 거래한다. 미래 자료 없음. 맞춰 넣는(fit) 것은 DROP 모델뿐이고 해마다 그 해 이전 자료로만 다시 맞춘다.
  현물(롱 전용): 한쪽 수수료 0.10% + 슬리피지 0.05% = 0.15%. 현금(스테이블코인)은 이자 0%.
  선물(무기한 USDT): 테이커 0.05% + 슬리피지 0.05% = 0.10%. 바이낸스 실제 펀딩비를 매일 반영 (2019-09~; 그 이전은 기본 금리 0.03%/일을 '가정').
  레버리지 1배·2배: 포지션별 격리 증거금으로 보고, 매일 고가/저가가 청산가(진입가 대비 1/레버리지 - 유지증거금 0.5%)를 건드리면 증거금을 잃고 청산.
  종목 범위: 바이낸스 USDT 마켓 거래대금(최근 90일 평균) 상위 N — 시가총액 대용 (무료 자료에 시점별 시총이 없다). 상장폐지된 코인 포함.
  시험 구간: BTC 단독 2015~ (Bitstamp BTC/USD 2013~ 자료), 여러 코인 2018~, 선물 2020~ (BTC 단독 선물은 2015~, 2019-09 이전 펀딩비는 가정). 공통 비교 구간 2020-01-01~.

    python research/backtest_crypto.py [--out research/results_crypto.json] [--fresh]
  (먼저 python research/crypto_data.py 로 자료를 받아 둔다.)
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import crypto_data as cd  # noqa: E402
import crypto_signals as cs  # noqa: E402
import drop_model as dm  # noqa: E402

CACHE = cd.CACHE
LOG = CACHE / "backtest.log"
DAYS = 365
SPOT_COST = 0.0010 + 0.0005             # 현물 수수료 0.10% + 슬리피지 0.05%
PERP_COST = 0.0005 + 0.0005             # 선물 테이커 0.05% + 슬리피지 0.05%
RUIN_LEVEL = 0.01                       # 시작 자금의 1% 아래로 내려가면 파산
MMR = 0.005                             # 유지증거금률 (보수적으로 0.5% 로 둠)
ASSUMED_FUNDING = 0.0003                # 바이낸스 기본 펀딩(8시간 0.01%) x 3 = 하루 0.03% (실제 펀딩비가 없는 2019-09 이전 구간에만)
FIRST_PERP = pd.Timestamp("2019-09-10")
COMMON = pd.Timestamp("2020-01-01")
SPLIT = pd.Timestamp("2021-01-01")
START_BTC, START_MULTI, START_PERP_MULTI, START_DROP = (pd.Timestamp(x) for x in ("2015-01-01", "2018-01-01", "2020-01-01", "2018-01-01"))
TAX_RATE, TAX_FREE_KRW, START_KRW = 0.22, 2_500_000, 100_000_000
KEY_YEARS = (2018, 2022)
UNIVERSE_WINDOW, UNIVERSE_MIN_DAYS = 90, 60
DROP_H, DROP_CUT, DROP_Q = 28, -0.20, 0.85


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- 자료

def load_btc():
    """Bitstamp BTC/USD 일봉 (2013~). 거래 가격이자 신호 계산용."""
    return pd.read_csv(CACHE / "bitstamp_btcusd.csv", index_col=0, parse_dates=True)


def load_panels(kind, symbols):
    """심볼별 일봉 -> {열: 날짜 x 심볼 표}."""
    frames = {s: cd.read_klines(kind, s) for s in symbols}
    frames = {s: f for s, f in frames.items() if f is not None}
    return {c: pd.DataFrame({s: f[c] for s, f in frames.items()}).sort_index() for c in ("open", "high", "low", "close", "quote_volume")}


def daily_funding_panel(symbols, index):
    out = {}
    for s in symbols:
        f = cd.daily_funding(s)
        if f is not None:
            out[s] = f
    return pd.DataFrame(out).reindex(index)


def splice_btc_perp(btc, perp):
    """BTC 무기한 선물 가격: 선물 시세가 이틀 연속 있는 날은 그 날의 선물 수익률·고저, 없는 날(2019-09 이전)은 Bitstamp 수익률을 이어 붙인 값.
    반환: close, high, low (Bitstamp 와 같은 날짜 색인)."""
    pc = btc["close"].shift(1)
    r_c, r_h, r_l = btc["close"] / pc, btc["high"] / pc, btc["low"] / pc
    if perp is not None:
        p = perp.reindex(btc.index)
        ppc = p["close"].shift(1)
        m = p["close"].notna() & ppc.notna()
        r_c, r_h, r_l = (pd.Series(np.where(m, num / ppc, old), index=btc.index) for num, old in ((p["close"], r_c), (p["high"], r_h), (p["low"], r_l)))
    r_c, r_h, r_l = (x.fillna(1.0) for x in (r_c, r_h, r_l))
    close = btc["close"].iloc[0] * r_c.cumprod()
    prev = close.shift(1).fillna(close.iloc[0])
    return close, prev * r_h, prev * r_l


def btc_funding(index, fund_btcusdt):
    """BTC 하루 펀딩비: 실제 값이 있으면 그것, 없는 구간(2019-09-10 이전)은 가정값."""
    f = pd.Series(ASSUMED_FUNDING, index=index)
    if fund_btcusdt is not None:
        real = fund_btcusdt.reindex(index)
        f[real.notna()] = real[real.notna()]
        f[(index >= FIRST_PERP) & real.isna()] = 0.0
    return f


# ---------------------------------------------------------------- 점 시점 종목 범위 (그 날짜에 큰 코인)

def trailing_volume(qv, window=UNIVERSE_WINDOW, min_days=UNIVERSE_MIN_DAYS):
    return qv.rolling(window, min_periods=min_days).mean()


def top_n(avg_vol, close, date, n):
    """date 종가까지의 자료로, 그 날 가격이 있는 코인 중 최근 90일 평균 거래대금 상위 n 개 (목록)."""
    row = avg_vol.loc[date].where(close.loc[date].notna()).dropna()
    return list(row.sort_values(ascending=False).index[:n])


# ---------------------------------------------------------------- 시뮬레이션 엔진

def simulate(target, trig, close, high, low, perp, lev=1.0, funding=None, start=None):
    """일 단위 시뮬레이션.
    target: 판단일(날짜 x 열) 목표 비중 (자기자본 대비, 음수=공매도). trig: 그 판단일에 목표대로 맞출지 (True 인 날 다음 날 종가에 거래).
    close/high/low: 날짜 x 열 가격. perp: 열별 선물 여부(bool 배열). lev: 선물 레버리지(격리 증거금). funding: 날짜 x 열 하루 펀딩비.
    포지션은 거래한 뒤 개수(코인 수)를 유지한다 (비중은 가격에 따라 흘러간다). 반환 dict."""
    idx, cols = close.index, close.columns
    n = len(idx)
    C, Hh, Ll = (x.reindex(index=idx, columns=cols).to_numpy(float) for x in (close, high, low))
    T = np.nan_to_num(target.reindex(index=idx, columns=cols).to_numpy(float))
    trg = trig.reindex(idx).fillna(False).to_numpy(bool)
    F = np.nan_to_num(funding.reindex(index=idx, columns=cols).to_numpy(float)) if funding is not None else np.zeros_like(C)
    perp = np.asarray(perp, bool)
    rate = np.where(perp, PERP_COST, SPOT_COST)
    i0 = max(1, int(idx.searchsorted(start))) if start is not None else 1
    u, pe, cum = np.zeros(len(cols)), np.zeros(len(cols)), np.zeros(len(cols))
    trg = trg.copy()
    trg[i0 - 1] = True                                            # 시작일에는 첫 목표대로 맞춘다
    E = 1.0
    ret, cost_s, turn, liq, opens, expo = (np.full(n, np.nan) for _ in range(6))
    ret[:i0] = np.nan
    ruined = False
    for d in range(i0, n):
        liq[d], opens[d], turn[d], cost_s[d] = 0, 0, 0.0, 0.0
        e_prev = E
        if d > i0 and E > 0:
            prev, cur = C[d - 1], C[d]
            held = u != 0
            u[held & ~np.isfinite(cur)] = 0                           # 가격이 끊김(상장폐지): 마지막 가격에 정리한 것으로 본다
            ok = (u != 0) & np.isfinite(cur) & np.isfinite(prev)
            fund = np.where(ok & perp, -u * np.where(ok, cur, 0.0) * F[d], 0.0)
            pnl = u * np.where(ok, cur - prev, 0.0) + fund                # 가격 손익 + 펀딩 (포지션 증거금에서 나간다)
            hit = np.zeros(len(cols), bool)
            if perp.any():
                worst = np.where(u > 0, Ll[d], Hh[d])
                margin = np.abs(u) * pe / lev
                with np.errstate(invalid="ignore"):
                    eq_pos = margin + cum + u * (worst - prev)            # 그날 가장 나쁜 가격에서 그 포지션의 남은 증거금
                    hit = ok & perp & np.isfinite(worst) & (eq_pos <= MMR * np.abs(u) * worst)
            if hit.any():
                pnl = np.where(hit, -margin - cum, pnl)                   # 청산: 증거금 전부 잃는다
                liq[d] = hit.sum()
                u = np.where(hit, 0.0, u)
            cum = np.where(hit | (u == 0), 0.0, cum + pnl)
            E = E + pnl.sum()
            if E < RUIN_LEVEL:                                         # 자기자본의 99% 넘게 잃으면 파산으로 보고 거래를 멈춘다
                E, ruined, u = 0.0, True, np.zeros(len(cols))
        if trg[d - 1] and E > 0:
            cur = C[d]
            tradable = np.isfinite(cur)
            tgt = np.where(tradable, T[d - 1], 0.0)
            px = np.where(tradable, cur, 1.0)
            new_u = np.where(tradable, tgt * E / px, 0.0)
            dn = np.abs(new_u - u) * np.where(tradable, cur, 0.0)
            c = float((dn * rate).sum())
            new_u = np.where(tradable, tgt * max(E - c, 0.0) / px, 0.0)      # 거래비용을 뺀 자기자본으로 수량을 정한다 (비용을 빌려 쓰지 않도록)
            dn = np.abs(new_u - u) * np.where(tradable, cur, 0.0)
            c = float((dn * rate).sum())
            changed = dn > 1e-9
            opens[d] = int((changed & (new_u != 0) & ((u == 0) | (np.sign(u) != np.sign(new_u)))).sum())
            pe = np.where(changed, px, pe)
            cum = np.where(changed, 0.0, cum)
            u = new_u
            E -= c
            cost_s[d], turn[d] = c / e_prev if e_prev > 0 else 0.0, float(dn.sum() / e_prev) if e_prev > 0 else 0.0
        expo[d] = float((np.abs(u) * np.where(np.isfinite(C[d]), C[d], 0.0)).sum() / E) if E > 0 else 0.0
        ret[d] = E / e_prev - 1 if e_prev > 0 else 0.0
    s = lambda a: pd.Series(a, index=idx)  # noqa: E731
    return {"ret": s(ret), "cost": s(cost_s), "turn": s(turn), "liq": s(liq), "opens": s(opens), "expo": s(expo), "ruined": ruined}


def change_trigger(target):
    """목표가 달라진 날(첫날 포함)만 True."""
    t = target.fillna(0.0)
    ch = (t.diff().abs() > 1e-12).any(axis=1)
    ch.iloc[0] = True
    return ch


# ---------------------------------------------------------------- 지표 (수익률 요약)

def yearly_returns(r):
    return (1 + r).groupby(r.index.year).prod() - 1


def cagr(r):
    n = len(r)
    return float((1 + r).prod() ** (DAYS / n) - 1) if n else float("nan")


def max_drawdown(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def sharpe(r):
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else float("nan")


def tax_after(yearly, start_krw=START_KRW, rate=TAX_RATE, free=TAX_FREE_KRW):
    """연 수익률 -> 세후. 앞선 주식 시험(backtest_algo.py)과 같은 단순 가정: 시작 자금 1억 원, 매년 번 돈을 전부 판 것으로 보고
    (이익 - 연 250만 원) x 22% 를 연말에 낸다 (손실 이월·환율·실제 매도 시점은 무시). 반환 (세후 연수익률 Series, 최종 자산)."""
    wealth, out = float(start_krw), {}
    for yr, r in yearly.items():
        if wealth <= 0:
            out[yr] = 0.0
            continue
        gain = wealth * r
        tax = rate * max(0.0, gain - free)
        out[yr] = (gain - tax) / wealth
        wealth += gain - tax
    return pd.Series(out), wealth


def tax_deferred(total_return, years, start_krw=START_KRW, rate=TAX_RATE, free=TAX_FREE_KRW):
    end = start_krw * (1 + total_return)
    end -= rate * max(0.0, end - start_krw - free)
    return (end / start_krw) ** (1 / years) - 1


def window_stats(sim, lo=None, hi=None, bench=None):
    """sim 결과에서 구간 [lo, hi] 의 요약. bench: 같은 구간 BTC 보유 수익률 Series (없으면 생략)."""
    r = sim["ret"].dropna()
    if lo is not None:
        r = r[r.index >= lo]
    if hi is not None:
        r = r[r.index <= hi]
    if len(r) < 30:
        return None
    gross = r + sim["cost"].reindex(r.index).fillna(0.0) * 1.0                # 근사: 비용을 전일 자기자본 대비로 되돌려 더함
    yr = yearly_returns(r)
    full_years = yr[(r.groupby(r.index.year).size() >= 300).reindex(yr.index).fillna(False)]
    after, final = tax_after(yr)
    years = len(r) / DAYS
    turn = sim["turn"].reindex(r.index).fillna(0.0)
    liq, opens = sim["liq"].reindex(r.index).fillna(0.0), sim["opens"].reindex(r.index).fillna(0.0)
    out = {"시작": str(r.index[0].date()), "끝": str(r.index[-1].date()), "일수": int(len(r)),
           "연수익_비용전": cagr(gross), "연수익_비용후": cagr(r), "연수익_세금후": float((final / START_KRW) ** (1 / years) - 1),
           "최대낙폭": max_drawdown(r), "변동성": float(r.std() * np.sqrt(DAYS)), "샤프": sharpe(r),
           "최악의해": (float(full_years.min()), int(full_years.idxmin())) if len(full_years) else None,
           "연도별": {str(k): float(v) for k, v in yr.items()},
           "연도별_세금후": {str(k): float(v) for k, v in after.items()},
           "연회전율": float(turn.sum() / years / 2), "청산횟수": int(liq.sum()), "새포지션수": int(opens.sum()),
           "평균노출": float(sim["expo"].reindex(r.index).fillna(0.0).mean())}
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        out["BTC보유_연수익"], out["BTC보유_샤프"], out["BTC보유_최대낙폭"] = cagr(b), sharpe(b), max_drawdown(b)
        out["BTC대비_연수익차"] = out["연수익_비용후"] - out["BTC보유_연수익"]
    return out


# ---------------------------------------------------------------- 여러 번 시험 보정 (deflated Sharpe, 부트스트랩)

def deflated_sharpe(r, n_trials, sr_var):
    """Bailey & López de Prado 의 deflated Sharpe: 변형이 n_trials 개일 때 '운 좋은 최고값' 을 감안해도 진짜 Sharpe>0 일 확률.
    r: 일 수익률, sr_var: 변형들의 일 Sharpe 분산."""
    nd = NormalDist()
    T = len(r)
    sd = r.std()
    if T < 30 or sd <= 0 or n_trials < 2:
        return float("nan")
    sr = r.mean() / sd
    g3, g4 = float(r.skew()), float(r.kurt() + 3)
    eg = 0.5772156649
    sr0 = np.sqrt(sr_var) * ((1 - eg) * nd.inv_cdf(1 - 1 / n_trials) + eg * nd.inv_cdf(1 - 1 / (n_trials * np.e)))
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    return float(nd.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(max(denom, 1e-9))))


def stationary_bootstrap_idx(T, n_boot, mean_block=20, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.empty((n_boot, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, n_boot)
    new = rng.random((n_boot, T)) < 1.0 / mean_block
    starts = rng.integers(0, T, (n_boot, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def multiple_comparison(R, bench, n_boot=1000):
    """R: 날짜 x 변형 일 수익률 (공통 구간), bench: BTC 보유.
    반환 DataFrame(변형별): DSR, Sharpe 차(vs BTC), 부트스트랩 95% 구간, 단일 비교 p, 여러 번 시험 보정 p (White 의 reality check 식 최대값 보정)."""
    cols = list(R.columns)
    X = np.column_stack([R.to_numpy(float), bench.to_numpy(float)])           # 마지막 열 = BTC
    T = len(X)
    sr = X.mean(0) / X.std(0, ddof=1) * np.sqrt(DAYS)
    obs_diff = sr[:-1] - sr[-1]
    idx = stationary_bootstrap_idx(T, n_boot)
    X2 = X ** 2
    diffs = np.empty((n_boot, len(cols)))
    for b in range(n_boot):
        m1, m2 = X[idx[b]].mean(0), X2[idx[b]].mean(0)
        s = m1 / np.sqrt(np.maximum(m2 - m1 ** 2, 1e-18)) * np.sqrt(DAYS)
        diffs[b] = s[:-1] - s[-1]
    centered_max = (diffs - obs_diff).max(axis=1)
    daily_sr = R.mean() / R.std()
    out = pd.DataFrame(index=cols)
    sr_var = float(np.var(daily_sr.dropna(), ddof=1))
    out["DSR"] = [deflated_sharpe(R[c], len(cols), sr_var) for c in cols]
    out["샤프차_BTC"] = obs_diff
    out["샤프차_95하한"] = np.percentile(diffs, 2.5, axis=0)
    out["샤프차_95상한"] = np.percentile(diffs, 97.5, axis=0)
    out["p_단일"] = (diffs <= 0).mean(axis=0)                                  # BTC 보유보다 낫지 않을 확률 (한 전략만 볼 때)
    out["p_보정"] = [(centered_max >= d).mean() for d in obs_diff]            # 변형 전부 중 최고를 골랐다는 점을 반영
    return out


# ---------------------------------------------------------------- 신호 만들기 (BTC 단독)

def vol_target_weight(close, target_vol=0.40, cap=1.0, window=30):
    vol = close.pct_change().rolling(window).std() * np.sqrt(DAYS)
    w = (target_vol / vol).clip(upper=cap)
    sunday = w.index.day_of_week == 6
    return w.where(sunday).ffill().fillna(0.0)                                  # 주 1회(일요일 종가) 새로 정함


def risk_switch_dd(close, out_dd=0.30, back_dd=0.15, window=365):
    m = close.rolling(window, min_periods=window).max()
    return pd.Series(cs.machine((close > (1 - back_dd) * m).to_numpy(), (close < (1 - out_dd) * m).to_numpy(), np.zeros(len(close), bool), np.zeros(len(close), bool)), index=close.index)


def risk_switch_vol(close, out_vol=1.0, back_vol=0.70, window=30):
    v = close.pct_change().rolling(window).std() * np.sqrt(DAYS)
    return pd.Series(cs.machine((v < back_vol).to_numpy(), (v > out_vol).to_numpy(), np.zeros(len(close), bool), np.zeros(len(close), bool)), index=close.index)


def drop_features(c):
    ret = c.pct_change()
    v30, v90 = ret.rolling(30).std() * np.sqrt(DAYS), ret.rolling(90).std() * np.sqrt(DAYS)
    f = pd.DataFrame({"r7": np.log(c / c.shift(7)), "r30": np.log(c / c.shift(30)), "r90": np.log(c / c.shift(90)), "vol30": np.log(v30),
                      "dd365": c / c.rolling(365).max() - 1, "dist200": c / c.rolling(200).mean() - 1, "vratio": np.log(v30 / v90)})
    return f


def drop_labels(c, h=DROP_H, cut=DROP_CUT):
    path = np.fmin.reduce([(c.shift(-k) / c - 1).to_numpy() for k in range(1, h + 1)])
    y = (path <= cut).astype(float)
    y[~np.isfinite(path) | ~np.isfinite(c.shift(-h).to_numpy())] = np.nan
    return pd.Series(y, index=c.index)


def drop_walk_forward(c, first_year=2018, last_year=2026, lam=10.0):
    """BTC 가 28일 안에 20% 넘게 빠질 확률: 해마다 그 해 시작 전에 결과가 끝난 날들로만 로지스틱을 다시 맞추고 그 해 확률을 낸다.
    '높다' 기준 = 그 해 훈련 구간 확률의 상위 15% 값 (해마다 훈련 자료만으로 정함). 반환 (확률 Series, 기준값 Series, 점검 dict)."""
    F, y = drop_features(c), drop_labels(c)
    X = F.to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    ends = c.index + pd.Timedelta(days=DROP_H)
    p, thr = pd.Series(np.nan, index=c.index), pd.Series(np.nan, index=c.index)
    for Y in range(first_year, last_year + 1):
        tr = (ends < pd.Timestamp(year=Y, month=1, day=1)) & ok & np.isfinite(y.to_numpy())
        sel = ok & (c.index.year == Y)
        if tr.sum() < 300 or not sel.any():
            continue
        m = dm.fit_logit(X[tr], y.to_numpy()[tr], lam=lam)
        p[sel] = dm.predict_logit(m, X[sel])
        thr[sel] = float(np.quantile(dm.predict_logit(m, X[tr]), DROP_Q))
    flag = p > thr
    valid = p.notna() & y.notna()
    check = {"기준 넘은 날 이후 28일 안 20% 하락 비율": float(y[valid & flag].mean()) if (valid & flag).any() else None,
             "안 넘은 날 비율": float(y[valid & ~flag].mean()) if (valid & ~flag).any() else None,
             "기준 넘은 날 비중": float(flag[p.notna()].mean())}
    return p, thr, check


# ---------------------------------------------------------------- 변형 목록 (고정)

@dataclass
class Variant:
    name: str
    group: str                  # 'core' | 'ta'
    mode: str                   # 'spot' | 'perp' | 'multi_spot' | 'multi_perp' | 'carry'
    desc: str
    lev: int = 1
    build: object = None        # 함수(ctx) -> (target DataFrame, trig Series, 열 정보 dict)
    start: pd.Timestamp = START_BTC
    note: str = ""
    long_start: object = None   # 선물 BTC 단독 변형: 2015년부터 도는 '긴 시험' 시작일 (실제 선물 구간 시험은 start)
    extra: dict = field(default_factory=dict)


def _single(sig, col="BTC"):
    t = sig.to_frame(col)
    return t, change_trigger(t)


def variants():
    """시험할 변형 전부. 이 목록에 없는 것은 시험하지 않았다."""
    V = []

    def add(name, group, mode, desc, build, lev=1, start=START_BTC, note=""):
        long_start = None
        if mode == "perp":                         # BTC 단독 선물: 본 시험은 선물이 실제로 있던 2020~, 긴 시험은 2015~(펀딩비 가정)
            long_start = start
            start = START_PERP_MULTI
        V.append(Variant(name, group, mode, desc, lev, build, start, note, long_start))

    # ---- 롱 전용 (현물) : BTC 단독
    add("BH_BTC", "core", "spot", "BTC 사서 계속 보유 (기준선)", lambda x: _single(pd.Series(1.0, index=x["btc"].index)))
    for n in (50, 100, 200):
        add(f"MA{n}", "core", "spot", f"BTC 가 {n}일 이동평균 위일 때만 보유, 아니면 현금", lambda x, n=n: _single(cs.sig_ma(x["btc"], n)))
    for n, lab in ((30, "1개월"), (90, "3개월"), (180, "6개월"), (365, "12개월")):
        add(f"TSMOM{n}", "core", "spot", f"시계열 모멘텀: 최근 {lab} 수익률이 +이면 보유, 아니면 현금", lambda x, n=n: _single(cs.sig_tsmom(x["btc"], n)))
    for n in (20, 55, 100):
        add(f"DON{n}", "core", "spot", f"돈치안: {n}일 고점 돌파 때 사고 {n // 2}일 저점 이탈 때 판다", lambda x, n=n: _single(cs.sig_donchian(x["btc"], n).clip(lower=0)))
    add("VOLTARGET", "core", "spot", "변동성 목표 40%: 비중 = min(1, 0.4 / 최근 30일 연 변동성), 매주 조정 (나머지 현금)", lambda x: _single(vol_target_weight(x["btc"]["close"])))
    add("RS_DD", "core", "spot", "위험 스위치(낙폭): 1년 고점보다 30% 빠지면 현금, 15% 안쪽으로 돌아오면 다시 보유", lambda x: _single(risk_switch_dd(x["btc"]["close"])))
    add("RS_VOL", "core", "spot", "위험 스위치(변동성): 30일 연 변동성 100% 넘으면 현금, 70% 아래로 내려오면 다시 보유", lambda x: _single(risk_switch_vol(x["btc"]["close"])))
    add("DROP_B0", "core", "spot", "큰 하락 모델(BTC 28일 안 -20% 확률, 해마다 다시 맞춤): 확률 높으면 전부 현금", lambda x: _single((~x["drop_flag"]).astype(float)), start=START_DROP)
    add("DROP_B50", "core", "spot", "큰 하락 모델: 확률 높으면 절반만 보유", lambda x: _single(1.0 - 0.5 * x["drop_flag"].astype(float)), start=START_DROP)
    # ---- 롱 전용 (현물) : 여러 코인
    add("EW10_M", "core", "multi_spot", "거래대금 상위 10개 동일 비중, 매월 다시 맞춤", lambda x: x["multi"]("ew10"), start=START_MULTI)
    add("EW10_M_SW200", "core", "multi_spot", "위와 같고, BTC 가 200일선 아래면 전부 현금(시장 위험 스위치)", lambda x: x["multi"]("ew10sw"), start=START_MULTI)
    add("XSMOM30", "core", "multi_spot", "상위 20개 중 최근 30일 수익률 상위 5개를 동일 비중, 매월", lambda x: x["multi"]("xs30"), start=START_MULTI)
    add("XSMOM90", "core", "multi_spot", "상위 20개 중 최근 90일 수익률 상위 5개를 동일 비중, 매월", lambda x: x["multi"]("xs90"), start=START_MULTI)
    # ---- 공매도 포함 (무기한 선물), 레버리지 1·2배
    for L in (1, 2):
        sfx = f"_{L}x"
        add("BH_PERP" + sfx, "core", "perp", f"참고: BTC 선물 롱을 계속 들고 있기 ({L}배)", lambda x: _single(pd.Series(1.0, index=x["btc"].index)), lev=L)
        for n in (100, 200):
            add(f"TLS_MA{n}{sfx}", "core", "perp", f"추세 롱숏: {n}일선 위 롱, 아래 숏 ({L}배)", lambda x, n=n: _single(np.sign(x["btc"]["close"] - cs.sma(x["btc"]["close"], n)).fillna(0)), lev=L)
        for n in (90, 180):
            add(f"TLS_MOM{n}{sfx}", "core", "perp", f"모멘텀 롱숏: 최근 {n}일 수익률 +이면 롱, -이면 숏 ({L}배)", lambda x, n=n: _single(np.sign(x["btc"]["close"] / x["btc"]["close"].shift(n) - 1).fillna(0)), lev=L)
        add("DON55_LS" + sfx, "core", "perp", f"돈치안 55일 롱숏 ({L}배)", lambda x: _single(cs.sig_donchian(x["btc"], 55, short=True)), lev=L)
        add("SHORT_BREAK" + sfx, "core", "perp", f"숏 전용: 55일 저점 이탈 때 공매도, 20일 고점 돌파 때 환매 ({L}배)", lambda x: _single(cs.sig_short_breakdown(x["btc"])), lev=L)
        add("RS_DD_LS" + sfx, "core", "perp", f"위험 스위치(낙폭)가 켜지면 현금 대신 공매도, 꺼지면 롱 ({L}배)", lambda x: _single(2 * risk_switch_dd(x["btc"]["close"]) - 1), lev=L)
        add("RS_VOL_LS" + sfx, "core", "perp", f"위험 스위치(변동성)가 켜지면 공매도, 꺼지면 롱 ({L}배)", lambda x: _single(2 * risk_switch_vol(x["btc"]["close"]) - 1), lev=L)
        add("DROP_LS" + sfx, "core", "perp", f"큰 하락 모델 확률이 높으면 공매도, 아니면 롱 ({L}배)", lambda x: _single(1.0 - 2.0 * x["drop_flag"].astype(float)), lev=L, start=START_DROP)
        add("XS30_LS" + sfx, "core", "multi_perp", f"선물 상위 20개: 30일 모멘텀 상위 5 롱 / 하위 5 숏, 매월 ({L}배)", lambda x: x["multi"]("xs30ls"), lev=L, start=START_PERP_MULTI)
        add("XS90_LS" + sfx, "core", "multi_perp", f"선물 상위 20개: 90일 모멘텀 상위 5 롱 / 하위 5 숏, 매월 ({L}배)", lambda x: x["multi"]("xs90ls"), lev=L, start=START_PERP_MULTI)
        for coin in ("BTC", "ETH"):
            add(f"CARRY_{coin}{sfx}", "core", "carry", f"캐리: {coin} 현물 롱 + 무기한 숏 (델타 중립), 항상 유지 ({L}배)", lambda x, coin=coin: x["carry"](coin, False), lev=L, start=START_PERP_MULTI)
            add(f"CARRY_{coin}_F{sfx}", "core", "carry", f"캐리: 위와 같고 최근 7일 평균 펀딩비가 +일 때만 ({L}배)", lambda x, coin=coin: x["carry"](coin, True), lev=L, start=START_PERP_MULTI)
    # ---- 차트 분석 (BTC 일봉, 표준 설정)
    for name, (fn, has_l, has_ls) in cs.TA_SPECS.items():
        if has_l:
            add(name + "_L", "ta", "spot", f"{name} 롱 전용 (같은 규칙의 매수 쪽만)", lambda x, fn=fn: _single(fn(x["btc"]).clip(lower=0)))
        if has_ls:
            for L in (1, 2):
                add(f"{name}_LS_{L}x", "ta", "perp", f"{name} 롱숏 ({L}배)", lambda x, fn=fn: _single(fn(x["btc"])), lev=L)
    return V


# ---------------------------------------------------------------- 실행

class Context:
    """자료를 한 번 읽어 모든 변형이 같이 쓴다."""

    def __init__(self):
        self.btc = load_btc()
        spot_syms, fut_syms = cd.usdt_symbols("spot"), cd.funding_symbols()
        self.spot = load_panels("spot", spot_syms)
        self.fut = load_panels("fut", fut_syms)
        self.index = self.btc.index
        for k in ("spot", "fut"):
            d = getattr(self, k)
            for c in d:
                d[c] = d[c].reindex(self.index)
        self.funding = daily_funding_panel(list(self.fut["close"].columns), self.index)
        keep = [s for s in self.fut["close"].columns if self.funding[s].notna().any()]
        for c in self.fut:
            self.fut[c] = self.fut[c][keep]
        self.funding = self.funding[keep]
        fb = self.funding["BTCUSDT"] if "BTCUSDT" in self.funding else None
        pc = cd.read_klines("fut", "BTCUSDT")
        self.perp_btc_close, self.perp_btc_high, self.perp_btc_low = splice_btc_perp(self.btc, pc)
        self.fund_btc = btc_funding(self.index, fb)
        p, thr, self.drop_check = drop_walk_forward(self.btc["close"])
        self.drop_prob, self.drop_thr = p, thr
        self.drop_flag = (p > thr).reindex(self.index).fillna(False)
        self.avg_spot = trailing_volume(self.spot["quote_volume"])
        self.avg_fut = trailing_volume(self.fut["quote_volume"])
        self._targets = {}

    def month_ends(self, start):
        i = self.index
        return i[i.is_month_end & (i >= start - pd.Timedelta(days=1))]

    def multi_targets(self, kind):
        """여러 코인 변형의 (목표 비중, 거래 신호). 판단일 = 매월 마지막 날 종가, 그 날 큰 코인만."""
        if kind in self._targets:
            return self._targets[kind]
        perp = kind.endswith("ls")
        P = self.fut if perp else self.spot
        avg = self.avg_fut if perp else self.avg_spot
        close = P["close"]
        W = pd.DataFrame(0.0, index=self.index, columns=close.columns)
        trig = pd.Series(False, index=self.index)
        sw = (self.btc["close"] > self.btc["close"].rolling(200).mean()).astype(float)
        for t in self.month_ends(pd.Timestamp("2017-10-01")):
            n_univ = 10 if kind.startswith("ew") else 20
            members = top_n(avg, close, t, n_univ)
            if len(members) < (3 if kind.startswith("ew") else 8):
                continue
            row = None
            if kind.startswith("ew"):
                row = pd.Series(1.0 / len(members), index=members)
            else:
                lb = 30 if "30" in kind else 90
                pos = self.index.get_loc(t)
                mom = (close.loc[t, members] / close.iloc[pos - lb][members] - 1).dropna()
                if len(mom) < 8:
                    continue
                rk = mom.sort_values(ascending=False)
                if perp:
                    row = pd.concat([pd.Series(0.5 / 5, index=rk.index[:5]), pd.Series(-0.5 / 5, index=rk.index[-5:])])
                else:
                    row = pd.Series(1.0 / 5, index=rk.index[:5])
            W.loc[t, row.index] = row.to_numpy()
            trig.loc[t] = True
            self._last = t
        # 판단일 사이에는 직전 목표를 그대로 둔다 (거래는 trig 인 날만)
        is_dec = trig.copy()
        Wf = W.where(is_dec, np.nan).ffill().fillna(0.0)
        if kind == "ew10sw":
            Wf = Wf.mul(sw.reindex(self.index).fillna(0.0), axis=0)
            trig = trig | (sw.diff().abs() > 0)
        self._targets[kind] = (Wf, trig)
        return self._targets[kind]


def build_inputs(ctx, v):
    """변형 v 를 시뮬레이션할 입력: (target, trig, close, high, low, perp 배열, funding)."""
    x = {"btc": ctx.btc, "drop_flag": ctx.drop_flag, "multi": lambda k: ctx.multi_targets(k), "carry": lambda coin, f: carry_targets(ctx, coin, f, v.lev)}
    target, trig = v.build(x)[:2]
    if v.mode == "spot":
        c = ctx.btc[["close"]].set_axis(["BTC"], axis=1)
        h, l = ctx.btc[["high"]].set_axis(["BTC"], axis=1), ctx.btc[["low"]].set_axis(["BTC"], axis=1)
        return target, trig, c, h, l, [False], None
    if v.mode == "perp":
        c = ctx.perp_btc_close.to_frame("BTC")
        return target * v.lev, trig | month_end_flags(ctx.index), c, ctx.perp_btc_high.to_frame("BTC"), ctx.perp_btc_low.to_frame("BTC"), [True], ctx.fund_btc.to_frame("BTC")
    if v.mode == "multi_spot":
        return target, trig, ctx.spot["close"], ctx.spot["close"], ctx.spot["close"], np.zeros(ctx.spot["close"].shape[1], bool), None
    if v.mode == "multi_perp":
        return target * v.lev, trig, ctx.fut["close"], ctx.fut["high"], ctx.fut["low"], np.ones(ctx.fut["close"].shape[1], bool), ctx.funding
    if v.mode == "carry":
        return target, trig | month_end_flags(ctx.index), *carry_panels(ctx, v)
    raise ValueError(v.mode)


def carry_panels(ctx, v):
    coin = v.name.split("_")[1]
    s, f = coin + "USDT", coin + "USDT"
    close = pd.DataFrame({"spot": ctx.spot["close"][s], "perp": ctx.fut["close"][f]})
    high = pd.DataFrame({"spot": ctx.spot["close"][s], "perp": ctx.fut["high"][f]})
    low = pd.DataFrame({"spot": ctx.spot["close"][s], "perp": ctx.fut["low"][f]})
    fund = pd.DataFrame({"spot": 0.0, "perp": ctx.funding[f]}, index=ctx.index)
    return close, high, low, [False, True], fund


def carry_targets(ctx, coin, filtered, lev):
    """현물 롱 x + 무기한 숏 x (x = L/(L+1): 현물 x + 선물 증거금 x/L = 자기자본 1)."""
    x = lev / (lev + 1.0)
    f = ctx.funding[coin + "USDT"]
    on = (f.rolling(7).mean() > 0).astype(float) if filtered else pd.Series(1.0, index=ctx.index)
    t = pd.DataFrame({"spot": on * x, "perp": -on * x}, index=ctx.index)
    return t, change_trigger(t)


def month_end_flags(index):
    """선물 포지션은 매월 마지막 날에 목표 레버리지로 다시 맞춘다 (증거금 재조정; 신호가 바뀌면 그 때도 거래)."""
    return pd.Series(index.is_month_end, index=index)


def code_hash():
    h = hashlib.sha1()
    for f in ("backtest_crypto.py", "crypto_signals.py"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:10]


def run_variant(ctx, v, long=False):
    target, trig, c, h, l, perp, fund = build_inputs(ctx, v)
    return simulate(target, trig, c, h, l, perp, lev=v.lev, funding=fund, start=v.long_start if long else v.start)


def run(out_path, fresh=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    sims_dir = CACHE / "sims" / code_hash()
    sims_dir.mkdir(parents=True, exist_ok=True)
    log(f"자료 읽는 중 (코드 해시 {code_hash()})")
    ctx = Context()
    V = variants()
    log(f"변형 {len(V)}개")
    sims = {}
    for i, v in enumerate(V, 1):
        for key, long in ((v.name, False), (v.name + "@long", True)):
            if long and v.long_start is None:
                continue
            p = sims_dir / f"{key}.pkl"
            if p.exists() and not fresh:
                sims[key] = pickle.loads(p.read_bytes())
                continue
            t0 = time.time()
            sims[key] = run_variant(ctx, v, long)
            p.write_bytes(pickle.dumps(sims[key]))
            log(f"[{i}/{len(V)}] {key} {time.time() - t0:.1f}s")
    return build_report(ctx, V, sims, out_path)


def survivorship_check(ctx):
    """월별 상위 10 에 한 번이라도 든 코인 수, 그 중 자료가 끝난 (상장폐지·거래 중단) 코인과 몇 개 예시. 대표 날짜의 상위 10."""
    W, _ = ctx.multi_targets("ew10")
    ever = [c for c in W.columns if (W[c] > 0).any()]
    close = ctx.spot["close"]
    end = ctx.index[-1]
    gone = [c for c in ever if close[c].last_valid_index() < end - pd.Timedelta(days=10)]
    snap = {}
    for d in ("2018-01-31", "2020-12-31", "2021-12-31", "2022-12-31", "2024-12-31"):
        t = pd.Timestamp(d)
        if t in W.index:
            snap[d] = [c[:-4] for c in W.columns[W.loc[t] > 0]]
    return {"상위10에 든 코인 수": len(ever), "그 중 자료가 끊긴 코인": [c[:-4] for c in gone], "끊긴 코인 수": len(gone), "날짜별 상위10": snap}


def btc_bench(ctx):
    return ctx.btc["close"].pct_change()


def _round(o, nd=5):
    if isinstance(o, float):
        return None if not np.isfinite(o) else round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    return o


def build_report(ctx, V, sims, out_path):
    bench = btc_bench(ctx)
    res = {"변형": {}}
    for v in V:
        s = sims[v.name]
        entry = {"설명": v.desc, "그룹": v.group, "방식": v.mode, "레버리지": v.lev, "시작일": str(v.start.date()), "파산": bool(s["ruined"])}
        pre = sims.get(v.name + "@long", s)                                   # 2021 이전은 (있으면) 2015 부터 도는 긴 시험에서
        entry["전체"] = window_stats(s, None, None, bench)
        entry["공통구간(2020~)"] = window_stats(s, COMMON, None, bench)
        entry["2021 이전"] = window_stats(pre, None, SPLIT - pd.Timedelta(days=1), bench)
        entry["2021 이후"] = window_stats(s, SPLIT, None, bench)
        if v.name + "@long" in sims:
            entry["긴시험(2015~, 펀딩 일부 가정)"] = window_stats(pre, None, None, bench)
        res["변형"][v.name] = entry
    # 여러 번 시험 보정 (공통 구간)
    R = pd.DataFrame({v.name: sims[v.name]["ret"] for v in V})
    R = R[R.index >= COMMON + pd.Timedelta(days=1)].dropna(how="any", axis=0)
    # 캐리(현물 롱 + 선물 숏)는 변동성이 극단적으로 낮아 Sharpe 가 다른 전략과 한 줄로 비교되지 않는다 -> 방향성 전략 / 캐리 두 묶음으로 나눠 각각 보정한다.
    fam = {v.name: ("캐리" if v.mode == "carry" else "방향성") for v in V}
    for f in ("방향성", "캐리"):
        cols = [c for c in R.columns if fam[c] == f]
        adj = multiple_comparison(R[cols], bench.reindex(R.index))
        for name in adj.index:
            res["변형"][name]["여러번시험보정"] = {**{k: float(adj.loc[name, k]) for k in adj.columns}, "묶음": f, "묶음변형수": len(cols)}
    bh_full = res["변형"]["BH_BTC"]["공통구간(2020~)"]
    bh_eq = float((1 + bench[bench.index >= COMMON]).prod()) - 1
    bh_full["세금후_끝까지보유_연수익"] = float(tax_deferred(bh_eq, bh_full["일수"] / DAYS))        # 사서 끝까지 들고 마지막에 한 번만 팔면
    res["생존편향점검"] = survivorship_check(ctx)
    res["메타"] = {"변형수": len(V), "공통구간": [str(R.index[0].date()), str(R.index[-1].date())], "보정에쓴일수": int(len(R)),
                 "현물비용": SPOT_COST, "선물비용": PERP_COST, "유지증거금": MMR, "가정펀딩(일)": ASSUMED_FUNDING,
                 "자료끝": str(ctx.index[-1].date()), "큰하락모델점검": ctx.drop_check,
                 "종목범위": "바이낸스 USDT 거래대금(90일 평균) 상위 N, 상장폐지 포함",
                 "현물심볼수": int(ctx.spot["close"].shape[1]), "선물심볼수(펀딩 있음)": int(ctx.fut["close"].shape[1])}
    res["BTC보유"] = {lab: window_stats({"ret": bench, "cost": bench * 0, "turn": bench * 0, "liq": bench * 0, "opens": bench * 0, "expo": bench * 0 + 1}, lo, hi)
                    for lab, lo, hi in (("2015~", START_BTC, None), ("2018~", START_MULTI, None), ("공통구간(2020~)", COMMON, None))}
    for v in res["변형"].values():                                       # 파일을 작게: 하위 구간은 연도별 표를 뺀다
        for lab, w in v.items():
            if isinstance(w, dict) and lab not in ("전체", "여러번시험보정", "긴시험(2015~, 펀딩 일부 가정)"):
                w.pop("연도별", None)
                w.pop("연도별_세금후", None)
    Path(out_path).write_text(json.dumps(_round(res), ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")
    log(f"저장: {out_path}")
    return res




# ---------------------------------------------------------------- 문서용 표 (python research/backtest_crypto.py --tables)

def _f2(x):
    return "-" if x is None else f"{x:.2f}"


def _pct(x, d=0):
    return "-" if x is None else f"{x * 100:.{d}f}"


NL = chr(10)
TABLE_HEAD = NL.join(["| 전략 | 연수익 비용 전 | 비용 후 | 세금 후 | 최대낙폭 | 변동성 | 샤프 | 최악의 해 | 2018 | 2022 | 2026(~12/14) | 연 회전율 | 청산 | 보정 p |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"])


def table_rows(res):
    """변형별 표 한 줄 재료: 공통 구간 요약 + 연도별 (2018 은 2015~ 긴 시험, 2022·2026 은 본 시험)."""
    yr = lambda w, y: (w["연도별"].get(str(y)) if w and "연도별" in w else None)  # noqa: E731
    rows = {}
    for n, v in res["변형"].items():
        long_ = v.get("긴시험(2015~, 펀딩 일부 가정)") or v["전체"]
        rows[n] = {"n": n, "v": v, "w": v["공통구간(2020~)"], "m": v["여러번시험보정"], "worst": v["공통구간(2020~)"]["최악의해"],
                   "y2018": yr(long_, 2018), "y2022": yr(v["전체"], 2022), "ylast": yr(v["전체"], 2026)}
    return rows


def table_line(r, name=None):
    w, m = r["w"], r["m"]
    ws = "-" if not r["worst"] else f"{r['worst'][0] * 100:.0f} ({r['worst'][1]})"
    ruin = " ⚠파산" if r["v"]["파산"] else ""
    return (f"| {name or r['n']}{ruin} | {_pct(w['연수익_비용전'])} | {_pct(w['연수익_비용후'])} | {_pct(w['연수익_세금후'])} | {_pct(w['최대낙폭'])} | {_pct(w['변동성'])} | "
            f"{_f2(w['샤프'])} | {ws} | {_pct(r['y2018'])} | {_pct(r['y2022'])} | {_pct(r['ylast'])} | {w['연회전율'] * 100:.0f}% | {w['청산횟수']} | {_f2(m['p_보정'])} |")


def markdown_tables(res):
    """results_crypto.json -> 문서에 붙일 표 (문자열 목록)."""
    rows = list(table_rows(res).values())
    ranked = sorted(rows, key=lambda r: -(r["w"]["샤프"] or -9))
    out = []
    for fam, title in (("방향성", "방향성 전략 전체 순위 (공통 구간 2020-01~, 샤프 순)"), ("캐리", "캐리 (현물 롱 + 선물 숏)")):
        out.append(f"### {title}" + NL * 2 + TABLE_HEAD + NL + NL.join(table_line(r) for r in ranked if r["m"]["묶음"] == fam))
    h2 = NL.join(["| 전략 | 2021 이전 연수익 | 샤프 | 2021 이후 연수익 | 샤프 | BTC 보유 이전 | 이후 |", "|---|---|---|---|---|---|---|"])
    lines = []
    for r in ranked:
        a, b = r["v"]["2021 이전"], r["v"]["2021 이후"]
        if not a or not b or a.get("BTC보유_연수익") is None:
            continue
        lines.append(f"| {r['n']} | {_pct(a['연수익_비용후'])} | {_f2(a['샤프'])} | {_pct(b['연수익_비용후'])} | {_f2(b['샤프'])} | {_pct(a['BTC보유_연수익'])} | {_pct(b['BTC보유_연수익'])} |")
    out.append("### 2021 전후" + NL * 2 + h2 + NL + NL.join(lines))
    btc = res["BTC보유"]["공통구간(2020~)"]
    out.append(f"BTC 보유(공통 구간): 연 {_pct(btc['연수익_비용후'])}%, 샤프 {_f2(btc['샤프'])}, 최대낙폭 {_pct(btc['최대낙폭'])}%")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_crypto.json"))
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--tables", help="results_crypto.json 에서 문서용 표만 출력")
    a = ap.parse_args()
    if a.tables:
        sep = chr(10) * 2
        print(sep.join(markdown_tables(json.loads(Path(a.tables).read_text(encoding="utf-8")))))
    else:
        run(a.out, a.fresh)
