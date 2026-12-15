"""코인 과거 시험의 매매 신호 (규칙은 결과를 보기 전에 고정). 모든 함수는 '그날 종가까지의 자료만' 쓴다 (미래 자료 없음).

입력 df: 일봉 표 (열: open, high, low, close, volume). 출력: 그날 종가에 정한 포지션 Series (+1 매수, 0 없음, -1 공매도).
롱 전용은 같은 규칙의 +1 쪽만 쓴다 (clip(lower=0)). 표준 설정값(14일 RSI 등)은 관례대로 두고 고치지 않았다.
"""
import numpy as np
import pandas as pd

HOLD_DAYS = 5          # 봉 패턴 보유 일수
PATTERN_HOLD = 30      # 쌍바닥·머리어깨 보유 일수


# ---------------------------------------------------------------- 지표

def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def true_range(df):
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return rma(true_range(df), n)


def rsi(close, n=14):
    d = close.diff()
    up, dn = rma(d.clip(lower=0), n), rma((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def stochastic(df, n=14, k_smooth=3, d_smooth=3):
    ll, hh = df["low"].rolling(n).min(), df["high"].rolling(n).max()
    k = sma(100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan), k_smooth)
    return k, sma(k, d_smooth)


def macd(close, fast=12, slow=26, sig=9):
    line = ema(close, fast) - ema(close, slow)
    return line, line.ewm(span=sig, adjust=False, min_periods=sig).mean()


def adx_di(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = rma(true_range(df), n)
    pdi, mdi = 100 * rma(pdm, n) / tr, 100 * rma(mdm, n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx.fillna(0), n), pdi, mdi


def psar_trend(df, step=0.02, maxaf=0.2):
    """파라볼릭 SAR 의 방향 (+1 위, -1 아래). 표준(0.02 시작, 0.02씩, 최대 0.2)."""
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    n = len(df)
    out = np.zeros(n)
    if n < 3:
        return pd.Series(out, index=df.index)
    up = h[1] > h[0] or l[1] >= l[0]
    ep = h[0] if up else l[0]
    sar = l[0] if up else h[0]
    af = step
    out[0] = 1 if up else -1
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, maxaf)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, maxaf)
        out[i] = 1 if up else -1
    return pd.Series(out, index=df.index)


def ichimoku_cloud(df, a=9, b=26, c=52):
    """지금 보이는 구름 (26일 전에 계산한 값을 26일 앞으로 민 것이라 미래 자료가 아니다). 반환: tenkan, kijun, 구름 위쪽, 구름 아래쪽."""
    mid = lambda n: (df["high"].rolling(n).max() + df["low"].rolling(n).min()) / 2  # noqa: E731
    ten, kij = mid(a), mid(b)
    sa, sb = ((ten + kij) / 2).shift(b), mid(c).shift(b)
    return ten, kij, np.fmax(sa, sb), np.fmin(sa, sb)


def heikin_ashi(df):
    hc = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    ho = np.empty(len(df))
    o, c = df["open"].to_numpy(float), hc.to_numpy(float)
    ho[0] = (o[0] + df["close"].iloc[0]) / 2
    for i in range(1, len(df)):
        ho[i] = (ho[i - 1] + c[i - 1]) / 2
    return pd.Series(ho, index=df.index), hc


def obv(df):
    return (np.sign(df["close"].diff().fillna(0)) * df["volume"]).cumsum()


def pivots(df, k=5):
    """피벗 고점·저점: 앞뒤 k일 중 가장 높은(낮은) 날. 확정은 k일 뒤라서 t 시점에는 p <= t-k 인 것만 쓴다.
    반환: (고점 위치 목록, 저점 위치 목록) -- 위치는 정수."""
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    ph, pl = [], []
    for p in range(k, len(df) - k):
        if h[p] == h[p - k:p + k + 1].max() and h[p] > h[p - 1]:
            ph.append(p)
        if l[p] == l[p - k:p + k + 1].min() and l[p] < l[p - 1]:
            pl.append(p)
    return ph, pl


# ---------------------------------------------------------------- 상태 기계

def machine(enter_long, exit_long, enter_short, exit_short):
    """진입·청산 조건(bool 배열)으로 포지션을 만든다. 긴 포지션이 청산되는 날 반대 진입이 있으면 바로 뒤집는다."""
    n = len(enter_long)
    el, xl, es, xs = (np.asarray(a, bool) for a in (enter_long, exit_long, enter_short, exit_short))
    pos = np.zeros(n)
    p = 0
    for i in range(n):
        if p == 1 and xl[i]:
            p = 0
        elif p == -1 and xs[i]:
            p = 0
        if p == 0:
            if el[i]:
                p = 1
            elif es[i]:
                p = -1
        pos[i] = p
    return pos


def _ser(df, arr):
    return pd.Series(arr, index=df.index)


def event_hold(events, days):
    """events: +1/-1/0 (그날 종가에 생긴 신호). 신호일부터 days 일 동안 그 방향 유지, 반대 신호가 나오면 바꾼다."""
    ev = np.asarray(events, float)
    pos, p, left = np.zeros(len(ev)), 0, 0
    for i in range(len(ev)):
        if ev[i] != 0:
            p, left = int(ev[i]), days
        if left > 0:
            pos[i] = p
            left -= 1
    return pos


# ---------------------------------------------------------------- 신호들 (롱/숏 포지션 Series)

def sig_ma(df, n):
    return (df["close"] > sma(df["close"], n)).astype(float)


def sig_tsmom(df, n):
    return (df["close"] / df["close"].shift(n) - 1 > 0).astype(float)


def sig_donchian(df, n, short=False):
    """n일 고점 돌파 매수, n/2 일 저점 이탈 청산 (터틀). short=True 면 반대(저점 돌파 매도)도 한다."""
    hi, lo = df["high"].rolling(n).max().shift(1), df["low"].rolling(n).min().shift(1)
    xh, xl_ = df["high"].rolling(n // 2).max().shift(1), df["low"].rolling(n // 2).min().shift(1)
    c = df["close"]
    f = pd.Series(False, index=df.index)
    pos = machine((c > hi).to_numpy(), (c < xl_).to_numpy(), (c < lo).to_numpy() if short else f, (c > xh).to_numpy())
    return _ser(df, pos)


def sig_short_breakdown(df, n=55, exit_n=20):
    """숏 전용: n일 저점 이탈 때 공매도, exit_n 일 고점 돌파 때 되산다."""
    lo, xh = df["low"].rolling(n).min().shift(1), df["high"].rolling(exit_n).max().shift(1)
    c = df["close"]
    f = np.zeros(len(df), bool)
    return _ser(df, machine(f, f, (c < lo).to_numpy(), (c > xh).to_numpy()))


def sig_macd(df):
    line, sg = macd(df["close"])
    return pd.Series(np.where(line.isna() | sg.isna(), 0, np.where(line > sg, 1, -1)), index=df.index).astype(float)


def sig_stoch(df):
    k, d = stochastic(df)
    bull = (k > d) & (k.shift(1) <= d.shift(1)) & (k < 20)
    bear = (k < d) & (k.shift(1) >= d.shift(1)) & (k > 80)
    return _ser(df, machine(bull, bear, bear, bull))


def sig_rsi_mr(df):
    r = rsi(df["close"])
    return _ser(df, machine(r < 30, r > 70, r > 70, r < 30))


def sig_rsi_trend(df):
    r = rsi(df["close"])
    return _ser(df, machine(r > 60, r < 50, r < 40, r > 50))


def sig_rsi_divergence(df, k=5, lookback=60, hold=20):
    """강세 다이버전스: 새 저점 피벗의 가격이 직전 저점 피벗보다 낮은데 RSI 는 더 높다 (직전 RSI < 40) -> 매수. 약세는 반대(공매도). 피벗 확정 시점(k일 뒤)에 신호, hold 일 보유."""
    r = rsi(df["close"]).to_numpy(float)
    ph, pl = pivots(df, k)
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    ev = np.zeros(len(df))
    for lst, price, sign in ((pl, l, 1), (ph, h, -1)):
        for a, b in zip(lst[:-1], lst[1:]):
            t = b + k
            if t >= len(df) or b - a > lookback or not np.isfinite(r[a]) or not np.isfinite(r[b]):
                continue
            if sign == 1 and price[b] < price[a] and r[b] > r[a] and r[a] < 40:
                ev[t] = 1
            if sign == -1 and price[b] > price[a] and r[b] < r[a] and r[a] > 60:
                ev[t] = -1
    return _ser(df, event_hold(ev, hold))


def sig_adx(df, thr=25):
    a, pdi, mdi = adx_di(df)
    return pd.Series(np.where(a > thr, np.where(pdi > mdi, 1, -1), 0), index=df.index).astype(float)


def sig_psar(df):
    return psar_trend(df)


def sig_ichimoku(df):
    ten, kij, top, bot = ichimoku_cloud(df)
    c = df["close"]
    return pd.Series(np.where((c > top) & (ten > kij), 1, np.where((c < bot) & (ten < kij), -1, 0)), index=df.index).astype(float)


def sig_keltner(df):
    mid, a = ema(df["close"], 20), atr(df, 10)
    up, lo, c = mid + 2 * a, mid - 2 * a, df["close"]
    return _ser(df, machine(c > up, c < mid, c < lo, c > mid))


def sig_bollinger(df, mode="breakout"):
    c = df["close"]
    mid, sd = sma(c, 20), c.rolling(20).std(ddof=0)
    up, lo = mid + 2 * sd, mid - 2 * sd
    if mode == "breakout":
        return _ser(df, machine(c > up, c < mid, c < lo, c > mid))
    return _ser(df, machine(c < lo, c > mid, c > up, c < mid))


def sig_obv(df, n_in=60, n_out=30):
    o = obv(df)
    hi, lo = o.rolling(n_in).max().shift(1), o.rolling(n_in).min().shift(1)
    xh, xl_ = o.rolling(n_out).max().shift(1), o.rolling(n_out).min().shift(1)
    return _ser(df, machine(o > hi, o < xl_, o < lo, o > xh))


def sig_volume_breakout(df, n=20, mult=2.0, n_out=10):
    c, v = df["close"], df["volume"]
    hi, lo = df["high"].rolling(n).max().shift(1), df["low"].rolling(n).min().shift(1)
    xh, xl_ = df["high"].rolling(n_out).max().shift(1), df["low"].rolling(n_out).min().shift(1)
    big = v > mult * v.rolling(n).mean().shift(1)
    return _ser(df, machine((c > hi) & big, c < xl_, (c < lo) & big, c > xh))


def sig_heikin(df):
    ho, hc = heikin_ashi(df)
    return pd.Series(np.where(hc > ho, 1, -1), index=df.index).astype(float)


def candle_events(df, kind):
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    n = len(df)
    ev = np.zeros(n)
    ma20 = sma(df["close"], 20).to_numpy(float)
    body, rng = np.abs(c - o), h - l
    low_sh, up_sh = np.minimum(o, c) - l, h - np.maximum(o, c)
    for i in range(8, n):
        if kind == "engulf":
            pb_lo, pb_hi, cb_lo, cb_hi = min(o[i - 1], c[i - 1]), max(o[i - 1], c[i - 1]), min(o[i], c[i]), max(o[i], c[i])
            if c[i - 1] < o[i - 1] and c[i] > o[i] and cb_lo <= pb_lo and cb_hi >= pb_hi:
                ev[i] = 1
            elif c[i - 1] > o[i - 1] and c[i] < o[i] and cb_lo <= pb_lo and cb_hi >= pb_hi:
                ev[i] = -1
        elif kind == "hammer":
            if rng[i] > 0 and body[i] > 0 and np.isfinite(ma20[i]):
                if low_sh[i] >= 2 * body[i] and up_sh[i] <= body[i] and c[i] < ma20[i]:
                    ev[i] = 1                                   # 망치형 (하락 뒤)
                elif up_sh[i] >= 2 * body[i] and low_sh[i] <= body[i] and c[i] > ma20[i]:
                    ev[i] = -1                                  # 유성형 (상승 뒤)
        elif kind == "doji":
            if rng[i] > 0 and body[i] <= 0.1 * rng[i] and np.isfinite(ma20[i]):
                ev[i] = 1 if c[i] < ma20[i] else -1             # 하락 뒤 도지 -> 반등, 상승 뒤 도지 -> 하락 기대
        elif kind == "inside":
            if h[i - 1] < h[i - 2] and l[i - 1] > l[i - 2]:
                if c[i] > h[i - 2]:
                    ev[i] = 1
                elif c[i] < l[i - 2]:
                    ev[i] = -1
        elif kind == "nr7":
            if rng[i - 1] == rng[i - 7:i].min():
                if c[i] > h[i - 1]:
                    ev[i] = 1
                elif c[i] < l[i - 1]:
                    ev[i] = -1
    return ev


def sig_candle(df, kind):
    return _ser(df, event_hold(candle_events(df, kind), HOLD_DAYS))


def sig_ath(df, stop=0.20):
    """사상 최고 종가를 넘으면 매수, 진입 후 최고 종가에서 20% 빠지면 청산 (첫 30일은 신호 없음)."""
    c = df["close"].to_numpy(float)
    pos, p, peak, top = np.zeros(len(c)), 0, -np.inf, 0.0
    for i in range(len(c)):
        if p == 0:
            if i >= 30 and c[i] > peak:
                p, top = 1, c[i]
        else:
            top = max(top, c[i])
            if c[i] < (1 - stop) * top:
                p = 0
        peak = max(peak, c[i])
        pos[i] = p
    return _ser(df, pos)


def sig_high365(df):
    """52주(365일) 고점 돌파 매수, 100일 저점 이탈 청산."""
    hi, xl_ = df["high"].rolling(365).max().shift(1), df["low"].rolling(100).min().shift(1)
    c = df["close"]
    f = np.zeros(len(df), bool)
    return _ser(df, machine((c > hi).to_numpy(), (c < xl_).to_numpy(), f, f))


def sig_support_resistance(df, k=5, window=180):
    """가장 최근 확정 피벗 고점(저항)을 종가가 넘으면 매수, 최근 피벗 저점(지지)을 깨면 청산·공매도."""
    ph, pl = pivots(df, k)
    n = len(df)
    h, l, c = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    res, sup = np.full(n, np.nan), np.full(n, np.nan)
    ih = il = 0
    for t in range(n):
        while ih < len(ph) and ph[ih] <= t - k:
            ih += 1
        while il < len(pl) and pl[il] <= t - k:
            il += 1
        if ih and t - ph[ih - 1] <= window:
            res[t] = h[ph[ih - 1]]
        if il and t - pl[il - 1] <= window:
            sup[t] = l[pl[il - 1]]
    with np.errstate(invalid="ignore"):
        up, dn = c > res, c < sup
        return _ser(df, machine(up, dn, dn, up))


def _pattern_events(df, k=5):
    """쌍바닥/쌍천장/머리어깨(역) 패턴의 신호일·손절가. 반환: 신호 배열 ev(+1/-1), 손절 배열 stop."""
    ph, pl = pivots(df, k)
    h, l, c = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    n = len(df)
    out = {"dbl": (np.zeros(n), np.full(n, np.nan)), "hs": (np.zeros(n), np.full(n, np.nan))}
    ev, st = out["dbl"]
    for lst, sign in ((pl, 1), (ph, -1)):                  # 쌍바닥 / 쌍천장
        px = l if sign == 1 else h
        for a, b in zip(lst[:-1], lst[1:]):
            if not 10 <= b - a <= 60 or abs(px[b] / px[a] - 1) > 0.03:
                continue
            mid = h[a:b + 1].max() if sign == 1 else l[a:b + 1].min()
            ext = min(px[a], px[b]) if sign == 1 else max(px[a], px[b])
            if sign == 1 and mid < 1.08 * ext or sign == -1 and mid > ext / 1.08:
                continue
            for t in range(b + k, min(b + k + 40, n)):
                brk = c[t] > mid and c[t - 1] <= mid if sign == 1 else c[t] < mid and c[t - 1] >= mid
                if brk:
                    if ev[t] == 0:
                        ev[t], st[t] = sign, ext * (0.97 if sign == 1 else 1.03)
                    break
    ev, st = out["hs"]
    for lst, other, sign in ((ph, pl, -1), (pl, ph, 1)):    # 머리어깨(공매도) / 역머리어깨(매수)
        px = h if sign == -1 else l
        for a, b, d in zip(lst[:-2], lst[1:-1], lst[2:]):
            if d - a > 120:
                continue
            sh = max(px[a], px[d]) if sign == -1 else min(px[a], px[d])
            head_ok = px[b] > 1.03 * sh if sign == -1 else px[b] < sh / 1.03
            if not head_ok or abs(px[d] / px[a] - 1) > 0.05:
                continue
            n1 = l[a:b + 1].min() if sign == -1 else h[a:b + 1].max()
            n2 = l[b:d + 1].min() if sign == -1 else h[b:d + 1].max()
            neck = (n1 + n2) / 2
            for t in range(d + k, min(d + k + 30, n)):
                brk = c[t] < neck and c[t - 1] >= neck if sign == -1 else c[t] > neck and c[t - 1] <= neck
                if brk:
                    if ev[t] == 0:
                        ev[t], st[t] = sign, px[d]
                    break
    return out


def _event_with_stop(df, ev, stop, days=PATTERN_HOLD):
    c = df["close"].to_numpy(float)
    pos, p, left, stp = np.zeros(len(c)), 0, 0, np.nan
    for i in range(len(c)):
        if p == 1 and c[i] < stp or p == -1 and c[i] > stp:
            p = 0
        if ev[i] != 0:
            p, left, stp = int(ev[i]), days, stop[i]
        if p != 0:
            if left <= 0:
                p = 0
            else:
                left -= 1
        pos[i] = p
    return pos


def sig_pattern(df, which):
    """which: 'dbl' (쌍바닥 매수 / 쌍천장 공매도) 또는 'hs' (역머리어깨 매수 / 머리어깨 공매도). 30일 보유 또는 손절."""
    ev, st = _pattern_events(df)[which]
    return _ser(df, _event_with_stop(df, ev, st))


def vote_score(df):
    """지표 10개의 표 (각 +1/-1, 일목은 구름 안이면 0). 합계가 -10~+10."""
    c = df["close"]
    line, sg = macd(c)
    k, _ = stochastic(df)
    a, pdi, mdi = adx_di(df)
    ten, kij, top, bot = ichimoku_cloud(df)
    bbmid = sma(c, 20)
    ho, hc = heikin_ashi(df)
    o = obv(df)
    votes = [np.sign(c - sma(c, 200)), np.sign(line - sg), np.sign(rsi(c) - 50), np.sign(k - 50), np.sign(pdi - mdi),
             psar_trend(df), pd.Series(np.where(c > top, 1, np.where(c < bot, -1, 0)), index=df.index).where(top.notna()),
             np.sign(c - bbmid), np.sign(hc - ho), np.sign(o - sma(o, 50))]
    return pd.concat(votes, axis=1).fillna(0).sum(axis=1)


def sig_vote(df, thr=4):
    s = vote_score(df)
    return pd.Series(np.where(s >= thr, 1, np.where(s <= -thr, -1, 0)), index=df.index).astype(float)


# 이름 -> (함수, 롱 전용 있음?, 롱숏 있음?) : 기술적 분석 목록 (전부 BTC 일봉)
TA_SPECS = {
    "MACD": (sig_macd, True, True),
    "STOCH": (sig_stoch, True, True),
    "RSI_MR": (sig_rsi_mr, True, True),
    "RSI_TREND": (sig_rsi_trend, True, True),
    "RSI_DIV": (sig_rsi_divergence, True, True),
    "ADX_DI": (sig_adx, True, True),
    "PSAR": (sig_psar, True, True),
    "ICHIMOKU": (sig_ichimoku, True, True),
    "KELTNER": (sig_keltner, True, True),
    "BB_BREAK": (lambda d: sig_bollinger(d, "breakout"), True, True),
    "BB_REVERT": (lambda d: sig_bollinger(d, "revert"), True, True),
    "OBV_BREAK": (sig_obv, True, True),
    "VOL_BREAK": (sig_volume_breakout, True, True),
    "HEIKIN": (sig_heikin, True, True),
    "CS_ENGULF": (lambda d: sig_candle(d, "engulf"), True, True),
    "CS_HAMMER": (lambda d: sig_candle(d, "hammer"), True, True),
    "CS_DOJI": (lambda d: sig_candle(d, "doji"), True, True),
    "CS_INSIDE": (lambda d: sig_candle(d, "inside"), True, True),
    "CS_NR7": (lambda d: sig_candle(d, "nr7"), True, True),
    "SUPPORT_RES": (sig_support_resistance, True, True),
    "DOUBLE_TB": (lambda d: sig_pattern(d, "dbl"), True, True),
    "HEAD_SHOULDERS": (lambda d: sig_pattern(d, "hs"), True, True),
    "VOTE": (sig_vote, True, True),
    "ATH_STOP20": (sig_ath, True, False),
    "HIGH365": (sig_high365, True, False),
}
