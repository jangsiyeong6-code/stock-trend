"""장세 전환 전략의 부품: 지표, 장세 판정기, 두 종류의 엔진(횡보=오실레이터, 추세=추세추종), 거래 시뮬레이션, 성과 지표, 검정.

원칙
  - 과거 자료만: 봉 t 의 종가까지 본 신호 -> 봉 t+1 시가에 체결 -> open(t+1) 에서 open(t+2) 까지 보유. 현금 수익 0.
  - 기간 값(14, 200 ...)은 '봉 개수'다. 일봉·4시간봉·1시간봉 모두 같은 숫자를 쓴다.
  - 장세: UP(상승장) / DOWN(하락장) / SIDE(횡보장) / UNC(불분명 = 매매 중단, 현금).
실제 주문·API 키 없음. 과거 가격으로 '그 규칙을 따랐다면'만 계산한다.
"""
import math

import numpy as np
import pandas as pd

UP, DOWN, SIDE, UNC = 1, -1, 2, 0
REGIME_NAMES = {UP: "상승장", DOWN: "하락장", SIDE: "횡보장", UNC: "불분명"}
REGIME_KEYS = {UP: "UP", DOWN: "DOWN", SIDE: "SIDE", UNC: "UNC"}

CLASSIFIERS = ["adx", "ma200", "er", "chop", "bbw", "vote_strict", "vote_major"]
OSCILLATORS = ["rsi", "stoch", "pctb", "willr", "cci"]
OSC_MODES = ["long", "longshort"]
TREND_ENGINES = ["macross", "donchian", "macd"]
DOWN_MODES = ["cash", "short"]
# (매수 기준, 청산 기준(중간선), 공매도 기준)
OSC_LEVELS = {"rsi": (30, 50, 70), "stoch": (20, 50, 80), "pctb": (0.0, 0.5, 1.0), "willr": (-80, -50, -20), "cci": (-100, 0, 100)}
CONFIRM, MIN_HOLD = 3, 5
WARMUP = 300                       # 평가 시작 전 건너뛰는 봉 수 (지표가 안정될 때까지)


# ───────────────────────── 지표 ─────────────────────────
def sma(x, n):
    return x.rolling(n).mean()


def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(x, n):
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def true_range(h, l, c):
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def adx_di(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    atr = wilder(true_range(h, l, c), n)
    pdi, mdi = 100 * wilder(pdm, n) / atr, 100 * wilder(mdm, n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return wilder(dx, n), pdi, mdi


def efficiency_ratio(c, n=20):
    return (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum().replace(0, np.nan)


def choppiness(h, l, c, n=14):
    tr = true_range(h, l, c).rolling(n).sum()
    rng = (h.rolling(n).max() - l.rolling(n).min()).replace(0, np.nan)
    return 100 * np.log10(tr / rng) / math.log10(n)


def bollinger(c, n=20, k=2.0):
    mid, sd = sma(c, n), c.rolling(n).std(ddof=0)
    width = (2 * k * sd).replace(0, np.nan)
    pctb = (c - (mid - k * sd)) / width
    bw = width / mid
    return pctb, bw


def rsi(c, n=14):
    d = c.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return out.where(~((dn == 0) & (up > 0)), 100.0).where(~((dn == 0) & (up == 0)), 50.0)   # 하락이 전혀 없으면 100, 변화가 없으면 50


def stochastic_k(h, l, c, n=14, smooth=3):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return (100 * (c - ll) / (hh - ll).replace(0, np.nan)).rolling(smooth).mean()


def williams_r(h, l, c, n=14):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return -100 * (hh - c) / (hh - ll).replace(0, np.nan)


def cci(h, l, c, n=20):
    tp = (h + l + c) / 3
    m = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda v: np.abs(v - v.mean()).mean(), raw=True)
    return (tp - m) / (0.015 * mad.replace(0, np.nan))


def macd_hist(c, fast=12, slow=26, sig=9):
    m = ema(c, fast) - ema(c, slow)
    return m - m.ewm(span=sig, adjust=False, min_periods=sig).mean()


# ───────────────────────── 장세 판정 ─────────────────────────
def _label(up, down, side):
    out = np.zeros(len(up), dtype=int)
    out[side] = SIDE
    out[up] = UP
    out[down] = DOWN
    return out


def raw_votes(df):
    """각 지표가 내는 한 표 (UP/DOWN/SIDE/UNC). 값이 비어 있으면(워밍업) UNC."""
    c, h, l = df["close"], df["high"], df["low"]
    v = {}
    adx, pdi, mdi = adx_di(h, l, c)
    trend, flat = (adx >= 25).values, (adx <= 20).values
    v["adx"] = _label(trend & (pdi > mdi).values, trend & (mdi > pdi).values, flat)
    m200 = sma(c, 200)
    dist, slope = (c / m200 - 1).values, (m200 / m200.shift(20) - 1).values
    with np.errstate(invalid="ignore"):
        side = (np.abs(dist) <= 0.02) & (np.abs(slope) <= 0.01)
        v["ma200"] = _label(~side & (dist > 0.02) & (slope > 0), ~side & (dist < -0.02) & (slope < 0), side)
    er = efficiency_ratio(c).values
    d20 = (c - c.shift(20)).values
    with np.errstate(invalid="ignore"):
        v["er"] = _label((er >= 0.35) & (d20 > 0), (er >= 0.35) & (d20 < 0), er <= 0.2)
    chop = choppiness(h, l, c).values
    above = (c > sma(c, 50)).values
    below = (c < sma(c, 50)).values
    with np.errstate(invalid="ignore"):
        v["chop"] = _label((chop <= 38.2) & above, (chop <= 38.2) & below, chop >= 61.8)
    _, bw = bollinger(c)
    rank = bw.rolling(250, min_periods=120).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True).values
    with np.errstate(invalid="ignore"):
        v["bbw"] = _label((rank >= 0.5) & above, (rank >= 0.5) & below, rank <= 0.25)
    four = np.stack([v[k] for k in ("adx", "ma200", "er", "chop")])
    cnt = {r: (four == r).sum(axis=0) for r in (UP, DOWN, SIDE)}
    strict, major = np.zeros(len(c), dtype=int), np.zeros(len(c), dtype=int)
    for r in (UP, DOWN, SIDE):
        strict[cnt[r] >= 3] = r                                              # 4개 중 3개 이상이 같은 의견
        others = sum(cnt[x] for x in (UP, DOWN, SIDE) if x != r)
        major[(cnt[r] >= 2) & (others == 0)] = r                              # 2개 이상 같은 의견이고 반대 의견이 하나도 없다
    v["vote_strict"], v["vote_major"] = strict, major
    return v


def hysteresis(raw, confirm=CONFIRM, min_hold=MIN_HOLD):
    """깜빡임 방지: 새 장세가 confirm 봉 연속 나와야 바꾸고, 한 장세에 최소 min_hold 봉은 머문다. 불분명은 즉시 반영(매매 중단)."""
    out = np.zeros(len(raw), dtype=int)
    cur, held, cand, run = UNC, 0, UNC, 0
    for i, r in enumerate(raw):
        held += 1
        if r == cur:
            cand, run = r, 0
        elif r == UNC:
            cur, held, cand, run = UNC, 0, UNC, 0
        else:
            run = run + 1 if r == cand else 1
            cand = r
            if run >= confirm and (cur == UNC or held >= min_hold):
                cur, held, cand, run = r, 0, UNC, 0
        out[i] = cur
    return out


# ───────────────────────── 엔진 ─────────────────────────
def oscillator_series(df):
    h, l, c = df["high"], df["low"], df["close"]
    pctb, _ = bollinger(c)
    return {"rsi": rsi(c).values, "stoch": stochastic_k(h, l, c).values, "pctb": pctb.values,
            "willr": williams_r(h, l, c).values, "cci": cci(h, l, c).values}


def gated_oscillator(x, regime, osc, mode):
    """횡보장(regime==SIDE) 에서만 진입. 과매도에서 매수해 중간선에서 청산, (longshort 면) 과매수에서 공매도해 중간선에서 청산.
    장세가 횡보를 벗어나면 즉시 정리(현금)."""
    lo, mid, hi = OSC_LEVELS[osc]
    pos = np.zeros(len(x), dtype=np.int8)
    p = 0
    ls = mode == "longshort"
    for i in range(len(x)):
        if regime is not None and regime[i] != SIDE:
            p = 0
        else:
            v = x[i]
            if v != v:                                     # NaN
                p = 0
            elif p == 0:
                if v <= lo:
                    p = 1
                elif ls and v >= hi:
                    p = -1
            elif p == 1 and v >= mid:
                p = 0
            elif p == -1 and v <= mid:
                p = 0
        pos[i] = p
    return pos


def trend_states(df):
    """추세 엔진 원 신호: +1 매수 상태 / -1 매도 상태 / 0 없음. (장세와 무관하게 가격만으로 계산)"""
    c, h, l = df["close"], df["high"], df["low"]
    f, s = sma(c, 20), sma(c, 100)
    macross = np.where(f.isna() | s.isna(), 0, np.sign(f - s)).astype(np.int8)
    mh = macd_hist(c)
    macd = np.where(mh.isna(), 0, np.sign(mh)).astype(np.int8)
    hh55, ll55 = h.rolling(55).max().shift(1).values, l.rolling(55).min().shift(1).values
    hh20, ll20 = h.rolling(20).max().shift(1).values, l.rolling(20).min().shift(1).values
    cv = c.values
    don = np.zeros(len(cv), dtype=np.int8)
    st = 0
    for i in range(len(cv)):
        if st == 1 and cv[i] < ll20[i]:
            st = 0
        elif st == -1 and cv[i] > hh20[i]:
            st = 0
        if st == 0:
            if cv[i] > hh55[i]:
                st = 1
            elif cv[i] < ll55[i]:
                st = -1
        don[i] = st
    return {"macross": macross, "macd": macd, "donchian": don}


def gated_trend(state, regime, down):
    """상승장에서는 매수 상태일 때 롱, 하락장에서는 (down=='short' 이면) 매도 상태일 때 숏, 아니면 현금. 횡보·불분명은 현금."""
    pos = np.zeros(len(state), dtype=np.int8)
    pos[(regime == UP) & (state == 1)] = 1
    if down == "short":
        pos[(regime == DOWN) & (state == -1)] = -1
    return pos


# ───────────────────────── 자산 한 개의 준비물 ─────────────────────────
class Asset:
    """한 종목(한 시간 간격)의 가격, 지표, 장세 판정, 엔진 신호를 한 번만 계산해 둔다."""

    def __init__(self, name, df, ppy, cost_short_year):
        df = df[["open", "high", "low", "close"]].astype(float).dropna()
        df = df[(df > 0).all(axis=1)]
        self.name, self.df, self.ppy = name, df, ppy
        self.idx = df.index
        self.o, self.c = df["open"].values, df["close"].values
        n = len(df)
        self.n = n
        self.short_bar = cost_short_year / ppy
        self.hold = np.full(n, np.nan)
        self.hold[: n - 2] = self.o[2:] / self.o[1:-1] - 1               # 결정 i -> open(i+1) 체결, open(i+2) 까지 보유
        self.warm = min(WARMUP, max(n // 3, 1))
        self.times = self.idx[1: n - 1][self.warm:] if n > 2 else self.idx[:0]   # 수익이 귀속되는 시각 (= 보유 시작 봉)
        votes = raw_votes(df)
        self.raw = votes
        self.regime = {k: hysteresis(v) for k, v in votes.items()}
        self.osc = oscillator_series(df)
        self.trend = trend_states(df)
        self._osc_cache = {}

    # 신호 -> 포지션 (결정 시점 i 기준, 길이 n)
    def osc_pos(self, clf, osc, mode):
        key = (clf, osc, mode)
        if key not in self._osc_cache:
            reg = None if clf is None else self.regime[clf]
            self._osc_cache[key] = gated_oscillator(self.osc[osc], reg, osc, mode)
        return self._osc_cache[key]

    def trend_pos(self, clf, engine, down):
        if clf is None:
            s = self.trend[engine]
            return (s == 1).astype(np.int8) if down == "cash" else s.astype(np.int8)
        return gated_trend(self.trend[engine], self.regime[clf], down)

    def position(self, spec):
        kind = spec[0]
        if kind == "bh":
            p = np.zeros(self.n, dtype=np.int8)
            p[self.warm:] = 1
            return p
        if kind == "combo":
            _, clf, osc, om, tr, dn = spec
            return self.osc_pos(clf, osc, om) + self.trend_pos(clf, tr, dn)
        if kind == "osc_only":
            return self.osc_pos(spec[1], spec[2], spec[3]).copy()
        if kind == "trend_only":
            return self.trend_pos(spec[1], spec[2], spec[3])
        if kind == "always_osc":
            return self.osc_pos(None, spec[1], spec[2]).copy()
        if kind == "always_trend":
            return self.trend_pos(None, spec[1], "cash" if spec[2] == "long" else "short")
        raise ValueError(spec)

    def sim(self, p):
        """포지션 -> (총수익 g, 회전 t) 두 배열(길이 n-2-warm). 순수익 = g - cost*t."""
        p = p.astype(float)
        prev = np.concatenate([[0.0], p[:-1]])
        g = p * self.hold - self.short_bar * (p < 0)
        t = np.abs(p - prev)
        sl = slice(self.warm, self.n - 2)
        return g[sl], t[sl], p[sl], self.hold[sl]


def spec_key(spec):
    return "|".join(spec)


def all_specs():
    """미리 선언한 시험 목록 전부 (이 개수가 다중비교 보정에 쓰인다)."""
    specs = [("bh",)]
    for o in OSCILLATORS:
        for m in OSC_MODES:
            specs.append(("always_osc", o, m))
    for t in TREND_ENGINES:
        for m in ("long", "longshort"):
            specs.append(("always_trend", t, m))
    for clf in CLASSIFIERS:
        for o in OSCILLATORS:
            for m in OSC_MODES:
                specs.append(("osc_only", clf, o, m))
        for t in TREND_ENGINES:
            for d in DOWN_MODES:
                specs.append(("trend_only", clf, t, d))
        for o in OSCILLATORS:
            for m in OSC_MODES:
                for t in TREND_ENGINES:
                    for d in DOWN_MODES:
                        specs.append(("combo", clf, o, m, t, d))
    return specs


# ───────────────────────── 성과 지표 ─────────────────────────
def max_drawdown(r):
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float((eq / peak - 1).min()) if len(eq) else float("nan")


def perf(r, ppy):
    r = r[~np.isnan(r)]
    if len(r) < 30:
        return {"cagr": float("nan"), "sharpe": float("nan"), "mdd": float("nan"), "n": len(r)}
    eq_end = float(np.prod(1 + r))
    years = len(r) / ppy
    cagr = eq_end ** (1 / years) - 1 if eq_end > 0 else -1.0
    sd = r.std(ddof=1)
    return {"cagr": cagr, "sharpe": float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0,
            "mdd": max_drawdown(r), "n": len(r)}


def episodes(p, hold, cost):
    """거래(같은 방향 보유 구간) 수와 이긴 거래 수. 한 거래 수익 = 보유 구간 총수익 - 왕복 비용."""
    if len(p) == 0:
        return 0, 0
    chg = np.concatenate([[True], p[1:] != p[:-1]])
    starts = np.flatnonzero(chg)
    seg = np.add.reduceat(np.log1p(np.nan_to_num(p * hold)), starts)
    m = p[starts] != 0
    gross = np.expm1(seg[m]) - 2 * cost
    return int(m.sum()), int((gross > 0).sum())


def newey_west_alpha(y, x, lags):
    """y = a + b x + e 에서 a 의 t값 (Newey-West). 단측 p = 1 - Phi(t)."""
    ok = ~(np.isnan(y) | np.isnan(x))
    y, x = y[ok], x[ok]
    n = len(y)
    if n < 50 or x.std() == 0:
        return {"alpha": float("nan"), "beta": float("nan"), "t": 0.0, "p": 1.0}
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    Xe = X * e[:, None]
    S = Xe.T @ Xe / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        G = Xe[k:].T @ Xe[:-k] / n
        S += w * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X / n)
    cov = XtXi @ S @ XtXi / n
    t = beta[0] / math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else 0.0
    return {"alpha": float(beta[0]), "beta": float(beta[1]), "t": float(t), "p": float(0.5 * math.erfc(t / math.sqrt(2)))}


def holm(pvals):
    """Holm-Bonferroni 보정 p값 (입력 순서 유지)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj.tolist()


# ───────────────────────── 여러 종목을 묶은 바구니 ─────────────────────────
class Family:
    """같은 시간 간격의 종목 묶음. 전략을 종목마다 돌려 날짜별 동일가중 평균(= 바구니)으로 비교한다."""

    def __init__(self, name, assets, ppy, dev_end, hold_start):
        self.name, self.assets, self.ppy = name, assets, ppy
        self.index = assets[0].times
        for a in assets[1:]:
            self.index = self.index.union(a.times)
        self.loc = [self.index.get_indexer(a.times) for a in assets]
        T = len(self.index)
        self.T = T
        self.dev = self.index <= pd.Timestamp(dev_end)
        self.hold = self.index >= pd.Timestamp(hold_start)
        self.lags = max(10, int(round(ppy / 365 * 5)) if ppy > 400 else 10)
        self._bh = {}

    def basket(self, spec):
        """바구니의 총수익 G, 회전 Tn (길이 T, 비는 곳 NaN) 과 종목별 (g,t,p,hold)."""
        G = np.full((len(self.assets), self.T), np.nan)
        Tn = np.full((len(self.assets), self.T), np.nan)
        parts = []
        for k, a in enumerate(self.assets):
            g, t, p, h = a.sim(a.position(spec))
            G[k, self.loc[k]] = g
            Tn[k, self.loc[k]] = t
            parts.append((g, t, p, h))
        with np.errstate(all="ignore"):
            return np.nanmean(G, axis=0), np.nanmean(Tn, axis=0), parts

    def net(self, G, Tn, cost):
        return G - cost * Tn

    def bh(self, cost):
        if cost not in self._bh:
            G, Tn, _ = self.basket(("bh",))
            self._bh[cost] = self.net(G, Tn, cost)
        return self._bh[cost]

    def evaluate(self, spec, cost, window):
        """window: 'dev' | 'hold' | 'all'. 반환: 성과 + B&H 대비 알파(NW)."""
        G, Tn, parts = self.basket(spec)
        return self.summarize(G, Tn, parts, cost, window)

    def mask(self, window):
        return {"dev": self.dev, "hold": self.hold, "all": np.ones(self.T, bool)}[window]

    def summarize(self, G, Tn, parts, cost, window, with_trades=False):
        m = self.mask(window)
        r = self.net(G, Tn, cost)[m]
        b = self.bh(cost)[m]
        out = perf(r, self.ppy)
        out.update({"bh_cagr": perf(b, self.ppy)["cagr"], "bh_sharpe": perf(b, self.ppy)["sharpe"], "bh_mdd": perf(b, self.ppy)["mdd"]})
        out.update({"alpha_" + k: v for k, v in newey_west_alpha(r, b, self.lags).items()})
        if with_trades:
            trades = wins = 0
            tim = []
            for k, (g, t, p, h) in enumerate(parts):
                mk = m[self.loc[k]]
                tr, w = episodes(p[mk], h[mk], cost)
                trades, wins = trades + tr, wins + w
                tim.append(float(np.mean(p[mk] != 0)) if mk.any() else 0.0)
            out.update({"trades": trades, "wins": wins, "win_rate": wins / trades if trades else float("nan"),
                        "time_in_market": float(np.mean(tim))})
        return out

    def break_even(self, G, Tn, window):
        """순수익 CAGR 이 0 이 되는 한쪽 비용(bp), 그리고 B&H 의 CAGR 과 같아지는 한쪽 비용(bp). 0bp 에서도 못 이기면 0, 200bp 까지도 넘으면 None."""
        m = self.mask(window)
        grid = np.arange(0, 201, 1) / 10000.0
        bh = perf(self.bh(0.0005)[m], self.ppy)["cagr"]
        cg = np.array([perf((G - c * Tn)[m], self.ppy)["cagr"] for c in grid])
        def first_below(level):
            ok = np.flatnonzero(cg <= level)
            if len(ok) == 0:
                return None
            return 0.0 if ok[0] == 0 else float(grid[ok[0] - 1] * 1e4)
        return {"zero_bp": first_below(0.0), "vs_bh_bp": first_below(bh)}

    def regime_breakdown(self, spec, clf, window):
        """장세별로 (비중, 봉당 평균 총수익을 연율로, 같은 시기 B&H 연율) 를 종목 전체 풀링."""
        m = self.mask(window)
        acc = {r: [0, 0.0, 0.0] for r in (UP, DOWN, SIDE, UNC)}
        for k, a in enumerate(self.assets):
            g, t, p, h = a.sim(a.position(spec))
            reg = a.regime[clf][a.warm: a.n - 2]
            mk = m[self.loc[k]]
            for r in acc:
                s = mk & (reg == r)
                acc[r][0] += int(s.sum())
                acc[r][1] += float(np.nansum(g[s]))
                acc[r][2] += float(np.nansum(h[s]))
        tot = sum(v[0] for v in acc.values()) or 1
        return {REGIME_KEYS[r]: {"share": v[0] / tot, "strategy_ann": (v[1] / v[0] * self.ppy) if v[0] else None,
                                 "bh_ann": (v[2] / v[0] * self.ppy) if v[0] else None} for r, v in acc.items()}

    def classifier_diag(self, clf, window="dev", horizon=20):
        """장세 판정이 맞았나: 판정 후 horizon 봉 동안의 실제 움직임 (진단용; 거래와 무관)."""
        m = self.mask(window)
        rows = {r: {"n": 0, "er": 0.0, "z": 0.0, "ret": 0.0, "pos": 0} for r in (UP, DOWN, SIDE, UNC)}
        for k, a in enumerate(self.assets):
            c = a.c
            n = a.n
            fwd = np.full(n, np.nan)
            fer = np.full(n, np.nan)
            fz = np.full(n, np.nan)
            fwd[: n - horizon] = c[horizon:] / c[: n - horizon] - 1
            ad = np.abs(np.diff(np.log(c)))                                         # ad[i] = |log c[i+1]/c[i]|
            cs = np.concatenate([[0.0], np.cumsum(ad)])
            path = cs[horizon:] - cs[: n - horizon]
            lr = np.abs(np.log(c[horizon:] / c[: n - horizon]))
            fer[: n - horizon] = lr / np.where(path > 0, path, np.nan)
            vol = pd.Series(np.diff(np.log(c), prepend=np.nan)).rolling(60).std().values
            fz[: n - horizon] = lr / (vol[: n - horizon] * math.sqrt(horizon))      # 판정 시점까지의 변동성으로 나눈 '추세 세기'
            reg = a.regime[clf]
            sl = slice(a.warm, a.n - 2)
            # 결정 i 의 수익은 times[i-warm] 에 귀속 -> 같은 기간 마스크
            mk = np.zeros(n, bool)
            mk[sl] = m[self.loc[k]]
            for r in rows:
                s = mk & (reg == r) & ~np.isnan(fer)
                if s.any():
                    rows[r]["n"] += int(s.sum())
                    rows[r]["er"] += float(fer[s].sum())
                    rows[r]["z"] += float(np.nansum(fz[s]))
                    rows[r]["ret"] += float(fwd[s].sum())
                    rows[r]["pos"] += int((fwd[s] > 0).sum())
        tot = sum(v["n"] for v in rows.values()) or 1
        out = {}
        for r, v in rows.items():
            nn = v["n"]
            out[REGIME_KEYS[r]] = {"share": nn / tot,
                                   "fwd_efficiency": v["er"] / nn if nn else None,
                                   "fwd_trend_z": v["z"] / nn if nn else None,
                                   "fwd_return": v["ret"] / nn if nn else None,
                                   "fwd_up_share": v["pos"] / nn if nn else None}
        return out


# ───────────────────────── 기존 '위험 줄이기' 규칙의 간이 복제 ─────────────────────────
def replica_portfolio(frames, btc, cost=0.0005, ma_days=210, btc_w=0.05):
    """SPY40/TLT20/GLD20/IEF20 (연 1회 재조정) + 코인 위성 5% (BTC 가 210일 평균 위일 때만 보유, 아니면 현금).
    strategy-lab 의 실제 규칙(R6b)을 단순화한 것: 기본 비중은 95% 로 줄이고, 시가->시가 일수익, 신호는 전날 종가까지.
    frames: {'SPY':df,'TLT':df,'GLD':df,'IEF':df} 의 열 open/close. btc: 일봉(없으면 None).
    반환: pandas.Series 일수익 (인덱스 = 보유 시작일)."""
    base = {"SPY": 0.4, "TLT": 0.2, "GLD": 0.2, "IEF": 0.2}
    idx = None
    for t in base:
        idx = frames[t].index if idx is None else idx.intersection(frames[t].index)
    op = pd.DataFrame({t: frames[t]["open"].reindex(idx) for t in base})
    ret = (op.shift(-1) / op - 1).iloc[:-1]                     # 날짜 d 의 시가 -> 다음 거래일 시가
    n = len(ret)
    btc_ret = np.zeros(n)
    sig = np.zeros(n, dtype=bool)
    if btc is not None:
        bo = btc["open"].reindex(idx.union(btc.index)).ffill().reindex(idx)
        br = (bo.shift(-1) / bo - 1).iloc[:-1]
        btc_ret = np.nan_to_num(br.values)
        ma = btc["close"].rolling(ma_days).mean()
        s = (btc["close"] > ma).reindex(idx.union(btc.index)).ffill().reindex(idx).fillna(False).shift(1).fillna(False)
        sig = s.values[:n].astype(bool)
    names = list(base) + ["BTC"]
    w = np.zeros(len(names))
    out = np.zeros(n)
    years = ret.index.year.values
    for i in range(n):
        target = np.array([base[t] * (1 - btc_w) for t in base] + [btc_w if sig[i] else 0.0])
        if i == 0 or years[i] != years[i - 1] or (sig[i] != sig[i - 1]):
            if i == 0 or years[i] != years[i - 1]:
                tgt = target
            else:                                           # 코인 신호만 바뀐 날: 코인과 현금 사이만 조정
                tgt = w.copy()
                tgt[-1] = target[-1]
            turn = np.abs(tgt - w).sum()
            out[i] -= cost * turn
            w = tgt
        r = np.append(ret.values[i], btc_ret[i])
        pr = float(w @ r)
        out[i] += pr
        w = w * (1 + r) / (1 + pr)
    return pd.Series(out, index=ret.index)
