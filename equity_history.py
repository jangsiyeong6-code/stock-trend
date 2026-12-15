"""Size/sector classification, similar past weekly moves and their historical base rate.

Situation = the latest completed week's close-to-close move (Sunday-start NYSE weeks,
as in analysis.next_week_performance). A past case is a week of the same direction and
similar size. Matching only reads that week's own data; outcomes are read from later
weeks only to describe what followed, and only for weeks that had finished by `as_of`.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import analysis
import earnings_results

PROFILES = Path(__file__).parent / "data" / "ticker_profiles.csv"
WEEKLY = Path(__file__).parent / "data" / "weekly_prices.csv.gz"
SMALL_MAX, MID_MAX = 2e9, 10e9          # USD: <2B 소형, 2-10B 중형, >=10B 대형
MIN_MOVE = 0.03                         # a week must move at least 3% to count as a situation
SIZE_RATIO = (0.7, 1.4)                 # past move must be 0.7x-1.4x the current move (or within +-1%p)
SIZE_ABS = 0.01
TIERS = {1: ("같은 종목", 3.0), 2: ("같은 업종·같은 규모", 2.0), 3: ("같은 업종·다른 규모", 1.0),
         4: ("같은 규모·다른 업종", 0.5)}
FALLBACK_BELOW = 10                     # tier 4 is fetched only if tiers 1-3 give fewer cases than this
FALLBACK_PEERS = 20
LOW_CONFIDENCE_N = 20
MAX_PEERS = 40
HISTORY_YEARS = 10
MONTH_WEEKS = 4

# One switch for the probability formula (validated in docs/WEIGHT_UPDATE.md, evaluation in prediction_eval.py):
#   "old": raw % moves, fixed tier weights 3/2/1/0.5.
#   "new": moves divided by the stock's recent weekly volatility, same-ticker rate shrunk towards the peer rate,
#          cases down-weighted by age. The later-period validation did not favour it, so the app stays on "old".
FORMULA = "old"
SHRINK_K = 100.0                        # same-ticker cases count as n, the peer rate as k extra cases
HALF_LIFE_YEARS = float("inf")          # case weight 0.5 ** (age_years / half-life); inf = no decay
VOL_WINDOW = 52                         # weeks of past returns for the volatility
VOL_MIN_PERIODS = 26
VOL_FLOOR = 0.01
MIN_Z, ABS_Z = 0.75, 0.25               # volatility-scaled versions of MIN_MOVE (3%) and SIZE_ABS (1%p)
PEER_WEIGHTS = {2: 2.0, 3: 1.0, 4: 0.5}


@dataclass(frozen=True)
class Profile:
    symbol: str
    sector: str
    industry: str
    market_cap: float | None
    index: str = ""

    @property
    def size(self):
        return classify_size(self.market_cap)


def classify_size(market_cap):
    if market_cap is None or not np.isfinite(market_cap) or market_cap <= 0:
        return None
    return "소형" if market_cap < SMALL_MAX else "중형" if market_cap < MID_MAX else "대형"


def load_profiles(path=PROFILES):
    if not Path(path).exists():
        return {}
    frame = pd.read_csv(path, encoding="utf-8-sig").fillna("")
    return {row.symbol: Profile(row.symbol, row.sector, row.industry,
                                float(row.market_cap) if row.market_cap != "" else None,
                                str(getattr(row, "index", "")))
            for row in frame.itertuples()}


@lru_cache(maxsize=1)
def _stored_weekly(path):
    if not Path(path).exists():
        return {}
    frame = pd.read_csv(path, dtype={"symbol": str}, parse_dates=["session"])
    return {symbol: group.set_index("session") for symbol, group in frame.groupby("symbol")}


def load_weekly(path=WEEKLY):
    """Stored weekly bars (build_weekly_prices.py) as {symbol: frame indexed by last session of the week}."""
    return _stored_weekly(str(path))


def weekly_as_prices(symbols, weekly, until=None):
    """Weekly bars as a daily-shaped frame (one row per week, dated at the week's last session).

    analysis.weekly_stats / next_week_performance only read each week's first open, last close and volume sum,
    so these bars give the same weekly numbers as the daily history. Weeks ending after `until` are dropped.
    """
    cols = pd.MultiIndex.from_product([["Open", "Close", "Volume"], list(symbols)])
    index = pd.DatetimeIndex(sorted(set().union(*[weekly[s].index for s in symbols]))) if symbols else pd.DatetimeIndex([])
    frame = pd.DataFrame(index=index, columns=cols, dtype=float)
    for symbol in symbols:
        bars = weekly[symbol]
        for field, column in (("Open", "open"), ("Close", "close"), ("Volume", "volume")):
            frame[(field, symbol)] = bars[column].astype(float)
    if until is not None:
        frame = frame[frame.index <= utc(until).tz_localize(None)]
    return frame


def fetch_profile(symbol):
    info = yf.Ticker(symbol).info
    cap = info.get("marketCap")
    return Profile(symbol, info.get("sector") or "", info.get("industry") or "",
                   float(cap) if isinstance(cap, (int, float)) and cap > 0 else None)


def utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def weekly_moves(prices, ticker):
    """Weekly close, close-to-close return and volume ratio vs the prior 4 weeks (all past data only)."""
    weekly = analysis.weekly_stats(prices, ticker)
    out = pd.DataFrame({"close": weekly["close"], "volume": weekly["volume"]})
    out["ret"] = out["close"].pct_change()
    out["volume_ratio"] = out["volume"] / out["volume"].shift(1).rolling(4).mean()
    # std of the 52 returns BEFORE each week (point-in-time), so z = move / usual weekly swing
    out["vol"] = out["ret"].shift(1).rolling(VOL_WINDOW, min_periods=VOL_MIN_PERIODS).std().clip(lower=VOL_FLOOR)
    out["z"] = out["ret"] / out["vol"]
    return out


def match_value(moves):
    """The series cases are matched on: raw return (old formula) or volatility-scaled return (new)."""
    return moves["z"] if FORMULA == "new" else moves["ret"]


def is_similar(past, current, minimum=None, absolute=None):
    new = FORMULA == "new"
    minimum = (MIN_Z if new else MIN_MOVE) if minimum is None else minimum
    absolute = (ABS_Z if new else SIZE_ABS) if absolute is None else absolute
    if not (np.isfinite(past) and np.isfinite(current)) or past * current <= 0:
        return False
    if abs(past) < minimum:
        return False
    lo, hi = abs(current) * SIZE_RATIO[0], abs(current) * SIZE_RATIO[1]
    return lo <= abs(past) <= hi or abs(past - current) <= absolute


def case_weeks(moves, current, exclude_from=None):
    """Matching weeks, one per run of consecutive matches (the first one), earlier than `exclude_from`."""
    weeks, previous = [], None
    for week, ret in match_value(moves).items():
        if exclude_from is not None and week >= exclude_from:
            break
        if is_similar(ret, current):
            if previous is None or week - previous > pd.Timedelta(weeks=1):
                weeks.append(week)
            previous = week
        else:
            previous = None
    return weeks


def outcomes(prices, ticker, weeks, as_of):
    """Next-week (analysis.next_week_performance) and next-4-week returns vs SPY, only for finished periods."""
    if not weeks:
        return pd.DataFrame()
    week_index = pd.DatetimeIndex(weeks)
    nxt = analysis.next_week_performance(week_index, prices, ticker, as_of=utc(as_of))
    # 1-month window = case-week close -> close 4 weeks later (same sessions for stock and SPY)
    sessions = analysis.final_sessions(week_index.min(), (week_index.max() + pd.Timedelta(weeks=MONTH_WEEKS + 1)))
    by_week = sessions.set_axis(sessions.index.to_period("W-SAT").start_time).index
    dates = pd.Series(sessions.index, index=by_week)
    closes = prices["Close"].reindex(columns=list(dict.fromkeys([ticker, analysis.MARKET])))
    closes = closes.set_axis(pd.DatetimeIndex(closes.index).tz_localize(None))
    start = dates.reindex(week_index)
    end = dates.reindex(week_index + pd.Timedelta(weeks=MONTH_WEEKS))
    done = sessions.set_axis(by_week).reindex(
        week_index + pd.Timedelta(weeks=MONTH_WEEKS)).le(utc(as_of)).to_numpy()
    r = closes.reindex(end.values).to_numpy() / closes.reindex(start.values).to_numpy() - 1
    month_ret = pd.Series(np.where(done, r[:, 0], np.nan), index=week_index)
    month_spy = pd.Series(np.where(done, r[:, -1], np.nan), index=week_index)
    return pd.DataFrame({
        "next_ret": nxt["stock_ret"], "next_spy": nxt["spy_ret"], "next_excess": nxt["excess"],
        "month_ret": month_ret, "month_excess": month_ret - month_spy,
    }, index=week_index)


def load_earnings(path=earnings_results.OUT):
    """Stored earnings results as {symbol: frame}; empty when the file is missing."""
    frame = earnings_results.load(path)
    return {symbol: group.reset_index(drop=True) for symbol, group in frame.groupby("symbol")}


def week_events(events):
    """{Sunday week start: event row dict} for reports that already have a reported EPS (one per week)."""
    if events is None or events.empty:
        return {}
    done = events[events["eps_actual"].notna()]
    starts = pd.to_datetime(done["report_date"]).dt.to_period("W-SAT").dt.start_time
    return {week: row for week, row in zip(starts, done.to_dict("records"))}


def earnings_label(event):
    """e.g. '예상 대비 -10.5%, 다음 거래일 -12.3%' (발표일 당일 반응이면 '발표 당일')."""
    if not event:
        return ""
    surprise = event.get("surprise_pct")
    parts = [f"예상 대비 {surprise:+.1f}%" if pd.notna(surprise) else "예상치 없음"]
    close = event.get("close_pct")
    if pd.notna(close):
        parts.append(f"{'다음 거래일' if event.get('timing') == earnings_results.AFTER else '발표 당일'} {close:+.1f}%")
    return ", ".join(parts)


def earnings_summary(events, as_of):
    """Latest reported event and next scheduled report date relative to `as_of` (UTC)."""
    if events is None or events.empty:
        return {"latest": None, "next": None}
    today = utc(as_of).tz_localize(None).normalize()
    dates = pd.to_datetime(events["report_date"])
    past = events[(dates <= today) & events["eps_actual"].notna()]
    future = events[dates > today]
    return {"latest": past.iloc[-1].to_dict() if len(past) else None,
            "next": future.iloc[0]["report_date"] if len(future) else None}


def build_cases(symbol, prices, tier, current, as_of, current_week, earnings=None):
    if symbol not in prices["Close"].columns or prices["Close"][symbol].dropna().empty:
        return []
    moves = weekly_moves(prices, symbol)
    weeks = case_weeks(moves, current, exclude_from=current_week)
    result = outcomes(prices, symbol, weeks, as_of)
    spy = analysis.weekly_stats(prices, analysis.MARKET)["close"].pct_change()
    cases = []
    by_week = week_events((earnings or {}).get(symbol))
    for week in weeks:
        row = result.loc[week]
        if pd.isna(row["next_excess"]):
            continue  # next week not finished at as_of
        cases.append({
            "tier": tier, "symbol": symbol, "week": week, "move": moves.at[week, "ret"],
            "spy_move": spy.get(week, np.nan), "volume_ratio": moves.at[week, "volume_ratio"], **row.to_dict(),
            "earnings": by_week.get(week),
        })
    return cases


def _new_share(cases, current_week):
    """Same-ticker rate shrunk towards the peer rate: (n*p_same + k*p_peer) / (n + k); n = age-weighted count."""
    newest = pd.Timestamp(current_week) if current_week is not None else max(pd.Timestamp(c["week"]) for c in cases) + pd.Timedelta(weeks=1)
    age = np.array([(newest - pd.Timestamp(c["week"])).days / 365.25 for c in cases])
    decay = np.ones(len(cases)) if not np.isfinite(HALF_LIFE_YEARS) else 0.5 ** (age / HALF_LIFE_YEARS)
    up = np.array([c["next_excess"] > 0 for c in cases])
    same = np.array([c["tier"] == 1 for c in cases])
    peer_w = decay * np.array([PEER_WEIGHTS.get(c["tier"], 0.0) for c in cases]) * ~same
    n_same = float(decay[same].sum())
    p_peer = float(peer_w[up].sum() / peer_w.sum()) if peer_w.sum() > 0 else None
    p_same = float(decay[same & up].sum() / n_same) if n_same > 0 else None
    if p_same is None:
        return p_peer
    if p_peer is None:
        return p_same
    return (n_same * p_same + SHRINK_K * p_peer) / (n_same + SHRINK_K)


def probability(cases, current_week=None):
    """Share of cases whose next week beat SPY (old: tier-weighted; new: see _new_share). None when no cases."""
    if not cases:
        return None
    up = np.array([c["next_excess"] > 0 for c in cases])
    n = len(cases)
    if FORMULA == "new":
        share = _new_share(cases, current_week)
        return {"up": share, "down": 1 - share, "n": n, "n_same": sum(c["tier"] == 1 for c in cases),
                "low_confidence": n < LOW_CONFIDENCE_N}
    weights = np.array([TIERS[c["tier"]][1] for c in cases])
    return {"up": float(weights[up].sum() / weights.sum()), "down": float(weights[~up].sum() / weights.sum()),
            "n": n, "n_same": sum(c["tier"] == 1 for c in cases), "low_confidence": n < LOW_CONFIDENCE_N}


def order_cases(cases):
    return sorted(cases, key=lambda c: (c["tier"], -pd.Timestamp(c["week"]).value))


def pick_peers(profile, profiles, limit=MAX_PEERS):
    """Peer tickers by tier: same sector+size first (closest market cap), then same sector other size."""
    def gap(peer):
        return abs(np.log(peer.market_cap / profile.market_cap)) if profile.market_cap and peer.market_cap else 99
    pool = [p for p in profiles.values() if p.symbol != profile.symbol and p.sector and p.sector == profile.sector]
    same = sorted((p for p in pool if p.size == profile.size), key=gap)
    other = sorted((p for p in pool if p.size != profile.size), key=gap)
    tier4 = sorted((p for p in profiles.values() if p.symbol != profile.symbol and p.sector != profile.sector
                    and p.size == profile.size and profile.size), key=gap)
    return {2: [p.symbol for p in same][:limit], 3: [p.symbol for p in other][:max(0, limit - len(same))],
            4: [p.symbol for p in tier4][:FALLBACK_PEERS]}


def live_events(symbol, prices, fetch=earnings_results.fetch_raw):
    """Fresh earnings events for the searched symbol (with reactions from `prices`)."""
    events = earnings_results.parse_events(fetch(symbol), symbol)
    return earnings_results.add_reactions(events, prices, symbol)


def similar_history(symbol, as_of, *, download=analysis.load_prices, fetch=fetch_profile, profiles=None,
                    earnings=None, fetch_earnings=None, weekly=None, etf=False):
    """Full lookup used by the search screen. Returns a dict, or {'error': ...} if prices are unavailable."""
    as_of = utc(as_of)
    profiles = load_profiles() if profiles is None else profiles
    earnings = dict(load_earnings() if earnings is None else earnings)
    weekly = load_weekly() if weekly is None else weekly
    profile = profiles.get(symbol)
    if etf:
        # Market-cap size and sector do not apply to funds; only the ETF's own past weeks are compared.
        profile = Profile(symbol, "", "", None)
    else:
        try:
            profile = fetch(symbol) if profile is None or profile.market_cap is None else profile
        except Exception:
            profile = profile or Profile(symbol, "", "", None)
    peers = pick_peers(profile, profiles) if profile.sector else {2: [], 3: [], 4: []}
    if etf:
        peers = {2: [], 3: [], 4: []}
    elif not profile.sector:
        peers[4] = pick_peers(profile, profiles)[4] if profile.size else []
    start = (as_of - pd.DateOffset(years=HISTORY_YEARS)).strftime("%Y-%m-%d")
    end = as_of.strftime("%Y-%m-%d")

    def get_prices(own, group, base=None):
        """Live daily prices for the searched symbol and for peers without stored weekly bars; stored bars otherwise.
        With `base` (an earlier download) and no live ticker needed, SPY is reused instead of downloading again."""
        group = [p for p in dict.fromkeys(group) if p != symbol]
        stored = [p for p in group if p in weekly]
        missing = [p for p in group if p not in weekly]
        if base is not None and not own and not missing:
            live = base[[c for c in base.columns if c[1] == analysis.MARKET]]
        else:
            live = download(start, tickers=[*own, *missing], end=end)
        return live if not stored else pd.concat([live, weekly_as_prices(stored, weekly, as_of)], axis=1)

    # `end` is exclusive: today's (possibly unfinished) bar is never downloaded
    prices = get_prices([symbol], [*peers[2], *peers[3]])
    if symbol not in prices["Close"].columns or prices["Close"][symbol].dropna().empty:
        return {"error": "과거 주가 없음", "profile": profile}
    moves = weekly_moves(prices, symbol).dropna(subset=["ret"])
    if moves.empty:
        return {"error": "완료된 주간 데이터 없음", "profile": profile}
    sessions = analysis.final_sessions(moves.index.min(), as_of.tz_localize(None).normalize())
    sessions = sessions.set_axis(sessions.index.to_period("W-SAT").start_time)
    moves = moves[moves.index.isin(sessions[sessions <= as_of].index)]  # completed weeks only
    if moves.empty:
        return {"error": "완료된 주간 데이터 없음", "profile": profile}
    current_week = moves.index[-1]
    current = float(match_value(moves).iloc[-1])      # matching scale; the raw move is shown below
    raw_current = float(moves["ret"].iloc[-1])
    if fetch_earnings is not None:   # fresh data for the searched symbol; stored data is the fallback
        try:
            earnings[symbol] = live_events(symbol, prices, fetch_earnings)
        except Exception:
            pass
    cases = []
    for tier, group in ((1, [symbol]), (2, peers[2]), (3, peers[3])):
        for peer in group:
            cases += build_cases(peer, prices, tier, current, as_of, current_week if peer == symbol else None, earnings)
    if etf and symbol == analysis.MARKET:
        # Excess return versus itself is always zero; use the plain next-week direction instead.
        for case in cases:
            case["next_excess"], case["month_excess"] = case["next_ret"], case["month_ret"]
    if len(cases) < FALLBACK_BELOW and peers[4]:
        extra = get_prices([], peers[4], base=prices)
        for peer in peers[4]:
            cases += build_cases(peer, extra, 4, current, as_of, None, earnings)
    spy_week = analysis.weekly_stats(prices, analysis.MARKET)["close"].pct_change().get(current_week, np.nan)
    peer_moves = [weekly_moves(prices, p)["ret"].get(current_week, np.nan)
                  for p in [*peers[2], *peers[3]] if p in prices["Close"].columns]
    peer_moves = [m for m in peer_moves if np.isfinite(m)]
    current_event = week_events(earnings.get(symbol)).get(current_week)
    earnings_cases = [c for c in cases if c.get("earnings")]
    return {"etf": etf, "vs_spy": symbol != analysis.MARKET,
            "profile": profile, "prices": prices, "current_week": current_week, "current_move": raw_current,
            "spy_move": float(spy_week), "peer_move": float(np.median(peer_moves)) if peer_moves else None,
            "volume_ratio": float(moves["volume_ratio"].iloc[-1]), "cases": order_cases(cases),
            "probability": probability(cases, current_week), "peers": peers,
            "earnings": {**earnings_summary(earnings.get(symbol), as_of), "current_week_event": current_event},
            "probability_earnings": probability(earnings_cases, current_week) if current_event else None}
