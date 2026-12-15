"""Point-in-time evaluation of the up/down probability (old vs new formula), rule-based, no look-ahead.

For every stock-week (a "target") the probability is computed as the app would have shown it at the end of that
week, using only weeks s <= t-1 whose next week (s+1) had finished by the end of week t. The actual result is the
next week's return vs SPY (stock - SPY > 0 = "beat").

Old formula: raw weekly move, match = same direction, |move| >= 3%, size 0.7-1.4x or +-1%p; weights 3/2/1.
New formula: (1) same-ticker rate shrunk towards the peer rate  p = (n*p_same + k*p_peer) / (n + k),
             (2) every case weighted by 0.5 ** (age_years / half_life), (3) the move is divided by that stock's
             volatility (std of the previous `vol_window` weekly returns) before matching.
Peers = equity_history.pick_peers (tiers 2-3, up to 40). Tier 4 (fallback) is not used. Sector/size come from the
current profile file (not point-in-time); only that classification looks ahead.

    predictions("NVDA")            # one ticker, a few hundred ms after the first (cached) load
    predictions(None)              # all tickers
    evaluate(preds, "2022-01-01")  # hit rate, Brier, calibration, clustered bootstrap
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import equity_history as eh

DATA = Path(__file__).parent / "data"
SPY_WEEKLY = DATA / "spy_weekly.csv"

# parameters of the new formula (the validation picks them; see docs/WEIGHT_UPDATE.md)
K = eh.SHRINK_K
HALF_LIFE = eh.HALF_LIFE_YEARS      # picked by the early-period grid (no decay won by a hair; 3 or 5 are within noise)
VOL_WINDOW = eh.VOL_WINDOW
MIN_Z, ABS_Z = eh.MIN_Z, eh.ABS_Z
VOL_MIN_PERIODS, VOL_FLOOR = eh.VOL_MIN_PERIODS, eh.VOL_FLOOR
PEER_W = eh.PEER_WEIGHTS
OLD_W = {t: w for t, (_, w) in eh.TIERS.items()}
EVAL_START = "2018-01-01"
SPLIT = "2022-01-01"


@lru_cache(maxsize=1)
def panel():
    """Weekly returns as week x ticker matrices. Index = Sunday week start; `spy` = SPY weekly return."""
    frame = pd.read_csv(eh.WEEKLY, dtype={"symbol": str}, parse_dates=["session"])
    frame["week"] = frame["session"].dt.to_period("W-SAT").dt.start_time
    close = frame.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
    spy = pd.read_csv(SPY_WEEKLY, parse_dates=["session"])
    spy = spy.set_index(spy["session"].dt.to_period("W-SAT").dt.start_time)["close"]
    weeks = pd.date_range(close.index.min(), close.index.max(), freq="7D")
    close, spy = close.reindex(weeks), spy.reindex(weeks)
    ret = close / close.shift(1) - 1                       # NaN if the previous week is missing
    spy_ret = spy / spy.shift(1) - 1
    excess_next = ret.sub(spy_ret, axis=0).shift(-1)       # row t = result of week t+1 vs SPY
    return {"ret": ret, "excess_next": excess_next, "weeks": weeks, "symbols": list(close.columns),
            "vol": {}}


def volatility(window):
    """Std of the previous `window` weekly returns (the current week excluded -> point-in-time)."""
    cache = panel()["vol"]
    if window not in cache:
        vol = panel()["ret"].shift(1).rolling(window, min_periods=min(VOL_MIN_PERIODS, window)).std()
        cache[window] = vol.clip(lower=VOL_FLOOR)
    return cache[window]


@lru_cache(maxsize=1)
def _profiles():
    return eh.load_profiles()


@lru_cache(maxsize=4096)
def peers_of(symbol):
    profiles = _profiles()
    profile = profiles.get(symbol)
    if profile is None or not profile.sector:
        return {2: (), 3: ()}
    picked = eh.pick_peers(profile, profiles)
    have = set(panel()["symbols"])
    return {t: tuple(p for p in picked[t] if p in have) for t in (2, 3)}


def _events(symbol, scale):
    """All (ticker, week) cases usable as history for `symbol`: scale value, week no., tier, beat flag, run-start flag."""
    p = panel()
    peers = peers_of(symbol)
    members = [(symbol, 1)] + [(s, t) for t in (2, 3) for s in peers[t]]
    members = [(s, t) for s, t in members if s in scale.columns]
    vals = np.column_stack([scale[s].to_numpy() for s, _ in members])       # weeks x members
    exc = np.column_stack([p["excess_next"][s].to_numpy() for s, _ in members])
    ok = np.isfinite(vals) & np.isfinite(exc)
    wk, mem = np.nonzero(ok)                                       # sorted by week then member
    order = np.lexsort((wk, mem))                                            # member-major, week ascending
    wk, mem = wk[order], mem[order]
    tier = np.array([t for _, t in members])[mem]
    prev_same = np.zeros(len(wk), bool)                                      # previous row = same ticker, week-1
    prev_same[1:] = (mem[1:] == mem[:-1]) & (wk[1:] == wk[:-1] + 1)
    return {"v": vals[wk, mem], "w": wk, "tier": tier, "up": exc[wk, mem] > 0, "prev_same": prev_same}


def _match(ev, cur, tw, minimum, absolute):
    """Targets x events matrix of 'first week of a run of similar past weeks, earlier than the target'."""
    v, cv = ev["v"][None, :], cur[:, None]
    mag, cmag = np.abs(v), np.abs(cv)
    similar = (v * cv > 0) & (mag >= minimum) & (((mag >= cmag * eh.SIZE_RATIO[0]) & (mag <= cmag * eh.SIZE_RATIO[1]))
                                                | (np.abs(v - cv) <= absolute))
    earlier = ev["w"][None, :] <= (tw[:, None] - 1)
    similar &= earlier
    start = similar.copy()
    start[:, 1:] &= ~(similar[:, :-1] & ev["prev_same"][None, 1:])
    return start


def _targets(symbol, scale, start, end):
    cur_all = scale[symbol]
    weeks = panel()["weeks"]
    keep = np.isfinite(cur_all.to_numpy())
    if start is not None:
        keep &= weeks >= pd.Timestamp(start)
    if end is not None:
        keep &= weeks < pd.Timestamp(end)
    return np.nonzero(keep)[0], cur_all.to_numpy()


def old_probability(ev, first):
    w = np.array([0.0, OLD_W[1], OLD_W[2], OLD_W[3]])[ev["tier"]]
    num = first.astype(np.float32) @ (w * ev["up"]).astype(np.float32)
    den = first.astype(np.float32) @ w.astype(np.float32)
    n = first.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan), n


def new_probability(ev, first, tw, k, half_life):
    """Shrunk, time-decayed probability for each target week index in `tw`. Returns (p, n_same_eff, n_cases)."""
    age = np.zeros(len(ev["w"])) if not np.isfinite(half_life) else None
    if age is None:   # decay = 2**-((t-s)/52/H) = f(t) * g(s): one matrix product instead of a T x E exponent
        g = 2.0 ** ((ev["w"] / 52.0) / half_life)
        f = 2.0 ** (-(tw / 52.0) / half_life)
    else:
        g, f = np.ones(len(ev["w"])), np.ones(len(tw))
    same, peer_w = ev["tier"] == 1, np.where(ev["tier"] == 1, 0.0, np.where(ev["tier"] == 2, PEER_W[2], PEER_W[3]))
    cols = np.column_stack([g * same * ev["up"], g * same, g * peer_w * ev["up"], g * peer_w]).astype(np.float64)
    s_up, s_all, p_up, p_all = (first.astype(np.float64) @ cols).T
    s_up, s_all = s_up * f, s_all * f
    with np.errstate(invalid="ignore", divide="ignore"):
        p_peer = np.where(p_all > 0, p_up / p_all, np.nan)
        shrunk = np.where(np.isfinite(p_peer), (s_up + k * p_peer) / (s_all + k), s_up / s_all)
        p = np.where(s_all > 0, shrunk, p_peer)
    return p, s_all, first.sum(1)


def ticker_frame(symbol, *, start=EVAL_START, end=None, k=None, half_life=None, vol_window=None,
                 grid=None):
    """Point-in-time predictions for one ticker. `grid` = list of (k, half_life) to score at once (columns p_k_H)."""
    k, half_life, vol_window = K if k is None else k, HALF_LIFE if half_life is None else half_life, VOL_WINDOW if vol_window is None else vol_window
    p = panel()
    if symbol not in p["ret"].columns:
        return pd.DataFrame()
    weeks = p["weeks"]
    # old formula (raw moves)
    raw = p["ret"]
    ev_o = _events(symbol, raw)
    tw_o, cur_o = _targets(symbol, raw, start, end)
    tw_o = tw_o[np.abs(cur_o[tw_o]) >= eh.MIN_MOVE]
    # new formula (vol-scaled moves)
    z = raw / volatility(vol_window)
    ev_n = _events(symbol, z)
    tw_n, cur_n = _targets(symbol, z, start, end)
    tw_n = tw_n[np.abs(cur_n[tw_n]) >= MIN_Z]
    common = np.intersect1d(tw_o, tw_n)
    out = pd.DataFrame({"ticker": symbol, "week": weeks[common], "move": cur_o[common], "z": cur_n[common]})
    out["next_excess"] = p["excess_next"][symbol].to_numpy()[common]
    if len(common) == 0:
        return out.assign(p_old=[], p_new=[])
    first_o = _match(ev_o, cur_o[common], common, eh.MIN_MOVE, eh.SIZE_ABS)
    out["p_old"], out["n_old"] = old_probability(ev_o, first_o)
    first_n = _match(ev_n, cur_n[common], common, MIN_Z, ABS_Z)
    out["p_new"], out["n_same_eff"], out["n_new"] = new_probability(ev_n, first_n, common, k, half_life)
    for gk, gh in grid or []:
        out[f"p_{gk}_{gh}"] = new_probability(ev_n, first_n, common, gk, gh)[0]
    return out


def predictions(ticker=None, *, symbols=None, **kwargs):
    """Point-in-time predictions and outcomes for one ticker (str) or all tickers (None). Columns: ticker, week,
    move, z, p_old, p_new, next_excess (NaN for the newest week). Rows without both probabilities are dropped."""
    names = [ticker] if ticker else (symbols or panel()["symbols"])
    frames = [ticker_frame(s, **kwargs) for s in names]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=["ticker", "week", "move", "z", "p_old", "p_new", "next_excess"])
    out = pd.concat(frames, ignore_index=True)
    return out.dropna(subset=["p_old", "p_new"]).reset_index(drop=True)


# ---------------------------------------------------------------- scoring

def _score(p, beat):
    pick_up = p > 0.5
    decided = p != 0.5
    return {"hit": float(np.mean((pick_up == beat)[decided])) if decided.any() else np.nan,
            "brier": float(np.mean((p - beat) ** 2)), "n": int(len(p))}


BUCKETS = [(0, 0.4, "0-40%"), (0.4, 0.5, "40-50%"), (0.5, 0.6, "50-60%"), (0.6, 1.0001, "60%+")]


def calibration(p, beat):
    rows = []
    for lo, hi, label in BUCKETS:
        m = (p >= lo) & (p < hi)
        rows.append({"구간": label, "건수": int(m.sum()), "예측 평균": float(p[m].mean()) if m.any() else np.nan,
                     "실제 이긴 비율": float(beat[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def evaluate(preds, start=SPLIT, end=None, *, new_col="p_new", n_boot=1000, seed=0):
    """Old vs new on the weeks in [start, end) with a known outcome. Bootstrap = resample tickers (clusters)."""
    d = preds.dropna(subset=["next_excess"])
    d = d[d["week"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["week"] < pd.Timestamp(end)]
    beat = (d["next_excess"] > 0).to_numpy().astype(float)
    result = {"old": _score(d["p_old"].to_numpy(), beat), "new": _score(d[new_col].to_numpy(), beat),
              "cal_old": calibration(d["p_old"].to_numpy(), beat), "cal_new": calibration(d[new_col].to_numpy(), beat),
              "base_rate": float(beat.mean()) if len(d) else np.nan}
    # per-ticker sums -> bootstrap over tickers
    po, pn = d["p_old"].to_numpy(), d[new_col].to_numpy()
    g = pd.DataFrame({"t": d["ticker"].to_numpy(), "n": 1.0,
                      "b_old": (po - beat) ** 2, "b_new": (pn - beat) ** 2,
                      "h_old": ((po > 0.5) == (beat > 0)) & (po != 0.5), "h_new": ((pn > 0.5) == (beat > 0)) & (pn != 0.5),
                      "d_old": po != 0.5, "d_new": pn != 0.5}).groupby("t").sum()
    arr = g.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    s = arr[idx].sum(1)
    cols = {c: i for i, c in enumerate(g.columns)}
    brier_diff = (s[:, cols["b_new"]] - s[:, cols["b_old"]]) / s[:, cols["n"]]
    hit_diff = s[:, cols["h_new"]] / s[:, cols["d_new"]] - s[:, cols["h_old"]] / s[:, cols["d_old"]]
    lo = lambda x: tuple(np.percentile(x, [2.5, 97.5]))
    result["brier_diff"] = (result["new"]["brier"] - result["old"]["brier"], *lo(brier_diff))   # < 0 = new better
    result["hit_diff"] = (result["new"]["hit"] - result["old"]["hit"], *lo(hit_diff))           # > 0 = new better
    result["n_tickers"] = int(len(g))
    return result


if __name__ == "__main__":
    import sys
    preds = predictions(None)
    res = evaluate(preds, SPLIT)
    print({k: v for k, v in res.items() if not k.startswith("cal")})
    print(res["cal_old"], res["cal_new"], sep="\n")
    preds.to_csv(sys.argv[1], index=False) if len(sys.argv) > 1 else None
