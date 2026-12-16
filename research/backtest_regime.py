"""장세 전환 전략 시험 (횡보 = 오실레이터, 상승·하락 = 추세추종, 불분명 = 매매 중단).

실제 주문·API 키 없음. 과거 가격으로 '그 규칙을 따랐다면'만 계산한다. 판정·엔진·시뮬레이션은 regime_lib.py.

순서 (봉인 구간은 한 번만 연다):
    python research/backtest_regime.py --dev        # 개발 구간(~2021)만 사용: 전체 변형 시험, 보정, 결선 후보 확정 -> results_regime_dev.json
    python research/backtest_regime.py --holdout    # 결선 후보 + 비교 대상만 봉인 구간(2022~)에서 단 한 번 평가 -> results_regime.json
research/holdout_lock_regime.json 에 미리 선언한 값과 코드가 다르면 실행을 거부한다.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import regime_data as rd  # noqa: E402
import regime_lib as rl  # noqa: E402

LOCK = HERE / "holdout_lock_regime.json"
DEV_RESULTS = HERE / "results_regime_dev.json"
RESULTS = HERE / "results_regime.json"
DEV_END, HOLD_START = "2021-12-31", "2022-01-01"
COSTS = {"us": 0.0005, "crypto": 0.0015}
SHORT_YEAR = {"us": 0.01, "crypto": 0.05}
COST_LEVELS = [0.0, 0.0005, 0.0010, 0.0015, 0.0025]
FAMILIES = {          # 이름: (자산 종류, 봉 간격, 연간 봉 수, 종목)
    "us_etf": ("us", "1d", 252, rd.US_ETFS),
    "us_stock": ("us", "1d", 252, rd.STOCKS),
    "crypto_1d": ("crypto", "1d", 365, rd.CRYPTO_DAILY),
    "crypto_4h": ("crypto", "4h", 365 * 6, rd.CRYPTO_INTRADAY),
    "crypto_1h": ("crypto", "1h", 365 * 24, rd.CRYPTO_INTRADAY),
}


# ───────────────────────── 봉인 규칙 ─────────────────────────
def load_lock():
    return json.loads(LOCK.read_text(encoding="utf-8"))


def check_lock(lock=None):
    """코드의 선언값이 미리 잠근 값과 다르면 실행을 거부한다 (결과를 본 뒤 규칙을 바꾸는 것을 막는다)."""
    lock = lock or load_lock()
    mine = {
        "split": {"dev_end": DEV_END, "holdout_start": HOLD_START},
        "classifiers": rl.CLASSIFIERS, "oscillators": rl.OSCILLATORS, "oscillator_modes": rl.OSC_MODES,
        "trend_engines": rl.TREND_ENGINES, "down_modes": rl.DOWN_MODES,
        "hysteresis": {"confirm_bars": rl.CONFIRM, "min_hold_bars": rl.MIN_HOLD, "unclear_enters_immediately": True},
        "cost_levels_bps": [round(c * 1e4) for c in COST_LEVELS],
        "families": list(FAMILIES),
    }
    for k, v in mine.items():
        if lock[k] != v:
            raise SystemExit(f"잠금 파일과 코드가 다르다: {k}: 잠금={lock[k]} 코드={v}")
    if lock["primary_cost_bps_per_side"] != {k: round(v * 1e4) for k, v in COSTS.items()}:
        raise SystemExit("잠금 파일과 코드가 다르다: primary_cost")
    if lock["short_holding_cost_per_year"] != SHORT_YEAR:
        raise SystemExit("잠금 파일과 코드가 다르다: short_holding_cost")
    return lock


def open_holdout(lock_path=LOCK):
    """봉인 구간을 연다. 이미 열린 적 있으면 거부한다. 연 시각을 파일에 남긴다."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("opened"):
        raise SystemExit(f"봉인 구간은 이미 {lock['opened']} 에 열렸다. 두 번 열 수 없다.")
    lock["opened"] = time.strftime("%Y-%m-%d %H:%M:%S")
    lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=1), encoding="utf-8")
    return lock["opened"]


# ───────────────────────── 자료 ─────────────────────────
def load_family(name):
    kind, iv, ppy, tickers = FAMILIES[name]
    assets = []
    for t in tickers:
        df = rd.get_etf(t) if kind == "us" else rd.get_crypto(t, iv)
        if len(df) < rl.WARMUP + 400:
            continue
        assets.append(rl.Asset(t, df, ppy, SHORT_YEAR[kind]))
    return rl.Family(name, assets, ppy, DEV_END, HOLD_START), kind


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def calmar(m):
    return m["cagr"] / abs(m["mdd"]) if m["mdd"] and m["mdd"] < 0 else float("nan")


# ───────────────────────── 개발 구간 ─────────────────────────
def dev_family(fam, kind, log):
    cost = COSTS[kind]
    specs = rl.all_specs()
    rows = {}
    t0 = time.time()
    for k, spec in enumerate(specs):
        m = fam.evaluate(spec, cost, "dev")
        rows[rl.spec_key(spec)] = {"spec": spec, **{x: m[x] for x in ("cagr", "sharpe", "mdd", "alpha_alpha", "alpha_beta", "alpha_t", "alpha_p")}}
        if k % 100 == 0:
            log(f"  {fam.name}: {k}/{len(specs)} ({time.time() - t0:.0f}s)")
    keys = [k for k in rows if k != "bh"]
    adj = rl.holm([rows[k]["alpha_p"] for k in keys])
    for k, a in zip(keys, adj):
        rows[k]["holm_p"] = a
    return rows


def pick_finalists(rows, fam_bh_cagr):
    """개발 구간 성적만으로: 알파 t값 상위 3 + (CAGR 이 B&H 의 50% 이상인 것 중) 칼마 상위 3."""
    keys = [k for k in rows if k != "bh"]
    by_t = sorted(keys, key=lambda k: -rows[k]["alpha_t"])[:3]
    ok = [k for k in keys if rows[k]["cagr"] == rows[k]["cagr"] and rows[k]["cagr"] >= 0.5 * fam_bh_cagr and rows[k]["mdd"] < 0]
    by_c = sorted(ok, key=lambda k: -(rows[k]["cagr"] / abs(rows[k]["mdd"])))[:3]
    best_osc = max([k for k in keys if rows[k]["spec"][0] == "always_osc"], key=lambda k: rows[k]["sharpe"])
    best_tr = max([k for k in keys if rows[k]["spec"][0] == "always_trend"], key=lambda k: rows[k]["sharpe"])
    out = []
    for k in by_t:
        out.append({"key": k, "why": "dev alpha t-stat top 3"})
    for k in by_c:
        if k not in [o["key"] for o in out]:
            out.append({"key": k, "why": "dev Calmar top 3 (CAGR >= 50% of B&H)"})
        else:
            [o for o in out if o["key"] == k][0]["why"] += " + Calmar top 3"
    base = [{"key": "bh", "why": "baseline: buy and hold"},
            {"key": best_osc, "why": "baseline: best always-oscillator by dev Sharpe"},
            {"key": best_tr, "why": "baseline: best always-trend by dev Sharpe"}]
    return out, base


def finalist_detail(fam, kind, spec, windows):
    """비용 단계별 성과, 손익분기 비용, 거래·승률·시장 체류, 장세별 분해, 종목별 성과."""
    G, Tn, parts = fam.basket(spec)
    res = {}
    for w in windows:
        costs = {}
        for c in COST_LEVELS:
            m = fam.summarize(G, Tn, parts, c, w, with_trades=(c == COSTS[kind]))
            costs[f"{round(c * 1e4)}bp"] = m
        res[w] = {"by_cost": costs, "break_even": fam.break_even(G, Tn, w)}
        if spec[0] in ("combo", "osc_only", "trend_only"):
            res[w]["by_regime"] = fam.regime_breakdown(spec, spec[1], w)
        per = {}
        m = fam.mask(w)
        for k, a in enumerate(fam.assets):
            g, t, p, h = parts[k]
            r = (g - COSTS[kind] * t)[m[fam.loc[k]]]
            bh = a.sim(a.position(("bh",)))
            b = (bh[0] - COSTS[kind] * bh[1])[m[fam.loc[k]]]
            if len(r) >= 30:
                pr, pb = rl.perf(r, fam.ppy), rl.perf(b, fam.ppy)
                per[a.name] = {"cagr": pr["cagr"], "sharpe": pr["sharpe"], "mdd": pr["mdd"], "bh_cagr": pb["cagr"], "bh_sharpe": pb["sharpe"], "bh_mdd": pb["mdd"]}
        res[w]["per_asset"] = per
    return res


def diagnostics(fam, kind):
    """판정기별: 장세에 머문 비중, 판정 후 실제 추세, 엔진(가림 없이 항상 켠 것)이 장세별로 번 수익."""
    out = {"classifier": {}, "engine_by_regime": {}}
    engines = [("always_osc", o, m) for o in rl.OSCILLATORS for m in rl.OSC_MODES] + [("always_trend", t, m) for t in rl.TREND_ENGINES for m in ("long", "longshort")]
    for clf in rl.CLASSIFIERS:
        out["classifier"][clf] = fam.classifier_diag(clf, "dev")
        br = {"bh": fam.regime_breakdown(("bh",), clf, "dev")}
        agg = {}
        for e in engines:
            r = fam.regime_breakdown(e, clf, "dev")
            kind_key = f"{e[0]}|{e[2]}"
            for reg, v in r.items():
                if v["strategy_ann"] is None:
                    continue
                agg.setdefault(kind_key, {}).setdefault(reg, []).append(v["strategy_ann"])
        br["engines_mean"] = {k: {reg: float(np.mean(v)) for reg, v in d.items()} for k, d in agg.items()}
        br["bh_ann"] = {reg: v["bh_ann"] for reg, v in br["bh"].items()}
        br["share"] = {reg: v["share"] for reg, v in br["bh"].items()}
        del br["bh"]
        out["engine_by_regime"][clf] = br
    return out


def run_dev(log=print):
    lock = check_lock()
    if lock.get("opened"):
        log("주의: 봉인 구간은 이미 열렸다. 개발 구간 재계산만 한다.")
    results = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "dev_end": DEV_END, "families": {}}
    n_specs = len(rl.all_specs())
    results["trials"] = {"per_family": n_specs, "families": len(FAMILIES), "total": n_specs * len(FAMILIES)}
    for name in FAMILIES:
        t0 = time.time()
        fam, kind = load_family(name)
        log(f"[{name}] 종목 {[a.name for a in fam.assets]}  봉 {sum(a.n for a in fam.assets)}")
        rows = dev_family(fam, kind, log)
        bh = fam.evaluate(("bh",), COSTS[kind], "dev")
        fin, base = pick_finalists(rows, bh["cagr"])
        for k, v in rows.items():
            v["bonferroni_p_total"] = min(1.0, v["alpha_p"] * results["trials"]["total"]) if "alpha_p" in v and k != "bh" else None
        detail = {}
        for f in fin + base:
            detail[f["key"]] = finalist_detail(fam, kind, tuple(rows[f["key"]]["spec"]), ["dev"])
        results["families"][name] = {
            "assets": [a.name for a in fam.assets], "first_date": str(fam.index[0].date()), "primary_cost_bp": COSTS[kind] * 1e4,
            "bars_per_year": fam.ppy, "bh_dev": {k: bh[k] for k in ("cagr", "sharpe", "mdd")},
            "variants": {k: {x: y for x, y in v.items() if x != "spec"} | {"spec": list(v["spec"])} for k, v in rows.items()},
            "finalists": fin, "baselines": base, "dev_detail": detail, "diagnostics": diagnostics(fam, kind),
            "n_significant_holm": int(sum(1 for k, v in rows.items() if k != "bh" and v.get("holm_p", 1) < 0.05 and v["alpha_alpha"] > 0)),
            "min_holm_p": min(v["holm_p"] for k, v in rows.items() if k != "bh"),
        }
        log(f"[{name}] 끝 {time.time() - t0:.0f}s  Holm 통과 {results['families'][name]['n_significant_holm']}  결선 {[f['key'] for f in fin]}")
    DEV_RESULTS.write_text(json.dumps(clean(results), ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"저장: {DEV_RESULTS.name}")
    return results


# ───────────────────────── 봉인 구간 (한 번) ─────────────────────────
def spy_series(fam, spec, cost):
    a = [x for x in fam.assets if x.name == "SPY"][0]
    g, t, _, _ = a.sim(a.position(spec))
    return pd.Series(g - cost * t, index=a.times)


def window_perf(s, lo, hi):
    s = s[(s.index >= pd.Timestamp(lo)) & (s.index <= pd.Timestamp(hi))]
    p = rl.perf(s.values, 252)
    return {"cagr": p["cagr"], "sharpe": p["sharpe"], "mdd": p["mdd"], "n": p["n"]}


def replica_comparison(fam_etf, finalists):
    frames = {t: rd.get_etf(t) for t in ("SPY", "TLT", "GLD", "IEF")}
    btc = rd.get_crypto("BTCUSDT", "1d")
    rep = rl.replica_portfolio(frames, btc)
    rep_nobtc = rl.replica_portfolio(frames, None)
    cands = {"SPY 보유": ("bh",)} | {k: tuple(k.split("|")) for k in finalists}
    wins = {"dev": ("2005-01-01", DEV_END), "hold": (HOLD_START, "2100-01-01"), "all": ("2005-01-01", "2100-01-01")}
    out = {}
    for w, (lo, hi) in wins.items():
        out[w] = {"replica_with_btc_sleeve": window_perf(rep, lo, hi), "replica_no_sleeve": window_perf(rep_nobtc, lo, hi)}
        for name, spec in cands.items():
            out[w][f"SPY {name}"] = window_perf(spy_series(fam_etf, spec, COSTS["us"]), lo, hi)
    return out


def run_holdout(log=print):
    check_lock()
    if not DEV_RESULTS.exists():
        raise SystemExit("먼저 --dev 를 돌려 결선 후보를 확정해야 한다.")
    dev = json.loads(DEV_RESULTS.read_text(encoding="utf-8"))
    opened = open_holdout()
    log(f"봉인 구간 열림: {opened}")
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "holdout_opened": opened, "holdout_start": HOLD_START,
           "trials": dev["trials"], "families": {}}
    fams = {}
    for name, d in dev["families"].items():
        fam, kind = load_family(name)
        fams[name] = fam
        cost = COSTS[kind]
        fin, base = d["finalists"], d["baselines"]
        rows = []
        for f in fin + base:
            spec = tuple(d["variants"][f["key"]]["spec"])
            det = finalist_detail(fam, kind, spec, ["hold", "all"])
            hm = det["hold"]["by_cost"][f"{round(cost * 1e4)}bp"]
            rows.append({"key": f["key"], "why": f["why"], "is_baseline": f in base, "hold": det["hold"], "all": det["all"],
                         "dev": d["dev_detail"][f["key"]]["dev"], "hold_alpha_t": hm["alpha_t"], "hold_alpha_p": hm["alpha_p"],
                         "hold_alpha": hm["alpha_alpha"], "hold_beta": hm["alpha_beta"]})
        fin_rows = [r for r in rows if not r["is_baseline"]]
        adj = rl.holm([r["hold_alpha_p"] for r in fin_rows])
        for r, a in zip(fin_rows, adj):
            r["hold_holm_p"] = a
            v = d["variants"][r["key"]]
            devm = r["dev"]["by_cost"][f"{round(cost * 1e4)}bp"]
            r["survives"] = bool(v.get("holm_p", 1) < 0.05 and v["alpha_alpha"] > 0 and (devm.get("trades") or 0) >= 30
                                 and r["hold_alpha"] > 0 and a < 0.05)
            hmm = r["hold"]["by_cost"][f"{round(cost * 1e4)}bp"]
            r["reduces_losses"] = bool(hmm["mdd"] - hmm["bh_mdd"] >= 0.10)
        res["families"][name] = {"rows": rows, "primary_cost_bp": cost * 1e4}
        log(f"[{name}] 봉인 평가 끝  생존 {[r['key'] for r in fin_rows if r['survives']]}")
    etf_fin = [f["key"] for f in dev["families"]["us_etf"]["finalists"]]
    res["spy_vs_replica"] = replica_comparison(fams["us_etf"], etf_fin)
    RESULTS.write_text(json.dumps(clean(res | {"dev": {k: {x: v[x] for x in ("assets", "first_date", "bars_per_year", "bh_dev", "n_significant_holm", "min_holm_p", "diagnostics")}
                                                      for k, v in dev["families"].items()}}), ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"저장: {RESULTS.name}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args()
    if a.dev:
        run_dev()
    elif a.holdout:
        run_holdout()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
