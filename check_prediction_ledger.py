"""예측 장부(data/prediction_ledger/)의 지난 예측 가운데 기간이 끝난 것을 실제 결과와 견주어 짧은 요약을 쓴다 (규칙 기반, AI/LLM 호출 없음).

    python check_prediction_ledger.py        # data/prediction_ledger_summary.json 과 .txt 를 다시 쓴다 (장부는 읽기만 한다)

견주는 것:
  큰 하락 확률 (12주·6개월, 그 기간 안에 -20% 넘게 한 번이라도 빠졌나): 예측 확률 칸(구간)마다 평균 예측 vs 실제 비율
  상장폐지(실패) 위험 등급: 1년 안에 파산·상장 요건 미달로 폐지된 실제 비율 (인수합병은 실패가 아님, 사유 불명 폐지는 불확실이라 뺌)
  가격 범위 (1개월·6개월·1년, 50%·80%): 실제 가격이 범위 안에 들어간 비율
기간이 끝나지 않았으면 대기 건수와 첫 결과가 나오는 날만 말한다. 자료가 끊긴 종목은 상장폐지 사건표(data/delisted_events.csv, delisted_data.py 가 만듦)로 이어서 본다:
폐지일까지 가격이 있으면 쓰고, 없으면 연구와 같은 마지막 수익 규칙(파산 -70%, 요건 미달·사유 불명 -30%, 인수합병 0%)을 마지막 가격에 적용한다.
결과를 알 수 없는 건(자료 끊김 + 폐지 사건 없음)은 '확인 불가'로 따로 센다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import prediction_ledger as pl

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EVENTS = DATA / "delisted_events.csv"
DELISTED_PRICES = DATA / "delisted_weekly.csv.gz"
OUT_JSON = DATA / "prediction_ledger_summary.json"
OUT_TXT = DATA / "prediction_ledger_summary.txt"
TERMINAL = {"파산": -0.70, "상장 요건 미달·자진": -0.30, "기타(사유 불명)": -0.30, "인수합병": 0.0}
STRICT = {"파산", "상장 요건 미달·자진"}
HORIZON_WEEKS = {"1m": 4, "12w": 12, "6m": 26, "1y": 52}
HORIZON_NAME = {"1m": "1개월", "12w": "12주", "6m": "6개월", "1y": "1년"}
DROP_CUT = -0.20
BUCKETS = [(0.0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 1.01)]
BANDS = ["매우 높음", "높음", "보통", "낮음"]
RANGE_HORIZONS = {"1m": "1m", "6m": "6m", "1y": "1y"}


def week_start(x):
    return pd.DatetimeIndex(pd.to_datetime(x)).to_period("W-SAT").start_time


def load_world():
    """(주 x 종목 종가 표, 폐지 사건 표, 마지막 가격 날짜). 살아 있는 종목 가격이 우선, 없는 이름은 폐지 종목 가격으로 채운다."""
    w = pl.load_prices()
    data_end = pd.Timestamp(w["session"].max())
    w["week"] = week_start(w["session"])
    close = w.pivot_table(index="week", columns="symbol", values="close", aggfunc="last").sort_index()
    if DELISTED_PRICES.exists():
        d = pd.read_csv(DELISTED_PRICES, dtype={"symbol": str}, parse_dates=["week"])
        d["week"] = week_start(d["week"])
        dc = d.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
        dc = dc[[c for c in dc.columns if c not in close.columns]]
        close = close.join(dc, how="outer").sort_index()
    ev = pd.read_csv(EVENTS, dtype={"ticker": str}, parse_dates=["delist_date"]) if EVENTS.exists() else pd.DataFrame(columns=["ticker", "delist_date", "reason"])
    ev = ev.dropna(subset=["ticker", "delist_date"])
    ev = ev[~ev["still_listed"].fillna(False).astype(bool)] if "still_listed" in ev.columns else ev
    return close, ev, data_end


def events_by_symbol(ev):
    out = {}
    for r in ev.sort_values("delist_date").itertuples():
        out.setdefault(str(r.ticker).upper(), []).append((pd.Timestamp(r.delist_date), r.reason))
    return out


def path_after(close, sym, t0, weeks, evs):
    """t0 주 뒤 weeks 주까지의 가격 열 (길이 weeks, 끝까지 모르면 None) 과 폐지 사건 (없으면 None).
    자료가 끊겼고 그 창 안에 폐지 사건이 있으면 마지막 가격에 마지막 수익 규칙을 붙여 폐지 주에 놓는다."""
    idx = pd.date_range(t0 + pd.Timedelta(weeks=1), periods=weeks, freq="7D")
    s = close[sym] if sym in close.columns else pd.Series(dtype=float)
    p = s.reindex(idx)
    end = idx[-1]
    ev = next(((d, r) for d, r in evs.get(sym.upper(), []) if t0 < d <= end + pd.Timedelta(days=6)), None)
    if p.iloc[-1] == p.iloc[-1]:
        return p.to_numpy(float), ev
    if ev is None:
        return None, None
    d, reason = ev
    dw = week_start([d])[0]
    known = s.dropna()
    known = known[(known.index > t0) & (known.index <= end)]
    last = float(known.iloc[-1]) if len(known) else None
    if last is None:
        base = s[:t0].dropna()
        last = float(base.iloc[-1]) if len(base) else None
    if last is None:
        return None, ev
    p = p.copy()
    last_known_week = known.index.max() if len(known) else t0
    gap = p.index[(p.index > last_known_week)]
    p.loc[gap] = last
    p.loc[p.index >= min(dw, end)] = last * (1 + TERMINAL.get(reason, TERMINAL["기타(사유 불명)"]))
    return p.to_numpy(float), ev


def evaluate(ledger, close, ev, data_end):
    """장부 줄마다, 기간이 끝난 것에 대해 결과 열을 만든다. 반환: dict(horizon -> DataFrame)."""
    evs = events_by_symbol(ev)
    res = {}
    for key, weeks in HORIZON_WEEKS.items():
        rows = []
        for r in ledger.itertuples():
            t0 = week_start([r.as_of])[0]
            if pd.Timestamp(r.as_of) + pd.Timedelta(weeks=weeks) > data_end + pd.Timedelta(days=6):
                continue
            rows.append((r, t0))
        out = []
        for r, t0 in rows:
            path, evt = path_after(close, r.symbol, t0, weeks, evs)
            if key == "1y":
                end_day = pd.Timestamp(r.as_of) + pd.Timedelta(days=365)
                hit = [(d, why) for d, why in evs.get(str(r.symbol).upper(), []) if pd.Timestamp(r.as_of) < d <= end_day]
                if not hit:
                    fail = 0.0
                else:
                    why = hit[0][1]
                    fail = 1.0 if why in STRICT else (np.nan if why == "기타(사유 불명)" else 0.0)
            else:
                fail = np.nan
            out.append({"as_of": r.as_of, "symbol": r.symbol, "path": path, "fail": fail, "ledger": r})
        res[key] = out
    return res


def bucket_label(lo, hi):
    return f"{lo * 100:.0f}–{min(hi, 1.0) * 100:.0f}%"


def summarize_drop(items, col):
    pred, act = [], []
    unknown = 0
    for it in items:
        p = getattr(it["ledger"], col)
        if p != p:
            continue
        path = it["path"]
        if path is None:
            unknown += 1
            continue
        p0 = float(it["ledger"].price)
        fin = path[np.isfinite(path)]
        pred.append(float(p))
        act.append(1.0 if len(fin) and fin.min() / p0 - 1 <= DROP_CUT else 0.0)
    pred, act = np.array(pred), np.array(act)
    buckets = []
    for lo, hi in BUCKETS:
        m = (pred >= lo) & (pred < hi)
        if m.any():
            buckets.append({"bucket": bucket_label(lo, hi), "n": int(m.sum()), "predicted": round(float(pred[m].mean()), 4), "actual": round(float(act[m].mean()), 4)})
    return {"n": int(len(pred)), "unknown": unknown, "predicted": round(float(pred.mean()), 4) if len(pred) else None,
            "actual": round(float(act.mean()), 4) if len(act) else None, "buckets": buckets}


def summarize_bands(items):
    out = {}
    for b in BANDS:
        vals = [it["fail"] for it in items if it["ledger"].fr_band == b]
        known = [v for v in vals if v == v]
        out[b] = {"n": len(known), "failed": int(sum(known)), "rate": round(sum(known) / len(known), 4) if known else None, "uncertain_excluded": len(vals) - len(known)}
    return out


def summarize_ranges(items, rkey):
    res = {}
    for lv in (50, 80):
        inside, unknown, n = 0, 0, 0
        for it in items:
            r = it["ledger"]
            lo, hi, base = getattr(r, f"pr_{rkey}_{lv}_lo"), getattr(r, f"pr_{rkey}_{lv}_hi"), r.pr_base
            if lo != lo or hi != hi or base != base:
                continue
            if it["path"] is None or not np.isfinite(it["path"][-1]):
                unknown += 1
                continue
            ratio = it["path"][-1] / float(base)
            n += 1
            inside += int(lo <= ratio <= hi)
        res[str(lv)] = {"n": n, "inside": inside, "share": round(inside / n, 4) if n else None, "unknown": unknown}
    return res


def waiting_info(ledger, data_end):
    first = week_start([ledger["as_of"].min()])[0] if len(ledger) else None
    out = {}
    for key, weeks in HORIZON_WEEKS.items():
        ready = pd.to_datetime(ledger["as_of"]) + pd.Timedelta(weeks=weeks) <= data_end + pd.Timedelta(days=6)
        info = {"ready": int(ready.sum()), "waiting": int((~ready).sum())}
        if first is not None and info["ready"] == 0:
            info["first_results"] = (pd.Timestamp(ledger["as_of"].min()) + pd.Timedelta(weeks=weeks)).strftime("%Y-%m-%d")
        out[key] = info
    return out


def build_summary():
    ledger = pl.read_ledger()
    if ledger.empty:
        return {"ledger_rows": 0, "weeks": 0}, "예측 장부가 아직 비어 있습니다."
    close, ev, data_end = load_world()
    wait = waiting_info(ledger, data_end)
    summary = {"checked_through": data_end.strftime("%Y-%m-%d"), "ledger_rows": int(len(ledger)), "weeks": int(ledger["as_of"].nunique()),
               "first_as_of": str(ledger["as_of"].min()), "last_as_of": str(ledger["as_of"].max()), "horizons": wait}
    res = evaluate(ledger, close, ev, data_end)
    summary["drop"] = {k: summarize_drop(res[k], c) for k, c in (("12w", "p12"), ("6m", "p26")) if res[k]}
    summary["failure_bands_1y"] = summarize_bands(res["1y"]) if res["1y"] else None
    summary["ranges"] = {k: summarize_ranges(res[k], k) for k in ("1m", "6m", "1y") if res[k]}
    return summary, render_text(summary)


def render_text(s):
    L = [f"예측 장부 확인 (가격 자료 {s['checked_through']}까지): 기록 {s['ledger_rows']:,}줄, {s['weeks']}주 분 ({s['first_as_of']} – {s['last_as_of']})"]
    wait = s["horizons"]
    if all(w["ready"] == 0 for w in wait.values()):
        first = min(w["first_results"] for w in wait.values())
        L.append(f"아직 기간이 끝난 예측이 없습니다. 대기 중 {s['ledger_rows']:,}건. 첫 결과(1개월 범위)는 {first} 이후에 나옵니다.")
        for k, w in wait.items():
            L.append(f"  {HORIZON_NAME[k]} 뒤 결과: {w['first_results']} 이후")
        return "\n".join(L) + "\n"
    for k, w in wait.items():
        L.append(f"{HORIZON_NAME[k]}: 확인 가능 {w['ready']:,}건, 대기 {w['waiting']:,}건" + (f" (첫 결과 {w['first_results']} 이후)" if "first_results" in w else ""))
    for k, name in (("12w", "12주"), ("6m", "6개월")):
        d = s.get("drop", {}).get(k)
        if d:
            L.append(f"\n[{name} 안에 20% 넘게 하락] 예측 평균 {d['predicted'] * 100:.1f}% / 실제 {d['actual'] * 100:.1f}% ({d['n']:,}건, 확인 불가 {d['unknown']:,})")
            for b in d["buckets"]:
                L.append(f"  예측 {b['bucket']}: 평균 예측 {b['predicted'] * 100:.1f}% / 실제 {b['actual'] * 100:.1f}% ({b['n']:,}건)")
    fb = s.get("failure_bands_1y")
    if fb:
        L.append("\n[상장폐지(실패) 위험 등급, 1년 안 실제 실패 비율]")
        for b, v in fb.items():
            L.append(f"  {b}: " + (f"{v['rate'] * 100:.2f}% ({v['n']:,}건 중 {v['failed']})" if v["rate"] is not None else "건수 없음"))
    for k, d in s.get("ranges", {}).items():
        L.append(f"\n[{HORIZON_NAME[k]} 가격 범위] 50% 범위 안: " + (f"{d['50']['share'] * 100:.1f}% ({d['50']['n']:,}건)" if d["50"]["n"] else "없음")
                 + " / 80% 범위 안: " + (f"{d['80']['share'] * 100:.1f}% ({d['80']['n']:,}건)" if d["80"]["n"] else "없음"))
    return "\n".join(L) + "\n"


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    summary, text = build_summary()
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_TXT.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
