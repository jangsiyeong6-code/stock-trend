"""앞으로 쓰는 예측 장부: 이번 주 사이트가 보여 주는 값을 종목별로 한 줄씩 덧붙여 둔다 (규칙 기반, AI/LLM 호출 없음).

    python prediction_ledger.py            # 최신 주간 가격 날짜(as_of)의 예측을 data/prediction_ledger/<연도>.csv.gz 에 덧붙인다
    python prediction_ledger.py --dry      # 아무것도 쓰지 않고 몇 줄이 붙을지만 보여 준다

기록 내용 (종목 x 날짜 한 줄): 그때 쓴 가격, 큰 하락 확률(12주 -20%, 6개월 -20%), 상장폐지(실패) 위험 등급, 앞으로 1개월·6개월·1년 가격 범위(50%·80%).
원칙: 덧붙이기만 한다. 같은 as_of 가 이미 장부에 있으면 아무것도 안 하고 (다시 돌려도 안전), 과거 줄은 절대 고치지 않는다 (gzip 조각을 뒤에 이어 붙인다).
결과 확인은 check_prediction_ledger.py. 설명: docs/PREDICTION_LEDGER.md
"""
import argparse
import gzip
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LEDGER_DIR = DATA / "prediction_ledger"
PRICES = DATA / "weekly_prices.csv.gz"
FAILURE = DATA / "failure_risk.csv"
RANGES = DATA / "price_ranges.csv"
DROP_HORIZONS = {12: "p12", 26: "p26"}
RANGE_HORIZONS = ("1m", "6m", "1y")
RANGE_COLS = [f"{h}_{lv}_{e}" for h in RANGE_HORIZONS for lv in (50, 80) for e in ("lo", "hi")]
COLUMNS = (["as_of", "symbol", "price", "p12", "p26", "drop_variant", "drop_built", "fr_band", "fr_score", "fr_asof", "pr_asof", "pr_base"]
           + ["pr_" + c for c in RANGE_COLS])


def ledger_files():
    return sorted(LEDGER_DIR.glob("*.csv.gz")) if LEDGER_DIR.exists() else []


def read_ledger(files=None):
    parts = [pd.read_csv(f, dtype={"symbol": str}) for f in (files if files is not None else ledger_files())]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def latest_session(prices):
    return pd.Timestamp(prices["session"].max())


def load_prices():
    return pd.read_csv(PRICES, usecols=["symbol", "session", "close"], dtype={"symbol": str}, parse_dates=["session"])


def drop_columns(prices, as_of, model, credit="fetch"):
    """사이트와 같은 계산(drop_model.predict_for)을 주간 가격으로 모든 종목에 한다. 시장 자료를 못 받으면 빈 표(그 주는 확률 칸이 빈다)."""
    import drop_model as dm
    out = {}
    try:
        px = dm.fetch_prices(["SPY", "^VIX"], years=3)
        spy, vix = px["SPY"], px["^VIX"]
        spy, vix = spy[spy.index <= as_of + pd.Timedelta(days=1)], vix[vix.index <= as_of + pd.Timedelta(days=1)]
        credit_d = dm.fetch_credit() if isinstance(credit, str) else credit
        market = dm.market_features(spy, vix, credit_d).iloc[-1]
    except Exception as exc:                                        # noqa: BLE001 - 네트워크 실패는 확률 칸만 비운다
        print(f"큰 하락 확률 건너뜀 (시장 자료): {type(exc).__name__}: {str(exc)[:120]}")
        return out
    for sym, g in prices.groupby("symbol"):
        s = g.set_index("session")["close"].dropna()
        if len(s) < dm.MIN_WEEKS or s.index.max() < as_of - pd.Timedelta(days=6):
            continue
        try:
            sf = dm.stock_features(s, spy).iloc[-1]
            mk = {c: float(market[c]) for c in dm.MARKET_FEATURES_NO_CREDIT}
            mk["credit"] = float(market["credit"]) if "credit" in market.index and np.isfinite(market["credit"]) else None
            st = {c: float(sf[c]) for c in dm.STOCK_FEATURES}
            if not all(np.isfinite(list(mk[c] for c in dm.MARKET_FEATURES_NO_CREDIT) + list(st.values()))):
                continue
            pr = dm.drop_probabilities(model, mk, st)
        except Exception:                                           # noqa: BLE001
            continue
        out[sym] = {"p12": pr[12]["p"], "p26": pr[26]["p"], "drop_variant": pr[12]["variant"]}
    return out


def build_rows(prices, as_of, model, credit="fetch", drops=None):
    last = prices[prices["session"] >= as_of - pd.Timedelta(days=6)].sort_values("session").groupby("symbol")["close"].last()
    rows = pd.DataFrame({"as_of": as_of.strftime("%Y-%m-%d"), "symbol": last.index, "price": last.round(4).to_numpy()})
    drops = drop_columns(prices, as_of, model, credit) if drops is None else drops
    d = pd.DataFrame.from_dict(drops, orient="index") if drops else pd.DataFrame(columns=["p12", "p26", "drop_variant"])
    rows = rows.merge(d.rename_axis("symbol").reset_index(), on="symbol", how="left")
    rows["drop_built"] = model.get("built", "")
    if FAILURE.exists():
        f = pd.read_csv(FAILURE, dtype={"symbol": str})
        f = f[f["status"] == "ok"][["symbol", "band", "score", "as_of"]].rename(columns={"band": "fr_band", "score": "fr_score", "as_of": "fr_asof"})
        rows = rows.merge(f, on="symbol", how="left")
    if RANGES.exists():
        r = pd.read_csv(RANGES, dtype={"symbol": str})
        r = r[r["status"] == "ok"]
        r = r[["symbol", "as_of", "base_price"] + RANGE_COLS].rename(columns={"as_of": "pr_asof", "base_price": "pr_base", **{c: "pr_" + c for c in RANGE_COLS}})
        rows = rows.merge(r, on="symbol", how="left")
    for c in COLUMNS:
        if c not in rows.columns:
            rows[c] = np.nan
    rows["p12"], rows["p26"] = rows["p12"].round(5), rows["p26"].round(5)
    return rows[COLUMNS].sort_values("symbol").reset_index(drop=True)


def append_rows(rows, as_of):
    """해당 연도 파일 끝에 gzip 조각으로 이어 붙인다 (기존 바이트는 건드리지 않는다)."""
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    path = LEDGER_DIR / f"{as_of.year}.csv.gz"
    buf = io.StringIO()
    rows.to_csv(buf, index=False, header=not path.exists(), lineterminator="\n")
    with open(path, "ab") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    return path


def run(dry=False, credit="fetch", drops=None):
    prices = load_prices()
    as_of = latest_session(prices)
    have = read_ledger()
    if len(have) and as_of.strftime("%Y-%m-%d") in set(have["as_of"].astype(str)):
        return {"status": "skipped", "detail": f"{as_of:%Y-%m-%d} 는 이미 장부에 있음 (새 주가 없음)", "as_of": f"{as_of:%Y-%m-%d}", "rows": 0}
    import drop_model as dm
    rows = build_rows(prices, as_of, dm.load_model(), credit, drops)
    if dry:
        return {"status": "ok", "detail": "dry: 쓰지 않음", "as_of": f"{as_of:%Y-%m-%d}", "rows": len(rows)}
    path = append_rows(rows, as_of)
    return {"status": "ok", "as_of": f"{as_of:%Y-%m-%d}", "rows": len(rows), "file": str(path.relative_to(ROOT)),
            "with_drop": int(rows["p12"].notna().sum()), "with_band": int(rows["fr_band"].notna().sum()), "with_ranges": int(rows["pr_base"].notna().sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    res = run(a.dry)
    print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
