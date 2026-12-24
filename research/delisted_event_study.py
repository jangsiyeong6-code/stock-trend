"""상장폐지 전 6·3·1개월: 공매도·내부자 거래·기관 보유는 어땠나? (사건 연구, 규칙 기반, AI 호출 없음)

폐지된 회사(data/delisted_*.csv.gz, collect_delisted_b.py)를 '실패'(파산·상장 요건 미달·사유 불명)와 '인수합병'으로 나누고,
폐지일 D 의 182·91·30일 전(t)마다 그 시점에 **알 수 있던** 값만으로 일곱 가지 지표를 계산해, 같은 날짜(t)에 살아 있던
**비슷한 생존 종목 5개**(같은 업종, 규모가 가장 가까운)의 평균과 비교한다. 사건마다 (사건 - 짝 평균) 차이를 구해 평균과 95% 신뢰구간(부트스트랩)을 낸다.
지표: 공매도 잔고 비율(%), days-to-cover, 최근 4주 공매도 거래량 비율, 13주 내부자 순매수액/시가총액(bp), 13주 안 군집 매수(0/1),
      13F 보유 기관 수 전 분기 대비 변화율, 1년 전 대비 변화율.
비교 수 = 2 집단 x 3 시점 x 7 지표 = 42 를 전부 세고 본페로니 보정 p 도 낸다.
규모: 폐지 회사 = 폐지 직전 공개 유통 시가총액(SEC 표지), 생존 종목 = 그때 발행주식수 x 그 주 종가 (둘은 같은 값이 아니라 어림).
업종: 폐지 회사 = SEC SIC 코드를 규칙으로 야후 업종 11개에 옮김(sic_to_sector), 생존 종목 = data/ticker_profiles.csv.

    python research/delisted_event_study.py     # 결과: research/results_delisted_event_study.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import collect_delisted_b as cd  # noqa: E402
import collect_short_insider_13f as cs  # noqa: E402

DATA = ROOT / "data"
OUT = HERE / "results_delisted_event_study.json"
OFFSETS = {"6개월 전": 182, "3개월 전": 91, "1개월 전": 30}
FEATURES = ["si_pct", "dtc", "sv_ratio", "ins_net_bp", "ins_cluster", "inst_chg_q", "inst_chg_y"]
LABEL = {"si_pct": "공매도 잔고/발행주식수(%)", "dtc": "days-to-cover(일)", "sv_ratio": "4주 공매도 거래량 비율", "ins_net_bp": "13주 내부자 순매수/시가총액(bp)",
         "ins_cluster": "13주 안 군집 매수(비율)", "inst_chg_q": "13F 보유 기관 수, 전 분기 대비", "inst_chg_y": "13F 보유 기관 수, 1년 전 대비"}
K_CONTROLS, CAP_RATIO, MIN_CONTROLS = 5, 3.0, 3
N_BOOT, SEED = 10000, 0
SI_MAX, INS_CLIP = 100.0, 500.0                     # 발행주식수 오류로 공매도 비율이 100% 를 넘는 값은 버리고, 내부자 순매수(bp)는 ±500 으로 자른다


def sic_to_sector(sic):
    """SEC SIC 코드(4자리) -> 야후 업종 11개 (규칙 기반 어림)."""
    try:
        s = int(str(sic)[:4])
    except (TypeError, ValueError):
        return "Industrials"
    if s in (1311, 1381, 1382, 1389, 2911, 2990, 4610, 5171, 5172, 1389) or 2900 <= s < 3000:
        return "Energy"
    if 1000 <= s < 1500 or 2600 <= s < 2700 or 2800 <= s < 2830 or 2860 <= s < 2900 or 3200 <= s < 3400 or 2400 <= s < 2500:
        return "Basic Materials"
    if 1500 <= s < 1800 or 3400 <= s < 3600 and not 3570 <= s < 3580 or 4000 <= s < 4800 or 5000 <= s < 5200 and s != 5122 or 7300 <= s < 7370 or s >= 8700:
        return "Industrials"
    if 2000 <= s < 2200 or 5400 <= s < 5500 or s in (5140, 5150, 5160, 5180, 5190):
        return "Consumer Defensive"
    if 2830 <= s < 2860 or s in (5122, 5047) or 3840 <= s < 3860 or 8000 <= s < 8100 or s in (3826, 3829, 8071):
        return "Healthcare"
    if 3570 <= s < 3580 or 3660 <= s < 3700 or 3670 <= s < 3680 or 3820 <= s < 3830 or 7370 <= s < 7380 or s in (3559, 3661, 3663, 3669, 3674, 3690):
        return "Technology"
    if 3600 <= s < 3700:
        return "Technology"
    if 4800 <= s < 4900 or 2700 <= s < 2800 or 7800 <= s < 8000:
        return "Communication Services"
    if 4900 <= s < 5000:
        return "Utilities"
    if 6500 <= s < 6800:
        return "Real Estate"
    if 6000 <= s < 6500:
        return "Financial Services"
    return "Consumer Cyclical"


def boot_ci(x, n_boot=N_BOOT, seed=SEED):
    """평균과 95% 부트스트랩 신뢰구간, 두 쪽 p(평균이 0 인 쪽으로 옮긴 분포에서)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return {"n": int(len(x)), "평균": float(np.mean(x)) if len(x) else None, "CI95": None, "p": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    means = x[idx].mean(axis=1)
    m = float(x.mean())
    p = float(min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean())))
    p = max(p, 1.0 / n_boot)
    return {"n": int(len(x)), "평균": m, "CI95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))], "p": p}


class Book:
    """생존 종목 + 폐지 종목 표를 키(S:티커 / D:cik)로 묶어 두고 어느 시점 t 의 지표를 계산한다."""

    def __init__(self):
        rd = cs.read_yearly
        d = lambda n, **k: pd.read_csv(DATA / n, **k)  # noqa: E731
        si = rd("short_interest", parse_dates=["settle", "avail"])
        si["key"] = "S:" + si["ticker"]
        dsi = d("delisted_short_interest.csv.gz", parse_dates=["settle", "avail"])
        dsi["key"] = "D:" + dsi["cik"].astype(str)
        self.si = pd.concat([si, dsi], ignore_index=True)[["key", "avail", "short", "dtc", "shares_out"]].dropna(subset=["short"])
        sv = rd("short_volume_weekly", parse_dates=["week"])
        sv["key"] = "S:" + sv["ticker"]
        dsv = d("delisted_short_volume_weekly.csv.gz", parse_dates=["week"])
        dsv["key"] = "D:" + dsv["cik"].astype(str)
        self.sv = pd.concat([sv, dsv], ignore_index=True)[["key", "week", "short_ratio", "total_k"]]
        ins = d("insider_weekly.csv.gz", parse_dates=["week"])
        ins["key"] = "S:" + ins["ticker"]
        dins = d("delisted_insider_weekly.csv.gz", parse_dates=["week"])
        dins["key"] = "D:" + dins["cik"].astype(str)
        self.ins = pd.concat([ins, dins], ignore_index=True)[["key", "week", "net_value", "cluster"]]
        self.ins_end = ins["week"].max() + pd.Timedelta(days=28)
        q = d("inst13f_quarterly.csv.gz", parse_dates=["period", "avail"])
        q["key"] = "S:" + q["ticker"]
        dq = d("delisted_inst13f_quarterly.csv.gz", parse_dates=["period", "avail"])
        dq["key"] = "D:" + dq["cik"].astype(str)
        self.q = pd.concat([q, dq], ignore_index=True)[["key", "period", "avail", "holders"]]
        self.shares = d("shares_outstanding.csv.gz", parse_dates=["avail"])[["ticker", "avail", "shares"]]
        self.g = {n: {k: v.sort_values(v.columns[1]) for k, v in getattr(self, n).groupby("key")} for n in ("si", "sv", "ins", "q")}
        w = d("weekly_prices.csv.gz", usecols=["symbol", "session", "close"], dtype={"symbol": str}, parse_dates=["session"])
        w["week"] = w["session"].dt.to_period("W-SAT").dt.start_time
        self.close = w.pivot_table(index="week", columns="symbol", values="close", aggfunc="last").sort_index()
        prof = d("ticker_profiles.csv", dtype=str)
        self.sector = dict(zip(prof["symbol"], prof["sector"]))
        self.first_price = w.groupby("symbol")["session"].min()

    def cap_survivors(self, t):
        """t 시점 생존 종목 시가총액 = 그때 알던 발행주식수 x 그 주 종가."""
        row = self.close.loc[:t].iloc[-1] if len(self.close.loc[:t]) else None
        if row is None or (t - self.close.loc[:t].index[-1]).days > 10:
            return pd.Series(dtype=float)
        sh = self.shares[(self.shares["avail"] <= t) & (self.shares["avail"] > t - pd.Timedelta(days=550))].sort_values("avail").groupby("ticker")["shares"].last()
        cap = (row.dropna() * sh.reindex(row.dropna().index)).dropna()
        return cap[cap > 0]

    def features(self, key, t, cap):
        out = dict.fromkeys(FEATURES, np.nan)
        s = self.g["si"].get(key)
        if s is not None:
            s = s[(s["avail"] <= t) & (s["avail"] > t - pd.Timedelta(days=40))]
            if len(s):
                r = s.iloc[-1]
                out["dtc"] = r["dtc"]
                if r["shares_out"] and r["shares_out"] > 0:
                    v = r["short"] / r["shares_out"] * 100
                    out["si_pct"] = v if v <= SI_MAX else np.nan
        v = self.g["sv"].get(key)
        if v is not None:
            v = v[(v["week"] + pd.Timedelta(days=6) <= t)].tail(4)
            v = v[v["week"] > t - pd.Timedelta(days=35)]
            if len(v) >= 2 and v["total_k"].sum() > 0:
                out["sv_ratio"] = float((v["short_ratio"] * v["total_k"]).sum() / v["total_k"].sum())
        if t <= self.ins_end or key.startswith("D:"):
            i = self.g["ins"].get(key)
            if i is not None:
                i = i[(i["week"] + pd.Timedelta(days=6) <= t) & (i["week"] > t - pd.Timedelta(days=91))]
            net, cl = (float(i["net_value"].sum()), float(i["cluster"].max())) if i is not None and len(i) else (0.0, 0.0)
            out["ins_cluster"] = cl
            if cap and cap > 0:
                out["ins_net_bp"] = float(np.clip(net / cap * 1e4, -INS_CLIP, INS_CLIP))
        q = self.g["q"].get(key)
        if q is not None:
            q = q[q["avail"] <= t]
            if len(q):
                cur = q.iloc[-1]
                if t - cur["avail"] <= pd.Timedelta(days=200):
                    for col, lo, hi in (("inst_chg_q", 80, 100), ("inst_chg_y", 350, 380)):
                        prev = q[(cur["period"] - q["period"]).dt.days.between(lo, hi)]
                        if len(prev) and prev.iloc[-1]["holders"] > 0:
                            out[col] = cur["holders"] / prev.iloc[-1]["holders"] - 1
        return out


def run(path=OUT):
    ev = cd.load_events()
    ev["sector"] = ev["sic"].map(sic_to_sector)
    book = Book()
    alive = [s for s in book.close.columns if s in book.sector]
    rows = []
    for _, e in ev.iterrows():
        for lab, days in OFFSETS.items():
            t = e["delist_date"] - pd.Timedelta(days=days)
            if t < pd.Timestamp("2018-09-01"):                          # FINRA 일별 거래량 이력 시작 전
                continue
            cap_s = book.cap_survivors(t)
            cap_s = cap_s[[s for s in cap_s.index if book.sector.get(s) == e["sector"] and book.first_price.get(s, t) < t - pd.Timedelta(days=380)]]
            cap_e = float(e["float_usd"]) if pd.notna(e["float_usd"]) and e["float_usd"] > 0 else np.nan
            ctrl = []
            if np.isfinite(cap_e) and len(cap_s):
                near = (np.log(cap_s) - np.log(cap_e)).abs().sort_values()
                near = near[near <= np.log(CAP_RATIO)].head(K_CONTROLS)
                ctrl = list(near.index)
            fe = book.features(f"D:{e['cik']}", t, cap_e)
            fc = [book.features("S:" + c_, t, cap_s[c_]) for c_ in ctrl] if len(ctrl) >= MIN_CONTROLS else []
            for f in FEATURES:
                cv = [x[f] for x in fc if np.isfinite(x[f])]
                rows.append({"cik": int(e["cik"]), "group": e["outcome"], "when": lab, "feature": f, "event": fe[f],
                             "control": float(np.mean(cv)) if cv and len(fc) >= MIN_CONTROLS else np.nan, "n_ctrl": len(cv)})
    R = pd.DataFrame(rows)
    results, n_cmp = [], 0
    for (g, w, f), x in R.groupby(["group", "when", "feature"]):
        both = x.dropna(subset=["event", "control"])
        st = boot_ci((both["event"] - both["control"]).to_numpy())
        n_cmp += 1
        results.append({"집단": g, "시점": w, "지표": f, "지표 설명": LABEL[f], "사건 수(전체)": int(x["cik"].nunique()), "짝 맺은 사건 수": st["n"],
                        "폐지 회사 평균": float(both["event"].mean()) if len(both) else None, "비슷한 생존 종목 평균": float(both["control"].mean()) if len(both) else None,
                        "차이(폐지-생존) 평균": st["평균"], "차이 95% 신뢰구간": st["CI95"], "p(부트스트랩, 두 쪽)": st["p"]})
    for r in results:
        r["p 본페로니"] = None if r["p(부트스트랩, 두 쪽)"] is None else min(1.0, r["p(부트스트랩, 두 쪽)"] * n_cmp)
    cov = (R.dropna(subset=["event"]).groupby(["group", "when", "feature"])["cik"].nunique().unstack("feature").fillna(0).astype(int))
    out = {"설명": __doc__.split("\n")[0], "비교 수": n_cmp, "본페로니 기준 p": 0.05 / max(n_cmp, 1), "짝 수(생존 종목)": K_CONTROLS,
           "사건 수": ev["outcome"].value_counts().to_dict(), "지표가 있는 사건 수": {f"{a}|{b}": r.to_dict() for (a, b), r in cov.iterrows()}, "결과": results}
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    out = run()
    for r in out["결과"]:
        if r["짝 맺은 사건 수"]:
            print(f"{r['집단']:8s} {r['시점']} {r['지표']:11s} n={r['짝 맺은 사건 수']:4d} 폐지 {r['폐지 회사 평균']:.3f} 생존 {r['비슷한 생존 종목 평균']:.3f} 차이 {r['차이(폐지-생존) 평균']:+.3f} "
                  f"CI {r['차이 95% 신뢰구간'][0]:+.3f}~{r['차이 95% 신뢰구간'][1]:+.3f} p {r['p(부트스트랩, 두 쪽)']:.3f}")
