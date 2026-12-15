"""예측력 개선 실험 8차 — 시장 분위기 + 업종 분위기를 큰 하락 확률에 반영 (앱의 공식은 바꾸지 않는다).

기준선 = 7차 2단계 모델(시장이 크게 빠질 확률 x 종목 민감도, 2000년부터 학습).
이번에는 (1) 업종(ETF·업종 평균) 분위기 단계를 하나 더 끼운 3단계 모델, (2) 시장 분위기를 넓힌 1단계(시장 폭, 신저가-신고가,
등락, 분산, 위험선호), (3) 상호작용(약한 시장 x 약한 업종, 시장이 중립일 때만 업종 분위기)을 비교하고,
(4) 방향(SPY보다 더 오름)에도 같은 분위기 특성을 짧게 다시 확인한다.

규칙: 그 날짜 전에 결과가 끝난 행만으로 맞추고(해마다 그 해 시작 전에 끝난 주로 다시 맞춘 바깥 표본 확률을 학습 입력으로 사용),
시험은 2022 이후로만, 설정은 2022 전만으로 미리 정한 규칙(학습 마감 2010·2014·2018 점검의 연도별 ECE 평균 + 최악 연도)으로 고른다.
비교는 전부 센다(1~7차 846개 + 이번).

    python research/data_sources.py etf          # 업종 ETF (한 번, 캐시)
    python research/predict_experiments8.py [--out research/results8.json]
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import equity_history as eh  # noqa: E402
import predict_experiments as px  # noqa: E402
import predict_experiments3 as p3  # noqa: E402
import predict_experiments5 as p5  # noqa: E402
import predict_experiments6 as p6  # noqa: E402
import predict_experiments7 as p7  # noqa: E402

CACHE = HERE / "cache"
SPLIT = px.SPLIT
PRIOR_COMPARISONS = 846
HS = p7.HS
DROP = p7.DROP
R5 = p7.R5
TALLY = []
ORIGINS = (2010, 2014, 2018)
SECTOR_CUT = {1: -0.04, 4: -0.08, 12: -0.13, 26: -0.16}        # 업종 지수가 크게 빠졌다고 보는 기준 (미리 정함)
SECTOR_ETF = {"Technology": "XLK", "Financial Services": "XLF", "Energy": "XLE", "Healthcare": "XLV", "Industrials": "XLI",
              "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Utilities": "XLU", "Basic Materials": "XLB",
              "Real Estate": "XLRE", "Communication Services": "XLC"}
SEC_BASE = ["s_tr40", "s_r4", "s_r13", "s_r26", "s_dd52", "s_rv", "s_breadth", "s_low52", "s_disp", "s_rel13"]
MKT_BASE = p7.MKT_FEATS                                          # 7차 1단계 입력
MKT_MOOD = ["m_breadth", "m_nhnl", "m_ad4", "m_disp", "m_iwm", "m_cyc", "m_credchg", "ts9"]   # 넓힌 시장 분위기 (ts9 = VIX9D/VIX, 2011~)
MKT_MOOD_CORE = ["m_breadth", "m_nhnl", "m_ad4", "m_disp", "m_iwm", "m_cyc", "m_credchg"]


# ---------------------------------------------------------------- 자료: 업종·시장 분위기

def load_etf():
    with open(CACHE / "etf_long.pkl", "rb") as f:
        return pickle.load(f)


def sector_map():
    prof = eh.load_profiles()
    return {s: p.sector for s, p in prof.items() if p.sector in SECTOR_ETF}


def index_features(ix, members_ret, above, low52, spy_r13, prefix="s_"):
    """업종 지수(수준)와 구성 종목 통계로 만든 주간 업종 분위기. 전부 그 주 끝까지의 정보."""
    r = ix / ix.shift(1) - 1
    out = pd.DataFrame(index=ix.index)
    out[prefix + "tr40"] = ix / ix.rolling(40, min_periods=30).mean() - 1
    for k in (4, 13, 26):
        out[f"{prefix}r{k}"] = ix / ix.shift(k) - 1
    out[prefix + "dd52"] = ix / ix.rolling(52, min_periods=40).max() - 1
    out[prefix + "rv"] = np.log(r.rolling(13, min_periods=10).std().clip(lower=1e-4))
    out[prefix + "breadth"] = above
    out[prefix + "low52"] = low52
    out[prefix + "disp"] = np.log(members_ret.std(axis=1).rolling(4, min_periods=3).mean().clip(lower=1e-4))
    out[prefix + "rel13"] = out[prefix + "r13"] - spy_r13
    return out


def build_panel8(refresh=False):
    """(A8, sec, mk8, weeks). A8 = 7차 패널 + 업종·시장 분위기 + 업종 베타 + 초과수익(ex1, ex4).
    sec = (주, 업종) 표: 업종 분위기 특성과 업종 지수의 큰 하락 사건(s1·s4·s12·s26)."""
    f = CACHE / "panel8.pkl"
    if f.exists() and not refresh:
        with open(f, "rb") as fh:
            return pickle.load(fh)
    A, mk, weeks = p7.build_panel7()
    daily = p7.load_long()
    tick = [c for c in daily.columns if not c.startswith("^") and c != "SPY"]
    cw = p7.weekly_from_daily(daily[tick])
    spy = p7.weekly_from_daily(daily[["SPY"]])["SPY"].reindex(weeks)
    ret = (cw / cw.shift(1) - 1).reindex(weeks)
    cw = cw.reindex(weeks)
    etf = p7.weekly_from_daily(load_etf()).reindex(weeks)
    spy_r13 = spy / spy.shift(13) - 1
    valid40 = cw.rolling(40, min_periods=30).mean()
    above = (cw > valid40).astype(float).where(valid40.notna())
    hi52, lo52 = cw.rolling(52, min_periods=40).max(), cw.rolling(52, min_periods=40).min()
    at_low = (cw <= lo52).astype(float).where(lo52.notna())
    at_high = (cw >= hi52).astype(float).where(hi52.notna())
    # --- 시장 분위기
    mk8 = mk.copy()
    mk8["m_breadth"] = above.mean(axis=1)
    mk8["m_nhnl"] = at_high.mean(axis=1) - at_low.mean(axis=1)
    mk8["m_ad4"] = (ret > 0).astype(float).where(ret.notna()).mean(axis=1).rolling(4, min_periods=3).mean()
    mk8["m_disp"] = np.log(ret.std(axis=1).rolling(4, min_periods=3).mean().clip(lower=1e-4))
    iwm, xly, xlp = etf["IWM"], etf["XLY"], etf["XLP"]
    for name, num, den in (("m_iwm", iwm, spy), ("m_cyc", xly, xlp)):
        lr = np.log(num / den)
        mk8[name] = lr - lr.rolling(40, min_periods=30).mean()                # 위험선호: 비율이 40주 평균보다 위인가
    mk8["m_credchg"] = mk8["credit"] - mk8["credit"].shift(4)
    # --- 업종 분위기
    smap = sector_map()
    sec_of = pd.Series(smap)
    rows, sidx_ret = [], {}
    sec_names = list(SECTOR_ETF)
    idx_etf, idx_comp = {}, {}
    for sname, etf_t in SECTOR_ETF.items():
        members = [t for t in sec_of.index[sec_of == sname] if t in cw.columns]
        mret = ret[members]
        comp_r = mret.mean(axis=1)                                            # 구성 종목 동일가중 주간 수익
        etf_r = etf[etf_t] / etf[etf_t].shift(1) - 1
        spliced = etf_r.where(etf_r.notna(), comp_r)                          # ETF 가 없던 때는 구성 종목 평균으로 이어 붙임
        ix_e = (1 + spliced.fillna(0)).cumprod()
        ix_c = (1 + comp_r.fillna(0)).cumprod()
        idx_etf[sname], idx_comp[sname] = ix_e, ix_c
        sidx_ret[sname] = spliced
        feat = index_features(ix_e, mret, above[members].mean(axis=1), at_low[members].mean(axis=1), spy_r13)
        featc = index_features(ix_c, mret, above[members].mean(axis=1), at_low[members].mean(axis=1), spy_r13, prefix="c_")
        feat = feat.join(featc[["c_tr40", "c_r4", "c_r13", "c_r26", "c_dd52", "c_rv"]])
        feat["sector"] = sname
        feat.index.name = "week"
        rows.append(feat.reset_index())
    sec = pd.concat(rows, ignore_index=True)
    ie, ic = pd.DataFrame(idx_etf), pd.DataFrame(idx_comp)
    for h, cut in SECTOR_CUT.items():
        for tag, ix in (("s", ie), ("c", ic)):
            tf = p6.tail_flag(ix, h, cut).stack(future_stack=True).rename(f"{tag}{h}")
            tf.index.names = ["week", "sector"]
            sec = sec.merge(tf.reset_index(), on=["week", "sector"], how="left")
    # --- 종목의 업종 베타(52주) / 업종 대비 특이변동성
    beta_sec = pd.DataFrame(np.nan, index=weeks, columns=cw.columns)
    for sname in sec_names:
        members = [t for t in sec_of.index[sec_of == sname] if t in cw.columns]
        sr = sidx_ret[sname]
        var_s = sr.rolling(52, min_periods=40).var()
        beta_sec[members] = ret[members].rolling(52, min_periods=40).cov(sr).div(var_s, axis=0)
    key = pd.MultiIndex.from_frame(A[["week", "ticker"]])
    A["sector"] = A["ticker"].map(sec_of)
    A["beta_sec"] = beta_sec.stack(future_stack=True).reindex(key).to_numpy()
    for h in (1, 4):
        fr = cw.shift(-h) / cw - 1
        ex = fr.sub(spy.shift(-h) / spy - 1, axis=0)
        A[f"ex{h}"] = ex.stack(future_stack=True).reindex(key).to_numpy()
    A = A.merge(sec.drop(columns=[c for c in sec.columns if c[0] in "sc" and c[1:].isdigit()]), on=["week", "sector"], how="left")
    for c in MKT_MOOD:
        if c not in A:
            A[c] = A["week"].map(mk8[c])
    A = A[A["sector"].notna()].reset_index(drop=True)
    out = (A, sec, mk8, weeks)
    with open(f, "wb") as fh:
        pickle.dump(out, fh)
    return out


# ---------------------------------------------------------------- 모델: 시장 -> 업종 -> 종목

logit, sigmoid, jan1 = p7.logit, p7.sigmoid, p7.jan1


def psec_weekly(sec, mk_p, h, feats, cut, mode, event="s", lam=10.0, first_year=2005):
    """2단계(업종): '업종 지수가 h주 안에 크게(SECTOR_CUT) 빠질 확률'. 입력 = 업종 분위기 + logit(시장 확률) + 업종 더미.
    해마다 그 해 시작 전에 결과가 끝난 (주, 업종) 행으로 다시 맞춘 바깥 표본 값(mode 'roll'), 또는 cut 이후는 cut 에서 한 번(mode 'fixed')."""
    wk = pd.DatetimeIndex(sec["week"])
    lp = logit(sec["week"].map(mk_p).to_numpy(float))
    dummies = pd.get_dummies(sec["sector"]).to_numpy(float)[:, 1:]
    X = np.column_stack([sec[feats].to_numpy(float), lp, dummies])
    y = sec[f"{event}{h}"].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    ends = wk + pd.Timedelta(days=7 * h)
    out = np.full(len(sec), np.nan)
    for Y in range(first_year, 2027):
        fit_cut = cut if (mode == "fixed" and jan1(Y) >= cut) else jan1(Y)
        tr = np.asarray(ends < fit_cut) & ok & np.isfinite(y)
        sel = ok & np.asarray(wk.year == Y)
        if tr.sum() < 300 or not sel.any():
            continue
        m = px.fit_logit(X[tr], y[tr], lam=lam)
        out[sel] = px.predict_logit(m, X[sel])
    return pd.Series(out, index=pd.MultiIndex.from_frame(sec[["week", "sector"]]))


def row_vals(A, ser):
    return ser.reindex(pd.MultiIndex.from_frame(A[["week", "sector"]])).to_numpy(float)


def stock_X(A, h, cut, lp, ls=None, mood=None, sec_direct=False, inter=False, neutral=False):
    """종목 단계 입력. lp = logit(시장 확률), ls = logit(업종 확률). 상호작용의 기준(상위 1/3·하위 1/3)은 cut 전에 결과가 끝난 주만으로 정한다."""
    cols = [lp, A[R5].to_numpy(float), (A["beta"].to_numpy(float) * lp)[:, None], (A["ivol"].to_numpy(float) * lp)[:, None]]
    cols[0] = lp[:, None]
    if ls is not None:
        cols += [ls[:, None], (A["beta_sec"].clip(-3, 5).to_numpy(float) * ls)[:, None], (A["ivol"].to_numpy(float) * ls)[:, None]]
    if mood:
        cols.append(A[mood].to_numpy(float))
    if sec_direct:
        cols.append(A[SEC_BASE].to_numpy(float))
    if inter or neutral:
        tm = p7.train_mask(A, h, cut, jan1(2005))
        q = lambda v, a: np.nanquantile(v[tm], a)
        wm = (lp >= q(lp, 2 / 3)).astype(float)
        if inter:
            ws = (ls >= q(ls, 2 / 3)).astype(float) if ls is not None else np.zeros(len(A))
            cols.append(np.column_stack([wm, ws, wm * ws]))
        if neutral:
            nm = ((lp > q(lp, 1 / 3)) & (lp < q(lp, 2 / 3))).astype(float)
            cols.append(np.column_stack([nm * A["s_tr40"].to_numpy(float), nm * A["s_r13"].to_numpy(float), nm * A["s_dd52"].to_numpy(float)]))
    return np.column_stack(cols)


def run_variant(A, sec, mk8, h, cut, spec):
    """spec: dict(mkt=특성목록, mode='fixed'|'roll', sector=None|dict(feats, event), 나머지 stock_X 옵션)."""
    pm = p7.pmkt_weekly(mk8, h, spec["mkt"], cut, spec["mode"])
    lp = logit(A["week"].map(pm).to_numpy(float))
    ls = None
    if spec.get("sector"):
        ps = psec_weekly(sec, pm, h, spec["sector"]["feats"], cut, spec["mode"], spec["sector"].get("event", "s"))
        ls = logit(row_vals(A, ps))
    X = stock_X(A, h, cut, lp, ls, spec.get("mood"), spec.get("sec_direct", False), spec.get("inter", False), spec.get("neutral", False))
    return p7.fit_pred_X(A, h, cut, X, start=jan1(2005))


SEC_ETF = {"feats": SEC_BASE, "event": "s"}
SEC_COMP = {"feats": ["c_tr40", "c_r4", "c_r13", "c_r26", "c_dd52", "c_rv", "s_breadth", "s_low52", "s_disp", "s_rel13"], "event": "c"}
VARIANTS = {
    "7차 2단계(고정)": ("기준", dict(mkt=MKT_BASE, mode="fixed")),
    "7차 2단계(매년)": ("기준", dict(mkt=MKT_BASE, mode="roll")),
    "3단계: 시장+업종+종목": ("3단계", dict(mkt=MKT_BASE, mode="fixed", sector=SEC_ETF)),
    "3단계 (매년)": ("3단계", dict(mkt=MKT_BASE, mode="roll", sector=SEC_ETF)),
    "3단계, 업종 지수=구성종목 평균(ETF 없이)": ("3단계", dict(mkt=MKT_BASE, mode="fixed", sector=SEC_COMP)),
    "2단계 + 넓힌 시장 분위기를 1단계에": ("시장분위기", dict(mkt=MKT_BASE + MKT_MOOD_CORE, mode="fixed")),
    "2단계 + 넓힌 시장 분위기 (매년)": ("시장분위기", dict(mkt=MKT_BASE + MKT_MOOD_CORE, mode="roll")),
    "3단계 + 넓힌 시장 분위기": ("3단계+시장", dict(mkt=MKT_BASE + MKT_MOOD_CORE, mode="fixed", sector=SEC_ETF)),
    "3단계 + 넓힌 시장 분위기 (매년)": ("3단계+시장", dict(mkt=MKT_BASE + MKT_MOOD_CORE, mode="roll", sector=SEC_ETF)),
    "2단계 + 업종 분위기를 종목 모델에 직접(10개)": ("업종직접", dict(mkt=MKT_BASE, mode="fixed", sec_direct=True)),
    "2단계 + 업종·시장 분위기 직접": ("업종직접", dict(mkt=MKT_BASE, mode="fixed", sec_direct=True, mood=MKT_MOOD_CORE)),
    "3단계 + 약한 시장 x 약한 업종": ("상호작용", dict(mkt=MKT_BASE, mode="fixed", sector=SEC_ETF, inter=True)),
    "3단계 + 업종 추세는 시장이 중립일 때만": ("상호작용", dict(mkt=MKT_BASE, mode="fixed", sector=SEC_ETF, neutral=True)),
    "3단계 + 넓힌 시장 + 상호작용 둘 다": ("상호작용", dict(mkt=MKT_BASE + MKT_MOOD_CORE, mode="fixed", sector=SEC_ETF, inter=True, neutral=True)),
}


# ---------------------------------------------------------------- 한 목표 실행 (큰 하락)

BASELINE = "7차 2단계(고정)"
FIVE = "5차 모델(변동성+5개, 2018~ 학습)"


def origin_score(A, h, p, o, bp):
    cut, end = jan1(o), jan1(o + 4)
    sc = p7.phase_score(A, h, p, cut, end, bp, tuple(range(o, o + 4)), SPLIT)
    return sc["연도별 ECE 평균"] + sc["최악 연도 ECE"], sc


def run_target(A, sec, mk8, h):
    ycol = f"drop{h}"
    test_cut, test_end, years = SPLIT, jan1(2027), (2022, 2023, 2024, 2025, 2026)
    bp_test = p7.base_rate_p(A, h, test_cut, len(A))
    P, orig = {}, {}
    for name, (fam, spec) in VARIANTS.items():
        P[name] = (fam, run_variant(A, sec, mk8, h, test_cut, spec))
        orig[name] = []
        for o in ORIGINS:
            bpo = p7.base_rate_p(A, h, jan1(o), len(A))
            orig[name].append(origin_score(A, h, run_variant(A, sec, mk8, h, jan1(o), spec), o, bpo)[0])
    P[FIVE] = ("5차", p7.fit_pred_logit(A, h, test_cut, R5, start=p7.BASE_START))
    P["기준비율(긴 학습)"] = ("기준", bp_test)
    score = {n: p7.phase_score(A, h, p, test_cut, test_end, bp_test, years) for n, (fam, p) in P.items()}
    cand = {n: float(np.mean(orig[n])) for n, (fam, spec) in VARIANTS.items() if fam != "기준"}
    best = min(cand, key=cand.get)
    rows = p7.period_rows(A, h, test_cut, test_end) & np.isfinite(P[BASELINE][1])
    y = A[ycol].to_numpy(float)
    cl = p3.block_ids(A.loc[rows, "week"], h)
    base_p = P[BASELINE][1]
    for n, (fam, p) in P.items():
        m, se, g, pv = p6.t_vs(cl, (p[rows] - y[rows]) ** 2 - (base_p[rows] - y[rows]) ** 2)
        score[n]["7차 대비 Brier"], score[n]["7차 대비 p(개선)"] = m, pv
    TALLY.extend(f"{h}|{n}" for n in score)
    hind = min((n for n in score if P[n][0] not in ("기준", "5차")), key=lambda n: score[n]["선택 점수"])
    return {"h": h, "기준": f"{h}주 안에 {DROP[h]:.0%} 이하(주간 종가)", "시험 건수": int(rows.sum()), "변형 수": len(score),
            "새 최고(2022 전 점검으로 선택)": best, "시험 후 최고(참고)": hind,
            "변형": {n: {"가족": P[n][0], "점검 점수(2010·2014·2018 평균)": (float(np.mean(orig[n])) if n in orig else None),
                       "점검 점수 각각": orig.get(n), "시험": score[n]} for n in score}}


# ---------------------------------------------------------------- 방향 (SPY 대비) 짧게 다시 확인

DIR_HS = (1, 4)
DIR_MKT = MKT_BASE + MKT_MOOD_CORE
DIR_SIG = {"업종 13주 수익": "s_r13", "업종 40주선 대비": "s_tr40", "업종 시장 폭": "s_breadth", "업종 상대수익(13주)": "s_rel13", "업종 52주 낙폭": "s_dd52"}


def dir_fit(A, h, X, name, ref_n=None):
    ycol = f"ex{h}"
    d = (A[ycol] > 0).astype(float).where(A[ycol].notna()).to_numpy(float)
    ends = p7.end_date(A, h)
    tr = np.asarray((ends < SPLIT) & (A["week"] >= jan1(2005))) & np.isfinite(d) & np.isfinite(X).all(axis=1)
    te = np.asarray(A["week"] >= SPLIT) & np.isfinite(d) & np.isfinite(X).all(axis=1)
    m = px.fit_logit(X[tr], d[tr])
    p = px.predict_logit(m, X[te])
    base = float(d[tr].mean())
    cl = p3.block_ids(A.loc[te, "week"], h)
    diff = (p - d[te]) ** 2 - (base - d[te]) ** 2
    mm, se, g, pv = p6.t_vs(cl, diff)
    TALLY.append(f"방향|{name}|h{h}")
    return {"이름": name, "h": h, "건수": int(te.sum()), "Brier 차이": mm, "p(개선)": pv, "AUC": p6.auc(p, d[te]), "ECE": p5.ece(p, d[te]),
            "적중": float(np.mean((p > 0.5) == (d[te] > 0.5))), "기준선 적중": float(np.mean((base > 0.5) == (d[te] > 0.5))),
            "확률 범위": [float(np.percentile(p, 1)), float(np.percentile(p, 99))]}


def run_direction(A):
    A = A.copy()
    A["sgn"] = np.sign(A["move"])
    out = {"모델": [], "순위": []}
    sg = A["sgn"].to_numpy(float)[:, None]
    for h in DIR_HS:
        fm, fs = A[DIR_MKT].to_numpy(float), A[SEC_BASE].to_numpy(float)
        out["모델"].append(dir_fit(A, h, np.column_stack([fm, fm * sg, sg]), "시장 분위기(방향 곱 포함)"))
        out["모델"].append(dir_fit(A, h, np.column_stack([fs, fs * sg, sg]), "업종 분위기(방향 곱 포함)"))
        allf = np.column_stack([fm, fs])
        out["모델"].append(dir_fit(A, h, np.column_stack([allf, allf * sg, sg]), "시장 + 업종 분위기(방향 곱 포함)"))
        y = f"ex{h}"
        d = A[(A["week"] >= SPLIT) & A[y].notna()]
        for nm, col in DIR_SIG.items():
            ic = p6.p4.period_stats(p6.p2.weekly_rank_ic(d, col, y), h)
            sp = p6.p4.period_stats(p6.p2.quintile_spread(d, col, y), h)
            TALLY.append(f"방향|순위 IC|{nm}|h{h}")
            if ic and sp:
                out["순위"].append({"신호": nm, "h": h, "IC": ic["평균"], "IC t": ic["t"], "IC p": ic["p(양쪽)"], "상−하위 20% 차이": sp["평균"],
                                  "차이 p": sp["p(양쪽)"], "독립 기간": ic["독립 기간"]})
    return out


def run_all(hs=HS):
    A, sec, mk8, weeks = build_panel8()
    keep = {"week", "ticker", "sector", "beta", "ivol", "beta_sec", "move", "ex1", "ex4"} | set(R5) | set(SEC_BASE) | set(MKT_MOOD) | set(MKT_BASE) | \
           set(SEC_COMP["feats"]) | {f"drop{h}" for h in HS} | {f"lg_garch{h}" for h in HS} | {"nret1"}
    A = A[[c for c in A.columns if c in keep]].copy()
    res = {"패널": {"행": int(len(A)), "업종 수": int(A["sector"].nunique()), "기간": [str(A["week"].min().date()), str(A["week"].max().date())]}, "목표": {}}
    for h in hs:
        res["목표"][str(h)] = run_target(A, sec, mk8, h)
        print("target", h, "variants", res["목표"][str(h)]["변형 수"], "tally", len(TALLY), flush=True)
    res["방향"] = run_direction(A)
    res["tally8"] = len(TALLY)
    res["tally_total"] = PRIOR_COMPARISONS + len(TALLY)
    res["bonferroni_p"] = 0.05 / res["tally_total"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results8.json"))
    ap.add_argument("--h", type=int, nargs="*", default=list(HS))
    a = ap.parse_args()
    out = run_all(tuple(a.h))
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; round-8 variants", out["tally8"], "total", out["tally_total"])
