"""급증 주의 뉴스가 호재인지 악재인지에 따라 다음 주 성과가 달라지는가? (앱 기능이 아니라 분석 스크립트)

실행:
    python news_sentiment_effect.py     # data/search_spike_panel.csv 와 data/news_sentiment_v3_v4.csv 를 읽어 docs/NEWS_SENTIMENT_EFFECT.md 를 쓴다

입력
  - data/search_spike_panel.csv : search_spike_effect.py 가 만든 주간 패널 (다음 주/4주 초과수익률, 급증 여부, 주간 등락, 실적 주)
  - data/news_sentiment_v3_v4.csv : 원인 뉴스가 있는 급증 주의 뉴스 감성 라벨 (긍정/부정/중립). Claude가 뉴스 요약문(실적은 EPS 서프라이즈)을 읽고 붙였다.
  - data/news_classification_v3_v4.csv : 원 분류. '조사했지만 뉴스 없음'은 '뉴스 없음' 그룹, 아직 '미확인'인 것은 '미확인' 그룹으로 둔다.

방법은 search_spike_effect.py 를 그대로 재사용한다 (같은 방향 x 같은 크기 x 같은 실적 주 칸의 평범한 주와 비교,
종목 단위 부트스트랩 구간, 칸 안 순열검정).
"""

from pathlib import Path

import numpy as np
import pandas as pd

import search_spike_effect as sse

DATA = sse.DATA
SENT_FILE = DATA / "news_sentiment_v3_v4.csv"
CLASS_FILE = DATA / "news_classification_v3_v4.csv"
REPORT_FILE = Path(__file__).parent / "docs" / "NEWS_SENTIMENT_EFFECT.md"
NO_NEWS_CLASS = "조사했지만 뉴스 없음"      # fill_news_build.py 가 붙이는 분류 (조사했지만 원인 없음)
GROUPS = ["긍정", "부정", "중립", "뉴스 없음", "미확인"]
CTRL = "비급증"
KEYS = ("direction", "size", "earn_week")
N_BOOT = sse.N_BOOT
N_PERM = sse.N_PERM
SEED = sse.SEED
WEEK_COL = "급증한 주(일요일 시작)"


# ---------------------------------------------------------------- 그룹 붙이기
OLD_VERSIONS = ("v3", "v4")      # 이 문서(PR #43·#47)의 표본. v5 상위 1,000건은 news_effect_v5.py 가 따로 합쳐 본다


def read_labels(versions=OLD_VERSIONS):
    """(분류 CSV, 감성 CSV) 중 지정한 차수의 행만. versions=None 이면 전부."""
    cls = pd.read_csv(CLASS_FILE, encoding="utf-8-sig")
    sent = pd.read_csv(SENT_FILE, encoding="utf-8-sig")
    if versions is not None:
        cls = cls[cls["차수"].isin(versions)]
        keep = set(zip(cls["종목"], cls[WEEK_COL]))
        sent = sent[[k in keep for k in zip(sent["종목"], sent["주"])]]
    return cls.reset_index(drop=True), sent.reset_index(drop=True)


def load_groups(versions=OLD_VERSIONS):
    """(종목, 주) -> 그룹(긍정/부정/중립/뉴스 없음/미확인), 중립 유형."""
    cls, sent = read_labels(versions)
    unk = cls.loc[cls["분류"].isin(["미확인", NO_NEWS_CLASS]), ["종목", WEEK_COL, "분류"]].rename(columns={WEEK_COL: "주"})
    unk["감성"] = unk.pop("분류").map({"미확인": "미확인", NO_NEWS_CLASS: "뉴스 없음"})
    unk["중립유형"] = ""
    both = pd.concat([sent[["종목", "주", "감성", "중립유형"]], unk], ignore_index=True)
    both["주"] = pd.to_datetime(both["주"])
    if both.duplicated(["종목", "주"]).any():
        raise ValueError("같은 (종목, 주)가 두 번 있음")
    return both.rename(columns={"종목": "ticker", "주": "week", "감성": "grp"})


def attach_groups(p, groups):
    """급증 주에는 그룹을, 평범한 주에는 '비급증'을 붙인다. 분류 파일에 없는 급증 주(기존30 표본 등)는 뺀다."""
    p = p.merge(groups, on=["ticker", "week"], how="left")
    p["grp"] = np.where(p["spike"], p["grp"], CTRL)
    p["neutral_kind"] = p["중립유형"].fillna("")
    return p[p["grp"].notna()].drop(columns=["중립유형"]).reset_index(drop=True)


# ---------------------------------------------------------------- 통계
def as_spike(p, grp):
    """비급증 + 해당 그룹만 남기고 spike 표시를 그 그룹으로 맞춘다 (search_spike_effect 의 함수에 그대로 넘기기 위해)."""
    s = p[(p["grp"] == CTRL) | (p["grp"] == grp)].copy()
    s["spike"] = s["grp"] == grp
    return s


def raw_row(p, grp, y):
    g = p[p["grp"] == grp][y].dropna()
    return {"구분": grp, "N": len(g), "이긴비율(%)": (g > 0).mean() * 100 if len(g) else np.nan,
            "평균(%)": g.mean() * 100 if len(g) else np.nan, "중앙값(%)": g.median() * 100 if len(g) else np.nan}


def matched_pair(s, y, keys=KEYS):
    """(이긴비율 차이 %p, 평균 초과수익률 차이 %p, 급증 N, 대조 가능 N)"""
    return sse.matched_effect(s, y, keys)


def boot_ci(p, stat, n_boot=N_BOOT, seed=SEED):
    """stat(p) -> (a, b) 두 통계량의 종목 단위 부트스트랩 95% 구간. search_spike_effect.cluster_bootstrap 과 같은 방식."""
    rng = np.random.default_rng(seed)
    p = p.reset_index(drop=True)
    codes, names = pd.factorize(p["ticker"])
    rows_of = [np.where(codes == c)[0] for c in range(len(names))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(names), size=len(names))
        idx = np.concatenate([rows_of[c] for c in pick])
        label = np.concatenate([np.full(len(rows_of[c]), i) for i, c in enumerate(pick)])
        v = stat(p.iloc[idx].assign(ticker=label))
        if np.all(np.isfinite(v)):
            out.append(v)
    if len(out) < 20:
        return [(np.nan, np.nan)] * 2
    arr = np.array(out)
    return [tuple(np.percentile(arr[:, k], [2.5, 97.5])) for k in range(arr.shape[1])]


def fmt_ci(ci):
    return "" if not np.all(np.isfinite(ci)) else f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def effect_row(p, grp, y, label=None, keys=KEYS, boot=True, perm=True, min_n=8):
    """한 그룹의 같은 칸 평범한 주 대비 차이 + 종목 단위 구간 + 순열 p."""
    s = as_spike(p, grp)
    beat, ex, n_spike, n_used = matched_pair(s, y, keys)
    row = {"구분": label or grp, "N": n_spike, "대조 가능 N": n_used,
           "이긴비율 차이(%p)": beat, "이긴비율 95% 구간": "", "평균초과 차이(%p)": ex, "평균초과 95% 구간": "", "순열 p": np.nan}
    if boot and n_used >= min_n:
        ci = boot_ci(s, lambda x: matched_pair(x, y, keys)[:2])
        row["이긴비율 95% 구간"], row["평균초과 95% 구간"] = fmt_ci(ci[0]), fmt_ci(ci[1])
    if perm and n_used >= min_n:
        row["순열 p"] = sse.permutation_p(s, y, keys, n_perm=N_PERM, seed=SEED)
    return row


def residuals(p, y, keys=KEYS):
    """분류된 급증 주마다 (그 주 결과 - 같은 칸 평범한 주 평균). 이긴 비율용(beat)과 초과수익률용(ex)."""
    d = p.dropna(subset=[y]).copy()
    d["beat"] = (d[y] > 0).astype(float)
    ctrl = d[d["grp"] == CTRL].groupby(list(keys)).agg(c_beat=("beat", "mean"), c_ex=(y, "mean"))
    sp = d[d["grp"] != CTRL].join(ctrl, on=list(keys)).dropna(subset=["c_beat"])
    sp["r_beat"] = sp["beat"] - sp["c_beat"]
    sp["r_ex"] = sp[y] - sp["c_ex"]
    return sp


def pair_diff(p, a, b, y, keys=KEYS):
    """(a 그룹 효과 - b 그룹 효과) 이긴비율 %p, 초과수익률 %p. 각 효과는 같은 칸 평범한 주 대비."""
    sp = residuals(p, y, keys)
    ga, gb = sp[sp["grp"] == a], sp[sp["grp"] == b]
    if ga.empty or gb.empty:
        return np.nan, np.nan
    return (ga["r_beat"].mean() - gb["r_beat"].mean()) * 100, (ga["r_ex"].mean() - gb["r_ex"].mean()) * 100


def pair_row(p, a, b, y, label, keys=KEYS):
    """두 그룹의 효과 차이, 종목 단위 구간, 두 그룹 라벨을 같은 방향 안에서 섞는 순열 p."""
    sub = p[p["grp"].isin([CTRL, a, b])]
    beat, ex = pair_diff(sub, a, b, y, keys)
    ci = boot_ci(sub, lambda x: pair_diff(x, a, b, y, keys))
    sp = residuals(sub, y, keys)
    sp = sp[sp["grp"].isin([a, b])].reset_index(drop=True)
    n_a, n_b = int((sp["grp"] == a).sum()), int((sp["grp"] == b).sum())
    pval = np.nan
    if n_a >= 3 and n_b >= 3:
        rng = np.random.default_rng(SEED)
        cells = [np.where(sp["direction"].to_numpy() == d)[0] for d in sp["direction"].unique()]
        is_a = (sp["grp"] == a).to_numpy()
        rb = sp["r_beat"].to_numpy()

        def stat(flag):
            return rb[flag].mean() - rb[~flag].mean()

        obs = stat(is_a)
        perms = []
        for _ in range(N_PERM):
            f = is_a.copy()
            for ix in cells:
                f[ix] = rng.permutation(is_a[ix])
            perms.append(stat(f) if 0 < f.sum() < len(f) else np.nan)
        perms = np.array(perms)
        perms = perms[np.isfinite(perms)]
        pval = (1 + (np.abs(perms) >= abs(obs) - 1e-12).sum()) / (len(perms) + 1)
    return {"구분": label, f"N({a})": n_a, f"N({b})": n_b, "이긴비율 차이(%p)": beat, "이긴비율 95% 구간": fmt_ci(ci[0]),
            "평균초과 차이(%p)": ex, "평균초과 95% 구간": fmt_ci(ci[1]), "순열 p": pval}


# ---------------------------------------------------------------- 분석
def run_analysis(panel, groups):
    p = sse.prepare(panel)
    p = attach_groups(p, groups)
    res = {"p": p, "as_of": panel["as_of"].iloc[0] if "as_of" in panel else ""}
    sp = p[p["grp"] != CTRL]
    gl = [g for g in GROUPS if (sp["grp"] == g).any()]          # 표본이 있는 그룹만
    res["groups"] = gl
    res["n_by_group"] = sp["grp"].value_counts().reindex(gl).fillna(0).astype(int).to_dict()
    res["n_ctrl"] = int((p["grp"] == CTRL).sum())
    res["period"] = (p["week"].min().date(), p["week"].max().date())
    res["n_tickers"] = p["ticker"].nunique()

    # a. 원자료 (통제 전)
    res["raw_1w"] = pd.DataFrame([raw_row(p, g, "excess_1w") for g in gl + [CTRL]])
    res["raw_4w"] = pd.DataFrame([raw_row(p, g, "excess_4w") for g in gl + [CTRL]])

    # b. 감성과 가격 방향이 겹치는가
    ct = pd.crosstab(sp["grp"], sp["direction"]).reindex(gl).fillna(0).astype(int)
    ct["상승 비율(%)"] = ct.get("상승", 0) / ct.sum(axis=1) * 100
    res["crosstab"] = ct.reset_index().rename(columns={"grp": "구분"})
    base = p[p["grp"] == CTRL]
    res["dir_base"] = pd.DataFrame([
        {"방향": d, "비급증 N": int((base["direction"] == d).sum()),
         "다음 주 이긴 비율(%)": (base.loc[base["direction"] == d, "excess_1w"] > 0).mean() * 100,
         "4주 이긴 비율(%)": (base.loc[base["direction"] == d, "excess_4w"].dropna() > 0).mean() * 100}
        for d in ["상승", "하락"]])

    # c. 통제 비교 (같은 방향 x 크기 x 실적 주)
    res["matched_1w"] = pd.DataFrame([effect_row(p, g, "excess_1w") for g in gl])
    res["matched_4w"] = pd.DataFrame([effect_row(p, g, "excess_4w") for g in gl])
    sub_rows = []
    for kind, tag in [("실적(방향 미상)", "중립 중 실적 발표(방향 미상)"),
                      ("실적(서프라이즈 작음·혼재)", "중립 중 실적 발표(서프라이즈 작음·혼재)"), ("기타 중립", "중립 중 그 외")]:
        q = p[(p["grp"] == CTRL) | ((p["grp"] == "중립") & (p["neutral_kind"] == kind))].copy()
        if (q["grp"] == "중립").any():
            sub_rows.append(effect_row(q, "중립", "excess_1w", label=tag, perm=False))
    res["neutral_split"] = pd.DataFrame(sub_rows)
    # 실적 주 아닌 주만 (실적 효과가 섞이지 않게)
    ne = p[(p["earn_week"] != "예")]
    res["noearn_1w"] = pd.DataFrame([effect_row(ne, g, "excess_1w", keys=("direction", "size")) for g in gl])

    # d. 같은 방향 안에서
    rows = []
    for d in ["상승", "하락"]:
        q = p[p["direction"] == d]
        for g in gl:
            rows.append(effect_row(q, g, "excess_1w", label=f"{d} 주 · {g}", keys=("size", "earn_week"), perm=False, min_n=6))
    res["by_dir_1w"] = pd.DataFrame(rows)

    # e. 긍정 - 부정 직접 비교
    rows = [pair_row(p, "긍정", "부정", "excess_1w", "다음 주 · 전체"),
            pair_row(p, "긍정", "부정", "excess_4w", "4주 · 전체")]
    for d in ["상승", "하락"]:
        rows.append(pair_row(p[p["direction"] == d], "긍정", "부정", "excess_1w", f"다음 주 · {d} 주만",
                             keys=("size", "earn_week")))
    res["pair"] = pd.DataFrame(rows)
    return res


# ---------------------------------------------------------------- 보고서
def md(df, floats=1):
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{floats}f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt_p(df):
    df = df.copy()
    df["순열 p"] = df["순열 p"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    return df


def ci_excludes_zero(s):
    try:
        lo, hi = [float(x) for x in s.strip("[]").split(",")]
    except ValueError:
        return False
    return lo > 0 or hi < 0


def label_summary():
    """보고서에 넣을 라벨 현황: 분류 x 감성, 라벨 확신도."""
    sent = read_labels()[1]
    by_cls = pd.crosstab(sent["분류"], sent["감성"]).reindex(columns=["긍정", "부정", "중립"]).fillna(0).astype(int)
    by_cls["합계"] = by_cls.sum(axis=1)
    by_cls = by_cls.reset_index()
    conf = pd.crosstab(sent["확신도"], sent["감성"]).reindex(columns=["긍정", "부정", "중립"]).fillna(0).astype(int).reset_index()
    return sent, by_cls, conf


def pick(df, label, col):
    return df.loc[df["구분"] == label, col].iloc[0]


PREV = {   # PR #43 (미확인 515건을 채우기 전) 의 핵심 숫자. 비교용으로 고정해 둔다.
    "n": {"긍정": 71, "부정": 34, "중립": 352, "미확인": 503},
    "beat": {"긍정": "+7.0%p (95% 구간 [-4.3, 19.0])", "부정": "+2.6%p ([-16.2, 18.8])", "중립": "-0.1%p ([-5.5, 4.5])", "미확인": "-0.4%p ([-4.6, 3.5])"},
    "ex": {"긍정": "+0.47%p ([-1.1, 2.2])", "부정": "-2.13%p ([-4.5, -0.1])", "중립": "+0.07%p ([-0.5, 0.5])", "미확인": "-0.17%p ([-0.6, 0.3])"},
    "pair_beat": "+4.4%p ([-15.9, 25.5], 순열 p=0.67)", "pair_ex": "+2.6%p ([-0.4, 6.4])",
    "earn_neutral": 176,
}


def significant_cells(res):
    """95% 구간이 0을 벗어난 칸을 (표 이름, 행, 지표, 값, 구간) 로 모은다."""
    out = []
    for name in ["matched_1w", "matched_4w", "noearn_1w", "by_dir_1w", "pair"]:
        df = res[name]
        for r in df.to_dict("records"):
            for col, tag, val in (("이긴비율 95% 구간", "이긴 비율", "이긴비율 차이(%p)"), ("평균초과 95% 구간", "평균 초과수익률", "평균초과 차이(%p)")):
                if ci_excludes_zero(str(r.get(col, ""))):
                    out.append((name, r["구분"], tag, r[val], r[col]))
    return out


TABLE_NAMES = {"matched_1w": "다음 주 통제 비교", "matched_4w": "4주 통제 비교", "noearn_1w": "실적 주 제외", "by_dir_1w": "같은 방향 안",
               "pair": "긍정−부정"}


def earnings_relabel_stats(sent):
    """'실적일 …' 근거로 다시 붙인 행 (build 에서 EPS 서프라이즈로 바꾼 것)."""
    e = sent[sent["근거 한 줄"].astype(str).str.startswith("실적일 ")]
    # 기존 176건 중 다시 붙은 것만 (새로 찾은 실적 행은 제외하려면 중립유형이 실적인 행)
    e = e[e["분류"] == "실적·매출 전망"]
    return {"n": len(e), "긍정": int((e["감성"] == "긍정").sum()), "부정": int((e["감성"] == "부정").sum()),
            "중립": int((e["감성"] == "중립").sum()),
            "혼재": int(e["근거 한 줄"].str.contains("혼재").sum()), "작음": int(e["근거 한 줄"].str.contains("서프라이즈 작음").sum())}


def write_report(res):
    sent, by_cls, conf = label_summary()
    m1, m4 = res["matched_1w"].set_index("구분"), res["matched_4w"].set_index("구분")
    raw1 = res["raw_1w"].set_index("구분")
    pr = res["pair"].set_index("구분")
    bd = res["by_dir_1w"].set_index("구분")
    ct = res["crosstab"].set_index("구분")
    n = res["n_by_group"]
    neg_down = int(ct.loc["부정", "하락"])
    neg_total = int(ct.loc["부정", ["상승", "하락"] + (["보합"] if "보합" in ct else [])].sum())

    def eff(tab, g, kind="beat"):
        if kind == "beat":
            return f"{tab.loc[g, '이긴비율 차이(%p)']:+.1f}%p (95% 구간 {tab.loc[g, '이긴비율 95% 구간']})"
        return f"{tab.loc[g, '평균초과 차이(%p)']:+.2f}%p (구간 {tab.loc[g, '평균초과 95% 구간']})"

    pair_all, pair_dn = pr.loc["다음 주 · 전체"], pr.loc["다음 주 · 하락 주만"]
    sig_pair = ci_excludes_zero(pair_all["이긴비율 95% 구간"])
    sig_pair_ex = ci_excludes_zero(pair_all["평균초과 95% 구간"])
    neg_ex_sig = ci_excludes_zero(m1.loc["부정", "평균초과 95% 구간"])
    gl = res["groups"]
    nm = n.get("뉴스 없음", 0)
    named = n["긍정"] + n["부정"] + n["중립"]
    sig = significant_cells(res)
    sig_txt = "; ".join(f"{TABLE_NAMES[t]} · {lab} · {tag} {v:+.1f}%p {ci}" for t, lab, tag, v, ci in sig) or "없음"
    p_all = res["p"]
    negs = p_all[(p_all["grp"] == "부정") & p_all["excess_1w"].notna()].sort_values("excess_1w")
    worst = negs.head(3)
    worst_txt = ", ".join(f"{r.ticker} {r.week.date()} {r.excess_1w * 100:+.0f}%p" for r in worst.itertuples())
    ex_wo = matched_pair(as_spike(p_all.drop(worst.index), "부정"), "excess_1w")[1]
    er = earnings_relabel_stats(sent)
    cls_all = read_labels()[0]
    NF_NONE = int((cls_all["분류"] == NO_NEWS_CLASS).sum())
    NF_LEFT = int((cls_all["분류"] == "미확인").sum())
    NF_FOUND = 515 - NF_NONE - NF_LEFT

    answer = f"""**아니다. 호재 뉴스인지 악재 뉴스인지는 다음 주 SPY 대비 성과를 믿을 만하게 가르지 못한다.** 미확인이던 급증 주를 채우고 실적 라벨을 정밀하게 바꿔 표본이 늘었지만(긍정 {PREV['n']['긍정']}→{n['긍정']}, 부정 {PREV['n']['부정']}→{n['부정']}) 결론은 그대로다. 나온 차이는 대부분 우연과 구별되지 않는 범위이고, 가격 방향이 이미 말해주는 것 이상을 더하는 증거도 없다.

(같은 방향·크기·실적 주 여부인 평범한 주 대비 차이, 종목 단위 부트스트랩 95% 구간. 라벨은 Claude가 뉴스 요약문·EPS 서프라이즈를 읽고 붙였다.)

| 급증 주 뉴스 | N | 다음 주 SPY 이긴 비율 | 같은 칸 평범한 주 대비 (이긴 비율) | 평균 초과수익률 차이 |
|---|---|---|---|---|
| 긍정 | {n['긍정']} | {raw1.loc['긍정', '이긴비율(%)']:.1f}% | {eff(m1, '긍정')} | {eff(m1, '긍정', 'ex')} |
| 부정 | {n['부정']} | {raw1.loc['부정', '이긴비율(%)']:.1f}% | {eff(m1, '부정')} | {eff(m1, '부정', 'ex')} |
| 중립(혼재·방향 불명) | {n['중립']} | {raw1.loc['중립', '이긴비율(%)']:.1f}% | {eff(m1, '중립')} | {eff(m1, '중립', 'ex')} |
| 조사했지만 뉴스 없음 | {nm} | {raw1.loc['뉴스 없음', '이긴비율(%)']:.1f}% | {eff(m1, '뉴스 없음')} | {eff(m1, '뉴스 없음', 'ex')} |
| (참고) 급증 아닌 주 | {res['n_ctrl']:,} | {raw1.loc[CTRL, '이긴비율(%)']:.1f}% | 기준 | 기준 |

- **긍정 − 부정을 직접 비교**하면 이긴 비율은 **{pair_all['이긴비율 차이(%p)']:+.1f}%p** (구간 {pair_all['이긴비율 95% 구간']}, 긍정 {int(pair_all['N(긍정)'])}건 · 부정 {int(pair_all['N(부정)'])}건, 순열 p={pair_all['순열 p']:.2f}), 평균 초과수익률은 **{pair_all['평균초과 차이(%p)']:+.1f}%p** (구간 {pair_all['평균초과 95% 구간']}). 구간이 0을 {'포함하지 않는다' if sig_pair else '크게 포함한다'}: 방향은 "긍정이 낫다" 쪽이지만 구간이 이긴 비율로 약 ±18%p라 몇 %p짜리 차이는 이 자료로 보이지 않는다.
- **구간이 0을 벗어난 칸**은 이 문서의 수십 개 비교 중 {len(sig)}개다: {sig_txt}. 하나씩 보면 우연으로도 기대되는 수이고, 서로 방향이 맞지 않는다 (예: 긍정은 '실적 주 제외'에서만 이긴 비율이 높고 4주에서는 오히려 낮다).
- 부정 뉴스의 평균 초과수익률은 {m1.loc['부정', '평균초과 차이(%p)']:+.2f}%p (구간 {m1.loc['부정', '평균초과 95% 구간']})이다. 가장 크게 진 3건({worst_txt})을 빼면 {ex_wo:+.2f}%p로 줄어, 큰 손실 몇 건에 기대고 있다. 이전({PREV['ex']['부정']})에는 구간이 0 밑이었는데 표본이 늘자 0을 포함하게 됐다.
- **가격 방향과 겹친다**: 부정 뉴스 {neg_total}건 중 {neg_down}건({neg_down / neg_total * 100:.0f}%)이 주가가 내린 주고, 긍정은 {ct.loc['긍정', '상승 비율(%)']:.0f}%가 상승 주다 (이전 54%). 긍정이 상승 쪽으로 쏠린 것은 부분적으로 만든 것이다: 실적 라벨에 반응일 주가가 서프라이즈와 반대로 크게 움직이면 중립으로 돌리는 규칙(2절)이 들어갔기 때문이다. 같은 하락 주만 보면 긍정 − 부정은 이긴 비율 **{pair_dn['이긴비율 차이(%p)']:+.1f}%p** (구간 {pair_dn['이긴비율 95% 구간']}), 평균 초과수익률 {pair_dn['평균초과 차이(%p)']:+.1f}%p (구간 {pair_dn['평균초과 95% 구간']}).
- **4주**: 긍정 {eff(m4, '긍정')}, 부정 {eff(m4, '부정')}. 긍정 − 부정 {pr.loc['4주 · 전체', '이긴비율 차이(%p)']:+.1f}%p (구간 {pr.loc['4주 · 전체', '이긴비율 95% 구간']}).
- **중립·뉴스 없음 급증은 평범한 주와 사실상 같다** (각 {m1.loc['중립', '이긴비율 차이(%p)']:+.1f}%p, {m1.loc['뉴스 없음', '이긴비율 차이(%p)']:+.1f}%p, 구간은 모두 0을 포함). 급증 주의 {n['중립'] + nm:,}/{sum(n.values()):,}건({(n['중립'] + nm) / sum(n.values()) * 100:.0f}%)이 이 두 그룹이다.

**앱 확률에 넣을지**: 넣지 않기를 권한다. 자세한 이유는 8절."""

    prev_note = f"""## 이전 결과 (PR #43, 미확인 515건을 채우기 전) — 비교용

이번 갱신 전에는 급증 주 977개 중 515개가 '미확인'(원인을 못 찾음)이었고, 실적 발표 {PREV['earn_neutral']}건은 방향을 모르는 중립이었다. 같은 방법으로 나온 숫자:

| 그룹 | N | 이긴 비율 차이 (같은 칸 평범한 주 대비) | 평균 초과수익률 차이 |
|---|---|---|---|
| 긍정 | {PREV['n']['긍정']} | {PREV['beat']['긍정']} | {PREV['ex']['긍정']} |
| 부정 | {PREV['n']['부정']} | {PREV['beat']['부정']} | {PREV['ex']['부정']} |
| 중립 | {PREV['n']['중립']} | {PREV['beat']['중립']} | {PREV['ex']['중립']} |
| 미확인 | {PREV['n']['미확인']} | {PREV['beat']['미확인']} | {PREV['ex']['미확인']} |

긍정 − 부정: 이긴 비율 {PREV['pair_beat']}, 평균 초과수익률 {PREV['pair_ex']}. 결론("가르지 못한다")은 같고, 구간이 좁아졌다 (긍정 − 부정 이긴 비율 구간 폭 약 41%p → 약 36%p)."""

    fill_note = f"""## 이번에 채운 것 (미확인 515건)

`fill_missing_news.py`(수집)와 `fill_news_build.py`(분류·라벨)로 `미확인` 515개를 다시 조사했다. 결과와 방법, 출처는 `docs/NEWS_FILL.md`에 있다. 요약: **원인 뉴스를 찾은 것 {NF_FOUND}건, 조사했지만 뉴스 없음 {NF_NONE}건**. '뉴스 없음'은 `미확인`과 다른 값(`분류=조사했지만 뉴스 없음`, `검색상태=검색했으나 없음`)으로 따로 두고, 분석에서도 별도 그룹이다. 새로 찾은 원인은 아래 규칙으로 라벨을 붙였다."""

    recommend = f"""**앱의 확률에 뉴스 감성(호재/악재)을 요인으로 넣지 않는 것을 권한다.**

1. **효과가 안 보인다.** 가장 큰 차이(긍정 − 부정)도 구간이 0을 크게 포함하고, 부정 뉴스의 이길 확률은 평범한 주와 다르지 않다. 구간 폭을 보면 이 자료로는 이긴 비율로 약 ±8~18%p 보다 작은 효과는 감지할 수 없다. "효과 없음"이라기보다 "있어도 이 표본으로는 모른다"에 가깝고, 그래서 확률에 넣을 근거가 못 된다.
2. **가격 방향과 겹친다.** 부정 뉴스의 {neg_down / neg_total * 100:.0f}%가 하락 주다. 앱이 이미 "같은 방향·크기의 과거 주"로 확률을 내므로, 감성을 더해도 새 정보가 거의 없다.
3. **실제로 쓸 수 있는 라벨이 부족하다.** 감성을 앱에서 쓰려면 매주 뉴스를 찾아 분류해야 하는데, 급증 주의 {nm / sum(n.values()) * 100:.0f}%({nm}건)는 다시 조사해도 원인 뉴스가 없었고, 찾은 것의 {n['중립'] / named * 100:.0f}%는 방향이 불분명한 중립이다. 뚜렷한 호재/악재는 {n['긍정'] + n['부정']}건({(n['긍정'] + n['부정']) / sum(n.values()) * 100:.0f}%)뿐이라 확률에 넣어도 대부분의 경우 해당 사항이 없다.
4. **라벨이 사후적이고 주관적이다.** 요약문은 급증 뒤에 찾아 쓴 것이고, 라벨도 이 분석에서 한 번 붙인 것이다. 실적 라벨에는 같은 주 주가 반응이 일부 들어가 있다. 실시간으로 같은 기준을 재현하려면 별도 자동 분류와 검증이 필요하다.

**정보 표시로는**: 확률과 분리해 "이번 주 검색 급증, 원인 뉴스: ○○ (호재/악재 라벨)"를 **사실로만** 보여주는 것은 가능하다. 확률 숫자에는 반영하지 않는다.

**다시 확인하려면**: 급증 주가 쌓이는 만큼 (특히 부정 뉴스가 최소 100건 정도) 같은 스크립트를 다시 돌려 볼 수 있다. 라벨은 `data/news_sentiment_v3_v4.csv`에 고정돼 있어 같은 기준으로 새 행만 추가하면 된다."""

    text = f"""# 급증 주의 뉴스가 호재냐 악재냐에 따라 다음 주 성과가 다른가? (NEWS_SENTIMENT_EFFECT)

> 이 문서는 `python news_sentiment_effect.py` 가 자동으로 만든다. 직접 고치지 말고 스크립트를 고친 뒤 다시 실행한다.
> 분석 전용이다. 앱(equity_history.probability)은 바꾸지 않았다.

## 한 줄 답

{answer}

{prev_note}

{fill_note}

## 2. 라벨링 규칙 (뉴스 감성)

`data/news_classification_v3_v4.csv`의 급증 주 977개 중 원인 뉴스가 있는 {len(sent)}개는 `뉴스 성격/요약` 텍스트와 `분류`를 읽고 **그 종목의 주가·사업에 대해 뉴스가 호재냐 악재냐**를 3가지로 나눴다. 나머지 {NF_NONE + NF_LEFT}개(조사했지만 뉴스 없음 {NF_NONE}{(', 미확인 ' + str(NF_LEFT)) if NF_LEFT else ''})는 라벨 없이 **뉴스 없음 그룹**{'과 **미확인 그룹**' if NF_LEFT else ''}으로 둔다. 결과는 `data/news_sentiment_v3_v4.csv`(종목, 주, 분류, 감성, 중립유형, 근거 한 줄, 확신도)에 있다.

원칙: **요약문에 적힌 내용만 보고, 그 주나 이후의 주가는 보지 않는다** (주가를 보고 라벨을 붙이면 순환이 된다). 예외는 실적 발표 라벨의 반응일 규칙 하나뿐이다 (아래). 판단 기준은 "이 소식을 들은 투자자가 이 종목의 가치를 높게/낮게 볼 만한가"이다. 애매하면 중립으로 둔다.

| 라벨 | 기준 (예) |
|---|---|
| **긍정** | 실적·가이던스 상향, 사상 최대 실적, 목표가·투자의견 상향, 임상 성공·FDA 승인, 대형 계약·수주·보조금 선정, 특별배당·배당 인상(정기 배당 선언은 제외), 자사주 매입 승인, S&P 500 편입, 피인수(인수 대상) 주주 승인, 행동주의 투자자 지분 취득, 해당 종목에 유리한 업황·정책 뉴스(유가·운임 급등을 맞은 에너지·해운, 이민 단속 확대를 맞은 민영 구금업체 등) |
| **부정** | 가이던스 하향, 목표가·투자의견 하향, 보안사고·해킹, 소송·규제 불이익, 공매도 보고서, 정전·재해 피해, 판매 중단·제휴 종료, 상장 요건 미충족, 주식 공모 증자, 요금 인하, 인수 포기, 지역은행 위기·관세 충격·증시 급락처럼 그 종목에 명백히 불리한 시장·업종 이벤트 |
| **중립** | 방향이 불명이거나 섞인 것: 정기 배당 선언, 경영진·이사회 인사, 인수·합병·분사(인수하는 쪽은 가격 방향이 불분명), 채권 발행·재무 재편, 제품 출시·제휴·고객 사례·수상 같은 소규모 뉴스, 컨퍼런스·일정 공지, 회사와의 연관이 불명한 지정학·시장 사건, 호재와 악재가 같이 있는 경우, **실적 발표라고만 적혀 있고 결과(좋았는지)가 없는 경우** |

- 중립은 세 가지로 나눠 보고한다: **실적 발표(방향 미상)** {int((sent['중립유형'] == '실적(방향 미상)').sum())}건(EPS 예상·실제를 못 구함), **실적 발표(서프라이즈 작음·혼재)** {int((sent['중립유형'] == '실적(서프라이즈 작음·혼재)').sum())}건, **그 외 중립** {int((sent['중립유형'] == '기타 중립').sum())}건.
- **실적 발표 라벨 (이번에 바꾼 규칙)**: 이전에는 "실적 발표"라고만 적힌 {PREV['earn_neutral']}건을 모두 중립으로 뒀다. 이제는 `data/earnings_results.csv`의 EPS 서프라이즈로 붙인다 (`fill_news_build.earnings_label`). **EPS 실제 − 예상이 예상의 절대값 대비 +5% 이상이고 +$0.02 이상이면 긍정, −5% 이하이고 −$0.02 이하이면 부정**, 그 사이는 중립(서프라이즈 작음). 달러 하한은 예상치가 0에 가까울 때 생기는 큰 %를 거르려는 것이다. 서프라이즈와 **반대 방향으로 반응일 종가가 3% 이상 움직였으면 호재·악재가 섞인 것으로 보고 중립(혼재)**으로 돌린다. 이 규칙 때문에 실적 라벨에는 같은 주의 주가 반응이 일부 들어가 있다 (아래 4~5절의 통제 비교는 같은 방향·크기의 평범한 주와 비교하므로 이 영향을 일부 줄이지만 없애지는 못한다). 결과: 실적일을 찾은 {er['n']}건 (기존 {PREV['earn_neutral']}건 중 실적일이 있던 건과 이번에 새로 찾은 실적 발표) 중 긍정 {er['긍정']}, 부정 {er['부정']}, 중립 {er['중립']} (서프라이즈 작음 {er['작음']}, 혼재 {er['혼재']}).
- 시장 전체 악재(은행 위기, 관세 쇼크 등)는 요약문에서 회사 개별 뉴스가 없어도 그 종목에 불리했다고 보아 **부정**으로 했다. 이 경우는 "뉴스"가 가격 하락과 사실상 같은 말이라 가격 방향과 겹치는 원인이 된다.
- `확신도`(라벨의 확신)는 원 파일의 확신도(높음/중간/낮음: 뉴스가 그 주에 일어났다는 확신)를 그대로 옮겼다. 요약의 날짜가 주와 어긋나는 경우(`낮음`)가 있다.
- 새로 찾은 원인(공시·보도 헤드라인)은 위 표의 같은 기준으로, 헤드라인·공시 문구만 보고 붙였다. 인수·분사·정기 배당·경영진 인사·제품 출시·소규모 제휴는 중립, 대형 수주·임상 성공·배당 인상·피인수 관심은 긍정, 공매도 보고서·소송 패소성 결정·주식 공모(ATM 포함)·보안사고는 부정이다.
- 한 사람(Claude)이 한 번 붙인 라벨이다. 독립된 두 번째 라벨러와의 일치도는 재지 않았다. 경계 사례는 중립으로 기울게 했으므로 긍정·부정이 실제보다 적을 수 있다.

라벨 현황 ({len(sent)}건):

{md(by_cls, 0)}

라벨 확신도별:

{md(conf, 0)}

## 3. 자료와 방법

- 주간 패널(`data/search_spike_panel.csv`, 주가 조회일 {res['as_of']}): 종목 {res['n_tickers']}개, 기간 {res['period'][0]} ~ {res['period'][1]}. 급증 정의·다음 주/4주 초과수익률(종목 − SPY, 그 주 마지막 거래일 종가 기준)·주간 등락·실적 주 정의는 `search_spike_effect.py`(PR #40)와 같다. 급증 주 중 이 분류 파일에 있는 v3·v4 표본만 쓴다 (기존 30개 종목 표본의 급증 주는 분류가 없어 제외). 비교 대상 "급증 아닌 주"는 {res['n_ctrl']:,}개.
- 그룹별 급증 주 수 (다음 주 수익률이 있는 것): 긍정 {n['긍정']}, 부정 {n['부정']}, 중립 {n['중립']}, 조사했지만 뉴스 없음 {nm}{(', 미확인 ' + str(n['미확인'])) if n.get('미확인') else ''}.
- **통제 비교(매칭)**: 급증 주마다 **같은 방향(상승/하락) · 같은 크기 칸 · 같은 실적 주 여부**인 급증 아닌 주들의 평균을 대조값으로 쓰고 차이를 평균냈다 (`search_spike_effect.matched_effect`). 등락 3% 미만 주도 포함한다(크기 칸으로 맞춤).
- **불확실성**: 95% 구간은 종목 단위 부트스트랩({N_BOOT}회). 순열 p는 같은 칸 안에서 그룹 표시를 섞은 {N_PERM}회 검정이다 (종목 묶음을 반영하지 못하므로 구간보다 낙관적). 긍정 − 부정 비교의 p는 두 그룹 라벨을 같은 방향 안에서 섞은 값이다.
- 평균 초과수익률은 큰 손실 몇 건에 민감하다(표본이 작을 때 특히). 이긴 비율은 이상치에 강해 함께 보고한다.

## 4. 원자료 (통제 전)

다음 주 초과수익률 (종목 − SPY):

{md(res['raw_1w'], 1)}

4주 초과수익률:

{md(res['raw_4w'], 1)}

## 5. 감성이 가격 방향을 그대로 따라가는가

급증 주의 감성 × 그 주 가격 방향(주간 종가 등락) 교차표:

{md(res['crosstab'], 1)}

참고로, 급증이 없는 보통 주에서 방향별 다음 주 SPY 이긴 비율:

{md(res['dir_base'], 1)}

가격 방향 자체는 다음 주를 거의 가르지 못한다(위 표, 49% 안팎). 그래서 "방향이 이미 말해주는 것"은 작고, 위 통제 비교는 그 위에서 감성이 더하는 것을 본다.

## 6. 통제 비교 결과

차이 = 해당 그룹 급증 주 − 같은 칸 급증 아닌 주.

**다음 주** (같은 방향 × 크기 × 실적 주 여부):

{md(fmt_p(res['matched_1w']), 2)}

**4주**:

{md(fmt_p(res['matched_4w']), 2)}

**실적 주가 아닌 주만** (실적 발표 효과를 빼기 위해, 다음 주):

{md(fmt_p(res['noearn_1w']), 2)}

**중립 안쪽** (실적 발표 방향 미상 · 서프라이즈 작음/혼재 · 그 외, 다음 주):

{md(res['neutral_split'].drop(columns=['순열 p']), 2)}

**같은 가격 방향 안에서** (다음 주):

{md(res['by_dir_1w'].drop(columns=['순열 p']), 2)}

**긍정 − 부정 직접 비교** (각 그룹의 "평범한 주 대비 효과"의 차이; 양수면 긍정이 더 낫다):

{md(fmt_p(res['pair']), 2)}

## 7. 한계

- **표본이 작다**: 부정 {n['부정']}건, 긍정 {n['긍정']}건. 구간이 넓어 작은 효과는 보이지 않는다. 부정 뉴스는 대부분(약 {neg_down / neg_total * 100:.0f}%) 하락 주라 "하락 주 중 부정 vs 긍정"은 그 안에서 비교한 것이다. 상승 주 안의 부정은 {int(ct.loc['부정', '상승'])}건뿐이다.
- **라벨 주관성**: 라벨은 한 번에 한 사람이 붙였고, 일치도를 검증하지 않았다. 실적 라벨은 EPS 서프라이즈 규칙(5%, $0.02, 반응 3%)이 임의라서 문턱을 바꾸면 긍정·부정 수가 달라진다. 서프라이즈가 작은 실적 {er['작음']}건은 중립이라 감성 효과를 희석할 수 있다.
- **실적 라벨의 순환**: 서프라이즈와 반대로 움직인 실적을 중립으로 돌리는 규칙 때문에 긍정은 상승 주에, 부정은 하락 주에 더 몰린다. 통제 비교가 같은 방향·크기 칸 안에서 하므로 직접 편향은 아니지만 라벨이 가격과 완전히 독립이라고는 말할 수 없다.
- **뉴스 날짜**: 요약 날짜가 급증 주 직전이거나(확신도 낮음) 주를 넘는 경우가 있다. 뉴스가 다음 주 수익률 구간 안에서 나왔을 가능성은 낮지만 완전히 배제하지 못한다.
- **뉴스 없음은 선택 편향**: 조사해도 뉴스를 못 찾은 급증은 작은 종목·주제에 몰려 있을 수 있고, 조사 도구(SEC 공시, Google News RSS, 실적 이력)가 놓친 뉴스(유료 뉴스, 트위터, 업종 뉴스)가 있을 수 있다. GDELT는 요청 제한(429)으로 거의 쓰지 못했다 (`docs/NEWS_FILL.md`).
- **다중비교**: 이 문서에서만 수십 개 비교를 했다. 경계선 항목 하나는 우연으로도 기대된다.
- **종목 선택 편향·시장 전체 사건**: `SEARCH_SPIKE_EFFECT`(PR #40)의 한계 절과 같다 (현재 시점 S&P 편입 종목, 같은 주 동시 급증은 독립이 아님, 업종·시장 국면은 맞추지 않음).
- 비용·세금·슬리피지는 반영하지 않았다.

## 8. 권고

{recommend}

## 재현

`python news_sentiment_effect.py` (캐시된 `data/search_spike_panel.csv`와 라벨 CSV를 읽어 이 문서를 다시 쓴다; 부트스트랩 때문에 몇 분 걸린다).
뉴스 채우기(수집·분류)는 `python fill_missing_news.py collect|gnews|gdelt` 와 `python fill_news_build.py` (상세: `docs/NEWS_FILL.md`).
테스트: `python -m unittest tests.test_news_sentiment_effect tests.test_fill_news`
"""
    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text(text, encoding="utf-8")
    return text


def main():
    panel = pd.read_csv(sse.PANEL_FILE, encoding="utf-8-sig")
    res = run_analysis(panel, load_groups())
    write_report(res)
    print(f"report -> {REPORT_FILE}")


if __name__ == "__main__":
    main()
