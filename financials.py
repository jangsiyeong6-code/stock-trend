"""SEC XBRL 재무 사실(companyfacts)을 '종목별 분기·연간 재무표'로 바꾸는 순수 계산 모듈 (규칙 기반, AI 호출 없음, 네트워크 없음).

입력은 창고 `sec_facts` 와 같은 모양의 긴 표(cik, taxonomy, tag, unit, period_start, period_end, value, accn, fy, fp, form, filed, frame).
단계:
  1) extract_long   : 정기 보고서(10-K/10-Q/20-F/40-F 와 정정본)의 사실 중 우리가 쓰는 항목만 골라 표준 항목 이름(field)으로 바꾼다.
                      같은 기간 값이 여러 번 공시되면(정정·재작성) 값이 달라질 때만 새 버전으로 남긴다(정정공시는 값이 같아도 남김).
  2) build_periods  : 기간 종류를 정한다. 분기(Q)와 연간(Y). 현금흐름처럼 누적으로만 나오는 분기와 4분기는 누적값 차이로 만든다(derived=True).
  3) to_wide        : (회사, 기간, 공시일) 한 줄 = 그 공시일에 알 수 있던 모든 항목 값(시점 정확, 바뀐 값만 새 줄).
  4) add_ratios     : 저장된 숫자로 비율(마진·성장률·부채비율·유동비율·ROE·PER·PSR)을 계산.
항목-태그 대응표(FIELDS)가 이 모듈의 '문서화된 매핑'이다. 앞에 있는 태그가 우선이다.
"""
import numpy as np
import pandas as pd

PERIODIC_FORMS = {"10-K", "10-K/A", "10-KT", "10-KT/A", "10-Q", "10-Q/A", "10-QT", "10-QT/A",
                  "20-F", "20-F/A", "40-F", "40-F/A"}
TAXONOMIES = ("us-gaap", "ifrs-full")

# kind: flow(기간 합계) / stock(그 날짜의 잔액) / eps(주당) / shares(가중평균 주식 수)
FIELDS = {
    "revenue": ("flow", [("us-gaap", "Revenues"), ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"), ("us-gaap", "SalesRevenueNet"),
                         ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"), ("us-gaap", "SalesRevenueGoodsNet"), ("us-gaap", "SalesRevenueServicesNet"),
                         ("us-gaap", "RegulatedAndUnregulatedOperatingRevenue"), ("us-gaap", "RevenuesNetOfInterestExpense"),
                         ("ifrs-full", "Revenue"), ("ifrs-full", "RevenueFromContractsWithCustomers")]),
    "cost_of_revenue": ("flow", [("us-gaap", "CostOfRevenue"), ("us-gaap", "CostOfGoodsAndServicesSold"), ("us-gaap", "CostOfGoodsSold"), ("us-gaap", "CostOfServices"),
                                 ("ifrs-full", "CostOfSales")]),
    "gross_profit": ("flow", [("us-gaap", "GrossProfit"), ("ifrs-full", "GrossProfit")]),
    "operating_income": ("flow", [("us-gaap", "OperatingIncomeLoss"), ("ifrs-full", "ProfitLossFromOperatingActivities"), ("ifrs-full", "OperatingProfitLossOperating")]),
    "net_income": ("flow", [("us-gaap", "NetIncomeLoss"), ("us-gaap", "ProfitLoss"), ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
                            ("ifrs-full", "ProfitLossAttributableToOwnersOfParent"), ("ifrs-full", "ProfitLoss")]),
    "eps_basic": ("eps", [("us-gaap", "EarningsPerShareBasic"), ("us-gaap", "EarningsPerShareBasicAndDiluted"), ("ifrs-full", "BasicEarningsLossPerShare")]),
    "eps_diluted": ("eps", [("us-gaap", "EarningsPerShareDiluted"), ("us-gaap", "EarningsPerShareBasicAndDiluted"), ("ifrs-full", "DilutedEarningsLossPerShare")]),
    "shares_basic": ("shares", [("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"), ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasicAndDiluted"),
                                ("ifrs-full", "WeightedAverageShares")]),
    "shares_diluted": ("shares", [("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"), ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasicAndDiluted"),
                                  ("ifrs-full", "AdjustedWeightedAverageShares"), ("ifrs-full", "WeightedAverageShares")]),
    "total_assets": ("stock", [("us-gaap", "Assets"), ("ifrs-full", "Assets")]),
    "total_liabilities": ("stock", [("us-gaap", "Liabilities"), ("ifrs-full", "Liabilities")]),
    "equity": ("stock", [("us-gaap", "StockholdersEquity"), ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
                         ("ifrs-full", "EquityAttributableToOwnersOfParent"), ("ifrs-full", "Equity")]),
    "cash": ("stock", [("us-gaap", "CashAndCashEquivalentsAtCarryingValue"), ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
                       ("us-gaap", "Cash"), ("us-gaap", "CashAndDueFromBanks"), ("ifrs-full", "CashAndCashEquivalents")]),
    "inventory": ("stock", [("us-gaap", "InventoryNet"), ("ifrs-full", "Inventories")]),
    "receivables": ("stock", [("us-gaap", "AccountsReceivableNetCurrent"), ("us-gaap", "ReceivablesNetCurrent"), ("us-gaap", "AccountsReceivableNet"),
                              ("ifrs-full", "TradeAndOtherCurrentReceivables"), ("ifrs-full", "CurrentTradeReceivables")]),
    "current_assets": ("stock", [("us-gaap", "AssetsCurrent"), ("ifrs-full", "CurrentAssets")]),
    "current_liabilities": ("stock", [("us-gaap", "LiabilitiesCurrent"), ("ifrs-full", "CurrentLiabilities")]),
    # 빚은 한 태그로 합쳐 나오지 않는 회사가 많아 조각으로 받은 뒤 합친다(add_combined)
    "debt_total": ("stock", [("us-gaap", "LongTermDebt"), ("us-gaap", "DebtLongtermAndShorttermCombinedAmount"),
                             ("us-gaap", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"), ("ifrs-full", "Borrowings")]),
    "debt_noncurrent": ("stock", [("us-gaap", "LongTermDebtNoncurrent"), ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
                                  ("us-gaap", "ConvertibleNotesPayableNoncurrent"), ("ifrs-full", "LongtermBorrowings")]),
    "debt_current_total": ("stock", [("us-gaap", "DebtCurrent"), ("ifrs-full", "CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings")]),
    "ltd_current": ("stock", [("us-gaap", "LongTermDebtCurrent"), ("us-gaap", "LongTermDebtAndCapitalLeaseObligationsCurrent"), ("ifrs-full", "CurrentPortionOfLongtermBorrowings")]),
    "short_borrow": ("stock", [("us-gaap", "ShortTermBorrowings"), ("ifrs-full", "ShorttermBorrowings")]),
    "cfo": ("flow", [("us-gaap", "NetCashProvidedByUsedInOperatingActivities"), ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
                     ("ifrs-full", "CashFlowsFromUsedInOperatingActivities")]),
    "capex": ("flow", [("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"), ("us-gaap", "PaymentsToAcquireProductiveAssets"),
                       ("us-gaap", "PaymentsToAcquireOtherPropertyPlantAndEquipment"),
                       ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
                       ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentIntangibleAssetsOtherThanGoodwillInvestmentPropertyAndOtherNoncurrentAssets")]),
    "dividends_paid": ("flow", [("us-gaap", "PaymentsOfDividends"), ("us-gaap", "PaymentsOfDividendsCommonStock"),
                                ("ifrs-full", "DividendsPaidClassifiedAsFinancingActivities"), ("ifrs-full", "DividendsPaid")]),
    "buybacks": ("flow", [("us-gaap", "PaymentsForRepurchaseOfCommonStock"), ("ifrs-full", "PaymentsToAcquireOrRedeemEntitysShares")]),
}
KIND = {f: k for f, (k, _) in FIELDS.items()}
VALUE_FIELDS = list(FIELDS)
DEBT_PARTS = ["debt_total", "debt_noncurrent", "debt_current_total", "ltd_current", "short_borrow"]
WIDE_FIELDS = [f for f in VALUE_FIELDS if f not in DEBT_PARTS] + ["debt", "fcf"]
RATIO_COLS = ["gross_margin", "op_margin", "net_margin", "fcf_margin", "rev_yoy", "ni_yoy", "eps_yoy", "debt_to_equity", "liab_to_equity", "current_ratio",
              "roe", "pe", "ps", "price", "ttm_revenue", "ttm_net_income", "ttm_eps"]
LONG_COLS = ["cik", "field", "kind", "ptype", "period_start", "period_end", "value", "filed", "accn", "form", "taxonomy", "tag", "unit", "fy", "fp"]
KEY = ["cik", "ptype", "period_end"]

# 기간 길이(일) -> 종류. 52/53주 회사도 들어오게 넉넉하게 잡는다.
DURATION_BINS = [(80, 100, "Q"), (170, 195, "C6"), (260, 285, "C9"), (350, 380, "FY")]
VERSION_TOLERANCE = 0.0005          # 같은 기간 값이 이 비율(0.05%) 이하로만 달라지면(반올림 수준) 새 버전으로 치지 않는다. 정정공시는 항상 남긴다
SNAP_DAYS = 7                        # 잔액(대차대조표) 날짜와 기간 끝 날짜가 이만큼 어긋나도 같은 기간으로 본다

_TAGS = pd.DataFrame([(tax, tag, f, k, i) for f, (k, tags) in FIELDS.items() for i, (tax, tag) in enumerate(tags)],
                     columns=["taxonomy", "tag", "field", "kind", "prio"])
TAG_FILTER = sorted(set(_TAGS["tag"]))


def _dates(df, cols):
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def classify_duration(days):
    """기간 길이(일) -> 'Q'(약 3개월) / 'C6' / 'C9' / 'FY', 해당 없으면 None."""
    if days is None or pd.isna(days):
        return None
    for lo, hi, name in DURATION_BINS:
        if lo <= days <= hi:
            return name
    return None


def _company_currency(d):
    """회사별 보고 통화: 총자산(없으면 금액 사실 전체)의 가장 흔한 단위."""
    money = d[d["kind"].isin(["flow", "stock"]) & ~d["unit"].str.contains("/", regex=False)]
    base = money[money["field"] == "total_assets"]
    base = base if len(base) else money
    cur = base.groupby("cik")["unit"].agg(lambda s: s.value_counts().index[0])
    allm = money.groupby("cik")["unit"].agg(lambda s: s.value_counts().index[0])
    return cur.combine_first(allm)


def extract_long(facts):
    """sec_facts 모양의 표 -> 표준 항목의 사실 표(LONG_COLS). 버전(공시일)별로 값이 달라진 것만 남긴다."""
    if facts is None or len(facts) == 0:
        return pd.DataFrame(columns=LONG_COLS)
    df = facts[facts["form"].isin(PERIODIC_FORMS) & facts["taxonomy"].isin(TAXONOMIES)]
    df = df.merge(_TAGS, on=["taxonomy", "tag"], how="inner")
    df = _dates(df.copy(), ["period_start", "period_end", "filed"])
    df = df[df["value"].notna() & df["period_end"].notna() & df["filed"].notna()]
    df = df[df["period_end"] <= df["filed"]]                    # 보고 기간이 공시일보다 늦은 줄은 제출 오류
    if df.empty:
        return pd.DataFrame(columns=LONG_COLS)
    df["unit"] = df["unit"].astype(str)
    cur = _company_currency(df)
    df["cur"] = df["cik"].map(cur)
    money = df["kind"].isin(["flow", "stock"])
    per_share = df["kind"] == "eps"
    keep = (money & (df["unit"] == df["cur"])) | (per_share & df["unit"].str.endswith("/shares")) | ((df["kind"] == "shares") & (df["unit"] == "shares"))
    df = df[keep].copy()
    df["um"] = (df["unit"] == df["cur"]) | (df["unit"] == df["cur"] + "/shares")
    stock = df["kind"] == "stock"
    df = df[(stock & df["period_start"].isna()) | (~stock & df["period_start"].notna())].copy()
    dur = (df["period_end"] - df["period_start"]).dt.days
    df["ptype"] = np.where(df["kind"] == "stock", "I", None)
    flow = df["kind"] != "stock"
    df.loc[flow, "ptype"] = dur[flow].map(classify_duration)
    df = df[df["ptype"].notna()].copy()
    df["period_start"] = df["period_start"].fillna(pd.Timestamp("1900-01-01"))
    grp = ["cik", "field", "period_start", "period_end"]
    # 같은 기간은 처음 공시된 태그(앵커)만 따라간다: 나중 보고서가 다른 태그(예: 비지배지분 포함 자본)로 적어 값이 달라 보이는 가짜 '재작성'을 막는다.
    # 첫 공시 안에서는 우선순위가 가장 높은 태그 하나가 앵커다.
    first = df.sort_values(grp + ["filed", "um", "prio"], ascending=[True] * 5 + [False, True], kind="stable").drop_duplicates(grp, keep="first")
    df = df.merge(first[grp + ["tag"]].rename(columns={"tag": "anchor"}), on=grp, how="left")
    df = df[df["tag"] == df["anchor"]]                         # 나중 보고서가 다른 태그로만 적은 값은 같은 숫자가 아닐 수 있어 버전으로 치지 않는다
    df = df.sort_values(grp + ["accn", "um", "prio"], ascending=[True] * 5 + [False, True], kind="stable")
    df = df.drop_duplicates(grp + ["accn"], keep="first")
    # 버전: 값이 바뀐 공시만 (정정공시는 값이 같아도 남긴다)
    df = df.sort_values(grp + ["filed", "accn"], kind="stable")
    prev = df.groupby(grp)["value"].shift()
    amend = df["form"].str.endswith("/A")
    changed = (df["value"] - prev).abs() > VERSION_TOLERANCE * prev.abs().clip(lower=1e-9)
    df = df[prev.isna() | changed | amend].copy()
    first = df.groupby(grp)[["fy", "fp"]].transform("first")
    df["fy"], df["fp"] = first["fy"], first["fp"]
    return df[LONG_COLS].reset_index(drop=True)


def _first_versions(d):
    return d.sort_values(["filed", "accn"], kind="stable").groupby(["cik", "field", "period_start", "period_end"], as_index=False).first()


def _q4_from_quarters(fy_idx, q_first, derived):
    """9개월 누적이 없는 회사: 4분기 = 연간 - (1~3분기 값의 합). 같은 회계연도 안의 분기 값이 정확히 3개일 때만."""
    fy = fy_idx.reset_index()
    fy = fy[~fy.duplicated(["cik", "field", "period_end"])]
    if derived:
        have = pd.concat([d[d["fp"] == "Q4"][["cik", "field", "period_end"]] for d in derived]).assign(_h=1)
        need = fy.merge(have, on=["cik", "field", "period_end"], how="left")
        need = need[need["_h"].isna()]
    else:
        need = fy
    cols = ["cik", "field", "period_end", "value", "filed"]
    qs = pd.concat([q_first[cols]] + [d[d["fp"].isin(["Q2", "Q3"])][cols] for d in derived], ignore_index=True)
    qs = qs.drop_duplicates(["cik", "field", "period_end"])
    if need.empty or qs.empty:
        return None
    m = need.merge(qs, on=["cik", "field"], suffixes=("", "_q"))
    m = m[(m["period_end_q"] > m["period_start"]) & (m["period_end_q"] < m["period_end"] - pd.Timedelta(days=60))]
    g = m.groupby(["cik", "field", "period_start", "period_end"], as_index=False).agg(n=("value_q", "size"), s=("value_q", "sum"), fq=("filed_q", "max"))
    g = g[g["n"] == 3]
    if g.empty:
        return None
    r = g.merge(need, on=["cik", "field", "period_start", "period_end"])
    return pd.DataFrame({"cik": r["cik"], "field": r["field"], "kind": r["kind"], "ptype": "Q", "period_start": r["period_start"], "period_end": r["period_end"],
                         "value": r["value"] - r["s"], "filed": r[["filed", "fq"]].max(axis=1), "accn": r["accn"], "form": r["form"], "taxonomy": r["taxonomy"],
                         "tag": r["tag"], "unit": r["unit"], "fy": r["fy"], "fp": "Q4", "derived": True})


def build_periods(long):
    """긴 표 -> 기간 표(ptype 은 Q/Y). 열: cik field ptype period_end value filed accn form taxonomy tag unit fy fp derived."""
    cols = ["cik", "field", "ptype", "period_end", "value", "filed", "accn", "form", "taxonomy", "tag", "unit", "fy", "fp", "derived"]
    if long is None or long.empty:
        return pd.DataFrame(columns=cols)
    out = []
    flows = long[long["ptype"] != "I"]
    stock = long[long["ptype"] == "I"]
    # 연간
    y = flows[flows["ptype"] == "FY"].copy()
    y["ptype"], y["derived"] = "Y", False
    y["fp"] = "FY"
    out.append(y)
    # 분기: 직접 나온 3개월 값
    q = flows[flows["ptype"] == "Q"].copy()
    q["ptype"], q["derived"] = "Q", False
    q["fp"] = q["fp"].where(q["fp"].isin(["Q1", "Q2", "Q3"]), "Q4")
    out.append(q)
    # 분기: 누적 값의 차이 (Q2 = 6개월 - Q1, Q3 = 9개월 - 6개월, Q4 = 연간 - 9개월). 처음 공시된 값끼리 뺀다.
    f = _first_versions(flows[flows["kind"].isin(["flow", "eps"])])
    parts = {t: f[f["ptype"] == t].set_index(["cik", "field", "period_start"]) for t in ("Q", "C6", "C9", "FY")}
    q1 = parts["Q"]
    q1 = q1[~q1.index.duplicated(keep="first")]

    def diff(hi, lo, label):
        a, b = parts[hi] if isinstance(hi, str) else hi, parts[lo] if isinstance(lo, str) else lo
        a = a[~a.index.duplicated(keep="first")]
        b = b[~b.index.duplicated(keep="first")]
        r = a.join(b.add_suffix("_lo"), how="inner").reset_index()
        if r.empty:
            return None
        return pd.DataFrame({"cik": r["cik"], "field": r["field"], "kind": r["kind"], "ptype": "Q", "period_start": r["period_start"], "period_end": r["period_end"],
                             "value": r["value"] - r["value_lo"], "filed": r[["filed", "filed_lo"]].max(axis=1), "accn": r["accn"], "form": r["form"],
                             "taxonomy": r["taxonomy"], "tag": r["tag"], "unit": r["unit"], "fy": r["fy"], "fp": label, "derived": True})
    derived = [r for r in (diff("C6", q1, "Q2"), diff("C9", "C6", "Q3"), diff("FY", "C9", "Q4")) if r is not None]
    fb = _q4_from_quarters(parts["FY"], f[f["ptype"] == "Q"], derived)
    if fb is not None:
        derived.append(fb)
    if derived:
        der = pd.concat(derived, ignore_index=True).sort_values("period_end")
        direct = q[["cik", "field", "period_end"]].drop_duplicates().assign(_d=lambda x: x["period_end"]).sort_values("period_end")
        if len(direct):
            # 같은 분기에 직접 값이 있으면(끝 날짜 ±SNAP_DAYS) 차이로 만든 값은 버린다
            near = pd.merge_asof(der, direct, on="period_end", by=["cik", "field"], direction="nearest", tolerance=pd.Timedelta(days=SNAP_DAYS))
            der = near[near["_d"].isna()].drop(columns=["_d"])
        out.append(der)
    periods = pd.concat([o for o in out if len(o)], ignore_index=True)
    periods = periods[periods["field"].map(KIND).isin(["flow", "eps", "shares"])]

    # 잔액: 연간 끝 / 분기 끝 날짜에 붙인다
    if len(stock):
        ends_all = periods.loc[periods["ptype"] == "Q", ["cik", "period_end"]].drop_duplicates()
        fy_ends = flows[flows["ptype"] == "FY"][["cik", "period_end"]].drop_duplicates()
        for ptype, ends in (("Y", fy_ends), ("Q", ends_all)):
            e = ends.rename(columns={"period_end": "end"}).sort_values("end")
            s = stock.sort_values("period_end")
            m = pd.merge_asof(s, e, left_on="period_end", right_on="end", by="cik", direction="nearest", tolerance=pd.Timedelta(days=SNAP_DAYS))
            m = m[m["end"].notna()].copy()
            if m.empty:
                continue
            m["period_end"] = m["end"]
            m["ptype"] = ptype
            m["derived"] = False
            if ptype == "Q":
                m["fp"] = m["fp"].where(m["fp"].isin(["Q1", "Q2", "Q3"]), "Q4")
            else:
                m["fp"] = "FY"
            periods = pd.concat([periods, m.drop(columns=["end"])], ignore_index=True)
    return periods[cols].reset_index(drop=True)


def to_wide(periods):
    """기간 표 -> (회사, 기간종류, 기간끝, 공시일) 한 줄. 같은 기간의 이전 공시 값은 새 공시일 줄로 이어 채운다(시점 정확)."""
    if periods is None or periods.empty:
        return pd.DataFrame(columns=["cik", "ptype", "period_end", "filed", "fy", "fp", "form", "accn", "taxonomy", "currency", "derived", *VALUE_FIELDS])
    p = periods.sort_values(KEY + ["filed", "accn"], kind="stable")
    vals = p.groupby(KEY + ["filed", "field"])["value"].last().unstack("field")
    for f in VALUE_FIELDS:
        if f not in vals:
            vals[f] = np.nan
    vals = vals[VALUE_FIELDS].reset_index()
    meta = p.groupby(KEY + ["filed"]).agg(form=("form", "last"), accn=("accn", "last"), taxonomy=("taxonomy", "last"), derived=("derived", "any")).reset_index()
    first = p.groupby(KEY).agg(fy=("fy", "first"), fp=("fp", "first")).reset_index()
    money = p[p["field"].map(KIND).isin(["flow", "stock"])]
    cur = money.groupby(KEY)["unit"].agg(lambda s: s.value_counts().index[0]).rename("currency").reset_index()
    w = vals.merge(meta, on=KEY + ["filed"]).merge(first, on=KEY, how="left").merge(cur, on=KEY, how="left")
    w = w.sort_values(KEY + ["filed"], kind="stable").reset_index(drop=True)
    w[VALUE_FIELDS] = w.groupby(KEY)[VALUE_FIELDS].ffill()
    w["derived"] = w.groupby(KEY)["derived"].cummax()
    return w


def add_combined(w):
    """빚(debt)·잉여현금흐름(fcf)·매출총이익 보충을 계산한다. 조각 열은 지운다."""
    w = w.copy()
    cur = w[["debt_current_total"]].squeeze(axis=1)
    cur = cur.where(cur.notna(), w[["ltd_current", "short_borrow"]].sum(axis=1, min_count=1))
    nc = w["debt_noncurrent"]
    parts = pd.concat([nc, cur], axis=1).sum(axis=1, min_count=1)
    w["debt"] = w["debt_total"].where(w["debt_total"].notna(), parts)
    w["gross_profit"] = w["gross_profit"].where(w["gross_profit"].notna(), w["revenue"] - w["cost_of_revenue"])
    w["fcf"] = w["cfo"] - w["capex"].abs()
    return w.drop(columns=DEBT_PARTS)


def _safe_div(a, b):
    return a / b.where(b != 0)


def _growth(cur, prev):
    """증가율: 이전 값이 0 이하이면 정의하지 않는다(NaN)."""
    return (cur - prev) / prev.where(prev > 0)


def _asof(w, pcol, cols, by_ptype=None):
    """w 의 각 줄에 대해 기간 pcol(period_end 값) 의 '그 줄 공시일까지 알려진 최신 버전' 값을 가져온다. 반환: w 와 같은 인덱스의 표(접두 없음)."""
    left = w[["cik", "ptype", "filed", pcol]].rename(columns={pcol: "period_end"})
    if by_ptype:
        left = left.assign(ptype=by_ptype)
    left = left[left["period_end"].notna()].reset_index().sort_values("filed")
    right = w[["cik", "ptype", "period_end", "filed", *cols]].sort_values("filed")
    m = pd.merge_asof(left, right, on="filed", by=["cik", "ptype", "period_end"])
    return m.set_index("index")[cols]


def add_ratios(w, price=None):
    """비율 계산. price: (cik, filed, price) 표(공시일 종가) 또는 None."""
    w = add_combined(w).reset_index(drop=True)
    if w.empty:
        for c in RATIO_COLS:
            w[c] = np.nan
        return w
    u = w[KEY].drop_duplicates().sort_values(KEY)
    for k in range(1, 5):
        u[f"p{k}"] = u.groupby(["cik", "ptype"])["period_end"].shift(k)
        gap = (u["period_end"] - u[f"p{k}"]).dt.days
        lo, hi = k * 80, k * 105
        ok_q = (u["ptype"] == "Q") & gap.between(lo, hi)
        ok_y = (u["ptype"] == "Y") & (k == 1) & gap.between(340, 390)
        u[f"p{k}"] = u[f"p{k}"].where(ok_q | ok_y)
    w = w.merge(u, on=KEY, how="left")
    if price is not None and len(price):
        w = w.drop(columns=["price"], errors="ignore").merge(price[["cik", "filed", "price"]].drop_duplicates(["cik", "filed"]), on=["cik", "filed"], how="left")
    else:
        w["price"] = np.nan
    base = ["revenue", "net_income", "eps_diluted"]
    prior = {k: _asof(w, f"p{k}", base).reindex(w.index) for k in range(1, 5)}
    isq = w["ptype"] == "Q"
    for c, out in (("revenue", "ttm_revenue"), ("net_income", "ttm_net_income"), ("eps_diluted", "ttm_eps")):
        s = w[c].copy()
        q_sum = w[c] + prior[1][c] + prior[2][c] + prior[3][c]
        w[out] = np.where(isq, q_sum, s)
    yoy_ref = {c: np.where(isq, prior[4][c], prior[1][c]) for c in base}
    w["rev_yoy"] = _growth(w["revenue"], pd.Series(yoy_ref["revenue"], index=w.index))
    w["ni_yoy"] = _growth(w["net_income"], pd.Series(yoy_ref["net_income"], index=w.index))
    w["eps_yoy"] = _growth(w["eps_diluted"], pd.Series(yoy_ref["eps_diluted"], index=w.index))
    rev = w["revenue"].where(w["revenue"] > 0)
    w["gross_margin"] = w["gross_profit"] / rev
    w["op_margin"] = w["operating_income"] / rev
    w["net_margin"] = w["net_income"] / rev
    w["fcf_margin"] = w["fcf"] / rev
    eq = w["equity"].where(w["equity"] > 0)
    w["debt_to_equity"] = w["debt"] / eq
    w["liab_to_equity"] = w["total_liabilities"] / eq
    w["current_ratio"] = _safe_div(w["current_assets"], w["current_liabilities"].where(w["current_liabilities"] > 0))
    w["roe"] = w["ttm_net_income"] / eq
    # 주식 수: 그 줄에 없으면(4분기) 같은 기간 끝의 연간 줄에서
    sh = w["shares_diluted"].where(w["shares_diluted"].notna(), w["shares_basic"])
    if sh.isna().any():
        fb = _asof(w, "period_end", ["shares_diluted", "shares_basic"], by_ptype="Y")
        fbs = fb["shares_diluted"].where(fb["shares_diluted"].notna(), fb["shares_basic"]).reindex(w.index)
        sh = sh.where(sh.notna(), fbs)
    usd = w["currency"] == "USD"
    w["pe"] = np.where(usd & (w["ttm_eps"] > 0), w["price"] / w["ttm_eps"].where(w["ttm_eps"] > 0), np.nan)
    w["ps"] = np.where(usd & (w["ttm_revenue"] > 0), w["price"] * sh / w["ttm_revenue"].where(w["ttm_revenue"] > 0), np.nan)
    return w.drop(columns=[f"p{k}" for k in range(1, 5)])


def build(facts, price_fn=None):
    """facts(sec_facts 모양) -> (사실 표 long, 시점 정확 재무표 wide). price_fn(wide)-> (cik, filed, price) 표 또는 None."""
    long = extract_long(facts)
    wide = to_wide(build_periods(long))
    price = price_fn(wide) if (price_fn and len(wide)) else None
    return long, add_ratios(wide, price)


# ---------------------------------------------------------------- 사이트용 요약
SUMMARY_FIELDS = ["revenue", "operating_income", "net_income", "eps_diluted", "fcf", "debt", "cash"]
SUMMARY_RATIOS = ["gross_margin", "op_margin", "net_margin", "rev_yoy", "ni_yoy", "debt_to_equity", "current_ratio", "roe", "pe", "ps"]
SUMMARY_MONEY = ["revenue", "operating_income", "net_income", "fcf", "debt", "cash"]
N_ANNUAL, N_QUARTER = 5, 8


def latest_versions(w):
    """(회사, 기간) 마다 가장 최근 공시 줄 하나."""
    return w.sort_values(KEY + ["filed"], kind="stable").groupby(KEY, as_index=False).tail(1)


def summary_rows(w, n_annual=N_ANNUAL, n_quarter=N_QUARTER):
    """사이트가 읽는 요약: 회사별 최근 연간 n_annual 개 + 분기 n_quarter 개의 핵심 항목(가장 최근 공시 기준). 금액은 천 단위(통화 단위의 1/1000), 비율은 소수 4자리."""
    lv = latest_versions(w)
    lv = lv.sort_values(["cik", "ptype", "period_end"], ascending=[True, True, False])
    lim = lv["ptype"].map({"Y": n_annual, "Q": n_quarter})
    lv = lv[lv.groupby(["cik", "ptype"]).cumcount() < lim]
    out = lv[["cik", "ptype", "period_end", "fy", "fp", "filed", "form", "taxonomy", "currency", "derived", *SUMMARY_FIELDS, *SUMMARY_RATIOS]].copy()
    for c in SUMMARY_MONEY:
        out[c] = (out[c] / 1000).round(0)
    out["eps_diluted"] = out["eps_diluted"].round(3)
    for c in SUMMARY_RATIOS:
        out[c] = out[c].round(3)
    out["period_end"] = pd.to_datetime(out["period_end"]).dt.strftime("%Y-%m-%d")
    out["filed"] = pd.to_datetime(out["filed"]).dt.strftime("%Y-%m-%d")
    out["derived"] = out["derived"].astype(int)
    return out.sort_values(["cik", "ptype", "period_end"], ascending=[True, True, False]).reset_index(drop=True)
