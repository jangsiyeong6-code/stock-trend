import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import data_sources as ds  # noqa: E402
import predict_experiments3 as p3  # noqa: E402


def test_cluster_z_and_blocks():
    weeks = pd.date_range("2022-01-02", periods=8, freq="7D").repeat(3)
    assert len(set(p3.block_ids(weeks, 1))) == 8
    assert len(set(p3.block_ids(weeks, 4))) == 2
    v = np.tile([1.0, 1.0, 1.0], 8)
    m, se, z = p3.cluster_z(p3.block_ids(weeks, 1), v)
    assert m == 1.0 and se == 0.0 and z == 0.0
    rng = np.random.default_rng(0)
    m, se, z = p3.cluster_z(p3.block_ids(weeks, 1), rng.normal(size=24) + 5)
    assert abs(z) > 5 and se > 0
    assert 0 <= p3.norm_cdf(-3) < 0.01 and abs(p3.norm_cdf(0) - 0.5) < 1e-12


def test_hmm_finds_high_vol_state_and_filter_is_causal():
    rng = np.random.default_rng(1)
    r = np.concatenate([rng.normal(0.002, 0.01, 300), rng.normal(-0.003, 0.04, 100), rng.normal(0.002, 0.01, 300)])
    par = p3.fit_hmm2(r[:500])
    assert par["sd"][1] > 2 * par["sd"][0]
    p = p3.filter_hmm2(par, r)
    assert p[320:395].mean() > 0.8 and p[100:290].mean() < 0.2
    r2 = r.copy()
    r2[500:] += 0.5                                         # 미래를 바꿔도 과거 확률은 그대로
    assert np.allclose(p3.filter_hmm2(par, r2)[:500], p[:500])


def test_seasonality_uses_only_prior_years():
    weeks = pd.date_range("2017-01-01", "2022-12-31", freq="7D")
    rng = np.random.default_rng(2)
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.002, 0.03, (len(weeks), 2)), axis=0), index=weeks, columns=["A", "B"])
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0.001, 0.01, len(weeks))), index=weeks)
    s1 = p3.seasonality(close, spy, weeks)
    c2, sp2 = close.copy(), spy.copy()
    c2.loc["2022-06-01":] *= 4                              # 2022 하반기를 바꿔도 그 전 값은 같아야 한다
    sp2.loc["2022-06-01":] *= 3
    s2 = p3.seasonality(c2, sp2, weeks)
    pd.testing.assert_frame_equal(s1.loc[:"2022-05-01"], s2.loc[:"2022-05-01"])
    assert s1.loc[:"2018-12-31"].isna().all().all()         # 같은 달 과거 2개 미만이면 값 없음


def test_leadlag_excludes_self_and_uses_top_caps():
    weeks = pd.date_range("2022-01-02", periods=5, freq="7D")
    names = [f"S{i}" for i in range(10)]
    ret = pd.DataFrame(0.0, index=weeks, columns=names)
    ret[["S0", "S1", "S2", "S3", "S4"]] = 0.10
    sector = pd.Series({n: "X" for n in names})
    mcap = {n: 100 - i for i, n in enumerate(names)}       # S0..S4 가 대형
    lead, sec = p3.leadlag(ret, pd.Series(0.0, index=weeks), sector, mcap)
    assert np.isnan(lead["S0"]).all() and np.allclose(lead["S9"], 0.10)
    assert np.allclose(sec["S9"], 0.05)


def test_fs_filings_ttm_fscore_and_point_in_time():
    # 한 회사: FY2020 10-K(연 순이익 100) -> 2021 Q1 10-Q(분기 30, 전년 같은 분기 20) => TTM = 100 + 30 - 20 = 110
    def row(form, fp, period, filed, tag, qtrs, prior, value):
        return dict(cik=1, form=form, fp=fp, period=pd.Timestamp(period), filed=pd.Timestamp(filed), tag=tag, qtrs=qtrs,
                    prior=prior, value=value)
    rows = []
    k = ("10-K", "FY", "2020-12-31", "2021-02-20")
    for tag, cur, pri, q in [("NetIncomeLoss", 100, 80, 4), ("NetCashProvidedByUsedInOperatingActivities", 150, 90, 4),
                             ("Revenues", 1000, 900, 4), ("GrossProfit", 400, 340, 4)]:
        rows += [row(*k, tag, q, False, cur), row(*k, tag, q, True, pri)]
    for tag, cur, pri in [("Assets", 1000, 950), ("AssetsCurrent", 500, 400), ("LiabilitiesCurrent", 200, 200)]:
        rows += [row(*k, tag, 0, False, cur), row(*k, tag, 0, True, pri)]
    q1 = ("10-Q", "Q1", "2021-03-31", "2021-05-05")
    rows += [row(*q1, "NetIncomeLoss", 1, False, 30), row(*q1, "NetIncomeLoss", 1, True, 20),
             row(*q1, "Assets", 0, False, 1100), row(*q1, "Assets", 0, True, 1000),
             row(*q1, "EarningsPerShareDiluted", 1, False, 0.5), row(*q1, "EarningsPerShareDiluted", 1, True, 0.3)]
    f = p3.fs_filings(pd.DataFrame(rows)).set_index("form")
    assert f.loc["10-K", "ni_ttm"] == 100
    assert f.loc["10-Q", "ni_ttm"] == 110
    assert np.isclose(f.loc["10-Q", "eps_diff"], 0.2)
    assert np.isclose(f.loc["10-K", "accruals"], (100 - 150) / 1000)
    assert np.isclose(f.loc["10-K", "asset_growth"], 1000 / 950 - 1)
    assert pd.isna(f.loc["10-K", "eps_diff"])
    assert f.loc["10-K", "fscore"] >= 5 and f.loc["10-Q", "fscore"] == f.loc["10-K", "fscore"]   # 10-K 값이 다음 분기로 이어짐
    assert f.loc["10-Q", "filed"] > f.loc["10-K", "filed"]


def test_insider_zip_reduction_and_headers(tmp_path, monkeypatch):
    import io
    import zipfile
    files = {
        "SUBMISSION.tsv": "ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERTRADINGSYMBOL\na1\t05-MAR-2021\t4\tAAA\na2\t06-MAR-2021\t4\tAAA\na3\t06-MAR-2021\t5\tBBB\n",
        "NONDERIV_TRANS.tsv": "ACCESSION_NUMBER\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\na1\tP\t100\t10\na2\tS\t50\t10\na2\tA\t10\t1\na3\tP\t1\t1\n",
        "REPORTINGOWNER.tsv": "ACCESSION_NUMBER\tRPTOWNERCIK\na1\t11\na2\t12\na3\t13\n",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, t in files.items():
            z.writestr(n, t)
    d = ds.reduce_insider_zip(buf.getvalue())
    assert len(d) == 2                                      # 코드 A 와 Form 5 는 제외
    assert sorted(d["sign"]) == [-1.0, 1.0] and d.loc[d["sign"] > 0, "value"].iloc[0] == 1000
    monkeypatch.delenv("STOCK_TREND_SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError) as err:
        ds.sec_headers()
    assert "STOCK_TREND_SEC_USER_AGENT" in str(err.value)
    monkeypatch.setenv("STOCK_TREND_SEC_USER_AGENT", "secret-ua-value")
    assert ds.sec_headers()["User-Agent"] == "secret-ua-value"


def test_no_user_agent_value_in_repo_files():
    root = Path(__file__).resolve().parent.parent
    ua = __import__("os").environ.get("STOCK_TREND_SEC_USER_AGENT")
    if not ua:
        pytest.skip("env var not set")
    for p in [root / "research" / "data_sources.py", root / "research" / "predict_experiments3.py",
              root / "docs" / "PREDICTION_RESEARCH.md"]:
        assert ua not in p.read_text(encoding="utf-8")


def test_run_model_logit_vs_base_and_choose_by_validation():
    rng = np.random.default_rng(5)
    n = 12000
    weeks = pd.date_range("2018-01-07", periods=300, freq="7D").repeat(n // 300)
    d = pd.DataFrame({"week": weeks, "f": rng.normal(size=n), "g": rng.normal(size=n)})
    d["ex1"] = d["f"] * 0.02 + rng.normal(size=n) * 0.02
    tr, te = d.iloc[:7000], d.iloc[7000:]
    r, p = p3.run_model(tr, te, "ex1", ["f"], "logit", 1, "t", count=False)
    assert r["Brier 차이"] < 0 and r["p(개선)"] < 0.01 and r["AUC"] > 0.6
    r2, _ = p3.run_model(tr, te, "ex1", ["g"], "logit", 1, "noise", ref_series=p, count=False)
    assert r2["참조 대비 차이"] > 0 and r2["Brier 차이"] > -0.001
    c = p3.choose_by_validation(d.assign(week=pd.date_range("2018-01-07", periods=n, freq="1D")), "ex1", ["f"], "l2", 1, "C", (0.003, 0.3))
    assert c in (0.003, 0.3)
    r3, _ = p3.run_model(tr, te, "ex1", ["f", "g"], "l1", 1, "l1", count=False, C=0.3)
    assert r3 is not None and r3["Brier 차이"] < 0
    r4, _ = p3.run_model(tr, te, "ex1", ["f", "g"], "knn", 1, "knn", count=False, k=100)
    assert r4 is not None and r4["AUC"] > 0.55
