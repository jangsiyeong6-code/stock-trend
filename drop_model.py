"""크게 떨어질 확률 (7차 연구의 '2단계 모델'을 앱에서 쓰는 코드; 규칙 기반 통계, AI 호출 없음).

1단계: 시장(SPY)이 h주 안에 크게(−3/−6/−10/−12%) 빠질 확률 = 로지스틱(VIX 수준, 신용 스프레드, SPY 40주선 대비·52주 낙폭·13주 수익).
2단계: 그 시장 확률에 종목의 변동성·베타·고유 변동성·최근 4주 최고 수익·52주 저점 대비·모멘텀을 더해,
       이 종목이 h주 안에 −5/−10/−20/−20% 넘게 떨어질 확률을 낸다.
계수는 data/drop_model.json (build_drop_model.py 가 만든다). 앱은 가격·VIX·신용 스프레드만 실시간으로 받아 특성을 계산한다.
신용 스프레드(FRED)를 못 받으면 그 입력이 없는 모델로 계산하고, VIX·가격을 못 받으면 계산하지 않는다.
"""
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).parent / "data" / "drop_model.json"
SCORECARD_PATH = Path(__file__).parent / "data" / "drop_scorecard.json"
HORIZONS = (1, 4, 12, 26)
LABELS = {1: "1주 안에 5% 넘게", 4: "한 달 안에 10% 넘게", 12: "12주 안에 20% 넘게", 26: "6개월 안에 20% 넘게"}
SHORT = {1: "1주 −5%", 4: "1개월 −10%", 12: "12주 −20%", 26: "6개월 −20%"}
RANGE_ONLY = {26}                         # 덜 정확해서 구간으로만 보여주는 목표
MARKET_FEATURES = ["vix_l", "credit", "spy_tr", "spy_dd", "spy13"]
MARKET_FEATURES_NO_CREDIT = ["vix_l", "spy_tr", "spy_dd", "spy13"]
STOCK_FEATURES = ["lvol", "ivol", "beta", "max4", "low52", "mom"]
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y"
MIN_WEEKS = 56                            # 52주 특성을 만들 만큼의 주간 자료


class Unavailable(Exception):
    """확률을 지금 계산할 수 없다 (자료 부족·다운로드 실패)."""


# ---------------------------------------------------------------- 로지스틱 (research/predict_experiments.py 의 fit_logit 과 같은 방식)

def fit_logit(X, y, lam=1.0, iters=50):
    """표준화 + L2 로지스틱(IRLS). 훈련 구간의 1–99% 로 특성을 잘라 극단값 영향을 줄인다. 계수는 JSON 으로 저장 가능한 dict."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    lo, hi = np.percentile(X, [1, 99], axis=0)
    Xc = np.clip(X, lo, hi)
    mu, sd = Xc.mean(0), Xc.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.column_stack([np.ones(len(X)), (Xc - mu) / sd])
    w = np.zeros(Z.shape[1])
    pen = np.eye(Z.shape[1]) * lam
    pen[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        s = np.clip(p * (1 - p), 1e-6, None)
        step = np.linalg.solve(Z.T @ (Z * s[:, None]) + pen, Z.T @ (y - p) - pen @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return {"lo": lo.tolist(), "hi": hi.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}


def predict_logit(m, X):
    X = np.atleast_2d(np.asarray(X, float))
    Z = np.column_stack([np.ones(len(X)), (np.clip(X, m["lo"], m["hi"]) - np.asarray(m["mu"])) / np.asarray(m["sd"])])
    return 1 / (1 + np.exp(-Z @ np.asarray(m["w"])))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stock_matrix(lp, f):
    """2단계 입력: logit(시장 확률), 종목 특성 6개, 베타 x logit, 고유 변동성 x logit (7차 '2단계'와 같다)."""
    lp = np.asarray(lp, float)
    return np.column_stack([lp, *[np.asarray(f[c], float) for c in STOCK_FEATURES],
                            np.asarray(f["beta"], float) * lp, np.asarray(f["ivol"], float) * lp])


# ---------------------------------------------------------------- 주간 특성 (research/predict_experiments7.py 의 정의와 같다)

def weekly_close(daily):
    """일별 종가 -> 주간(일요일 시작) 마지막 거래일 값. 아직 끝나지 않은 이번 주는 지금까지의 마지막 값."""
    daily = daily.dropna().sort_index()
    wk = daily.groupby(daily.index.to_period("W-SAT").start_time).last()
    return wk.reindex(pd.date_range(wk.index.min(), wk.index.max(), freq="7D"))


def market_features(spy_d, vix_d, credit_d=None):
    """주간 시장 상태: vix_l, credit(있으면), spy_tr, spy_dd, spy13."""
    spy = weekly_close(spy_d)
    mk = pd.DataFrame(index=spy.index)
    mk["vix_l"] = np.log(weekly_close(vix_d).reindex(spy.index).clip(lower=5))
    if credit_d is not None and len(credit_d.dropna()):
        cr = credit_d.dropna().sort_index()
        daily_idx = spy_d.dropna().index
        crd = cr.reindex(cr.index.union(daily_idx)).ffill().reindex(daily_idx)
        mk["credit"] = weekly_close(crd).reindex(spy.index)
    mk["spy_tr"] = spy / spy.rolling(40, min_periods=30).mean() - 1
    mk["spy_dd"] = spy / spy.rolling(52, min_periods=40).max() - 1
    mk["spy13"] = spy / spy.shift(13) - 1
    return mk


def stock_features(stock_d, spy_d):
    """주간 종목 특성 6개 + 그 주 변동(move)."""
    cw, spy = weekly_close(stock_d), weekly_close(spy_d)
    spy = spy.reindex(cw.index)
    ret, sret = cw / cw.shift(1) - 1, spy / spy.shift(1) - 1
    var_s = sret.rolling(52, min_periods=40).var()
    beta = ret.rolling(52, min_periods=40).cov(sret) / var_s
    idio = (ret.rolling(52, min_periods=40).var() - beta ** 2 * var_s).clip(lower=1e-8)
    out = pd.DataFrame({"move": ret, "lvol": np.log(ret.rolling(26, min_periods=20).std().clip(lower=1e-4)), "beta": beta,
                        "ivol": np.log(np.sqrt(idio)), "max4": ret.rolling(4, min_periods=3).max(),
                        "low52": cw / cw.rolling(52, min_periods=40).min() - 1, "mom": cw.shift(4) / cw.shift(52) - 1})
    return out


# ---------------------------------------------------------------- 예측

def load_model(path=MODEL_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def current_features(stock_d, spy_d, vix_d, credit_d=None):
    """가장 최근 시점의 (시장 특성 dict, 종목 특성 dict, 이번 주 변동, 평소 주간 변동). 모자라면 Unavailable."""
    for name, s in (("종목 가격", stock_d), ("SPY", spy_d), ("VIX", vix_d)):
        if s is None or len(s.dropna()) < 10:
            raise Unavailable(f"{name} 자료를 받지 못했습니다")
    if weekly_close(stock_d).notna().sum() < MIN_WEEKS:
        raise Unavailable("상장 기간이 짧아 1년치 주간 자료가 모자랍니다")
    mk = market_features(spy_d, vix_d, credit_d)
    sf = stock_features(stock_d, spy_d)
    m, s = mk.iloc[-1], sf.iloc[-1]
    need = [c for c in MARKET_FEATURES_NO_CREDIT if not np.isfinite(m[c])] + [c for c in STOCK_FEATURES if not np.isfinite(s[c])]
    if need:
        raise Unavailable("계산에 필요한 값이 모자랍니다: " + ", ".join(need))
    weekly_ret = (weekly_close(stock_d).pct_change()).dropna()
    usual = float(weekly_ret.iloc[-52:].std()) if len(weekly_ret) >= 20 else None
    credit = float(m["credit"]) if "credit" in m.index and np.isfinite(m["credit"]) else None
    return ({**{c: float(m[c]) for c in MARKET_FEATURES_NO_CREDIT}, "credit": credit},
            {c: float(s[c]) for c in STOCK_FEATURES}, float(s["move"]) if np.isfinite(s["move"]) else None, usual)


def recalibrate(p, recal):
    """2단계 확률을 '그때 종목 목록' 기준으로 보정: sigmoid(a + b * logit(p)). 보정 계수가 없으면 그대로 (build_drop_recalibration.py)."""
    if not recal:
        return p
    z = float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))))
    return float(1 / (1 + np.exp(-(recal["a"] + recal["b"] * z))))


def drop_probabilities(model, market, stock):
    """목표별 {p, p_market, 평균, ...}. market['credit'] 이 None 이면 신용 스프레드 없는 모델."""
    variant = "full" if market.get("credit") is not None else "no_credit"
    feats = MARKET_FEATURES if variant == "full" else MARKET_FEATURES_NO_CREDIT
    out = {}
    for h in HORIZONS:
        spec = model["horizons"][str(h)]
        p_mkt = float(predict_logit(spec["part1"][variant], [[market[c] for c in feats]])[0])
        X = stock_matrix([float(logit(p_mkt))], {k: [v] for k, v in stock.items()})
        if spec.get("regime_features"):                                    # 그때 종목 목록으로 다시 맞춘 목표: 시장 국면 특성이 2단계에 직접 들어간다
            X = np.column_stack([X, [[market[c] for c in spec["regime_features"]]]])
        p_raw = float(predict_logit(spec["part2"][variant], X)[0])
        p = recalibrate(p_raw, spec.get("recalibration"))
        out[h] = {"p": p, "p_raw": p_raw, "p_market": p_mkt, "average": spec["base_rate"], "drop": spec["drop"], "mkt_cut": spec["mkt_cut"],
                  "range_half": spec.get("range_half", 0.0), "variant": variant}
    return out


def round5(x):
    return int(round(x * 100 / 5.0) * 5)


def range_text(p, half):
    """6개월처럼 덜 정확한 확률은 오차 폭을 반영한 5% 단위 구간으로 보여준다 (예: 15–25%)."""
    lo, hi = round5(max(0.0, p - half)), round5(min(1.0, p + half))
    if hi <= lo:
        hi = lo + 5
    return f"{lo}–{hi}%"


def percent(p):
    return f"{p * 100:.0f}%"


def predict_for(model, stock_d, spy_d, vix_d, credit_d=None):
    market, stock, move, usual = current_features(stock_d, spy_d, vix_d, credit_d)
    return {"probabilities": drop_probabilities(model, market, stock), "week_move": move, "usual_move": usual,
            "credit_used": market["credit"] is not None, "market": market}


# ---------------------------------------------------------------- 자료 받기 (앱에서 실시간, 실패하면 Unavailable / None)

def fetch_prices(symbols, years=2):
    """yfinance 일별 수정종가 {symbol: Series}. 못 받은 것은 빠진다."""
    import yfinance as yf
    start = (pd.Timestamp.today().normalize() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
    data = yf.download(list(symbols), start=start, auto_adjust=True, progress=False, group_by="column", threads=False)
    if data is None or data.empty:
        return {}
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].rename(columns={"Close": symbols[0]})
    close.index = pd.DatetimeIndex(close.index).tz_localize(None) if close.index.tz is not None else pd.DatetimeIndex(close.index)
    return {c: close[c].dropna() for c in close.columns if close[c].notna().any()}


def fetch_credit(timeout=10):
    """FRED BAA10Y(회사채 Baa − 10년 국채 스프레드) 일별. 실패하면 None."""
    try:
        with urllib.request.urlopen(FRED_URL, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        df = pd.read_csv(io.StringIO(raw), na_values=["."])
        df.columns = ["date", "credit"]
        df["date"] = pd.to_datetime(df["date"])
        s = df.set_index("date")["credit"].dropna()
        return s if len(s) > 100 else None
    except Exception:
        return None


def compute_live(symbol, model, prices=None, credit="fetch"):
    """한 종목의 지금 확률. 반환 dict(predict_for) 또는 Unavailable."""
    if prices is None:
        try:
            prices = fetch_prices([symbol, "SPY", "^VIX"])
        except Exception as exc:  # noqa: BLE001
            raise Unavailable("가격 자료를 받지 못했습니다") from exc
    if symbol not in prices:
        raise Unavailable("이 종목의 가격 자료를 받지 못했습니다")
    for need in ("SPY", "^VIX"):
        if need not in prices:
            raise Unavailable(f"{need} 자료를 받지 못했습니다")
    credit_d = fetch_credit() if isinstance(credit, str) else credit
    return predict_for(model, prices[symbol], prices["SPY"], prices["^VIX"], credit_d)


# ---------------------------------------------------------------- 보여줄 문장

ACCURACY_LINE = ("2017년 12월부터 '그때 시가총액 3억 달러 이상이던 종목'(지금은 작아졌거나 사라진 종목 포함)으로 같은 방식으로 맞춰 보고, 2022년 이후만 따로 시험하니 "
                 "1주·1개월·12주 확률은 실제와 평균 1–2%p 차이였고 하락장이던 2022년에는 실제보다 3–5%p 낮게 나왔습니다. "
                 "확률이 높다고 한 경우에는 실제가 더 높은 편이었습니다. 과거 통계일 뿐 앞으로를 약속하지 않습니다.")
SMALL_NOTE = "작은 종목은 같은 방식으로 맞춰 본 오차가 더 클 수 있어 숫자를 더 느슨하게 보세요."
RANGE_NOTE = "6개월 확률은 오차가 더 커서(평균 3%p, 하락장이던 2022년에는 8%p) 구간으로만 보여줍니다."


def comparison_text(p, average):
    """종목 확률을 전체 평균과 견주는 말."""
    if average <= 0:
        return ""
    ratio = p / average
    if ratio >= 1.25:
        return "평균보다 높습니다"
    if ratio <= 0.8:
        return "평균보다 낮습니다"
    return "평균과 비슷합니다"


def move_line(usual, week_move=None):
    if usual is None:
        return ""
    text = f"이 종목은 평소 한 주에 ±{usual * 100:.1f}% 안팎으로 움직입니다 (최근 1년)."
    if week_move is not None and abs(week_move) < 0.03:
        text += " 이번 주 변동은 3% 미만이라, 모델이 학습한 '크게 움직인 주'와는 조금 다른 상황입니다."
    return text


def load_scorecard(path=SCORECARD_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def record_table(target):
    """보정표: 예측 구간별로 앱이 말한 평균 확률과 실제로 떨어진 비율."""
    return pd.DataFrame([{"앱이 말한 확률(평균)": percent(r["예측 평균"]), "실제로 떨어진 비율": percent(r["실제 비율"]), "건수": f"{r['건수']:,}"}
                         for r in target["구간"]])
