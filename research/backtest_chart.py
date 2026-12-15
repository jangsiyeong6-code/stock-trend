"""차트(기술적 분석) 기법 과거 시험 — 실제 주문·증권사 연결·API 키 없이, 과거 가격으로만 '그 규칙을 따랐다면' 을 계산한다.
(MA 시점, 골든크로스, MACD 교차, 돈치안/터틀, RSI(2), 볼린저 되돌림은 다른 작업에서 시험한다. 여기서는 나머지 기법만.)

정직한 시험 틀 (research/backtest_algo.py 와 같은 정신):
  - 규칙·숫자는 교과서 표준값으로 결과를 보기 전에 고정. 변형은 기법 함수가 돌려주는 목록(VARIANT 이름)이 전부다. 맞추는(fit) 값 없음.
  - 그날 종가로 판단하고 '다음 거래일 시가'에 거래 (민감도로 '다음 거래일 종가' 도 계산). 미래 자료 사용 없음
    (피벗은 k일 뒤에야 확정, 일목 구름은 26일 앞으로 밀기, 커널 평활은 창 안의 자료만) — tests/test_backtest_chart.py 가 잘라서 비교해 확인.
  - 비용: 한쪽 0.15% (매수·매도 각각). 세금: 해외주식 양도세 22%, 연 250만 원 공제, 시작 1억 원 (backtest_algo.tax_after 와 같은 근사).
  - 현금(안 들고 있는 날)은 3개월 단기국채(^IRX) 이자.
  - 롱 온리: 신호 상태면 100% 보유, 아니면 현금.
기법 두 종류:
  상태형(pos)  지표가 '사라' 상태인 동안 보유 (예: 스토캐스틱 과매도 진입 → 과매수 청산).
  사건형(event) 신호가 뜬 날 이후 정해진 일수만 보유 (캔들 5거래일, 차트 패턴 21거래일).
  모든 변형에 대해 '신호 이후 1일·1주(5일)·1개월(21일)' 수익을 같은 종목의 무조건 평균과 비교한다 (사서 신호=매수 시작, 청산·약세 신호=bear).
여러 번 시험한 효과 보정: 노출 맞춘 보유 대비 초과수익에 대한 White 현실 확인(블록 부트스트랩)과 디플레이티드 샤프 (Bailey–López de Prado).
2010년 전/후로 나눠 보고, 해마다 '직전 5년 최고 변형' 을 골라 쓰는 걸어가기 시험도 한다.

    python research/backtest_chart.py [--out research/results_chart.json] [--log research/cache/chart/chart.log] [--workers 6]
"""
import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from backtest_algo import START_KRW, tax_after, tax_deferred  # noqa: E402

CACHE = HERE / "cache" / "chart"
CODE_VERSION = "v2"
COST = 0.0015                       # 한쪽 0.15%
ANN = 252
START_BAR = 300                     # 지표가 안정되는 데 필요한 첫 거래일 수 (모든 기법·보유 공통 시작)
SPLIT = pd.Timestamp("2010-01-01")
HORIZONS = (1, 5, 21)
HOLD_CANDLE, HOLD_PATTERN = 5, 21
KEY_YEARS = (2008, 2020, 2022)
INDEX_ETFS = {"SPY": "S&P 500", "QQQ": "나스닥 100", "DIA": "다우", "IWM": "러셀 2000", "MDY": "S&P 400"}
SECTOR_ETFS = {"XLK": "기술", "XLF": "금융", "XLE": "에너지", "XLV": "헬스케어", "XLY": "경기소비재", "XLP": "필수소비재",
               "XLI": "산업재", "XLB": "소재", "XLU": "유틸리티"}
N_STOCKS, STOCK_POOL, STOCK_MAX_FIRST = 60, 120, pd.Timestamp("2005-12-31")


def log(msg, path=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ======================================================================= 자료

def clean_prices(raw):
    """yfinance(auto_adjust=False) 표 -> 배당·분할 반영 시가/고가/저가/종가 + 거래량 (열 o,h,l,c,v). 이상한 행은 뺀다."""
    r = raw.copy()
    if isinstance(r.columns, pd.MultiIndex):
        r.columns = r.columns.get_level_values(0)
    f = (r["Adj Close"] / r["Close"]).replace([np.inf, -np.inf], np.nan)
    d = pd.DataFrame({"o": r["Open"] * f, "h": r["High"] * f, "l": r["Low"] * f, "c": r["Adj Close"],
                      "v": r["Volume"].astype(float)}, index=pd.to_datetime(r.index))
    d = d.dropna(subset=["o", "h", "l", "c"])
    d = d[(d[["o", "h", "l", "c"]] > 0).all(axis=1)]
    d["h"] = d[["h", "o", "c"]].max(axis=1)
    d["l"] = d[["l", "o", "c"]].min(axis=1)
    d["v"] = d["v"].fillna(0.0)
    return d[~d.index.duplicated()].sort_index()


def fetch_prices(sym, refresh=False, retries=3):
    """일별 자료. research/cache/chart 에 저장해 두고 다시 받지 않는다 (git 에는 안 올라간다)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"px_{sym.replace('^', '_')}.pkl"
    if p.exists() and not refresh:
        return pickle.loads(p.read_bytes())
    import yfinance as yf
    last = None
    for k in range(retries):
        try:
            raw = yf.download(sym, start="1990-01-01", auto_adjust=False, progress=False, threads=False)
            if raw is not None and len(raw) > 50:
                d = clean_prices(raw)
                p.write_bytes(pickle.dumps(d))
                return d
        except Exception as e:                       # 네트워크 일시 오류
            last = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"{sym} 자료를 못 받음: {last}")


def pick_stocks(csv_path=ROOT / "data" / "universe_300m.csv", pool=STOCK_POOL):
    """repo 종목 목록(시총 3억 달러 이상)에서 시총 큰 순으로 후보 pool 개 (옛 S&P 1500 쪽 'old' 우선). 생존 편향: '지금' 큰 회사만이다."""
    u = pd.read_csv(csv_path, encoding="utf-8-sig")
    u = u[u["target"] == "old"].sort_values("market_cap", ascending=False)
    syms = [s.replace(".", "-") for s in u["symbol"] if isinstance(s, str) and s.replace(".", "-").replace("-", "").isalpha()]
    return syms[:pool]


# ======================================================================= 지표 도구

def sma(x, n):
    return x.rolling(n).mean()


def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(x, n):
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(c, n=14):
    d = c.diff()
    ru, rd = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + ru / rd)


def atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return wilder(tr, n)


def xup(a, b):
    """a 가 b 를 아래에서 위로 뚫은 날 (Series 또는 숫자 b)."""
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    return (a > b) & (a.shift(1) <= b.shift(1))


def xdn(a, b):
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    return (a < b) & (a.shift(1) >= b.shift(1))


def arr(x):
    """Series/배열 -> 불리언 배열 (NaN 은 False)."""
    return np.asarray(x.fillna(False) if hasattr(x, "fillna") else x, dtype=bool)


def hold_state(enter, exit_):
    """진입 신호가 뜨면 보유, 청산 신호가 뜨면 현금 (같은 날 청산 후 재진입 없음). 반환: 0/1 배열."""
    e, x = arr(enter), arr(exit_)
    out, s = np.zeros(len(e)), 0
    for i in range(len(e)):
        if s == 0:
            if e[i]:
                s = 1
        elif x[i]:
            s = 0
        out[i] = s
    return out


def hold_days(event, n):
    """사건이 뜬 날부터 n 거래일(그날 종가 판단 기준 n 번의 보유 칸) 보유."""
    return pd.Series(arr(event).astype(float)).rolling(n, min_periods=1).max().to_numpy()


def P(pos, label):
    return {"pos": np.array(np.nan_to_num(np.asarray(pos, float))), "label": label}


def E(bull, bear, hold, label, fill=None):
    n = len(bull) if bull is not None else len(bear)
    z = np.zeros(n, bool)
    out = {"bull": arr(bull) if bull is not None else z, "bear": arr(bear) if bear is not None else z, "hold": hold, "label": label}
    if fill is not None:                      # 갭 메움 비율(설명용, 미래 자료 사용 — 신호나 거래에는 안 쓴다)
        out["fill"] = fill
    return out


def pivot_conf(h, l, k=5):
    """고점·저점 피벗 (앞뒤 k 일 중 가장 높은/낮은 날). 피벗 날 + k 일째에야 확정된다 -> 확정된 날에 True."""
    ph = (h.shift(k) == h.rolling(2 * k + 1).max()) & h.shift(k).notna()
    pl = (l.shift(k) == l.rolling(2 * k + 1).min()) & l.shift(k).notna()
    return arr(ph), arr(pl)


def pivot_tracks(h, l, k=5):
    """확정된 최근 두 고점·저점 피벗의 값과 자리(번호). 반환 dict: PH1(최근),PH2(그 전),IH1,IH2, PL1,PL2,IL1,IL2 (아직 없으면 NaN)."""
    ph, pl = pivot_conf(h, l, k)
    n = len(h)
    hv, lv = h.to_numpy(float), l.to_numpy(float)
    names = ["PH1", "PH2", "IH1", "IH2", "PL1", "PL2", "IL1", "IL2"]
    out = {m: np.full(n, np.nan) for m in names}
    hs, ls = [], []                         # (번호, 값)
    for t in range(n):
        if ph[t]:
            hs.append((t - k, hv[t - k]))
        if pl[t]:
            ls.append((t - k, lv[t - k]))
        if len(hs) >= 1:
            out["IH1"][t], out["PH1"][t] = hs[-1]
        if len(hs) >= 2:
            out["IH2"][t], out["PH2"][t] = hs[-2]
        if len(ls) >= 1:
            out["IL1"][t], out["PL1"][t] = ls[-1]
        if len(ls) >= 2:
            out["IL2"][t], out["PL2"][t] = ls[-2]
    return out


TECHNIQUES = {}                 # 기법 이름 -> (분류, 한 줄 설명, 함수)


def technique(name, family, desc):
    def deco(fn):
        TECHNIQUES[name] = (family, desc, fn)
        return fn
    return deco


def _core(d):
    return d["o"], d["h"], d["l"], d["c"], d["v"]


def _stoch(d, n=14, k=3, s=3):
    _, h, l, c, _ = _core(d)
    fast = 100 * (c - l.rolling(n).min()) / (h.rolling(n).max() - l.rolling(n).min())
    kk = fast.rolling(k).mean()
    return kk, kk.rolling(s).mean()


def _dmi(d, n=14):
    _, h, l, c, _ = _core(d)
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    a = atr(h, l, c, n)
    pdi, mdi = 100 * wilder(pdm, n) / a, 100 * wilder(mdm, n) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return pdi, mdi, wilder(dx.fillna(0).where(pdi.notna()), n)


def _psar(h, l, step=0.02, top=0.2):
    hv, lv = h.to_numpy(float), l.to_numpy(float)
    n = len(hv)
    trend = np.zeros(n)
    trend[0], sar, ep, af, tr = 1, lv[0], hv[0], step, 1
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if tr == 1:
            sar = min(sar, lv[i - 1], lv[i - 2] if i >= 2 else lv[i - 1])
            if lv[i] < sar:
                tr, sar, ep, af = -1, ep, lv[i], step
            elif hv[i] > ep:
                ep, af = hv[i], min(af + step, top)
        else:
            sar = max(sar, hv[i - 1], hv[i - 2] if i >= 2 else hv[i - 1])
            if hv[i] > sar:
                tr, sar, ep, af = 1, ep, hv[i], step
            elif lv[i] < ep:
                ep, af = lv[i], min(af + step, top)
        trend[i] = tr
    return trend


def _ichimoku(d):
    _, h, l, c, _ = _core(d)
    ten = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kij = (h.rolling(26).max() + l.rolling(26).min()) / 2
    sa = ((ten + kij) / 2).shift(26)                       # 26일 앞으로 밀기 = 오늘 구름은 26일 전 값으로 만든 것
    sb = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    return ten, kij, np.maximum(sa, sb), np.minimum(sa, sb)


def _heikin(d):
    o, h, l, c, _ = _core(d)
    hc = (o + h + l + c) / 4
    ho = np.zeros(len(d))
    hcv, ov = hc.to_numpy(float), o.to_numpy(float)
    cv = c.to_numpy(float)
    ho[0] = (ov[0] + cv[0]) / 2
    for i in range(1, len(d)):
        ho[i] = (ho[i - 1] + hcv[i - 1]) / 2
    ho = pd.Series(ho, index=d.index)
    return ho, hc, np.minimum(l, np.minimum(ho, hc))


def _mfi(d, n=14):
    _, h, l, c, v = _core(d)
    tp = (h + l + c) / 3
    mf = tp * v
    pos = mf.where(tp > tp.shift(1), 0.0).rolling(n).sum()
    neg = mf.where(tp < tp.shift(1), 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg)


def _cci(d, n=20):
    _, h, l, c, _ = _core(d)
    tp = (h + l + c) / 3
    m = tp.rolling(n).mean()
    md = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - m) / (0.015 * md)


def _willr(d, n=14):
    _, h, l, c, _ = _core(d)
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return -100 * (hh - c) / (hh - ll)


def _obv(d):
    c, v = d["c"], d["v"]
    return (np.sign(c.diff()).fillna(0) * v).cumsum()


# ======================================================================= 지표 기법 (상태형)

@technique("stochastic", "지표", "스토캐스틱(14,3,3): 과매도에서 %K 가 %D 를 뚫고 오르면 매수")
def t_stochastic(d):
    k, dd = _stoch(d)
    return {"stochastic.zone_cross": P(hold_state(xup(k, dd) & (k < 20), xdn(k, dd) & (k > 80)), "과매도(20 아래)에서 %K 상향교차 매수 → 과매수(80 위) 하향교차 매도"),
            "stochastic.zone": P(hold_state(k < 20, k > 80), "%K 가 20 아래면 매수 → 80 위면 매도"),
            "stochastic.cross": P((k > dd).to_numpy(), "%K 가 %D 위면 보유 (구역 무관)")}


@technique("rsi14", "지표", "RSI(14) 30/70: 30 아래 과매도 매수, 70 위 과매수 매도 (RSI(2)는 다른 작업)")
def t_rsi14(d):
    r = rsi(d["c"], 14)
    return {"rsi14.zone": P(hold_state(r < 30, r > 70), "RSI14 30 아래 매수 → 70 위 매도"),
            "rsi14.cross": P(hold_state(xup(r, 30), xdn(r, 70)), "RSI14 가 30 을 위로 뚫으면 매수 → 70 을 아래로 뚫으면 매도"),
            "rsi14.mid": P((r > 50).to_numpy(), "RSI14 가 50 위면 보유 (추세 추종)")}


@technique("rsi_divergence", "지표", "RSI 다이버전스: 가격은 더 낮은 저점인데 RSI 는 더 높은 저점(강세) / 반대(약세)")
def t_rsi_divergence(d):
    _, h, l, c, _ = _core(d)
    r = rsi(c, 14).to_numpy(float)
    tr = pivot_tracks(h, l, 5)
    ph, pl = pivot_conf(h, l, 5)
    n = len(d)
    bull, bear = np.zeros(n, bool), np.zeros(n, bool)
    lv, hv = l.to_numpy(float), h.to_numpy(float)
    for t in range(n):
        if pl[t] and np.isfinite(tr["IL2"][t]):
            i1, i2 = int(tr["IL2"][t]), int(tr["IL1"][t])
            if i2 - i1 <= 60 and np.isfinite(r[i1]) and np.isfinite(r[i2]) and lv[i2] < lv[i1] and r[i2] > r[i1]:
                bull[t] = True
        if ph[t] and np.isfinite(tr["IH2"][t]):
            i1, i2 = int(tr["IH2"][t]), int(tr["IH1"][t])
            if i2 - i1 <= 60 and np.isfinite(r[i1]) and np.isfinite(r[i2]) and hv[i2] > hv[i1] and r[i2] < r[i1]:
                bear[t] = True
    return {"rsi_divergence.div": E(bull, bear, HOLD_PATTERN, "강세 다이버전스(저점 확정일) 매수 / 약세 다이버전스는 약세 신호")}


@technique("adx_dmi", "지표", "ADX/DMI: +DI 가 -DI 위이고 ADX 가 25 이상이면 '추세가 강한 상승'")
def t_adx_dmi(d):
    pdi, mdi, adx = _dmi(d)
    return {"adx_dmi.di_adx25": P(hold_state((pdi > mdi) & (adx > 25), (pdi < mdi) | (adx < 20)), "+DI>-DI 이고 ADX>25 매수 → +DI<-DI 이거나 ADX<20 매도"),
            "adx_dmi.di": P((pdi > mdi).to_numpy(), "+DI 가 -DI 위면 보유"),
            "adx_dmi.di_cross": P(hold_state(xup(pdi, mdi) & (adx > 20), xup(mdi, pdi)), "ADX>20 에서 +DI 가 -DI 를 상향교차하면 매수 → 하향교차 매도")}


@technique("psar", "지표", "파라볼릭 SAR(0.02, 0.2): 가격이 SAR 점 위에 있으면 상승 추세")
def t_psar(d):
    return {"psar.trend": P(_psar(d["h"], d["l"]) == 1, "가격이 SAR 위에 있으면 보유")}


@technique("ichimoku", "지표", "일목균형표(9,26,52): 가격이 구름 위에 있으면 상승, 전환선이 기준선 위면 힘이 강함")
def t_ichimoku(d):
    ten, kij, top, bot = _ichimoku(d)
    c = d["c"]
    return {"ichimoku.cloud": P((c > top).to_numpy(), "종가가 구름 위면 보유"),
            "ichimoku.tk_cloud": P(((ten > kij) & (c > top)).to_numpy(), "전환선>기준선 이고 구름 위면 보유"),
            "ichimoku.tk": P((ten > kij).to_numpy(), "전환선이 기준선 위면 보유 (구름 무시)")}


@technique("keltner", "지표", "켈트너 채널(EMA20 ± 2×ATR10): 위쪽 선 돌파는 추세, 아래쪽 이탈은 되돌림 기회")
def t_keltner(d):
    _, h, l, c, _ = _core(d)
    mid = ema(c, 20)
    a = atr(h, l, c, 10)
    up, lo = mid + 2 * a, mid - 2 * a
    return {"keltner.breakout": P(hold_state(c > up, c < mid), "종가가 위쪽 선을 넘으면 매수 → 중간선 아래로 내려오면 매도"),
            "keltner.reversion": P(hold_state(c < lo, c > mid), "종가가 아래쪽 선 밑이면 매수 → 중간선 위로 오르면 매도")}


@technique("williams_r", "지표", "윌리엄스 %R(14): -80 아래 과매도, -20 위 과매수")
def t_williams_r(d):
    w = _willr(d)
    return {"williams_r.zone": P(hold_state(w < -80, w > -20), "%R -80 아래 매수 → -20 위 매도"),
            "williams_r.cross": P(hold_state(xup(w, -80), xdn(w, -20)), "%R 이 -80 을 위로 뚫으면 매수 → -20 을 아래로 뚫으면 매도")}


@technique("cci", "지표", "CCI(20): -100 아래 과매도, +100 위는 강한 상승")
def t_cci(d):
    x = _cci(d)
    return {"cci.lambert": P(hold_state(xup(x, -100), xdn(x, 100)), "CCI 가 -100 을 위로 뚫으면 매수 → +100 을 아래로 뚫으면 매도"),
            "cci.trend": P(hold_state(xup(x, 100), x < 0), "CCI 가 +100 을 위로 뚫으면 매수(추세) → 0 아래면 매도"),
            "cci.zone": P(hold_state(x < -100, x > 0), "CCI -100 아래 매수 → 0 위 매도")}


@technique("mfi", "지표", "MFI(14): 거래량을 곁들인 RSI. 20 아래 과매도, 80 위 과매수")
def t_mfi(d):
    m = _mfi(d)
    return {"mfi.zone": P(hold_state(m < 20, m > 80), "MFI 20 아래 매수 → 80 위 매도"),
            "mfi.cross": P(hold_state(xup(m, 20), xdn(m, 80)), "MFI 가 20 을 위로 뚫으면 매수 → 80 을 아래로 뚫으면 매도")}


@technique("obv", "지표", "OBV(거래량 누적): 거래량이 상승을 뒷받침하면(OBV 가 자기 평균 위) 상승 지속")
def t_obv(d):
    o = _obv(d)
    c = d["c"]
    return {"obv.sma20": P((o > sma(o, 20)).to_numpy(), "OBV 가 20일 평균 위면 보유"),
            "obv.confirm": P(((o > sma(o, 20)) & (c > sma(c, 20))).to_numpy(), "OBV 와 가격이 모두 20일 평균 위면 보유")}


@technique("volume_breakout", "지표", "거래량 돌파: 20일 신고가를 평소의 2배 거래량으로 넘기면 진짜 돌파")
def t_volume_breakout(d):
    _, h, l, c, v = _core(d)
    av = v.shift(1).rolling(20).mean()
    big = v >= 2 * av
    hi, lo = c.shift(1).rolling(20).max(), c.shift(1).rolling(20).min()
    o = _obv(d)
    obv_hi = o >= o.rolling(60).max()
    c_hi = c >= c.rolling(60).max()
    return {"volume_breakout.surge": E((c > hi) & big, (c < lo) & big, HOLD_PATTERN, "20일 신고가를 2배 거래량으로 돌파 / 신저가 이탈은 약세 신호"),
            "volume_breakout.obv_lead": E(obv_hi & ~c_hi, None, HOLD_PATTERN, "OBV 는 60일 신고가인데 가격은 아직 아닐 때 (몰래 매집)")}


@technique("anchored_vwap", "지표", "앵커드 VWAP: 최근 1년 최저(최고)점부터 거래량 가중 평균 매입단가. 가격이 그 위면 매수세가 이긴 것")
def t_anchored_vwap(d):
    _, h, l, c, v = _core(d)
    tp = ((h + l + c) / 3).to_numpy(float)
    pv, vv = np.cumsum(tp * v.to_numpy(float)), np.cumsum(v.to_numpy(float))
    n = len(d)
    out = {}
    for name, ser, fn, label in (("low", l, np.argmin, "최근 252일 최저점"), ("high", h, np.argmax, "최근 252일 최고점")):
        a = ser.rolling(252).apply(fn, raw=True).to_numpy(float)
        idx = np.arange(n) - 251 + np.nan_to_num(a, nan=0).astype(int)
        base_pv = np.where(idx > 0, pv[np.clip(idx - 1, 0, None)], 0.0)
        base_v = np.where(idx > 0, vv[np.clip(idx - 1, 0, None)], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            vw = (pv - base_pv) / (vv - base_v)
        ok = np.isfinite(a) & np.isfinite(vw)
        out[f"anchored_vwap.{name}"] = P(ok & (c.to_numpy(float) > vw), f"종가가 '{label}' 부터의 VWAP 위면 보유")
    return out


@technique("ma_ribbon", "지표", "이동평균 리본(EMA 8·13·21·34·55·89): 선들이 위에서부터 가지런히 정렬되면 강한 상승")
def t_ma_ribbon(d):
    c = d["c"]
    e = [ema(c, n) for n in (8, 13, 21, 34, 55, 89)]
    pairs = [(e[i] > e[i + 1]).astype(float).where(e[i + 1].notna()) for i in range(5)]
    cnt = sum(p.fillna(0) for p in pairs)
    ok = e[5].notna()
    return {"ma_ribbon.full": P((cnt == 5) & ok, "6개 선이 모두 빠른 것이 위로 정렬되면 보유"),
            "ma_ribbon.loose": P(((cnt >= 4) & (c > e[5])) & ok, "정렬 5쌍 중 4쌍 이상이고 종가가 EMA89 위면 보유")}


@technique("heikin_ashi", "지표", "하이킨아시: 평균 캔들로 잡음을 줄여 추세 색깔을 본다")
def t_heikin_ashi(d):
    ho, hc, hl = _heikin(d)
    green = hc > ho
    nowick = green & (hl >= ho - 1e-12)
    return {"heikin_ashi.color": P(green.to_numpy() & (np.arange(len(d)) > 5), "하이킨아시 양봉이면 보유, 음봉이면 현금"),
            "heikin_ashi.strong": P(hold_state(nowick & (np.arange(len(d)) > 5), ~green), "아랫꼬리 없는 강한 양봉에서 매수 → 음봉이면 매도")}


# ======================================================================= 캔들 패턴 (사건형, 5거래일 보유)

def _candle_parts(d):
    o, h, l, c, _ = _core(d)
    body, rng = (c - o).abs(), (h - l)
    return o, h, l, c, body, rng, h - np.maximum(o, c), np.minimum(o, c) - l


def _ctx(c):
    return c.shift(1) < c.shift(6), c.shift(1) > c.shift(6)        # 직전 5일 하락/상승


@technique("engulfing", "캔들", "장악형: 어제 몸통을 오늘 반대색 큰 몸통이 감싸면 추세 전환")
def t_engulfing(d):
    o, h, l, c, *_ = _candle_parts(d)
    dn, up = _ctx(c)
    o1, c1 = o.shift(1), c.shift(1)
    bull = (c1 < o1) & (c > o) & (o <= c1) & (c >= o1) & dn
    bear = (c1 > o1) & (c < o) & (o >= c1) & (c <= o1) & up
    return {"engulfing.pair": E(bull, bear, HOLD_CANDLE, "하락 뒤 상승장악 = 매수 신호 / 상승 뒤 하락장악 = 약세 신호")}


@technique("hammer", "캔들", "망치형/교수형·역망치/유성형: 긴 꼬리가 달린 작은 몸통 캔들")
def t_hammer(d):
    o, h, l, c, body, rng, upper, lower = _candle_parts(d)
    dn, up = _ctx(c)
    ham = (rng > 0) & (body <= 0.3 * rng) & (lower >= 0.6 * rng) & (upper <= 0.1 * rng)
    star = (rng > 0) & (body <= 0.3 * rng) & (upper >= 0.6 * rng) & (lower <= 0.1 * rng)
    return {"hammer.hammer_hanging": E(ham & dn, ham & up, HOLD_CANDLE, "하락 뒤 망치 = 매수 신호 / 상승 뒤 같은 모양(교수형) = 약세 신호"),
            "hammer.inverted_star": E(star & dn, star & up, HOLD_CANDLE, "하락 뒤 역망치 = 매수 신호 / 상승 뒤 유성형 = 약세 신호")}


@technique("doji", "캔들", "도지: 시가와 종가가 거의 같은 캔들(망설임). 앞선 추세가 꺾이는 신호라고 한다")
def t_doji(d):
    o, h, l, c, body, rng, *_ = _candle_parts(d)
    dn, up = _ctx(c)
    dj = (rng > 0) & (body <= 0.1 * rng)
    return {"doji.context": E(dj & dn, dj & up, HOLD_CANDLE, "하락 뒤 도지 = 매수 신호 / 상승 뒤 도지 = 약세 신호")}


@technique("morning_star", "캔들", "샛별형/저녁별형: 큰 음봉 → 작은 별 → 큰 양봉(반대는 저녁별)의 3일 반전")
def t_morning_star(d):
    o, h, l, c, body, rng, *_ = _candle_parts(d)
    o1, c1, b1, r1 = o.shift(2), c.shift(2), body.shift(2), rng.shift(2)
    o2, c2, b2 = o.shift(1), c.shift(1), body.shift(1)
    bull = (c1 < o1) & (b1 >= 0.6 * r1) & (b2 <= 0.3 * b1) & (np.maximum(o2, c2) < c1) & (c > o) & (c > (o1 + c1) / 2)
    bear = (c1 > o1) & (b1 >= 0.6 * r1) & (b2 <= 0.3 * b1) & (np.minimum(o2, c2) > c1) & (c < o) & (c < (o1 + c1) / 2)
    return {"morning_star.pair": E(bull, bear, HOLD_CANDLE, "샛별형 = 매수 신호 / 저녁별형 = 약세 신호")}


@technique("three_soldiers", "캔들", "적삼병/흑삼병: 몸통이 큰 양봉(음봉)이 3일 연속 이어짐")
def t_three_soldiers(d):
    o, h, l, c, body, rng, *_ = _candle_parts(d)
    up1 = (c > o) & (c >= h - 0.25 * rng) & (o >= o.shift(1)) & (o <= c.shift(1))
    dn1 = (c < o) & (c <= l + 0.25 * rng) & (o <= o.shift(1)) & (o >= c.shift(1))
    bull = up1 & up1.shift(1, fill_value=False) & up1.shift(2, fill_value=False) & (c > c.shift(1)) & (c.shift(1) > c.shift(2))
    bear = dn1 & dn1.shift(1, fill_value=False) & dn1.shift(2, fill_value=False) & (c < c.shift(1)) & (c.shift(1) < c.shift(2))
    return {"three_soldiers.pair": E(bull, bear, HOLD_CANDLE, "적삼병 = 매수 신호 / 흑삼병 = 약세 신호")}


@technique("inside_outside_bar", "캔들", "인사이드 바(전일 범위 안)는 압축, 아웃사이드 바(전일 범위를 삼킴)는 확장")
def t_inside_outside_bar(d):
    o, h, l, c, *_ = _candle_parts(d)
    inside = (h < h.shift(1)) & (l > l.shift(1))
    ib = inside.shift(1, fill_value=False)
    outside = (h > h.shift(1)) & (l < l.shift(1))
    return {"inside_outside_bar.inside_break": E(ib & (c > h.shift(2)), ib & (c < l.shift(2)), HOLD_CANDLE, "인사이드 바 다음날 모(母)봉 고점 돌파 = 매수 / 저점 이탈 = 약세"),
            "inside_outside_bar.outside": E(outside & (c > h.shift(1)), outside & (c < l.shift(1)), HOLD_CANDLE, "아웃사이드 바가 전일 고점 위에서 마감 = 매수 / 저점 아래 = 약세")}


@technique("nr4_nr7", "캔들", "NR4/NR7: 최근 4(7)일 중 가장 좁은 날 다음에 큰 움직임이 나온다는 변동성 압축")
def t_nr4_nr7(d):
    o, h, l, c, body, rng, *_ = _candle_parts(d)
    out = {}
    for n in (4, 7):
        nr = (rng == rng.rolling(n).min()) & (rng > 0)
        p = nr.shift(1, fill_value=False)
        out[f"nr4_nr7.nr{n}"] = E(p & (c > h.shift(1)), p & (c < l.shift(1)), HOLD_CANDLE, f"NR{n} 다음날 그 고점 돌파 = 매수 / 저점 이탈 = 약세")
    return out


# ======================================================================= 차트 패턴 (사건형, 21거래일 보유)

def _cross_level(c, level, up=True):
    f = xup if up else xdn
    return f(c, level) & level.notna()


@technique("support_resistance", "차트패턴", "지지/저항: 확정된 두 고점(저점)이 2% 안에 모이면 그 선이 저항(지지). 돌파 또는 반등")
def t_support_resistance(d):
    o, h, l, c, v = _core(d)
    tr = pivot_tracks(h, l, 5)
    idx = np.arange(len(d))
    near = lambda a, b: np.abs(a / b - 1) <= 0.02
    res_ok = near(tr["PH1"], tr["PH2"]) & (idx - tr["IH2"] <= 120)
    sup_ok = near(tr["PL1"], tr["PL2"]) & (idx - tr["IL2"] <= 120)
    res = pd.Series(np.where(res_ok, np.maximum(tr["PH1"], tr["PH2"]), np.nan), index=d.index)
    sup = pd.Series(np.where(sup_ok, np.minimum(tr["PL1"], tr["PL2"]), np.nan), index=d.index)
    big = v >= 1.5 * v.shift(1).rolling(20).mean()
    brk, brkd = _cross_level(c, res, True), _cross_level(c, sup, False)
    bounce = sup.notna() & (l <= sup * 1.005) & (c > sup) & (c > o)
    reject = res.notna() & (h >= res * 0.995) & (c < res) & (c < o)
    return {"support_resistance.break": E(brk, brkd, HOLD_PATTERN, "저항선 위로 종가 돌파 = 매수 / 지지선 아래로 이탈 = 약세"),
            "support_resistance.break_vol": E(brk & big, brkd & big, HOLD_PATTERN, "같은 돌파인데 거래량이 20일 평균의 1.5배 이상일 때만"),
            "support_resistance.bounce": E(bounce, reject, HOLD_PATTERN, "지지선 터치 후 양봉 반등 = 매수 / 저항선 터치 후 음봉 거절 = 약세")}


@technique("high_52w", "차트패턴", "52주 신고가: 1년 최고가 근처 종목이 계속 오른다 (George & Hwang 2004)")
def t_high_52w(d):
    c = d["c"]
    hi, lo = c.shift(1).rolling(252).max(), c.shift(1).rolling(252).min()
    new_hi, new_lo = c > hi, c < lo
    return {"high_52w.break": E(new_hi & ~new_hi.shift(1, fill_value=False), new_lo & ~new_lo.shift(1, fill_value=False), HOLD_PATTERN, "52주 신고가를 처음 넘은 날 = 매수 / 52주 신저가 = 약세"),
            "high_52w.near": P(((c >= 0.95 * c.rolling(252).max()) & c.rolling(252).max().notna()).to_numpy(), "종가가 52주 최고가의 95% 이상이면 보유")}


@technique("double_top_bottom", "차트패턴", "쌍바닥/쌍봉: 비슷한 저점(고점) 두 개 뒤 목선(사이 고점/저점)을 돌파")
def t_double_top_bottom(d):
    o, h, l, c, v = _core(d)
    tr = pivot_tracks(h, l, 5)
    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    n = len(d)
    bull, bear = np.zeros(n, bool), np.zeros(n, bool)
    done_b, done_t = set(), set()
    for t in range(1, n):
        i1, i2 = tr["IL2"][t], tr["IL1"][t]
        if np.isfinite(i1) and 10 <= i2 - i1 <= 60 and t - i2 <= 40:
            a, b = tr["PL2"][t], tr["PL1"][t]
            neck = hv[int(i1):int(i2) + 1].max()
            if abs(a / b - 1) <= 0.03 and neck / min(a, b) - 1 >= 0.05 and cv[t] > neck >= cv[t - 1] and (i1, i2) not in done_b:
                bull[t] = True
                done_b.add((i1, i2))
        j1, j2 = tr["IH2"][t], tr["IH1"][t]
        if np.isfinite(j1) and 10 <= j2 - j1 <= 60 and t - j2 <= 40:
            a, b = tr["PH2"][t], tr["PH1"][t]
            neck = lv[int(j1):int(j2) + 1].min()
            if abs(a / b - 1) <= 0.03 and max(a, b) / neck - 1 >= 0.05 and cv[t] < neck <= cv[t - 1] and (j1, j2) not in done_t:
                bear[t] = True
                done_t.add((j1, j2))
    return {"double_top_bottom.neck": E(bull, bear, HOLD_PATTERN, "쌍바닥 목선 돌파 = 매수 / 쌍봉 목선 이탈 = 약세")}


@technique("head_shoulders", "차트패턴", "머리어깨형/역머리어깨형: 가운데 봉우리가 가장 높고 양 어깨가 비슷, 목선 이탈(돌파)")
def t_head_shoulders(d):
    o, h, l, c, v = _core(d)
    tr = pivot_tracks(h, l, 5)
    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    n = len(d)
    bull, bear = np.zeros(n, bool), np.zeros(n, bool)
    ph, pl = pivot_conf(h, l, 5)
    hs_hist, ls_hist = [], []            # 확정된 피벗 (번호, 값)
    done_t, done_b = set(), set()
    for t in range(n):
        if ph[t]:
            hs_hist.append((t - 5, hv[t - 5]))
        if pl[t]:
            ls_hist.append((t - 5, lv[t - 5]))
        if len(hs_hist) >= 3:
            (i1, p1), (i2, p2), (i3, p3) = hs_hist[-3:]
            if i3 - i1 <= 90 and p2 >= 1.03 * max(p1, p3) and abs(p1 / p3 - 1) <= 0.05 and t - i3 <= 40:
                neck = lv[i1:i3 + 1].min()
                # 목선 = 두 어깨 사이 가장 낮은 저점 (단순화: 수평)
                if cv[t] < neck <= cv[t - 1] and (i1, i3) not in done_t:
                    bear[t] = True
                    done_t.add((i1, i3))
        if len(ls_hist) >= 3:
            (i1, p1), (i2, p2), (i3, p3) = ls_hist[-3:]
            if i3 - i1 <= 90 and p2 <= p1 / 1.03 and p2 <= p3 / 1.03 and abs(p1 / p3 - 1) <= 0.05 and t - i3 <= 40:
                neck = hv[i1:i3 + 1].max()
                if cv[t] > neck >= cv[t - 1] and (i1, i3) not in done_b:
                    bull[t] = True
                    done_b.add((i1, i3))
    return {"head_shoulders.neck": E(bull, bear, HOLD_PATTERN, "역머리어깨형 목선 돌파 = 매수 / 머리어깨형 목선 이탈 = 약세")}


@technique("triangle", "차트패턴", "삼각수렴: 고점이 평평하고 저점이 올라가면(상승삼각형) 위로, 반대(하락삼각형)는 아래로 이탈")
def t_triangle(d):
    o, h, l, c, v = _core(d)
    tr = pivot_tracks(h, l, 5)
    idx = np.arange(len(d))
    flat_h = (np.abs(tr["PH1"] / tr["PH2"] - 1) <= 0.015) & (idx - tr["IH2"] <= 90)
    rise_l = (tr["PL1"] > tr["PL2"] * 1.01) & (idx - tr["IL2"] <= 90)
    flat_l = (np.abs(tr["PL1"] / tr["PL2"] - 1) <= 0.015) & (idx - tr["IL2"] <= 90)
    fall_h = (tr["PH1"] < tr["PH2"] / 1.01) & (idx - tr["IH2"] <= 90)
    res = pd.Series(np.where(flat_h & rise_l, np.maximum(tr["PH1"], tr["PH2"]), np.nan), index=d.index)
    sup = pd.Series(np.where(flat_l & fall_h, np.minimum(tr["PL1"], tr["PL2"]), np.nan), index=d.index)
    return {"triangle.asc_desc": E(_cross_level(c, res, True), _cross_level(c, sup, False), HOLD_PATTERN, "상승삼각형 위로 돌파 = 매수 / 하락삼각형 아래로 이탈 = 약세")}


@technique("flag", "차트패턴", "깃발형: 짧고 가파른 상승(깃대) 뒤 좁은 횡보(깃발)를 위로 돌파하면 추세 지속")
def t_flag(d):
    o, h, l, c, v = _core(d)
    sig = c.pct_change().rolling(60).std()
    pole = (c.shift(8) - c.shift(18))
    thr = 2.5 * sig.shift(8) * math.sqrt(10) * c.shift(18)
    cons_hi, cons_lo = h.shift(1).rolling(7).max(), l.shift(1).rolling(7).min()
    rng = cons_hi - cons_lo
    bull = (pole >= thr) & (rng <= 0.5 * pole) & (cons_lo >= c.shift(8) - 0.5 * pole) & (c > cons_hi)
    bear = (-pole >= thr) & (rng <= -0.5 * pole) & (cons_hi <= c.shift(8) - 0.5 * pole) & (c < cons_lo)
    return {"flag.pair": E(bull, bear, HOLD_PATTERN, "강세 깃발 위로 돌파 = 매수 / 약세 깃발 아래로 이탈 = 약세")}


@technique("gap", "차트패턴", "갭: 큰 거래량 동반 갭(이탈 갭)은 방향 지속, 평범한 갭은 메워진다(갭 메움)")
def t_gap(d):
    o, h, l, c, v = _core(d)
    a = atr(h, l, c, 14).shift(1)
    gu = (o - h.shift(1)) >= 0.5 * a
    gd = (l.shift(1) - o) >= 0.5 * a
    big = v >= 1.5 * v.shift(1).rolling(20).mean()
    n = len(d)
    hv, lv = h.to_numpy(float), l.to_numpy(float)
    fill_up, fill_dn = np.zeros(n, bool), np.zeros(n, bool)          # 설명용: 10일 안에 갭이 메워졌나
    for t in range(1, n - 10):
        fill_up[t] = lv[t:t + 11].min() <= hv[t - 1]
        fill_dn[t] = hv[t:t + 11].max() >= lv[t - 1]
    brk_up, brk_dn = gu & big & (c > h.shift(1)), gd & big & (c < l.shift(1))
    com_up, com_dn = gu & ~big, gd & ~big
    return {"gap.breakaway": E(brk_up, brk_dn, HOLD_PATTERN, "큰 거래량 위 갭이 메워지지 않고 마감 = 매수 / 아래 갭 = 약세", fill=(fill_up, fill_dn)),
            "gap.fade": E(com_dn, com_up, HOLD_CANDLE, "거래량 평범한 아래 갭 = 메워질 것(매수) / 위 갭 = 메워질 것(약세 신호)", fill=(fill_dn, fill_up))}


@technique("fibonacci", "차트패턴", "피보나치 되돌림: 오른 폭의 38.2/50/61.8% 까지 눌렸다가 양봉으로 반등")
def t_fibonacci(d):
    o, h, l, c, v = _core(d)
    tr = pivot_tracks(h, l, 5)
    n = len(d)
    hv, lv = h.to_numpy(float), l.to_numpy(float)
    ov, cv = o.to_numpy(float), c.to_numpy(float)
    ratios = {"382": 0.382, "500": 0.5, "618": 0.618}
    sig = {k: np.zeros(n, bool) for k in ratios}
    for t in range(n):
        ih = tr["IH1"][t]
        if not np.isfinite(ih):
            continue
        ih, H = int(ih), tr["PH1"][t]
        lo_start = max(0, ih - 60)
        L = lv[lo_start:ih + 1].min()
        if H / L - 1 < 0.10 or t - ih > 60 or hv[ih + 1:t + 1].max(initial=-np.inf) > H * 1.0000001 or lv[ih + 1:t + 1].min(initial=np.inf) <= L:
            continue
        for k, r in ratios.items():
            lvl = H - r * (H - L)
            if lv[t] <= lvl < cv[t] and cv[t] > ov[t]:
                sig[k][t] = True
    return {f"fibonacci.r{k}": E(sig[k], None, HOLD_PATTERN, f"큰 상승(10% 이상) 뒤 {int(ratios[k] * 1000) / 10:g}% 되돌림 선에 닿고 양봉으로 반등") for k in ratios}


# ---- Lo, Mamaysky & Wang (2000) 커널 평활 패턴

LMW_W = 35
LMW_GRID = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
LMW_SCALE = 0.3
LMW_PATTERNS = {"HS": ("bear", "머리어깨"), "IHS": ("bull", "역머리어깨"), "BTOP": ("bear", "확대형 천정"), "BBOT": ("bull", "확대형 바닥"),
                "TTOP": ("bear", "삼각 천정"), "TBOT": ("bull", "삼각 바닥"), "RTOP": ("bear", "사각 천정"), "RBOT": ("bull", "사각 바닥"),
                "DTOP": ("bear", "쌍봉"), "DBOT": ("bull", "쌍바닥")}


def _near(a, b, tol):
    return np.abs(a - b) <= tol * (a + b) / 2


def lmw_classify(E_, pos, first_max):
    """다섯 개 극값(E_: N x 5, 값), 그 자리(pos: N x 5), 첫 극값이 고점인지(first_max) -> 패턴별 불리언 배열 (LMW 2000 정의, 쌍봉·쌍바닥은 단순화)."""
    e1, e2, e3, e4, e5 = (E_[:, i] for i in range(5))
    fm = first_max
    out = {}
    out["HS"] = fm & (e3 > e1) & (e3 > e5) & _near(e1, e5, 0.015) & _near(e2, e4, 0.015)
    out["IHS"] = ~fm & (e3 < e1) & (e3 < e5) & _near(e1, e5, 0.015) & _near(e2, e4, 0.015)
    out["BTOP"] = fm & (e1 < e3) & (e3 < e5) & (e2 > e4)
    out["BBOT"] = ~fm & (e1 > e3) & (e3 > e5) & (e2 < e4)
    out["TTOP"] = fm & (e1 > e3) & (e3 > e5) & (e2 < e4)
    out["TBOT"] = ~fm & (e1 < e3) & (e3 < e5) & (e2 > e4)
    tops_hi = np.stack([e1, e3, e5], 1)
    avg_a, avg_b = tops_hi.mean(1), np.stack([e2, e4], 1).mean(1)
    tight_a = (np.abs(tops_hi - avg_a[:, None]) <= 0.0075 * avg_a[:, None]).all(1)
    tight_b = (np.abs(np.stack([e2, e4], 1) - avg_b[:, None]) <= 0.0075 * avg_b[:, None]).all(1)
    out["RTOP"] = fm & tight_a & tight_b & (tops_hi.min(1) > np.maximum(e2, e4))
    # 사각 바닥: 바닥 E1,E3,E5 가 가깝고 천장 E2,E4 가 가깝고, 천장의 최솟값이 바닥의 최댓값보다 위
    out["RBOT"] = ~fm & tight_a & tight_b & (np.minimum(e2, e4) > tops_hi.max(1))
    gap = pos[:, 2] - pos[:, 0]
    out["DTOP"] = fm & _near(e1, e3, 0.015) & (gap >= 22)
    out["DBOT"] = ~fm & _near(e1, e3, 0.015) & (gap >= 22)
    return out


def lmw_patterns(c, window=LMW_W):
    """종가 Series -> {패턴: 불리언 배열}. 매일 최근 window 일 창에 대해 커널 평활(대역폭 = 창 안 교차검증 최적 × 0.3)로 극값을 찾고 패턴을 판정.
    창 안의 자료만 쓰므로 미래 정보는 없다."""
    v = c.to_numpy(float)
    n = len(v)
    out = {k: np.zeros(n, bool) for k in LMW_PATTERNS}
    if n < window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    Y = sliding_window_view(v, window)                                         # (N, W)
    x = np.arange(window)
    d2 = (x[:, None] - x[None, :]) ** 2
    cv_err, smooth = [], []
    for h in LMW_GRID:
        K = np.exp(-d2 / (2 * h * h))
        np.fill_diagonal(K, 0.0)
        K /= K.sum(1, keepdims=True)
        cv_err.append(((Y - Y @ K.T) ** 2).sum(1))                             # 하나 빼고 맞추기(leave-one-out) 오차
        Ks = np.exp(-d2 / (2 * (h * LMW_SCALE) ** 2))
        Ks /= Ks.sum(1, keepdims=True)
        smooth.append(Y @ Ks.T)
    best = np.argmin(np.stack(cv_err), axis=0)
    S = np.take_along_axis(np.stack(smooth), best[None, :, None], axis=0)[0]  # (N, W)
    sg = np.sign(np.diff(S, axis=1))
    mx = (sg[:, :-1] > 0) & (sg[:, 1:] < 0)
    mn = (sg[:, :-1] < 0) & (sg[:, 1:] > 0)
    ext = mx | mn                                                              # 위치 j+1
    rank = np.cumsum(ext, axis=1)
    has5 = rank[:, -1] >= 5
    rows = np.arange(len(S))
    P_, V_ = [], []
    for k in range(1, 6):
        sel = ext & (rank == k)
        pk = sel.argmax(1) + 1
        P_.append(pk)
        V_.append(S[rows, pk])
    Pm, Vm = np.stack(P_, 1), np.stack(V_, 1)
    first_max = mx[rows, Pm[:, 0] - 1]
    cl = lmw_classify(Vm, Pm.astype(float), first_max)
    for k, m in cl.items():
        out[k][window - 1:] = m & has5
    return out


@technique("lmw_patterns", "차트패턴", "Lo-Mamaysky-Wang(2000) 커널 평활 패턴 10종: 머리어깨·삼각·사각·확대·쌍봉/쌍바닥을 규칙으로 자동 판정")
def t_lmw(d):
    det = lmw_patterns(d["c"])
    out, bulls = {}, np.zeros(len(d), bool)
    for k, (side, ko) in LMW_PATTERNS.items():
        m = det[k]
        edge = m & ~np.r_[False, m[:-1]]
        bull, bear = (edge, None) if side == "bull" else (None, edge)
        if side == "bull":
            bulls |= edge
        out[f"lmw_patterns.{k}"] = E(bull, bear, HOLD_PATTERN, f"{ko} 패턴이 처음 잡힌 날 ({'매수' if side == 'bull' else '약세'} 신호)")
    out["lmw_patterns.bull_any"] = E(bulls, None, HOLD_PATTERN, "강세 패턴 5종(역머리어깨·확대바닥·삼각바닥·사각바닥·쌍바닥) 중 하나라도")
    return out


# ======================================================================= 조합

def _trend_up(c):
    s200, s50 = sma(c, 200), sma(c, 50)
    return (c > s200) & (s50 > s200)


@technique("trend_pullback", "조합", "추세 필터 + 눌림목 진입: 장기 상승 추세(50일선>200일선, 종가>200일선)일 때만 단기 눌림에서 매수")
def t_trend_pullback(d):
    o, h, l, c, v = _core(d)
    up = _trend_up(c)
    r = rsi(c, 14)
    k, dd = _stoch(d)
    e20 = ema(c, 20)
    down3 = (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3))
    return {"trend_pullback.rsi": P(hold_state(up & (r < 40), (r > 60) | (c < sma(c, 200))), "상승추세에서 RSI14<40 매수 → RSI>60 또는 종가<200일선 매도"),
            "trend_pullback.stoch": P(hold_state(up & xup(k, dd) & (k.shift(1) < 20), (k > 80) | (c < sma(c, 200))), "상승추세에서 스토캐스틱 과매도 상향교차 매수 → %K>80 또는 종가<200일선 매도"),
            "trend_pullback.ema20": P(hold_state(up & (l <= e20) & (c > e20), (r > 65) | (c < sma(c, 200))), "상승추세에서 EMA20 에 닿았다 올라서면 매수 → RSI>65 또는 종가<200일선 매도"),
            "trend_pullback.down3": E(up & down3, None, HOLD_CANDLE, "상승추세에서 3일 연속 하락 마감 뒤 매수 (5거래일 보유)")}


@technique("vote", "조합", "여러 지표 투표(미리 고정): 추세 8개 지표 중 k개 이상이 상승이면 보유, 과매도 5개 지표 중 다수면 되돌림 매수")
def t_vote(d):
    o, h, l, c, v = _core(d)
    pdi, mdi, adx = _dmi(d)
    ten, kij, top, bot = _ichimoku(d)
    ho, hc, hl = _heikin(d)
    ob = _obv(d)
    macd = ema(c, 12) - ema(c, 26)
    trend_votes = (arr(c > sma(c, 200)).astype(int) + arr(pdi > mdi) + (_psar(h, l) == 1) + arr(c > top) + arr(rsi(c, 14) > 50)
                   + arr(macd > 0) + arr(ob > sma(ob, 20)) + arr(hc > ho))
    warm = np.arange(len(d)) >= 260
    k, _ = _stoch(d)
    r = rsi(c, 14)
    os_votes = arr(r < 30).astype(int) + arr(k < 20) + arr(_willr(d) < -80) + arr(_cci(d) < -100) + arr(_mfi(d) < 20)
    out = {f"vote.trend{m}": P(warm & (trend_votes >= m), f"추세 지표 8개 중 {m}개 이상이 상승이면 보유 (200일선·+DI·SAR·구름·RSI50·MACD>0·OBV·하이킨아시)") for m in (4, 5, 6)}
    out["vote.os2"] = P(hold_state(warm & (os_votes >= 2), r > 50), "과매도 지표(RSI·스토캐스틱·%R·CCI·MFI) 2개 이상 → 매수, RSI14>50 이면 매도")
    out["vote.os3"] = P(hold_state(warm & (os_votes >= 3), r > 50), "과매도 지표 3개 이상 → 매수, RSI14>50 이면 매도")
    up = _trend_up(c)
    out["vote.os2_trend"] = P(hold_state(warm & (os_votes >= 2) & up, (r > 50) | (c < sma(c, 200))), "상승추세일 때만 과매도 2개 이상 매수, RSI14>50 또는 종가<200일선 매도")
    return out


# ======================================================================= 신호 -> 포지션, 거래 시뮬레이션

def build_signals(d):
    """모든 기법 변형 -> {변형: {'pos','bull','bear','label'...}}. 사건형은 hold 일 보유 포지션을, 상태형은 진입/청산 전환을 신호로 같이 계산."""
    n = len(d)
    out = {}
    for name, (_, _, fn) in TECHNIQUES.items():
        for var, s in fn(d).items():
            if "pos" in s:
                p = s["pos"].copy()
                prev = np.r_[0.0, p[:-1]]
                s = {**s, "bull": (p == 1) & (prev == 0), "bear": (p == 0) & (prev == 1), "kind": "state"}
            else:
                s = {**s, "pos": hold_days(s["bull"], s["hold"]).copy(), "kind": "event"}
            s["pos"][:START_BAR] = 0.0
            out[var] = s
            assert len(s["pos"]) == n
    return out


def simulate_pos(pos, O, C, cash, cost=COST, mode="open"):
    """pos[t]: t 일 종가에 정한 보유(0/1). t+1 일에 체결해(mode 'open'=시가, 'close'=종가) 다음 체결가까지 보유.
    반환 (총수익, 순수익, 거래량) 배열, 계산 칸 j = START_BAR+1 .. n-2 (그 칸은 j 일 체결가 -> j+1 일 체결가)."""
    n = len(pos)
    px = O if mode == "open" else C
    gross, net, turn = (np.full(n, np.nan) for _ in range(3))
    j = np.arange(START_BAR + 1, n - 1)
    asset = px[j + 1] / px[j] - 1
    pl, pp = pos[j - 1], pos[j - 2]
    tn = np.abs(pl - pp)
    g = pl * asset + (1 - pl) * cash[j]
    gross[j], turn[j] = g, tn
    net[j] = (1 - tn * COST if cost == COST else 1 - tn * cost) * (1 + g) - 1
    return gross, net, turn


def perf(net, cash, split=SPLIT, key_years=KEY_YEARS):
    """일별 순수익 Series(날짜 index, NaN 은 건너뜀) -> 지표."""
    r = net.dropna()
    if len(r) < 50:
        return None
    yrs = len(r) / ANN
    eq = (1 + r).cumprod()
    ex = r - cash.reindex(r.index).fillna(0.0)
    sd = float(ex.std())
    yr = (1 + r).groupby(r.index.year).prod() - 1
    full = yr[(r.groupby(r.index.year).size() >= 200).reindex(yr.index)]
    after, final = tax_after(yr)

    def part(x):
        if len(x) < 100:
            return None, None
        e = x - cash.reindex(x.index).fillna(0.0)
        s = float(e.std())
        return float((1 + x).prod() ** (ANN / len(x)) - 1), (float(e.mean() / s * math.sqrt(ANN)) if s > 0 else None)

    pc, ps = part(r[r.index < split])
    qc, qs = part(r[r.index >= split])
    return {"cagr_net": float(eq.iloc[-1] ** (1 / yrs) - 1), "cagr_tax": float((final / START_KRW) ** (1 / yrs) - 1),
            "mdd": float((eq / eq.cummax() - 1).min()), "sharpe": float(ex.mean() / sd * math.sqrt(ANN)) if sd > 0 else None,
            "worst_year": float(full.min()) if len(full) else None, "worst_year_n": int(full.idxmin()) if len(full) else None,
            "y2008": float(yr[2008]) if 2008 in yr.index else None, "y2020": float(yr[2020]) if 2020 in yr.index else None,
            "y2022": float(yr[2022]) if 2022 in yr.index else None, "years": round(yrs, 2),
            "pre_cagr": pc, "pre_sharpe": ps, "post_cagr": qc, "post_sharpe": qs}


def cagr_sharpe(net, cash):
    r = net[np.isfinite(net)]
    if len(r) < 50:
        return None, None
    ex = r - cash[np.isfinite(net)]
    s = ex.std()
    return float((1 + r).prod() ** (ANN / len(r)) - 1), (float(ex.mean() / s * math.sqrt(ANN)) if s > 0 else None)


# ======================================================================= 신호 후 수익 (사건 통계)

def event_stats(side, O, valid_from, dates):
    """side: 신호 불리언 배열. 신호 다음날 시가에 사서 h 일 뒤 시가에 판 수익률 (h=1,5,21) 의 사건 통계.
    같은 종목에서 신호 사이를 h 일 이상 띄운 것만 센다(겹침 제거). 반환 {기간: {h: [개수, 합, 제곱합, 이긴 횟수]}}.
    기간: all / pre(2010 전) / post(2010 후)."""
    n = len(O)
    out = {}
    for per in ("all", "pre", "post"):
        pm = np.ones(n, bool) if per == "all" else ((dates < SPLIT) if per == "pre" else (dates >= SPLIT))
        res = {}
        for h in HORIZONS:
            fwd = np.full(n, np.nan)
            fwd[:n - 1 - h] = O[1 + h:] / O[1:n - h] - 1
            ok = np.isfinite(fwd) & pm & (np.arange(n) >= valid_from)
            idx = np.nonzero(side & ok)[0]
            keep, last = [], -10 ** 9
            for i in idx:
                if i - last >= h:
                    keep.append(i)
                    last = i
            x = fwd[keep]
            res[h] = [int(len(x)), float(x.sum()), float((x ** 2).sum()), int((x > 0).sum())]
        out[per] = res
    return out


def uncond_stats(O, valid_from, dates):
    n = len(O)
    out = {}
    for per in ("all", "pre", "post"):
        pm = np.ones(n, bool) if per == "all" else ((dates < SPLIT) if per == "pre" else (dates >= SPLIT))
        res = {}
        for h in HORIZONS:
            fwd = np.full(n, np.nan)
            fwd[:n - 1 - h] = O[1 + h:] / O[1:n - h] - 1
            x = fwd[np.isfinite(fwd) & pm & (np.arange(n) >= valid_from)]
            res[h] = [int(len(x)), float(x.mean()) if len(x) else None, float((x > 0).mean()) if len(x) else None]
        out[per] = res
    return out


# ======================================================================= 자산 하나 평가

def evaluate_asset(sym, d, cash_full, master):
    """한 자산의 모든 변형: 지표, 사건 통계, 일별 순수익·노출 맞춘 비교 수익 (master 날짜에 맞춤, float32)."""
    d = d[d.index.isin(master)]
    O, C = d["o"].to_numpy(float), d["c"].to_numpy(float)
    cash = cash_full.reindex(d.index).ffill().fillna(0.0).to_numpy(float)
    dates = d.index
    sigs = build_signals(d)
    ones = np.ones(len(d))
    _, bh_net, _ = simulate_pos(ones, O, C, cash)
    cashS = pd.Series(cash, index=dates)
    bh_perf = perf(pd.Series(bh_net, index=dates), cashS)
    bh_close = simulate_pos(ones, O, C, cash, mode="close")[1]
    ix = master.get_indexer(dates)
    names = list(sigs)
    K = len(names)
    NET = np.full((K, len(master)), np.nan, np.float32)
    MATCH = np.full((K, len(master)), np.nan, np.float32)
    GROSS = np.full((K, len(master)), np.nan, np.float32)
    res = {}
    for k, name in enumerate(names):
        s = sigs[name]
        g, net, turn = simulate_pos(s["pos"], O, C, cash)
        _, netc, _ = simulate_pos(s["pos"], O, C, cash, mode="close")
        valid = np.isfinite(net)
        expo = float(s["pos"][:-2][START_BAR - 1:].mean()) if valid.any() else 0.0
        match = expo * bh_net + (1 - expo) * cash
        m = perf(pd.Series(net, index=dates), cashS)
        cg, sc = cagr_sharpe(netc, cash)
        gc, _ = cagr_sharpe(g, cash)
        if m is not None:
            yrs = m["years"]
            m.update({"cagr_gross": gc, "turn": float(np.nansum(turn) / 2 / yrs), "expo": expo, "cagr_close": cg, "sharpe_close": sc,
                      "cagr_match": cagr_sharpe(np.where(valid, match, np.nan), cash)[0]})
        res[name] = {"m": m, "bull": event_stats(s["bull"], O, START_BAR, dates.to_numpy()), "bear": event_stats(s["bear"], O, START_BAR, dates.to_numpy()),
                     "n_bull": int(s["bull"][START_BAR:].sum()), "n_bear": int(s["bear"][START_BAR:].sum())}
        if "fill" in s:
            fb, fr = s["fill"]
            sel_b, sel_r = s["bull"][START_BAR:], s["bear"][START_BAR:]
            res[name]["fill"] = [int(sel_b.sum()), int(fb[START_BAR:][sel_b].sum()), int(sel_r.sum()), int(fr[START_BAR:][sel_r].sum())]
        NET[k, ix] = net
        GROSS[k, ix] = g
        MATCH[k, ix] = np.where(valid, match, np.nan)
    BH = np.full(len(master), np.nan, np.float32)
    BH[ix] = bh_net
    return {"sym": sym, "names": names, "labels": {n: sigs[n]["label"] for n in names}, "kind": {n: sigs[n]["kind"] for n in names},
            "res": res, "bh": bh_perf, "bh_close": cagr_sharpe(bh_close, cash), "uncond": uncond_stats(O, START_BAR, dates.to_numpy()),
            "bh_total": float(C[-1] / C[START_BAR] - 1), "bh_years": (len(C) - START_BAR) / ANN,
            "first": str(dates[0].date()), "last": str(dates[-1].date()), "NET": NET, "GROSS": GROSS, "MATCH": MATCH, "BHs": BH}


def _asset_job(args):
    sym, version, master_pkl, cash_pkl, log_path = args
    out_p = CACHE / f"res_{version}_{sym.replace('^', '_')}.pkl"
    if out_p.exists():
        return sym, "cached"
    t0 = time.time()
    d = pickle.loads((CACHE / f"px_{sym}.pkl").read_bytes())
    master, cash = pickle.loads(master_pkl), pickle.loads(cash_pkl)
    r = evaluate_asset(sym, d, cash, master)
    out_p.write_bytes(pickle.dumps(r, protocol=4))
    log(f"{sym} 완료 ({time.time() - t0:.0f}초, {len(d)}일)", log_path)
    return sym, "done"


# ======================================================================= 여러 번 시험 보정

def deflated_sharpe(x, n_trials, sr_var):
    """Bailey & López de Prado (2014) 디플레이티드 샤프: n_trials 번 시험해 가장 좋은 것을 골랐다는 점을 반영한
    '진짜 샤프가 0 보다 크다' 의 확률. x: 일별 수익(또는 초과수익), sr_var: 시험들의 (일별) 샤프 분산."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    sd = x.std(ddof=1)
    if T < 50 or sd <= 0 or n_trials < 2:
        return None
    sr = x.mean() / sd
    z = (x - x.mean()) / sd
    skew, kurt = (z ** 3).mean(), (z ** 4).mean()
    nd = NormalDist()
    g = 0.5772156649015329
    sr0 = math.sqrt(max(sr_var, 1e-18)) * ((1 - g) * nd.inv_cdf(1 - 1 / n_trials) + g * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(nd.cdf((sr - sr0) * math.sqrt(T - 1) / den))


def reality_check(D, block=20, B=1000, seed=0):
    """White (2000) 현실 확인(표준화 버전): D (T x K) 는 K 개 변형의 '기준 대비 초과 일수익'. 귀무가설 = 어느 변형도 기준을 못 이긴다.
    순환 블록 부트스트랩(블록 20일). 반환 {p, best(열 번호), best_t}."""
    D = np.asarray(D, float)
    T, K = D.shape
    mean, sd = D.mean(0), D.std(0, ddof=1)
    live = sd > 1e-12
    if not live.any():
        return {"p": None, "best": None, "best_t": None}
    D, mean, sd = D[:, live], mean[live], sd[live]
    stat = np.sqrt(T) * mean / sd
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(T / block))
    cs = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(np.vstack([D, D[:block - 1]]), axis=0)])
    maxb = np.empty(B)
    for s in range(0, B, 100):
        e = min(B, s + 100)
        st = rng.integers(0, T, (e - s, nb))
        mb = (cs[st + block] - cs[st]).sum(1) / (nb * block)
        maxb[s:e] = (np.sqrt(T) * (mb - mean) / sd).max(1)
    best_live = int(stat.argmax())
    best = int(np.nonzero(live)[0][best_live])
    return {"p": float((maxb >= stat.max()).mean()), "best": best, "best_t": float(stat.max())}


def spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna()
    if ok.sum() < 5:
        return None
    return float(a[ok].rank().corr(b[ok].rank()))


# ======================================================================= 묶음(그룹) 집계

def run_group(sums, bh_sum, cnt, names, master, cash_m):
    """그룹의 일별 평균 수익(매일 같은 비중으로 다시 맞춘 자산 묶음) -> 지표·다중비교용 배열."""
    c = np.where(cnt > 0, cnt, np.nan)
    net = pd.DataFrame((sums["NET"] / c).T, index=master, columns=names)
    match = pd.DataFrame((sums["MATCH"] / c).T, index=master, columns=names)
    gross = pd.DataFrame((sums["GROSS"] / c).T, index=master, columns=names)
    bh = pd.Series(bh_sum / c, index=master)
    return net, match, bh, gross


def walk_forward_pick(net, cash, first_year=2005, lookback=5):
    """해마다 1월에 '직전 lookback 년 순샤프가 가장 높았던 변형' 을 골라 그 해에 쓴다 (선택 과정의 낙관 확인)."""
    years = sorted(set(net.index.year))
    pieces, picks = [], {}
    for Y in years:
        if Y < first_year:
            continue
        tr = net[(net.index.year >= Y - lookback) & (net.index.year < Y)]
        ex = tr.sub(cash.reindex(tr.index).fillna(0.0), axis=0)
        sr = (ex.mean() / ex.std()).replace([np.inf, -np.inf], np.nan).dropna()
        if len(sr) == 0:
            continue
        best = sr.idxmax()
        picks[Y] = best
        pieces.append(net.loc[net.index.year == Y, best])
    return (pd.concat(pieces) if pieces else pd.Series(dtype=float)), picks


def aggregate_events(per_asset, names, sym_list, uncond_key=None):
    """여러 자산의 사건 통계 합산 -> {변형: {side: {기간: {h: {n, mean, base, diff, hit, base_hit, t}}}}}. base = 자산별 무조건 평균을 사건 수로 가중."""
    out = {}
    for n in names:
        o = {}
        for side in ("bull", "bear"):
            oo = {}
            for per in ("all", "pre", "post"):
                hh = {}
                for h in HORIZONS:
                    N = S = S2 = HIT = BM = BH_ = 0.0
                    for r in per_asset:
                        cnt, s, s2, hit = r["res"][n][side][per][h]
                        u = r["uncond"][per][h]
                        if cnt and u[1] is not None:
                            N += cnt
                            S += s
                            S2 += s2
                            HIT += hit
                            BM += cnt * u[1]
                            BH_ += cnt * u[2]
                    if N >= 1:
                        mean = S / N
                        base = BM / N
                        sd = math.sqrt(max(S2 / N - mean ** 2, 0.0))
                        hh[str(h)] = {"n": int(N), "mean": mean, "base": base, "diff": mean - base, "hit": HIT / N, "base_hit": BH_ / N,
                                      "t": (mean - base) / (sd / math.sqrt(N)) if sd > 0 and N > 1 else None}
                    else:
                        hh[str(h)] = {"n": 0}
                oo[per] = hh
            o[side] = oo
        out[n] = o
    return out


def build_results(version, syms_by_group, master, cash_m, log_path=None, n_boot=1000):
    """모든 자산의 캐시를 읽어 그룹별 지표·사건 통계·다중비교를 낸다."""
    cache = {}
    names = labels = kind = None
    for g, syms in syms_by_group.items():
        for s in syms:
            if s not in cache:
                cache[s] = pickle.loads((CACHE / f"res_{version}_{s}.pkl").read_bytes())
                names, labels, kind = cache[s]["names"], cache[s]["labels"], cache[s]["kind"]
    K, T = len(names), len(master)
    out = {"그룹": {}, "다중비교": {}, "걸어가기": {}}
    cashS = pd.Series(cash_m, index=master)
    for g, syms in syms_by_group.items():
        syms = [s for s in syms if s in cache]
        if not syms:
            continue
        sums = {"NET": np.zeros((K, T)), "GROSS": np.zeros((K, T)), "MATCH": np.zeros((K, T))}
        bh_sum, cnt = np.zeros(T), np.zeros(T)
        for s in syms:
            r = cache[s]
            ok = np.isfinite(r["BHs"])
            cnt += ok
            bh_sum += np.nan_to_num(r["BHs"])
            sums["NET"] += np.nan_to_num(r["NET"])
            sums["GROSS"] += np.nan_to_num(r["GROSS"])
            sums["MATCH"] += np.nan_to_num(r["MATCH"])
        net, match, bh, gross = run_group(sums, bh_sum, cnt, names, master, cashS)
        first = int(np.argmax(cnt > 0))
        keep = (cnt > 0)
        net, match, bh, gross = net[keep], match[keep], bh[keep], gross[keep]
        cash_g = cashS[keep]
        bhm = perf(bh, cash_g)
        bh_eq_years = len(bh) / ANN
        bhm["cagr_tax_hold"] = tax_deferred(float((1 + bh).prod() - 1), bh_eq_years)
        gm = {}
        pcs, pscs = [], []
        for n in names:
            m = perf(net[n], cash_g)
            if m is None:
                continue
            ms = [cache[s]["res"][n]["m"] for s in syms if cache[s]["res"][n]["m"]]
            m["cagr_gross"] = perf(gross[n], cash_g)["cagr_net"]
            m["turn"] = float(np.mean([x["turn"] for x in ms]))
            m["expo"] = float(np.mean([x["expo"] for x in ms]))
            m["cagr_match"] = perf(match[n], cash_g)["cagr_net"]
            m["sharpe_match"] = perf(match[n], cash_g)["sharpe"]
            m["cagr_close"] = float(np.mean([x["cagr_close"] for x in ms if x["cagr_close"] is not None]))
            m["sharpe_close"] = float(np.mean([x["sharpe_close"] for x in ms if x["sharpe_close"] is not None]))
            wins_s = [1.0 if (cache[s]["res"][n]["m"] and cache[s]["res"][n]["m"]["sharpe"] is not None and cache[s]["bh"]["sharpe"] is not None
                              and cache[s]["res"][n]["m"]["sharpe"] > cache[s]["bh"]["sharpe"]) else 0.0 for s in syms]
            wins_c = [1.0 if (cache[s]["res"][n]["m"] and cache[s]["res"][n]["m"]["cagr_net"] > cache[s]["bh"]["cagr_net"]) else 0.0 for s in syms]
            m["frac_beat_sharpe"], m["frac_beat_cagr"] = float(np.mean(wins_s)), float(np.mean(wins_c))
            m["n_bull"] = int(sum(cache[s]["res"][n]["n_bull"] for s in syms))
            m["n_bear"] = int(sum(cache[s]["res"][n]["n_bear"] for s in syms))
            gm[n] = m
        # 다중비교
        ex_cols = [n for n in names if n in gm]
        d_match = (net[ex_cols].sub(match[ex_cols])).dropna()
        d_bh = net[ex_cols].sub(bh, axis=0).dropna()
        rc_m = reality_check(d_match.to_numpy(), B=n_boot)
        rc_b = reality_check(d_bh.to_numpy(), B=n_boot)
        srs = (d_match.mean() / d_match.std().replace(0, np.nan)).dropna()
        sr_var = float(srs.var()) if len(srs) > 2 else 0.0
        dsr = {n: deflated_sharpe(d_match[n].to_numpy(), len(ex_cols), sr_var) for n in ex_cols}
        for n in ex_cols:
            gm[n]["dsr_timing"] = dsr[n]
            gm[n]["timing_alpha"] = float(d_match[n].mean() * ANN)
            gm[n]["timing_t"] = float(d_match[n].mean() / (d_match[n].std() / math.sqrt(len(d_match)))) if d_match[n].std() > 0 else None
        # 앞뒤 2010 일관성
        pre = {n: gm[n]["pre_sharpe"] for n in ex_cols}
        post = {n: gm[n]["post_sharpe"] for n in ex_cols}
        pre_t = {n: float(d_match[n][d_match.index < SPLIT].mean() * ANN) if (d_match.index < SPLIT).sum() > 200 else None for n in ex_cols}
        post_t = {n: float(d_match[n][d_match.index >= SPLIT].mean() * ANN) if (d_match.index >= SPLIT).sum() > 200 else None for n in ex_cols}
        for n in ex_cols:
            gm[n]["alpha_pre"], gm[n]["alpha_post"] = pre_t[n], post_t[n]
        both = [n for n in ex_cols if pre_t[n] is not None and post_t[n] is not None and pre_t[n] > 0 and post_t[n] > 0]
        out["그룹"][g] = {"자산 수": len(syms), "자산": syms, "기간": [str(net.index[0].date()), str(net.index[-1].date())],
                         "보유(B&H)": bhm, "전략": gm}
        out["다중비교"][g] = {"변형 수": len(ex_cols),
                           "현실확인_노출맞춘보유대비": {"p": rc_m["p"], "최고 변형": ex_cols[rc_m["best"]] if rc_m["best"] is not None else None, "표준화 통계": rc_m["best_t"]},
                           "현실확인_보유대비": {"p": rc_b["p"], "최고 변형": ex_cols[rc_b["best"]] if rc_b["best"] is not None else None, "표준화 통계": rc_b["best_t"]},
                           "2010 전·후 모두 타이밍 효과가 + 인 변형": both,
                           "전후 타이밍효과 순위상관(스피어만)": spearman(pd.Series(pre_t), pd.Series(post_t)),
                           "전후 샤프 순위상관(스피어만)": spearman(pd.Series(pre), pd.Series(post)),
                           "DSR 0.95 이상": [n for n in ex_cols if (dsr[n] or 0) >= 0.95]}
        wf, picks = walk_forward_pick(net[ex_cols], cash_g)
        wfm = perf(wf, cash_g) if len(wf) > 250 else None
        bh_same = bh[bh.index >= wf.index.min()] if len(wf) else bh
        out["걸어가기"][g] = {"지표": wfm, "같은 기간 보유": perf(bh_same, cash_g) if len(wf) else None, "고른 변형(연도별)": {str(k): v for k, v in picks.items()}}
        log(f"그룹 {g} 집계 완료 ({len(syms)}개 자산)", log_path)
        if "ev_pending" not in out:
            out["ev_pending"] = {}
        out["ev_pending"][g] = syms
    # 사건 통계는 그룹별로 따로 (캐시에서 다시)
    out["신호 후 수익"] = {g: aggregate_events([cache[s] for s in syms if s in cache], names, syms) for g, syms in out.pop("ev_pending").items()}
    fills = {}
    for g, syms in syms_by_group.items():
        f = {}
        for n in names:
            vs = [cache[s]["res"][n]["fill"] for s in syms if s in cache and "fill" in cache[s]["res"][n]]
            if vs:
                a = np.sum(vs, axis=0)
                f[n] = {"강세 신호 수": int(a[0]), "강세 신호 갭 메움(10일)": float(a[1] / a[0]) if a[0] else None,
                        "약세 신호 수": int(a[2]), "약세 신호 갭 메움(10일)": float(a[3] / a[2]) if a[2] else None}
        fills[g] = f
    out["갭 메움"] = fills
    out["변형"] = {n: {"설명": labels[n], "종류": ("상태형" if kind[n] == "state" else "사건형")} for n in names}
    out["자산별(샤프·연수익, 비용 후)"] = {s: {"보유": {"연수익": cache[s]["bh"]["cagr_net"], "샤프": cache[s]["bh"]["sharpe"], "시작": cache[s]["first"]},
                                      "전략": {n: [cache[s]["res"][n]["m"]["cagr_net"], cache[s]["res"][n]["m"]["sharpe"]] if cache[s]["res"][n]["m"] else None for n in names}}
                           for s in cache if s in ("SPY", "QQQ") or s in INDEX_ETFS or s in SECTOR_ETFS}
    return out


# ======================================================================= 전체 실행

def run(out_path, log_path=None, workers=4, refresh=False, limit=None, boot=1000):
    CACHE.mkdir(parents=True, exist_ok=True)
    log("자료 받는 중 (캐시 있으면 건너뜀)", log_path)
    etfs = list(INDEX_ETFS) + list(SECTOR_ETFS)
    for s in etfs + ["^IRX"]:
        fetch_prices(s, refresh)
    cands = pick_stocks()
    stocks = []
    for s in cands:
        if len(stocks) >= N_STOCKS:
            break
        try:
            d = fetch_prices(s, refresh)
        except Exception as e:
            log(f"{s} 건너뜀: {e}", log_path)
            continue
        if d.index[0] <= STOCK_MAX_FIRST and len(d) >= 4000:
            stocks.append(s)
    log(f"종목 {len(stocks)}개 확정 (후보 {len(cands)}개 중 2005년 이전 상장·4000일 이상)", log_path)
    if limit:
        etfs, stocks = etfs[:limit], stocks[:limit]
    spy = fetch_prices("SPY")
    master = spy.index
    irx = fetch_prices("^IRX")["c"]
    cash = (irx / 100 / ANN).reindex(master).ffill().fillna(0.0)
    cash_m = cash.to_numpy(float)
    mp, cp = pickle.dumps(master), pickle.dumps(cash)
    jobs = [(s, CODE_VERSION, mp, cp, log_path) for s in etfs + stocks]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for sym, st in ex.map(_asset_job, jobs):
                if st == "cached":
                    log(f"{sym} 캐시 사용", log_path)
    else:
        for j in jobs:
            _asset_job(j)
    groups = {"SPY": ["SPY"], "QQQ": ["QQQ"], "지수5": list(INDEX_ETFS), "업종9": list(SECTOR_ETFS), "ETF14": etfs, "종목": stocks}
    groups = {g: [s for s in v if s in set(etfs + stocks)] for g, v in groups.items()}
    res = build_results(CODE_VERSION, groups, master, cash_m, log_path, n_boot=boot)
    res["규칙"] = {"비용(한쪽)": COST, "시작 자금(원)": START_KRW, "양도세": 0.22, "공제(원/년)": 2_500_000, "체결": "신호 다음 거래일 시가(민감도: 종가)",
                 "보유 일수": {"캔들": HOLD_CANDLE, "차트 패턴": HOLD_PATTERN}, "신호 후 수익 기간(거래일)": list(HORIZONS), "나누는 날": str(SPLIT.date()),
                 "시작 거래일 번호": START_BAR, "변형 수": len(res["변형"]), "종목": stocks,
                 "생존 편향": "종목은 '지금' 시총이 큰 회사 중 2005년 이전부터 상장돼 있던 것이다. 그동안 망했거나 상장폐지된 회사가 빠져 있어 종목 결과는 실제보다 좋게 나온다. ETF 는 영향이 적다.",
                 "코드 버전": CODE_VERSION}
    Path(out_path).write_text(json.dumps(_clean(res), ensure_ascii=False, indent=1, allow_nan=False, default=_json_default), encoding="utf-8")
    log(f"결과 저장: {out_path}", log_path)
    return res


def _json_default(x):
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    raise TypeError(type(x))


def _clean(o):
    """allow_nan=False 를 쓰기 위해 NaN/inf 를 None 으로."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_chart.json"))
    ap.add_argument("--log", default=str(CACHE / "chart.log"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    run(a.out, a.log, a.workers, a.refresh, a.limit, a.boot)
