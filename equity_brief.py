"""Build an attributed Korean brief from headline metadata."""

from dataclasses import dataclass
from datetime import timedelta
import re

from equity_search import company_key
from official_news import EASTERN


@dataclass(frozen=True)
class BriefItem:
    kind: str
    text: str
    source: str
    url: str
    day: str


# Prefer complete headline claims and retain named products and counterparties.
# Partial matches for opinions are explicitly described as the source's angle.
ISSUER_EVENTS = (
    (r"(.+?) completes (?:the )?acquisition of (.+)", r"\1 측이 \2 인수 완료를 발표했습니다."),
    (r"(.+?) to acquire (.+?)(?: to .+)?", r"\1 측이 \2 인수 계획을 발표했습니다."),
    (r"(.+?) reports (.+?) financial results", r"\1 측이 \2 실적을 발표했습니다."),
    (r"(.+?) to report (.+?) financial results", r"\1 측이 \2 실적 발표를 예고했습니다."),
    (r"(.+?) and (.+?) accelerate AI deployment and enterprise modernization(?: for customers)?",
     r"\1·\2 양사가 기업 고객의 AI 도입과 시스템 현대화를 지원한다고 발표했습니다."),
    (r"join (.+?) and (.+?)[’']s new AI evaluation intensive",
     r"\1·\2 공동 AI 평가 집중 교육 프로그램을 안내했습니다."),
    (r"(.+?) adds smarter workout controls, automatic bedtime mode(?:,? and more)?",
     r"\1에 운동 제어 개선과 자동 취침 모드가 추가됐습니다."),
    (r"(.+?) can now turn your photos and video clips into short promo videos",
     r"\1에 사진과 영상 클립으로 짧은 홍보 영상을 만드는 기능이 추가됐습니다."),
    (r"introducing mid-conversation instructions in the (.+)",
     r"\1에 대화 도중 지시를 추가하는 기능이 공개됐습니다."),
    (r"introducing ([^:]+?)(?:: .+)?", r"\1 공개 소식을 전했습니다."),
    (r"(.+?) (?:launches|unveils|introduces) ([^:]+?)(?:: .+)?", r"\1 측이 \2 공개 소식을 전했습니다."),
    (r"(.+?) (?:announces|expands) (?:a |its )?(?:strategic )?partnership with ([^:]+?)(?:: .+)?",
     r"\1가 \2와의 협력 소식을 발표했습니다."),
)
PUBLISHER_EVENTS = (
    (r"(.+?) (?:agrees to acquire|agrees to buy) (.+?)(?: for .+)?",
     r"\1 측이 \2 인수에 합의했다고 보도했습니다.", "보도"),
    (r"(.+?) completes (?:the )?acquisition of (.+)",
     r"\1 측이 \2 인수를 완료했다고 보도했습니다.", "보도"),
    (r".+?\bARK Invest buys (.+?) shares worth over \$(\d+(?:\.\d+)?)M\b.*",
     r"ARK Invest가 \1 주식을 \2백만 달러 넘게 매입했다고 보도했습니다.", "보도"),
    (r".*?\b(.+?) expands into physical AI with (.+?) deal",
     r"\1의 \2 계약과 물리 AI 사업 확대를 보도했습니다.", "보도"),
    (r"is (.+?) stock underperforming the (S&P 500)\?",
     r"\1 주가의 \2 대비 성과를 비교했습니다.", "보도 관점"),
    (r"(.+?) up (\d+(?:\.\d+)?)% since (?:its )?last earnings report(?:: .+)?",
     r"\1 주가가 직전 실적 발표 이후 \2% 올랐다고 보도했습니다.", "보도"),
    (r"is (.+?) stock facing a China problem like (.+?)\? analysts say no",
     r"애널리스트들이 \1의 중국 사업 위험을 \2와 같게 보지 않는다고 전했습니다.", "보도 관점"),
    (r"(.+?)[’']s .+?P/E .+? by (?:its )?(.+?) and (.+?) stakes(?:[.!].*)?",
     r"\1의 주가수익비율(P/E)을 \2·\3 지분의 영향을 고려해 해석했습니다.", "보도 관점"),
    (r"(.+?)[’']s sensor stack is [“\"]an albatross[”\"], says (.+?)(?:[.!].*)?",
     r"\2가 \1의 센서 구성이 부담이라고 평가했다고 전했습니다.", "보도 관점"),
)
TOPIC_STOP_WORDS = set("a an and for in of on the to with after stock shares report says".split())


def matches_topic(left, right):
    shared = left & right
    return len(shared) >= 3 and len(shared) / len(left | right) >= 0.65


def situation_brief(official, articles, checked):
    return search_briefs(official, articles, checked, current_limit=0)[1]


def search_briefs(official, articles, checked, *, current_limit=2):
    dated = []
    for issuer, items in ((True, official), (False, articles)):
        for item in items:
            if item.published and checked - timedelta(days=14) <= item.published <= checked:
                dated.append((item.published, issuer, item))
    dated.sort(key=lambda row: row[:2], reverse=True)

    current, selected, topics = [], [], []
    candidates = []
    for published, issuer, item in dated:
        title = item.title.rstrip(".")
        rules = ((pattern, text, "회사 발표") for pattern, text in ISSUER_EVENTS) if issuer else PUBLISHER_EVENTS
        for pattern, translation, kind in rules:
            match = re.fullmatch(pattern, title, re.IGNORECASE)
            if match:
                break
        else:
            continue

        topic = set(company_key(" ".join(match.groups())).split()) - TOPIC_STOP_WORDS
        brief = BriefItem(kind, match.expand(translation), item.source, item.url,
                          published.astimezone(EASTERN).date().isoformat())
        candidates.append((issuer, brief, topic, published))

    for _, brief, topic, published in candidates:
        if len(current) == current_limit:
            break
        if brief.kind == "보도 관점" or published < checked - timedelta(days=7):
            continue
        if any(matches_topic(topic, previous) for previous in topics):
            continue
        current.append(brief)
        topics.append(topic)

    shown_urls = {brief.url for brief in current}
    candidates = [row for row in candidates if row[1].url not in shown_urls]
    mixed_sources = len({issuer for issuer, _, _, _ in candidates}) == 2
    candidates.sort(key=lambda candidate: candidate[1].kind == "보도 관점")
    for issuer, brief, topic, _ in candidates:
        # Retain space for both evidence types when both describe a recent event.
        if mixed_sources and sum((item.kind == "회사 발표") == issuer for item in selected) == 2:
            continue
        # When headlines differ only by their source or framing, keep one line.
        if any(matches_topic(topic, previous) for previous in topics):
            continue
        selected.append(brief)
        topics.append(topic)
        if len(selected) == 3:
            break

    if not selected and not current and dated:
        published, issuer, item = dated[0]
        selected.append(BriefItem("회사 발표 제목" if issuer else "보도 제목", item.title, item.source, item.url,
                                  published.astimezone(EASTERN).date().isoformat()))
    return current, selected


def pct(value):
    return f"{value * 100:+.1f}%"


def earnings_text(earnings):
    """Latest reported quarter, its price reaction and the next scheduled report date."""
    parts = []
    event = earnings.get("latest")
    if event:
        timing = {"장전": "장 시작 전", "장중": "장중", "장후": "장 마감 후"}.get(event.get("timing"), "")
        line = f"가장 최근 실적은 {event['report_date']} {timing} 발표".replace("  ", " ")
        if event.get("eps_actual") == event.get("eps_actual"):
            line += f", EPS {event['eps_actual']:g}"
            if event.get("eps_estimate") == event.get("eps_estimate"):
                line += f"(예상 {event['eps_estimate']:g}"
                if event.get("surprise_pct") == event.get("surprise_pct"):
                    line += f", {event['surprise_pct']:+.1f}%"
                line += ")"
        if event.get("close_pct") == event.get("close_pct"):
            when = "다음 거래일" if event.get("timing") == "장후" else "발표 당일"
            line += f". {when}({event['reaction_date']}) 종가 {event['close_pct']:+.1f}%"
            if event.get("gap_pct") == event.get("gap_pct"):
                line += f", 시가 갭 {event['gap_pct']:+.1f}%"
            if event.get("volume_ratio") == event.get("volume_ratio"):
                line += f", 거래량 20일 평균의 {event['volume_ratio']:.1f}배"
        parts.append(line + ".")
    if earnings.get("next"):
        parts.append(f"다음 발표 예정일은 {earnings['next']}입니다 (예정일은 바뀔 수 있습니다).")
    return " ".join(parts)


def situation_summary(bars, current, brief, history=None):
    """Rule-based multi-paragraph Korean summary from data the search already holds (no LLM).

    Returns a list of (heading, text) pairs. Everything is derived from completed daily bars,
    attributed news items and the optional similar-case lookup result.
    """
    sections = []
    close, volume = bars["Close"], bars.get("Volume")
    if len(close) >= 2:
        last = close.iloc[-1]
        parts = [f"최근 완료 종가 ${last:,.2f}, 전일 대비 {pct(last / close.iloc[-2] - 1)}"]
        if len(close) > 5:
            parts.append(f"5거래일 {pct(last / close.iloc[-6] - 1)}")
        if len(close) > 20:
            parts.append(f"20거래일 {pct(last / close.iloc[-21] - 1)}")
        high, low = bars["High"].max(), bars["Low"].min()
        position = (last - low) / (high - low) if high > low else 0.5
        where = "고점권" if position >= 0.8 else "저점권" if position <= 0.2 else "중간 구간"
        sections.append(("가격 흐름", ". ".join([", ".join(parts), f"조회 구간 고가 ${high:,.2f}~저가 ${low:,.2f} 중 {where}({position * 100:.0f}%)에 있습니다"]) + "."))
    if volume is not None and volume.notna().sum() >= 6:
        recent, base = volume.iloc[-1], volume.iloc[:-1].tail(20).mean()
        if base > 0:
            ratio = recent / base
            tone = "평소보다 크게 늘었습니다" if ratio >= 1.5 else "평소보다 적었습니다" if ratio <= 0.7 else "평소와 비슷했습니다"
            sections.append(("거래량", f"최근 거래일 거래량은 {recent:,.0f}주로 직전 20거래일 평균의 {ratio:.1f}배, {tone}."))
    news = [*current, *[item for item in brief if item not in current]]
    if news:
        lines = " ".join(f"({i}) {item.text} ({item.day}, {item.kind})" for i, item in enumerate(news[:4], 1))
        sections.append(("뉴스 재료", lines))
    else:
        sections.append(("뉴스 재료", "최근 14일간 조회한 자료에서 사건 내용을 확인할 수 있는 뉴스가 없어 가격 변동의 원인을 뉴스로 설명하지 않습니다."))
    if history and history.get("profile") is not None:
        profile = history["profile"]
        label = "ETF" if history.get("etf") else " · ".join(
            x for x in (profile.size and f"{profile.size}주", profile.sector, profile.industry) if x)
        context = [f"분류: {label or '정보 없음'}."]
        if history.get("current_move") is not None:
            week = f"최근 완료 주({history['current_week']:%Y-%m-%d} 시작) 이 종목 {pct(history['current_move'])}"
            if (history.get("vs_spy", True) and history.get("spy_move") is not None
                    and history["spy_move"] == history["spy_move"]):
                week += f", SPY {pct(history['spy_move'])}"
            if history.get("peer_move") is not None:
                week += f", 비교 동종 종목 중앙값 {pct(history['peer_move'])}"
            context.append(week + ".")
        sections.append(("업종·시장", " ".join(context)))
    earnings = history.get("earnings") if history else None
    if earnings and (earnings.get("latest") or earnings.get("next")):
        sections.append(("실적", earnings_text(earnings)))
    watch = []
    if history and history.get("probability"):
        p = history["probability"]
        watch.append(f"비슷한 과거 {p['n']}건 기준 다음 주 {'SPY 대비 ' if history.get('vs_spy', True) else ''}상승 {p['up'] * 100:.0f}% / 하락 {p['down'] * 100:.0f}% (과거 기준율, 예측 아님)")
        pe = history.get("probability_earnings")
        if pe:
            watch.append(f"이번 주에 실적 발표가 있어 실적 주 사례만 보면 {pe['n']}건 중 상승 {pe['up'] * 100:.0f}% / 하락 {pe['down'] * 100:.0f}%")
    watch.append("관련 후속 공시·보도와 거래량이 유지되는지, 직전 고가·저가 부근에서 가격이 어떻게 반응하는지")
    sections.append(("다음에 볼 점", "; ".join(watch) + "."))
    return sections
