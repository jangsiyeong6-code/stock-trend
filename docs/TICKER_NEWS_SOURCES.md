# Ticker news sources

The search page puts issuer announcements first in the summary and results. It displays credited headlines, publisher-supplied links, and the publication time or an unknown-time label. Publisher coverage retains both the publisher and the delivery service. The app compares normalized headlines and URLs to remove duplicates while keeping the original link on the selected item. Headlines are attributed to their publisher, and the summary makes no inference about why the stock moved.

## Issuer coverage

| Tickers | Official source |
| --- | --- |
| AMD | [AMD Investor Relations press releases](https://ir.amd.com/news-events/press-releases) · [RSS](https://ir.amd.com/news-events/press-releases/rss) |
| AAPL | [Apple Newsroom RSS](https://www.apple.com/newsroom/rss-feed.rss) |
| MSFT | [Microsoft Source press releases](https://news.microsoft.com/source/tag/press-releases/) · [RSS](https://news.microsoft.com/source/tag/press-releases/feed/) |
| NVDA | [NVIDIA Newsroom press-release RSS](https://nvidianews.nvidia.com/cats/press_release.xml) |
| GOOG, GOOGL | [Google's official newsroom, The Keyword](https://blog.google/company-news/inside-google/company-announcements/introducing-the-keyword-our-new-official-blog/) · [RSS](https://blog.google/rss/) |

Both Alphabet share classes use Google's first-party newsroom feed, which covers announcements from Google and its products. Alphabet investor-relations filings and announcements have distinct coverage. The app requests the published RSS feed on search and uses its headline, timestamp and link. Google's terms require respecting machine-readable access instructions, and the newsroom's current robots rules allow the RSS path. The feed is used as a local reader and conveys no broader redistribution rights. [Google Terms of Service](https://policies.google.com/terms?hl=en) · [The Keyword robots.txt](https://blog.google/robots.txt)

ORLY exercises the unsupported-issuer path in this release. O'Reilly publishes a corporate newsroom and a WordPress financial-news feed. That feed returned full release text from a third-party wire and no explicit reuse terms were confirmed for integrating it here. [O'Reilly newsroom](https://corporate.oreillyauto.com/oreilly-auto-parts-newsroom/) · [Financial-news feed](https://corporate.oreillyauto.com/category/financial-news/feed/)

## Optional Finnhub Company News for local personal use

When a ticker has no usable issuer items, the app can query Finnhub `GET /api/v1/company-news` for the listed symbol and UTC dates covering the last 14 days. Finnhub documents North American company coverage and one year of history on the free tier. The API key is sent via the `X-Finnhub-Token` header. The request has a five-second socket timeout. Available Yahoo Finance coverage is also retrieved and can supply results when Finnhub is unconfigured, empty, or fails. [Finnhub Company News and authentication](https://finnhub.io/docs/api/company-news)

Finnhub's self-serve plans are for eligible personal users unless expressly stated otherwise. Business use even internally on a personal plan, sharing access, and redistribution of data or derived results require written approval. Securities professionals, business users, and those deducting the expense as a business expense are excluded from personal plans. Finnhub's terms also require deleting data at the end of the subscription. The reviewed general terms and endpoint docs specify no separate headline attribution format. The app credits Finnhub as the delivery service and keeps the publisher name and link supplied by the API. It displays metadata in the local session, without displaying article bodies or writing Finnhub data to disk. Publisher credits do not grant republication rights. Keep this integration disabled on shared, public, or commercial deployments unless written authorization covers that deployment and any attribution obligations. [Finnhub Terms of Service](https://finnhub.io/terms-of-service) · [Finnhub pricing](https://finnhub.io/pricing)

For an eligible user with an existing authorized key, set these in the local app process environment. Use a localhost-only binding, avoid placing the key in command history or source control, and keep the opt-in unset by default.

```powershell
$env:STOCK_TREND_FINNHUB_API_KEY = Read-Host "Finnhub API key" -MaskInput
$env:STOCK_TREND_FINNHUB_ENABLED = "1"
python -m streamlit run app.py --server.address 127.0.0.1
```

The source status distinguishes unconfigured, unsupported issuer, successful empty, failed, and partial results. An empty response from the existing yfinance adapter is marked unconfirmed because yfinance can return an empty list for some upstream failures. When a provider returns valid rows alongside malformed rows, available rows remain visible.

## SEC EDGAR

The SEC requests use the official ticker mapping and submission endpoints where applicable, with the existing verified mappings for select issuers. The app spaces SEC requests and uses an eight-second socket timeout. Latest filings run independently from the chart and news. The UI checks for completion for up to 17 seconds from submission and shows the source status when it cannot obtain filings. Configure `STOCK_TREND_SEC_USER_AGENT` with the operator's identity and contact per SEC fair-access guidance. An HTTP 403 appears as a source failure. [EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [SEC fair-access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)

## Verification

- Live checks on December 8, 2026 used the local app code. AMD returned 10 issuer releases and displayed its chart and attributed summary while SEC submissions returned HTTP 403. GOOG and GOOGL each returned 20 Google newsroom items from the real feed and displayed up to 10. ORLY returned four attributed Yahoo Finance stories and a chart, with the issuer unsupported, Finnhub unconfigured and the SEC ticker mapping returning HTTP 403.
- Streamlit fixtures cover SEC pending, 403, timeout and successful filings, chart and news isolation, official-first deduplication, and the ORLY fallback with Finnhub unconfigured, empty, failed and partially successful. Finnhub authentication, symbol/date parameters and normalization were verified with fixtures. No authorized Finnhub credential was available for a live request.
- Run the regression suite with `python -m unittest discover -s tests -v`. Streamlit checks use `AppTest` on the app entry point.
