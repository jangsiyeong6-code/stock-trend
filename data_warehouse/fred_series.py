"""FRED 공개 CSV 로 받는 거시지표 목록 (id, 영문 제목, 묶음). 키 없음. 못 받는 지표는 상태에 기록하고 넘어간다."""
S = """
rates|DGS1MO|1-Month Treasury
rates|DGS3MO|3-Month Treasury
rates|DGS6MO|6-Month Treasury
rates|DGS1|1-Year Treasury
rates|DGS2|2-Year Treasury
rates|DGS3|3-Year Treasury
rates|DGS5|5-Year Treasury
rates|DGS7|7-Year Treasury
rates|DGS10|10-Year Treasury
rates|DGS20|20-Year Treasury
rates|DGS30|30-Year Treasury
rates|DFII5|5-Year TIPS yield
rates|DFII10|10-Year TIPS yield
rates|T5YIE|5-Year breakeven inflation
rates|T10YIE|10-Year breakeven inflation
rates|T5YIFR|5y5y forward inflation expectation
rates|FEDFUNDS|Effective federal funds rate (monthly)
rates|DFF|Effective federal funds rate (daily)
rates|SOFR|SOFR
rates|DPRIME|Bank prime loan rate
rates|DTB3|3-Month T-bill secondary market
rates|TB3MS|3-Month T-bill (monthly)
rates|IORB|Interest on reserve balances
rates|DFEDTARU|Fed funds target upper
rates|DFEDTARL|Fed funds target lower
rates|MORTGAGE30US|30-Year mortgage rate
rates|MORTGAGE15US|15-Year mortgage rate
rates|AAA|Moody's Aaa corporate yield
rates|BAA|Moody's Baa corporate yield
rates|GS10|10-Year Treasury (monthly)
rates|GS2|2-Year Treasury (monthly)
rates|GS30|30-Year Treasury (monthly)
rates|TEDRATE|TED spread
rates|USD3MTD156N|3-Month LIBOR USD
rates|EFFR|Effective federal funds rate
spreads|T10Y2Y|10Y minus 2Y
spreads|T10Y3M|10Y minus 3M
spreads|T10YFF|10Y minus fed funds
spreads|T5YIE|5Y breakeven
spreads|BAA10Y|Baa minus 10Y
spreads|AAA10Y|Aaa minus 10Y
spreads|BAMLH0A0HYM2|ICE BofA US High Yield OAS
spreads|BAMLC0A0CM|ICE BofA US Corporate OAS
spreads|BAMLC0A4CBBB|ICE BofA BBB OAS
spreads|BAMLH0A3HYC|ICE BofA CCC OAS
spreads|BAMLEMCBPIOAS|ICE BofA EM corporate OAS
spreads|STLFSI4|St. Louis Fed financial stress index
spreads|NFCI|Chicago Fed national financial conditions
spreads|ANFCI|Chicago Fed adjusted NFCI
spreads|KCFSI|Kansas City financial stress
inflation|CPIAUCSL|CPI all items
inflation|CPIAUCNS|CPI all items (not adjusted)
inflation|CPILFESL|Core CPI
inflation|CPIUFDSL|CPI food
inflation|CPIENGSL|CPI energy
inflation|CUSR0000SAH1|CPI shelter
inflation|CUSR0000SAM|CPI medical care
inflation|CUSR0000SETA01|CPI new vehicles
inflation|PCEPI|PCE price index
inflation|PCEPILFE|Core PCE price index
inflation|PPIACO|PPI all commodities
inflation|PPIFIS|PPI final demand
inflation|WPSFD49207|PPI final demand goods
inflation|MICH|U Michigan inflation expectation 1y
inflation|EXPINF1YR|Cleveland Fed 1y expected inflation
inflation|EXPINF10YR|Cleveland Fed 10y expected inflation
inflation|STICKCPIM159SFRBATL|Sticky CPI
inflation|CORESTICKM159SFRBATL|Core sticky CPI
inflation|MEDCPIM158SFRBCLE|Median CPI
inflation|TRMMEANCPIM159SFRBCLE|Trimmed mean CPI
employment|UNRATE|Unemployment rate
employment|U6RATE|U-6 unemployment rate
employment|PAYEMS|Nonfarm payrolls
employment|USPRIV|Private payrolls
employment|MANEMP|Manufacturing employment
employment|USCONS|Construction employment
employment|USGOVT|Government employment
employment|CES0500000003|Average hourly earnings private
employment|AWHAETP|Average weekly hours private
employment|CIVPART|Labor force participation
employment|EMRATIO|Employment-population ratio
employment|LNS12300060|Prime-age employment ratio
employment|ICSA|Initial jobless claims
employment|CCSA|Continued claims
employment|IC4WSA|Initial claims 4-week avg
employment|JTSJOL|JOLTS job openings
employment|JTSQUR|JOLTS quits rate
employment|JTSHIR|JOLTS hires
employment|JTSLDL|JOLTS layoffs
employment|UEMPMEAN|Mean duration of unemployment
employment|UNEMPLOY|Unemployed level
employment|CLF16OV|Labor force
employment|ECIALLCIV|Employment cost index
employment|OPHNFB|Nonfarm productivity
employment|ULCNFB|Unit labor cost
employment|SAHMREALTIME|Sahm rule recession indicator
employment|SAHMCURRENT|Sahm rule (current)
employment|USREC|NBER recession indicator
employment|USRECM|NBER recession indicator (monthly)
housing|HOUST|Housing starts
housing|HOUST1F|Single-family starts
housing|PERMIT|Building permits
housing|HSN1F|New home sales
housing|EXHOSLUSM495S|Existing home sales
housing|MSPUS|Median new house price
housing|CSUSHPISA|Case-Shiller national home price index
housing|CSUSHPINSA|Case-Shiller national (not adjusted)
housing|SPCS20RSA|Case-Shiller 20-city
housing|USSTHPI|FHFA house price index
housing|RRVRUSQ156N|Rental vacancy rate
housing|RHORUSQ156N|Homeownership rate
housing|MSACSR|Months supply of houses
housing|COMPUTSA|Housing completions
housing|TTLCON|Total construction spending
housing|DRSFRMACBS|Mortgage delinquency rate
housing|MDSP|Mortgage debt service payments ratio
money|M1SL|M1
money|M2SL|M2
money|M2V|Velocity of M2
money|BOGMBASE|Monetary base
money|WALCL|Fed total assets
money|WRESBAL|Reserve balances
money|RRPONTSYD|Overnight reverse repo
money|WTREGEN|Treasury general account
money|TOTRESNS|Total reserves
money|BUSLOANS|Commercial & industrial loans
money|TOTALSL|Consumer credit
money|REVOLSL|Revolving consumer credit
money|CONSUMER|Consumer loans
money|MORTGAGE|Mortgage loans
money|DRTSCILM|Senior loan officer tightening C&I
money|DRCCLACBS|Credit card delinquency rate
money|TERMCBCCALLNS|Credit card interest rate
money|GFDEBTN|Federal debt total
money|GFDEGDQ188S|Federal debt to GDP
money|FYFSD|Federal surplus/deficit
money|MTSDS133FMS|Federal surplus/deficit monthly
money|FDHBFRBN|Fed holdings of federal debt
money|BASE|Monetary base (alt)
production|INDPRO|Industrial production
production|IPMAN|Industrial production manufacturing
production|IPUTIL|Industrial production utilities
production|IPMINE|Industrial production mining
production|TCU|Capacity utilization
production|MCUMFN|Manufacturing capacity utilization
production|DGORDER|Durable goods orders
production|NEWORDER|Core capital goods orders
production|AMTMNO|Manufacturers new orders
production|ISRATIO|Inventory to sales ratio
production|BUSINV|Business inventories
production|RETAILSMNSA|Retail sales
production|RSAFS|Advance retail sales
production|RSXFS|Retail sales ex autos
production|ALTSALES|Light vehicle sales
production|TOTALSA|Total vehicle sales
production|TRFVOLUSM227NFWA|Freight transportation index
production|RAILFRTCARLOADSD11|Rail carloads
production|CFNAI|Chicago Fed national activity index
production|PCEC96|Real personal consumption
production|DSPIC96|Real disposable income
production|PSAVERT|Personal saving rate
production|PI|Personal income
production|PCE|Personal consumption expenditures
production|BOPGSTB|Trade balance
production|IMPGS|Imports
production|EXPGS|Exports
growth|GDP|GDP
growth|GDPC1|Real GDP
growth|A191RL1Q225SBEA|Real GDP growth
growth|GDPPOT|Potential GDP
growth|NYGDPPCAPKDWLD|World GDP per capita
growth|GPDI|Gross private domestic investment
growth|PNFI|Private nonresidential fixed investment
growth|CP|Corporate profits after tax
growth|A053RC1Q027SBEA|Corporate profits
growth|GDPNOW|Atlanta Fed GDPNow
growth|STLENI|St Louis Fed economic news index
sentiment|UMCSENT|U Michigan consumer sentiment
sentiment|CSCICP03USM665S|OECD consumer confidence US
sentiment|BSCICP03USM665S|OECD business confidence US
sentiment|USSLIND|Leading index
sentiment|NAPM|ISM manufacturing PMI (old id)
sentiment|MANEMP|Manufacturing employment
sentiment|USEPUINDXD|Economic policy uncertainty (daily)
sentiment|USEPUINDXM|Economic policy uncertainty (monthly)
sentiment|GEPUCURRENT|Global economic policy uncertainty
sentiment|VIXCLS|VIX
sentiment|VXVCLS|VIX 3-month
sentiment|VXNCLS|Nasdaq VIX
sentiment|RVXCLS|Russell 2000 VIX
sentiment|OVXCLS|Crude oil volatility
sentiment|GVZCLS|Gold volatility
sentiment|EVZCLS|Euro currency volatility
sentiment|SP500|S&P 500 (FRED copy)
sentiment|NASDAQCOM|Nasdaq composite (FRED copy)
sentiment|DJIA|Dow Jones (FRED copy)
sentiment|NASDAQ100|Nasdaq 100 (FRED copy)
sentiment|WILL5000INDFC|Wilshire 5000 full cap
oil|DCOILWTICO|WTI crude oil
oil|DCOILBRENTEU|Brent crude oil
oil|DHHNGSP|Henry Hub natural gas
oil|GASREGW|US regular gasoline price
oil|GASDESW|US diesel price
oil|DJFUELUSGULF|Jet fuel Gulf Coast
oil|MCOILWTICO|WTI monthly
oil|WCESTUS1|US crude oil stocks
oil|WCRSTUS1|US crude stocks ex SPR
oil|WCRFPUS2|US crude production
oil|GOLDAMGBD228NLBM|Gold fixing price
oil|GOLDPMGBD228NLBM|Gold fixing PM
oil|PCOPPUSDM|Copper price
oil|PALUMUSDM|Aluminum price
oil|PWHEAMTUSDM|Wheat price
oil|PMAIZMTUSDM|Corn price
oil|PSOYBUSDM|Soybean price
oil|PCOTTINDUSDM|Cotton price
oil|PSUGAISAUSDM|Sugar price
oil|PNGASUSUSDM|US natural gas price
oil|PPIDCO|PPI crude petroleum
oil|PNRGINDEXM|Global energy price index
oil|PALLFNFINDEXQ|Global commodity price index
fx|DEXUSEU|USD per EUR
fx|DEXJPUS|JPY per USD
fx|DEXUSUK|USD per GBP
fx|DEXCHUS|CNY per USD
fx|DEXKOUS|KRW per USD
fx|DEXCAUS|CAD per USD
fx|DEXSZUS|CHF per USD
fx|DEXUSAL|USD per AUD
fx|DEXINUS|INR per USD
fx|DEXMXUS|MXN per USD
fx|DEXBZUS|BRL per USD
fx|DEXSIUS|SGD per USD
fx|DEXHKUS|HKD per USD
fx|DEXTAUS|TWD per USD
fx|DEXTHUS|THB per USD
fx|DEXSFUS|ZAR per USD
fx|DEXNOUS|NOK per USD
fx|DEXSDUS|SEK per USD
fx|DEXDNUS|DKK per USD
fx|DEXUSNZ|USD per NZD
fx|DTWEXBGS|Broad dollar index
fx|DTWEXAFEGS|Advanced economies dollar index
fx|DTWEXEMEGS|Emerging markets dollar index
fx|RTWEXBGS|Real broad dollar index
fx|AEXUSEU|USD per EUR (annual)
global|IRLTLT01DEM156N|Germany 10Y yield
global|IRLTLT01JPM156N|Japan 10Y yield
global|IRLTLT01GBM156N|UK 10Y yield
global|IRLTLT01KRM156N|Korea 10Y yield
global|IRLTLT01CAM156N|Canada 10Y yield
global|IRLTLT01AUM156N|Australia 10Y yield
global|IRLTLT01FRM156N|France 10Y yield
global|IRLTLT01ITM156N|Italy 10Y yield
global|IR3TIB01KRM156N|Korea 3M rate
global|IR3TIB01EZM156N|Euro area 3M rate
global|ECBDFR|ECB deposit facility rate
global|CPALTT01KRM659N|Korea CPI inflation
global|CPALTT01EZM659N|Euro area CPI inflation
global|CPALTT01JPM659N|Japan CPI inflation
global|CPALTT01GBM659N|UK CPI inflation
global|CPALTT01CNM659N|China CPI inflation
global|LRHUTTTTKRM156S|Korea unemployment
global|LRHUTTTTEZM156S|Euro area unemployment
global|LRHUTTTTJPM156S|Japan unemployment
global|LRHUTTTTGBM156S|UK unemployment
global|CLVMNACSCAB1GQKR|Korea real GDP
global|CLVMNACSCAB1GQEA19|Euro area real GDP
global|JPNRGDPEXP|Japan real GDP
global|CHNGDPNQDSMEI|China GDP
global|DEXUSEU|USD per EUR
global|XTEXVA01KRM667S|Korea exports
global|BPBLTT01KRQ188S|Korea balance of payments
global|NBKRMTM|Korea unemployment (alt)
global|SPASTT01KRM661N|Korea share price index
global|SPASTT01JPM661N|Japan share price index
global|SPASTT01GBM661N|UK share price index
global|SPASTT01DEM661N|Germany share price index
global|SPASTT01CNM661N|China share price index
global|SPASTT01INM661N|India share price index
global|SPASTT01BRM661N|Brazil share price index
global|DEXKOUS|KRW per USD
global|FPCPITOTLZGUSA|US inflation (annual)
global|FPCPITOTLZGKOR|Korea inflation (annual)
global|FPCPITOTLZGJPN|Japan inflation (annual)
global|FPCPITOTLZGCHN|China inflation (annual)
global|NYGDPMKTPCDWLD|World GDP
fiscal|FGEXPND|Federal government expenditures
fiscal|FGRECPT|Federal receipts
fiscal|W006RC1Q027SBEA|Federal tax receipts
fiscal|MTSDS133FMS|Federal surplus/deficit
fiscal|FYONET|Federal net outlays
fiscal|FDEFX|Federal defense spending
fiscal|SLEXPND|State and local expenditures
fiscal|HHMSDODNS|Household debt
fiscal|TDSP|Household debt service ratio
fiscal|FODSP|Household financial obligations ratio
fiscal|NCBCMDPMVCE|Nonfinancial corporate market value of debt
fiscal|BCNSDODNS|Nonfinancial corporate debt
fiscal|TNWBSHNO|Household net worth
fiscal|BOGZ1FL073164003Q|Household equity holdings
fiscal|NETEXP|Net exports
fiscal|FRGSHPUSM649NCIS|Cass freight shipments index
fiscal|TSIFRGHT|Freight transportation services index
fiscal|IPG3361T3S|Motor vehicle production
fiscal|AISRSA|Auto inventory to sales
fiscal|WM2NS|M2 weekly
fiscal|H8B1058NCBCMG|Bank credit
fiscal|TOTBKCR|Bank credit all banks
fiscal|DPSACBW027SBOG|Bank deposits
fiscal|CPFF|Commercial paper minus fed funds
fiscal|DCPN3M|3-Month nonfinancial commercial paper
fiscal|DCPF3M|3-Month financial commercial paper
fiscal|WSHOMCB|Fed MBS holdings
fiscal|WSHOSHO|Fed Treasury holdings
"""


def series():
    seen, out = set(), []
    for line in S.strip().splitlines():
        grp, sid, title = line.split("|")
        if sid not in seen:
            seen.add(sid)
            out.append((sid, title, grp))
    return out
