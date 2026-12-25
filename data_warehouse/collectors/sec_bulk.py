"""SEC 대용량 일괄 파일 두 개를 받아 창고 표로 푼다 (키 없음, User-Agent 는 환경 변수에서만).

  companyfacts.zip -> sec_facts        : 모든 XBRL 사실 (긴 표: cik, taxonomy, tag, unit, period_start, period_end, value, accn, fy, fp, form, filed, frame)
  submissions.zip  -> sec_companies    : 회사 목록 (cik, 이름, 업종 SIC, 티커, 거래소, 옛 이름 ...)
                      sec_filings      : 공시 색인 (cik, form, filing_date, report_date, items, ...) — 상장(티커 있음)·알려진 상장폐지 회사만
원본 zip 은 _raw/ 에 받아(이어받기 지원) 풀고 나면 지운다. 풀기는 묶음(chunk) 단위로 파일을 만들어 중단 후 이어서 돌 수 있다.
"""
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import pandas as pd

from .. import config
from ..config import log, root, dataset_dir, check_room, StopStep
from ..store import write_parquet

BASE = "https://www.sec.gov/Archives/edgar/daily-index"
URLS = {"companyfacts": f"{BASE}/xbrl/companyfacts.zip", "submissions": f"{BASE}/bulkdata/submissions.zip"}


def download(kind, force=False):
    """zip 을 _raw/ 로 받는다. 이미 완전하면 건너뛰고, 중간에 끊겼으면 이어받는다."""
    import urllib.request
    raw = root() / "_raw"
    raw.mkdir(exist_ok=True)
    dest = raw / f"{kind}.zip"
    h = {"User-Agent": config.need_sec_ua()}
    head = urllib.request.urlopen(urllib.request.Request(URLS[kind], method="HEAD", headers=h), timeout=60)
    total = int(head.headers.get("Content-Length") or 0)
    have = dest.stat().st_size if dest.exists() else 0
    if force or have > total:
        have = 0
    if total and have == total:
        return dest
    check_room(expected_bytes=total - have)
    log(f"{kind}.zip 받는 중: {have / 1e6:.0f}/{total / 1e6:.0f}MB 부터")
    req = urllib.request.Request(URLS[kind], headers={**h, "Range": f"bytes={have}-"} if have else h)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have and r_ok(r) else "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    if total and dest.stat().st_size != total:
        raise RuntimeError(f"{kind}.zip 크기가 맞지 않음 (다시 실행하면 이어받음)")
    return dest


def r_ok(resp):
    return resp.status == 206 or resp.headers.get("Content-Range") is not None


# ---------------------------------------------------------------- companyfacts
FACT_COLS = ["cik", "taxonomy", "tag", "unit", "period_start", "period_end", "value", "accn", "fy", "fp", "form", "filed", "frame"]


def facts_rows(doc):
    """companyfacts JSON 하나 -> 긴 표 (DataFrame). 순수 함수 (시험 대상)."""
    cik = int(doc.get("cik", 0))
    cols = {k: [] for k in FACT_COLS[1:]}
    for tax, tags in (doc.get("facts") or {}).items():
        for tag, body in tags.items():
            for unit, items in (body.get("units") or {}).items():
                for it in items:
                    cols["taxonomy"].append(tax)
                    cols["tag"].append(tag)
                    cols["unit"].append(unit)
                    cols["period_start"].append(it.get("start"))
                    cols["period_end"].append(it.get("end"))
                    cols["value"].append(it.get("val"))
                    cols["accn"].append(it.get("accn"))
                    cols["fy"].append(it.get("fy"))
                    cols["fp"].append(it.get("fp"))
                    cols["form"].append(it.get("form"))
                    cols["filed"].append(it.get("filed"))
                    cols["frame"].append(it.get("frame"))
    df = pd.DataFrame(cols)
    df.insert(0, "cik", cik)
    if df.empty:
        return df
    for c in ("period_start", "period_end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["fy"] = pd.to_numeric(df["fy"], errors="coerce").astype("Int32")
    df["cik"] = df["cik"].astype("int32")
    return df.sort_values(["tag", "unit", "period_end", "filed"], kind="stable")


def build_facts(chunk=600, zip_path=None, prefix=""):
    zp = zip_path or download("companyfacts")
    out = dataset_dir(prefix + "sec_facts")
    st = config.load_state(prefix.strip("_/") + "sec_facts")
    z = zipfile.ZipFile(zp)
    names = sorted(n for n in z.namelist() if n.startswith("CIK") and n.endswith(".json"))
    log(f"sec_facts: 회사 {len(names)}개, 묶음 {chunk}개씩")
    rows_total = st.get("rows", 0)
    for i in range(0, len(names), chunk):
        idx = i // chunk
        target = out / f"facts_{idx:04d}.parquet"
        if target.exists():
            continue
        check_room(expected_bytes=60 * 1024 * 1024)
        parts = []
        for n in names[i:i + chunk]:
            try:
                parts.append(facts_rows(json.loads(z.read(n))))
            except (ValueError, KeyError):
                log(f"sec_facts {n} 읽기 실패 (건너뜀)")
        parts = [p for p in parts if len(p)]
        if parts:
            df = pd.concat(parts, ignore_index=True)
            write_parquet(df, target)
            rows_total += len(df)
        else:
            write_parquet(pd.DataFrame(columns=FACT_COLS), target)
        st.update(done_chunks=idx + 1, rows=rows_total, total_chunks=-(-len(names) // chunk))
        config.save_state(prefix.strip("_/") + "sec_facts", st)
        log(f"sec_facts 묶음 {idx + 1}/{st['total_chunks']} 완료, 누적 {rows_total:,}행, 창고 {config.folder_bytes(root()) / 1e9:.2f}GB")
    st["complete"] = True
    config.save_state(prefix.strip("_/") + "sec_facts", st)
    z.close()
    cleanup_raw("companyfacts")


def cleanup_raw(kind):
    p = root() / "_raw" / f"{kind}.zip"
    try:
        p.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------- submissions
FILING_COLS = ["accession", "filing_date", "report_date", "acceptance", "act", "form", "file_number", "items", "size", "is_xbrl", "is_inline_xbrl", "primary_doc", "primary_desc"]
KEYMAP = {"accessionNumber": "accession", "filingDate": "filing_date", "reportDate": "report_date", "acceptanceDateTime": "acceptance",
          "act": "act", "form": "form", "fileNumber": "file_number", "items": "items", "size": "size", "isXBRL": "is_xbrl",
          "isInlineXBRL": "is_inline_xbrl", "primaryDocument": "primary_doc", "primaryDocDescription": "primary_desc"}


def company_row(doc):
    ex = doc.get("exchanges") or []
    return {"cik": int(doc.get("cik", 0)), "name": doc.get("name"), "entity_type": doc.get("entityType"), "sic": doc.get("sic"),
            "sic_desc": doc.get("sicDescription"), "tickers": "|".join(doc.get("tickers") or []), "exchanges": "|".join(x for x in ex if x),
            "fiscal_year_end": doc.get("fiscalYearEnd"), "state_inc": doc.get("stateOfIncorporation"), "category": doc.get("category"),
            "former_names": json.dumps([{"name": f.get("name"), "to": (f.get("to") or "")[:10]} for f in doc.get("formerNames") or []], ensure_ascii=False)}


def filing_rows(block, cik):
    """submissions 의 병렬 배열(recent 또는 추가 파일) -> DataFrame."""
    if not block or not block.get("accessionNumber"):
        return pd.DataFrame(columns=["cik"] + FILING_COLS)
    df = pd.DataFrame({new: block.get(old) for old, new in KEYMAP.items() if block.get(old) is not None})
    for c in FILING_COLS:
        if c not in df:
            df[c] = None
    df = df[FILING_COLS].copy()
    for c in ("filing_date", "report_date"):
        df[c] = pd.to_datetime(df[c].replace("", None), errors="coerce").dt.date
    df["size"] = pd.to_numeric(df["size"], errors="coerce")
    df.insert(0, "cik", int(cik))
    return df


def keep_filings(doc, known_ciks):
    return bool(doc.get("tickers")) or int(doc.get("cik", 0)) in known_ciks


def known_cik_set():
    """상장폐지 회사 등 저장소가 이미 아는 CIK."""
    out = set()
    for f, col in (("data/delisted_events.csv", "cik"), ("data/delisted_coverage.csv", "cik")):
        p = config.REPO / f
        if p.exists():
            out |= set(pd.read_csv(p, usecols=[col])[col].dropna().astype(int))
    return out


def build_submissions(chunk=3000, zip_path=None, prefix=""):
    zp = zip_path or download("submissions")
    z = zipfile.ZipFile(zp)
    allnames = z.namelist()
    mains = sorted(n for n in allnames if n.startswith("CIK") and n.count("-") == 0 and n.endswith(".json"))
    extras = {}
    for n in allnames:
        if "-submissions-" in n:
            extras.setdefault(n.split("-")[0], []).append(n)
    known = known_cik_set()
    cdir, fdir = dataset_dir(prefix + "sec_companies"), dataset_dir(prefix + "sec_filings")
    st = config.load_state(prefix.strip("_/") + "sec_submissions")
    log(f"sec_submissions: 회사 파일 {len(mains)}개")
    comp_rows, nfil = [], st.get("filing_rows", 0)
    for i in range(0, len(mains), chunk):
        idx = i // chunk
        ft = fdir / f"filings_{idx:04d}.parquet"
        ct = cdir / f"companies_{idx:04d}.parquet"
        if ft.exists() and ct.exists():
            continue
        check_room(expected_bytes=80 * 1024 * 1024)
        crow, fparts = [], []
        for n in mains[i:i + chunk]:
            try:
                doc = json.loads(z.read(n))
            except ValueError:
                continue
            crow.append(company_row(doc))
            if keep_filings(doc, known):
                cik = int(doc.get("cik", 0))
                fparts.append(filing_rows((doc.get("filings") or {}).get("recent"), cik))
                for en in extras.get(n[:-5], []):
                    try:
                        fparts.append(filing_rows(json.loads(z.read(en)), cik))
                    except (ValueError, KeyError):
                        pass
        fparts = [p for p in fparts if len(p)]
        fdf = pd.concat(fparts, ignore_index=True) if fparts else pd.DataFrame(columns=["cik"] + FILING_COLS)
        write_parquet(fdf, ft, sort=["cik", "filing_date"])
        write_parquet(pd.DataFrame(crow), ct, sort=["cik"])
        nfil += len(fdf)
        st.update(done_chunks=idx + 1, filing_rows=nfil, total_chunks=-(-len(mains) // chunk))
        config.save_state(prefix.strip("_/") + "sec_submissions", st)
        log(f"sec_submissions 묶음 {idx + 1}/{st['total_chunks']}, 공시 색인 누적 {nfil:,}행")
    st["complete"] = True
    config.save_state(prefix.strip("_/") + "sec_submissions", st)
    z.close()
    cleanup_raw("submissions")


def stale_days(name="sec_facts_state"):
    st = config.load_state("sec_facts")
    f = config.state_path("sec_facts")
    if not st.get("complete") or not f.exists():
        return 10 ** 6
    return (time.time() - f.stat().st_mtime) / 86400


def swap_in(prefix="_build/"):
    """새로 만든 폴더를 이름 바꿔 끼운다 (만드는 동안 기존 자료는 그대로 쓸 수 있다)."""
    for n in ("sec_facts", "sec_companies", "sec_filings"):
        new, old = root() / (prefix + n), root() / n
        if new.exists() and any(new.glob("*.parquet")):
            if old.exists():
                shutil.rmtree(old)
            os.replace(new, old)
    for n in ("sec_facts", "sec_submissions"):
        src = config.state_path(prefix.strip("_/") + n)
        if src.exists():
            os.replace(src, config.state_path(n))


def run(which=("submissions", "facts"), refresh=False):
    """처음엔 그대로 받는다. refresh=True 는 _build/ 에 새로 만든 뒤 기존 것과 바꿔 끼운다 (분기에 한 번쯤; 오래 걸리면 다음 실행에서 이어서)."""
    prefix = "_build/" if refresh or config.load_state("build_sec").get("active") else ""
    if prefix:
        config.save_state("build_sec", {"active": True})
    if "submissions" in which and not config.load_state(prefix.strip("_/") + "sec_submissions").get("complete"):
        build_submissions(prefix=prefix)
    if "facts" in which and not config.load_state(prefix.strip("_/") + "sec_facts").get("complete"):
        build_facts(prefix=prefix)
    if prefix:
        swap_in(prefix)
        config.save_state("build_sec", {})
