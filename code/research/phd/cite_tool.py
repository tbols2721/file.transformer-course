"""Resolve, format, map and audit citations; check the PhD research 5 done-when.

PhD research 5 (tutorial/00_phd_research_5_citations_and_sources.md).

Every source you cite should be reachable from an identifier: an arXiv id, a DOI, a pinned software
release, a pinned model or dataset revision.  This tool turns identifiers into normalised records,
keeps them in an offline cache, writes BibTeX from the cache, measures a seed paper's citation
neighbourhood, and audits a draft for citations that do not resolve, duplicates and version drift.

Subcommands
  resolve  ID [ID ...] | --from FILE | --bib FILE
           arXiv id (1706.03762, 1706.03762v5, arXiv:physics/0508025, an arxiv.org URL), DOI
           (10.xxxx/..., doi:..., https://doi.org/...), title ("title:Attention Is All You Need"),
           GitHub release (github:owner/repo@tag), Hugging Face model or dataset revision
           (hf:org/name@rev, hf-dataset:org/name@rev).  Sources: arXiv API, Semantic Scholar
           (published venue), Crossref, DataCite, GitHub, Hugging Face.  Records go to the cache
           (default work/phd/cite_cache.json).  --offline reads the cache only.
  bib      records -> BibTeX with stable keys (first author + year of first public version + first
           title word), arXiv-vs-published dedupe, software/dataset/model entries with versions and
           access dates.  Default --out work/phd/references.bib.
  graph    SEED: backward (references) and forward (citations) counts and a ranked reading list from
           Semantic Scholar; --library also measures which explainer links are real citations.
           Falls back to the local explainer links (lit_map.py) when the API is unreachable.
  audit    FILE [FILE ...]: find citations in Markdown/LaTeX (keys, arXiv ids/URLs, DOIs, explainer
           links); report unresolved items, duplicates, version drift, retractions, title mismatches.
           Default --out work/phd/cite_audit.md.
  check    the done-when: work/phd/references.bib (>= 15 entries, each resolving against
           the cache) and work/phd/related_work.md (>= 3 paragraphs, >= 8 distinct
           citations, all keys in the .bib, not a copy of the author's reference draft).

  .venv/bin/python code/research/phd/cite_tool.py resolve 1706.03762 10.18653/v1/N19-1423
  .venv/bin/python code/research/phd/cite_tool.py bib --from work/phd/sources.txt
  .venv/bin/python code/research/phd/cite_tool.py graph 1706.03762 --library
  .venv/bin/python code/research/phd/cite_tool.py audit tutorial/12_after_the_paper.md
  .venv/bin/python code/research/phd/cite_tool.py check

Network etiquette: arXiv asks for no more than one request every three seconds; Semantic Scholar's
unauthenticated pool is shared and returns HTTP 429 when busy (set S2_API_KEY if you have a key; the
tool backs off and retries).  Set CITE_TOOL_MAILTO=you@example.org to join Crossref's polite pool.
Nothing writes under runs/ (author evidence).  Standard library only, except that
`graph` imports lit_map.py (numpy) for the offline fallback and CITATION.cff parsing uses PyYAML if
installed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import importlib.util
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
READER_DIR = Path("work/phd")
REFERENCE_DIR = Path("runs/research/reference")
REFERENCE_PART5 = REFERENCE_DIR / "phd" / "part5"
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
        "os": "http://a9.com/-/spec/opensearch/1.1/"}
TODAY = dt.date.today().isoformat()

# ------------------------------------------------------------------------------------ identifiers
NEW_ARXIV = r"\d{4}\.\d{4,5}"
OLD_ARXIV = r"[a-z][a-z\-]+(?:\.[A-Z]{2})?/\d{7}"
ARXIV_ID_RE = re.compile(rf"^(?:arxiv:)?({NEW_ARXIV}|{OLD_ARXIV})(v\d+)?$", re.I)
ARXIV_URL_RE = re.compile(rf"arxiv\.org/(?:abs|pdf|html)/({NEW_ARXIV}|{OLD_ARXIV})(v\d+)?", re.I)
ARXIV_DOI_RE = re.compile(rf"^10\.48550/arxiv\.({NEW_ARXIV}|{OLD_ARXIV})$", re.I)
DOI_RE = re.compile(r"^(?:doi:|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/\S+)$", re.I)
GITHUB_RE = re.compile(r"^(?:github:|https?://github\.com/)([\w.-]+)/([\w.-]+?)(?:\.git)?(?:@([\w.+-]+))?/?$", re.I)
HF_RE = re.compile(r"^(hf|hf-dataset):([\w.-]+/[\w.-]+)(?:@([\w.-]+))?$", re.I)


def parse_identifier(text: str) -> dict:
    """Classify one identifier string. Returns {"kind", "value", "version"/"rev", "raw"}."""
    s = text.strip().strip("<>").rstrip(".,;")
    if s.lower().startswith("title:"):
        return {"kind": "title", "value": s[6:].strip(), "raw": text}
    m = ARXIV_URL_RE.search(s)
    if m and "doi.org" not in s:
        return {"kind": "arxiv", "value": m.group(1), "version": m.group(2), "raw": text}
    m = ARXIV_ID_RE.match(s)
    if m:
        return {"kind": "arxiv", "value": m.group(1), "version": m.group(2), "raw": text}
    m = DOI_RE.match(s)
    if m:
        doi = m.group(1).lower()
        a = ARXIV_DOI_RE.match(doi)
        if a:  # arXiv's own DataCite DOI names the same work as the arXiv id
            return {"kind": "arxiv", "value": a.group(1), "version": None, "raw": text, "via_doi": doi}
        return {"kind": "doi", "value": doi, "raw": text}
    m = GITHUB_RE.match(s)
    if m:
        return {"kind": "github", "value": f"{m.group(1)}/{m.group(2)}", "rev": m.group(3), "raw": text}
    m = HF_RE.match(s)
    if m:
        return {"kind": m.group(1).lower(), "value": m.group(2), "rev": m.group(3), "raw": text}
    if " " in s and len(s) > 12:
        return {"kind": "title", "value": s, "raw": text}
    return {"kind": "unknown", "value": s, "raw": text}


def record_id(ident: dict) -> str:
    """The cache key for an identifier (versions and revisions of a work share one arXiv key)."""
    k, v = ident["kind"], ident["value"]
    if k == "arxiv":
        return f"arxiv:{v.lower()}"
    if k == "doi":
        return f"doi:{v.lower()}"
    if k in ("github", "hf", "hf-dataset"):
        return f"{k}:{v.lower()}" + (f"@{ident['rev']}" if ident.get("rev") else "")
    if k == "title":
        return "title:" + norm_title(v)
    return f"unknown:{v}"


# ------------------------------------------------------------------------------------ text helpers
def ascii_fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def norm_title(t: str) -> str:
    t = ascii_fold(t or "").lower()
    t = re.sub(r"[{}\\$]", "", t)
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


PARTICLES = {"van", "von", "de", "der", "den", "del", "della", "di", "da", "le", "la", "las", "los", "du", "dos", "ter"}


def split_name(name: str) -> dict:
    """'Aidan N. Gomez' -> family Gomez; 'Laurens van der Maaten' -> family 'van der Maaten'."""
    name = re.sub(r"\s+", " ", name).strip()
    if "," in name:
        family, given = [p.strip() for p in name.split(",", 1)]
        return {"family": family, "given": given}
    parts = name.split(" ")
    if len(parts) == 1:
        return {"family": parts[0], "given": ""}
    i = len(parts) - 1
    while i > 1 and parts[i - 1].lower() in PARTICLES:
        i -= 1
    return {"family": " ".join(parts[i:]), "given": " ".join(parts[:i])}


STOP = {"a", "an", "the", "on", "of", "in", "for", "and", "to", "is", "are", "with", "via", "from", "by", "at",
        "towards", "toward", "do", "does", "how", "what", "when", "why", "can", "we", "you", "your"}


def first_word(title: str) -> str:
    for w in norm_title(title).split():
        if w not in STOP and not w.isdigit():
            return w
    return "untitled"


# ------------------------------------------------------------------------------------ network
class NetworkError(RuntimeError):
    pass


_LAST_CALL: dict[str, float] = {}
MIN_GAP = {"export.arxiv.org": 3.1, "api.semanticscholar.org": 1.1}


def _user_agent() -> str:
    mail = os.environ.get("CITE_TOOL_MAILTO")
    return "cite_tool/1.0 (file.transformer tutorial)" + (f" mailto:{mail}" if mail else "")


def http_fetch(url: str, accept: str | None = None, data: bytes | None = None, timeout: float = 40,
               retries: int = 4) -> bytes:
    """GET (or POST when data is given) with per-host spacing and backoff on 429/5xx."""
    host = urllib.parse.urlparse(url).netloc
    headers = {"User-Agent": _user_agent()}
    if accept:
        headers["Accept"] = accept
    if data is not None:
        headers["Content-Type"] = "application/json"
    if host == "api.semanticscholar.org" and os.environ.get("S2_API_KEY"):
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    for attempt in range(retries + 1):
        gap = MIN_GAP.get(host, 0.0) - (time.monotonic() - _LAST_CALL.get(host, -1e9))
        if gap > 0:
            time.sleep(gap)
        _LAST_CALL[host] = time.monotonic()
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise NetworkError(f"404 {url}") from None
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = e.headers.get("Retry-After") if e.headers else None
                time.sleep(float(wait) if wait and wait.isdigit() else 5 * 2 ** attempt)
                continue
            raise NetworkError(f"HTTP {e.code} {url}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise NetworkError(f"{type(e).__name__}: {e} ({url})") from None
    raise NetworkError(url)


FETCH = http_fetch  # tests replace this with a fake


def fetch_json(url: str, data: dict | None = None):
    body = json.dumps(data).encode() if data is not None else None
    return json.loads(FETCH(url, accept="application/json", data=body).decode("utf-8"))


# ------------------------------------------------------------------------------------ sources
def parse_arxiv_atom(xml_bytes: bytes) -> dict[str, dict]:
    """Parse an arXiv API Atom feed into records keyed by unversioned id."""
    root = ET.fromstring(xml_bytes)
    out = {}
    for e in root.findall("a:entry", ATOM):
        raw_id = (e.findtext("a:id", "", ATOM) or "").strip()
        m = re.search(rf"abs/({NEW_ARXIV}|{OLD_ARXIV})(v\d+)?$", raw_id)
        title = re.sub(r"\s+", " ", e.findtext("a:title", "", ATOM) or "").strip()
        if not m or not title or title.lower() == "error":
            continue
        aid, ver = m.group(1), m.group(2) or "v1"
        published = (e.findtext("a:published", "", ATOM) or "")[:10]
        updated = (e.findtext("a:updated", "", ATOM) or "")[:10]
        prim = e.find("arxiv:primary_category", ATOM)
        rec = {
            "id": f"arxiv:{aid.lower()}", "kind": "arxiv", "type": "preprint", "title": title,
            "authors": [split_name(a.findtext("a:name", "", ATOM)) for a in e.findall("a:author", ATOM)],
            "year": int(published[:4]) if published else None, "arxiv": aid, "latest_version": ver,
            "first_posted": published, "updated": updated,
            "primary_class": prim.get("term") if prim is not None else None,
            "abstract": re.sub(r"\s+", " ", e.findtext("a:summary", "", ATOM) or "").strip(),
            "url": f"https://arxiv.org/abs/{aid}",
            "source": "arxiv-api", "fetched": TODAY,
        }
        doi = e.findtext("arxiv:doi", None, ATOM)
        jref = e.findtext("arxiv:journal_ref", None, ATOM)
        comment = e.findtext("arxiv:comment", None, ATOM)
        if doi:
            rec["published_doi"] = doi.strip().lower()
        if jref:
            rec["journal_ref"] = re.sub(r"\s+", " ", jref).strip()
        if comment:
            rec["comment"] = re.sub(r"\s+", " ", comment).strip()
            if re.search(r"withdrawn|retracted", comment, re.I):
                rec.setdefault("flags", []).append("withdrawn-or-retracted (arXiv comment)")
        out[rec["id"]] = rec
    return out


def resolve_arxiv_batch(ids: list[str]) -> dict[str, dict]:
    out = {}
    for i in range(0, len(ids), 40):
        chunk = ids[i:i + 40]
        url = ("https://export.arxiv.org/api/query?max_results=100&id_list="
               + ",".join(urllib.parse.quote(x, safe="/.") for x in chunk))
        out.update(parse_arxiv_atom(FETCH(url)))
    return out


S2_FIELDS = "title,year,venue,publicationVenue,externalIds,citationCount,referenceCount,influentialCitationCount,publicationTypes,journal"
VENUE_BOOKTITLE = {
    "neural information processing systems": "Advances in Neural Information Processing Systems",
    "international conference on machine learning": "Proceedings of the International Conference on Machine Learning",
    "international conference on learning representations": "International Conference on Learning Representations",
    "annual meeting of the association for computational linguistics": "Proceedings of the Annual Meeting of the Association for Computational Linguistics",
    "north american chapter of the association for computational linguistics": "Proceedings of the Conference of the North American Chapter of the Association for Computational Linguistics",
    "conference on empirical methods in natural language processing": "Proceedings of the Conference on Empirical Methods in Natural Language Processing",
    "computer vision and pattern recognition": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition",
    "symposium on operating systems principles": "Proceedings of the ACM Symposium on Operating Systems Principles",
}


def s2_enrich(records: dict[str, dict]) -> None:
    """Add Semantic Scholar venue, published DOI and counts to arXiv records (one batch call)."""
    ids = [r["arxiv"] for r in records.values() if r.get("arxiv")]
    if not ids:
        return
    for i in range(0, len(ids), 400):
        chunk = ids[i:i + 400]
        data = fetch_json(f"https://api.semanticscholar.org/graph/v1/paper/batch?fields={S2_FIELDS}",
                          {"ids": [f"arXiv:{x}" for x in chunk]})
        for aid, p in zip(chunk, data):
            if not p:
                continue
            rec = records[f"arxiv:{aid.lower()}"]
            ext = p.get("externalIds") or {}
            pv = p.get("publicationVenue") or {}
            rec["s2"] = {"paperId": p.get("paperId"), "year": p.get("year"), "venue": p.get("venue") or None,
                         "venue_type": pv.get("type"), "doi": (ext.get("DOI") or "").lower() or None,
                         "dblp": ext.get("DBLP"), "citationCount": p.get("citationCount"),
                         "referenceCount": p.get("referenceCount"),
                         "influentialCitationCount": p.get("influentialCitationCount"),
                         "journal": p.get("journal"), "fetched": TODAY}
            venue = (p.get("venue") or "").strip()
            if venue and venue.lower() not in ("arxiv.org", "arxiv", "corr"):
                rec["venue"] = venue  # S2's "year" is the paper's first year, not the venue's: not copied
                rec["venue_type"] = pv.get("type")
            doi = rec["s2"]["doi"]
            if doi and not doi.startswith("10.48550/"):
                rec.setdefault("published_doi", doi)


def _crossref_year(m: dict):
    for k in ("published-print", "published-online", "issued", "published", "posted", "created"):
        parts = (m.get(k) or {}).get("date-parts") or [[None]]
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


CROSSREF_TYPE = {"journal-article": "article", "proceedings-article": "inproceedings", "posted-content": "preprint",
                 "book-chapter": "incollection", "book": "book", "monograph": "book", "dataset": "dataset",
                 "report": "report", "dissertation": "thesis"}


def crossref_record(m: dict) -> dict:
    doi = m["DOI"].lower()
    authors = [{"family": a.get("family") or a.get("name", ""), "given": a.get("given", "")}
               for a in m.get("author", [])]
    rec = {"id": f"doi:{doi}", "kind": "doi", "doi": doi, "type": CROSSREF_TYPE.get(m.get("type"), "misc"),
           "crossref_type": m.get("type"), "title": re.sub(r"\s+", " ", " ".join(m.get("title") or [""])).strip(),
           "authors": authors, "year": _crossref_year(m),
           "container": (m.get("container-title") or [None])[0], "publisher": m.get("publisher"),
           "volume": m.get("volume"), "number": m.get("issue"), "pages": m.get("page"),
           "url": f"https://doi.org/{doi}", "cited_by_count": m.get("is-referenced-by-count"),
           "source": "crossref", "fetched": TODAY}
    updates = [{"type": u.get("type"), "doi": u.get("DOI"), "source": u.get("source"),
                "date": ((u.get("updated") or {}).get("date-time") or "")[:10]} for u in m.get("updated-by", [])]
    if updates:
        rec["updated_by"] = updates
        kinds = {u["type"] for u in updates}
        if "retraction" in kinds:
            rec.setdefault("flags", []).append("RETRACTED")
        if kinds & {"correction", "erratum", "corrigendum"}:
            rec.setdefault("flags", []).append("corrected")
        if "expression_of_concern" in kinds or "expression-of-concern" in kinds:
            rec.setdefault("flags", []).append("expression of concern")
    return {k: v for k, v in rec.items() if v not in (None, "", [])}


DATACITE_TYPE = {"Software": "software", "Dataset": "dataset", "Preprint": "preprint", "Text": "misc",
                 "JournalArticle": "article", "ConferencePaper": "inproceedings", "Model": "model"}


def datacite_record(d: dict) -> dict:
    a = d["attributes"]
    doi = a["doi"].lower()
    creators = []
    for c in a.get("creators", []):
        if c.get("familyName") and not (c["familyName"] == c.get("name") and " " in c["familyName"] and not c.get("givenName")):
            creators.append({"family": c["familyName"], "given": c.get("givenName", "")})
        elif c.get("nameType") == "Organizational":
            creators.append({"family": c.get("name", ""), "given": "", "organization": True})
        else:
            creators.append(split_name(c.get("name", "")))
    publisher = a.get("publisher")
    if isinstance(publisher, dict):
        publisher = publisher.get("name")
    rtype = (a.get("types") or {}).get("resourceTypeGeneral")
    rec = {"id": f"doi:{doi}", "kind": "doi", "doi": doi, "type": DATACITE_TYPE.get(rtype, "misc"),
           "datacite_type": rtype, "title": (a.get("titles") or [{}])[0].get("title", ""),
           "authors": creators, "year": a.get("publicationYear"), "publisher": publisher,
           "version": a.get("version"), "url": a.get("url") or f"https://doi.org/{doi}",
           "source": "datacite", "fetched": TODAY}
    for rel in a.get("relatedIdentifiers") or []:
        if rel.get("relationType") == "IsVersionOf" and rel.get("relatedIdentifierType") == "DOI":
            rec["concept_doi"] = rel["relatedIdentifier"].lower()
        if rel.get("relationType") == "IsSupplementTo" and rel.get("relatedIdentifierType") == "URL":
            rec["supplement_to"] = rel["relatedIdentifier"]
    if isinstance(rec["year"], str) and rec["year"].isdigit():
        rec["year"] = int(rec["year"])
    return {k: v for k, v in rec.items() if v not in (None, "", [])}


def resolve_doi(doi: str) -> dict:
    q = urllib.parse.quote(doi, safe="/()<>;:")
    try:
        return crossref_record(fetch_json(f"https://api.crossref.org/works/{q}")["message"])
    except NetworkError as e:
        if "404" not in str(e):
            raise
    return datacite_record(fetch_json(f"https://api.datacite.org/dois/{q}")["data"])


def resolve_title(title: str, rows: int = 5) -> dict:
    """Search arXiv and Crossref by title (optionally 'title|author'); return the best match, listing
    every other record with a near-identical title, because a title is not an identifier."""
    cands = []
    title, _, author = (x.strip() for x in title.partition("|"))
    q = urllib.parse.quote(f'ti:"{title}"' + (f" AND au:{author}" if author else ""))
    try:
        for rec in parse_arxiv_atom(FETCH(f"https://export.arxiv.org/api/query?search_query={q}&max_results={rows}")).values():
            cands.append(rec)
    except NetworkError:
        pass
    try:
        data = fetch_json("https://api.crossref.org/works?rows=%d&query.bibliographic=%s"
                          % (rows, urllib.parse.quote(f"{title} {author}".strip())))
        cands += [crossref_record(m) for m in data["message"]["items"]]
    except NetworkError:
        pass
    scored = sorted(((title_similarity(title, c.get("title", "")), c) for c in cands),
                    key=lambda x: (-x[0], x[1].get("year") or 9999, x[1]["id"]))
    if not scored or scored[0][0] < 0.9:
        raise NetworkError(f"no title match >= 0.90 for {title!r}")
    exact = [c for s, c in scored if s >= 0.97]
    # prefer the earliest arXiv record among exact matches: the original, not a re-posting
    arx = [c for c in exact if c["kind"] == "arxiv"]
    best = dict(min(arx, key=lambda c: c.get("year") or 9999) if arx else scored[0][1])
    best["match_score"] = round(scored[0][0], 3)
    if len(exact) > 1:
        best["title_candidates"] = [f"{c['id']} ({c.get('year')}, {c.get('crossref_type') or c.get('type')}, "
                                    f"{c.get('publisher') or c.get('source')})" for c in exact]
    return best


def resolve_github(repo: str, rev: str | None) -> dict:
    meta = fetch_json(f"https://api.github.com/repos/{repo}")
    rec = {"id": f"github:{repo.lower()}" + (f"@{rev}" if rev else ""), "kind": "github", "type": "software",
           "title": meta.get("name"), "description": meta.get("description"),
           "authors": [{"family": meta.get("owner", {}).get("login", repo.split("/")[0]), "given": "", "organization": True}],
           "url": meta.get("html_url"), "license": (meta.get("license") or {}).get("spdx_id"),
           "version": rev, "accessed": TODAY, "source": "github", "fetched": TODAY}
    if rev:
        try:
            rel = fetch_json(f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(rev)}")
            rec["release_date"] = (rel.get("published_at") or "")[:10]
            rec["year"] = int(rec["release_date"][:4]) if rec["release_date"] else None
            rec["url"] = rel.get("html_url") or rec["url"]
        except NetworkError:
            rec["url"] = f"{meta.get('html_url')}/tree/{rev}"
    cff_ref = rev or meta.get("default_branch", "main")
    try:
        cff = FETCH(f"https://raw.githubusercontent.com/{repo}/{cff_ref}/CITATION.cff").decode("utf-8")
        rec["citation_cff"] = parse_cff(cff)
    except (NetworkError, UnicodeDecodeError):
        pass
    if not rec.get("year"):
        rec["year"] = int(TODAY[:4])
    return {k: v for k, v in rec.items() if v not in (None, "", [])}


def parse_cff(text: str) -> dict:
    """Minimal CITATION.cff reader: title, authors, doi, version, and the preferred-citation block."""
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text) or {}
    except Exception:  # noqa: BLE001 - PyYAML missing or malformed file
        return {"raw_lines": len(text.splitlines())}
    out = {k: data.get(k) for k in ("title", "doi", "version", "date-released") if data.get(k)}
    out["authors"] = [{"family": a.get("family-names") or a.get("name", ""), "given": a.get("given-names", "")}
                      for a in data.get("authors", []) if isinstance(a, dict)]
    pref = data.get("preferred-citation")
    if isinstance(pref, dict):
        out["preferred_citation"] = {k: pref.get(k) for k in ("type", "title", "doi", "year") if pref.get(k)}
        ids = [i.get("value") for i in pref.get("identifiers", []) if isinstance(i, dict)]
        if pref.get("url"):
            ids.append(pref["url"])
        if ids:
            out["preferred_citation"]["identifiers"] = ids
    return out


def resolve_hf(kind: str, repo: str, rev: str | None) -> dict:
    api = "datasets" if kind == "hf-dataset" else "models"
    url = f"https://huggingface.co/api/{api}/{repo}" + (f"/revision/{rev}" if rev else "")
    meta = fetch_json(url)
    sha = meta.get("sha")
    tags = meta.get("tags", [])
    web = f"https://huggingface.co/{'datasets/' if api == 'datasets' else ''}{repo}"
    rec = {"id": f"{kind}:{repo.lower()}@{rev or sha}", "kind": kind, "type": "dataset" if api == "datasets" else "model",
           "title": repo.split("/")[1], "authors": [{"family": meta.get("author") or repo.split("/")[0], "given": "", "organization": True}],
           "url": f"{web}/tree/{sha}" if sha else web, "revision": sha,
           "last_modified": (meta.get("lastModified") or "")[:10],
           "license": next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None),
           "papers": [t.split(":", 1)[1] for t in tags if t.startswith("arxiv:")],
           "accessed": TODAY, "source": "huggingface", "fetched": TODAY}
    rec["year"] = int(rec["last_modified"][:4]) if rec["last_modified"] else int(TODAY[:4])
    return {k: v for k, v in rec.items() if v not in (None, "", [])}


# ------------------------------------------------------------------------------------ cache
def default_cache(root: Path) -> Path:
    return root / READER_DIR / "cite_cache.json"


def load_cache(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"version": 1, "records": {}, "aliases": {}, "graphs": {}}


def save_cache(path: Path, cache: dict, root: Path) -> None:
    guard(path, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def lookup(cache: dict, ident: dict) -> dict | None:
    rid = record_id(ident)
    rid = cache.get("aliases", {}).get(rid, rid)
    rec = cache["records"].get(rid)
    if rec is None and ident["kind"] in ("github", "hf", "hf-dataset") and not ident.get("rev"):
        pref = rid + "@"
        hits = [r for k, r in cache["records"].items() if k.startswith(pref)]
        rec = hits[0] if len(hits) == 1 else None
    return rec


def resolve_many(idents: list[dict], cache: dict, offline: bool, s2: bool = True,
                 log=print) -> tuple[list[dict], list[str]]:
    """Resolve identifiers through the cache, fetching only what is missing. Returns (records, errors)."""
    errors, records = [], []
    missing_arxiv = sorted({i["value"] for i in idents if i["kind"] == "arxiv" and lookup(cache, i) is None})
    if missing_arxiv and not offline:
        try:
            got = resolve_arxiv_batch(missing_arxiv)
            if s2 and got:
                try:
                    s2_enrich(got)
                except NetworkError as e:
                    log(f"note: Semantic Scholar unavailable ({e}); venues not added")
            cache["records"].update(got)
            for rec in got.values():  # fetch the published version's own record, so bib can merge it
                pd = rec.get("published_doi")
                if pd and f"doi:{pd}" not in cache["records"]:
                    try:
                        cache["records"][f"doi:{pd}"] = resolve_doi(pd)
                    except NetworkError as e:
                        log(f"note: published DOI {pd} of {rec['id']} did not resolve ({e})")
        except NetworkError as e:
            errors.append(f"arXiv API: {e}")
    for ident in idents:
        rec = lookup(cache, ident)
        if rec is None and not offline and ident["kind"] != "arxiv":
            try:
                if ident["kind"] == "doi":
                    rec = resolve_doi(ident["value"])
                elif ident["kind"] == "title":
                    rec = resolve_title(ident["value"])
                    if rec["kind"] == "arxiv" and s2:
                        try:
                            s2_enrich({rec["id"]: rec})
                        except NetworkError:
                            pass
                elif ident["kind"] == "github":
                    rec = resolve_github(ident["value"], ident.get("rev"))
                elif ident["kind"] in ("hf", "hf-dataset"):
                    rec = resolve_hf(ident["kind"], ident["value"], ident.get("rev"))
                if rec is not None:
                    cache["records"][rec["id"]] = rec
                    alias = record_id(ident)
                    if alias != rec["id"]:
                        cache.setdefault("aliases", {})[alias] = rec["id"]
            except NetworkError as e:
                errors.append(f"{ident['raw']}: {e}")
        if rec is None:
            if ident["kind"] == "unknown":
                errors.append(f"{ident['raw']}: not an identifier I recognise")
            elif offline:
                errors.append(f"{ident['raw']}: not in cache (offline)")
            elif not any(ident["raw"] in e for e in errors):
                errors.append(f"{ident['raw']}: did not resolve")
            continue
        rec = dict(rec)
        if ident.get("version"):
            rec["cited_version"] = ident["version"]
        if ident.get("overrides"):
            rec["overrides"] = ident["overrides"]
        records.append(rec)
    return records, errors


OVERRIDE_FIELDS = {"booktitle", "journal", "year", "volume", "number", "pages", "publisher", "verified", "note", "key", "author"}


def read_sources(path: Path) -> list[str]:
    """One identifier per line; '# ...' comments; optional '| field=value; field=value' overrides that
    record what you verified by hand (e.g. the venue year on the proceedings page)."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def parse_source_line(line: str) -> dict:
    ident_text, _, rest = line.partition(" | ")
    ident = parse_identifier(ident_text)
    if rest:
        ov = {}
        for part in rest.split(";"):
            k, _, v = part.partition("=")
            k, v = k.strip().lower(), v.strip()
            if k not in OVERRIDE_FIELDS or not v:
                raise SystemExit(f"bad override {part.strip()!r} in line {line!r}; allowed: {', '.join(sorted(OVERRIDE_FIELDS))}")
            ov[k] = v
        ident["overrides"] = ov
    return ident


# ------------------------------------------------------------------------------------ BibTeX
def bib_escape(s: str) -> str:
    s = str(s).replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")
    return s


def protect_title(t: str) -> str:
    """Brace words with internal capitals or digits (BERT, GPT-3, LLaMA) so styles keep their case."""
    words = []
    for w in t.split(" "):
        core = re.sub(r"[^\w-]", "", w)
        if re.search(r"[A-Z].*[A-Z]|\d", core[1:] if core else "") or re.match(r"^[A-Z]{2,}", core):
            words.append("{" + bib_escape(w) + "}")
        else:
            words.append(bib_escape(w))
    return " ".join(words)


def bib_authors(authors: list[dict]) -> str:
    names = []
    for a in authors:
        if a.get("organization") or not a.get("given"):
            names.append("{" + bib_escape(a["family"]) + "}" if a.get("organization") else bib_escape(a["family"]))
        else:
            names.append(f"{bib_escape(a['family'])}, {bib_escape(a['given'])}")
    return " and ".join(names) if names else "{Anonymous}"


def work_key(rec: dict) -> tuple:
    return (norm_title(rec.get("title", ""))[:80], ascii_fold((rec.get("authors") or [{}])[0].get("family", "")).lower())


def dedupe(records: list[dict]) -> tuple[list[dict], list[str]]:
    """Merge records naming the same work: arXiv id + its published DOI, or same title + first author."""
    merged, notes, index = [], [], {}
    for rec in sorted(records, key=lambda r: (r["kind"] != "arxiv", r["id"])):
        keys = {rec["id"]}
        if rec.get("published_doi"):
            keys.add(f"doi:{rec['published_doi']}")
        if rec["kind"] in ("arxiv", "doi") and rec.get("title"):
            keys.add("work:" + "|".join(work_key(rec)))
        hit = next((index[k] for k in keys if k in index), None)
        if hit is None:
            entry = dict(rec)
            entry["merged_ids"] = [rec["id"]]
            merged.append(entry)
            for k in keys:
                index[k] = entry
            continue
        if rec["id"] in hit["merged_ids"]:
            if rec.get("cited_version") and rec.get("cited_version") != hit.get("cited_version"):
                notes.append(f"{rec['id']}: cited as {hit.get('cited_version')} and {rec['cited_version']}; kept {hit.get('cited_version')}")
            continue
        notes.append(f"merged {rec['id']} into {hit['merged_ids'][0]} (same work)")
        hit["merged_ids"].append(rec["id"])
        if rec.get("overrides"):
            hit["overrides"] = {**rec["overrides"], **hit.get("overrides", {})}
        if rec["kind"] == "doi" and rec.get("type") in ("article", "inproceedings", "incollection", "book"):
            for f in ("type", "container", "volume", "number", "pages", "publisher", "doi", "flags", "updated_by"):
                if rec.get(f):
                    hit[f if f != "doi" else "published_doi"] = rec[f]
            hit["published_year"] = rec.get("year")
            hit["published_source"] = "crossref"
        for k in keys:
            index.setdefault(k, hit)
    return merged, notes


def entry_type(rec: dict, style: str) -> str:
    t = rec.get("type")
    ov = rec.get("overrides") or {}
    if ov.get("booktitle"):
        return "inproceedings"
    if ov.get("journal"):
        return "article"
    if rec["kind"] == "arxiv":
        if rec.get("container") and rec.get("published_source") == "crossref":
            return "article" if t == "article" else "inproceedings"
        # a venue reported only by Semantic Scholar is unverified: cite the preprint, note the venue
        return "online" if style == "biblatex" else "misc"
    if t in ("software", "dataset"):
        return t if style == "biblatex" else "misc"
    if t == "model":
        return "software" if style == "biblatex" else "misc"
    if t == "preprint":
        return "online" if style == "biblatex" else "misc"
    return {"article": "article", "inproceedings": "inproceedings", "incollection": "incollection",
            "book": "book", "report": "techreport", "thesis": "phdthesis"}.get(t, "misc")


def base_key(rec: dict) -> str:
    fam = (rec.get("authors") or [{"family": "anon"}])[0].get("family", "anon")
    fam = re.sub(r"[^a-z]", "", ascii_fold(fam).lower()) or "anon"
    if rec["kind"] in ("github", "hf", "hf-dataset"):
        name = re.sub(r"[^a-z0-9]", "", rec.get("title", "").lower())[:20] or "artefact"
        return f"{name}{rec.get('year') or ''}"
    year = rec.get("year") or ""  # arXiv records: year of v1, so the key survives later publication
    return f"{fam}{year}{first_word(rec.get('title', ''))}"


def assign_keys(entries: list[dict]) -> None:
    groups: dict[str, list[dict]] = {}
    for e in entries:
        groups.setdefault((e.get("overrides") or {}).get("key") or base_key(e), []).append(e)
    for k, es in groups.items():
        es.sort(key=lambda e: e["id"])
        for i, e in enumerate(es):
            e["key"] = k if len(es) == 1 else k + "abcdefghijklmnopqrstuvwxyz"[i]


def bib_entry(rec: dict, style: str = "bibtex") -> str:
    et = entry_type(rec, style)
    author = (rec.get("overrides") or {}).get("author") or bib_authors(rec.get("authors", []))
    f: list[tuple[str, str]] = [("title", "{" + protect_title(rec.get("title", "")) + "}"),
                                ("author", "{" + author + "}")]
    ov = rec.get("overrides") or {}
    published_year = ov.get("year") or rec.get("published_year")
    year = published_year if (et in ("inproceedings", "article") and published_year) else rec.get("year")
    if year:
        f.append(("year", "{%s}" % year))
    if et == "inproceedings":
        bt = ov.get("booktitle") or rec.get("container") or VENUE_BOOKTITLE.get((rec.get("venue") or "").lower(), rec.get("venue"))
        f.append(("booktitle", "{" + bib_escape(bt) + "}"))
    if et == "article":
        jt = ov.get("journal") or rec.get("container") or ((rec.get("s2") or {}).get("journal") or {}).get("name") or rec.get("venue")
        if jt:
            f.append(("journal", "{" + bib_escape(jt) + "}"))
    for fld in ("volume", "number", "pages"):
        val = ov.get(fld) or rec.get(fld)
        if val and et in ("article", "inproceedings", "incollection"):
            f.append((fld, "{" + bib_escape(str(val).replace("--", "-").replace("-", "--")) + "}"))
    if ov.get("publisher"):
        f.append(("publisher", "{" + bib_escape(ov["publisher"]) + "}"))
    elif rec.get("publisher") and et in ("book", "incollection", "misc", "software", "dataset", "techreport", "online"):
        f.append(("publisher", "{" + bib_escape(rec["publisher"]) + "}"))
    doi = rec.get("doi") or rec.get("published_doi")
    if doi and not doi.startswith("10.48550/"):
        f.append(("doi", "{" + doi + "}"))
    if rec.get("arxiv"):
        ver = rec.get("cited_version") or rec.get("latest_version") or ""
        if style == "biblatex":
            f += [("eprint", "{%s}" % rec["arxiv"]), ("eprinttype", "{arxiv}")]
            if rec.get("primary_class"):
                f.append(("eprintclass", "{%s}" % rec["primary_class"]))
        else:
            f += [("eprint", "{%s}" % rec["arxiv"]), ("archivePrefix", "{arXiv}")]
            if rec.get("primary_class"):
                f.append(("primaryClass", "{%s}" % rec["primary_class"]))
        f.append(("url", "{https://arxiv.org/abs/%s%s}" % (rec["arxiv"], ver)))
        if ver:
            f.append(("note", ("{arXiv version %s consulted}" if rec.get("cited_version") else "{latest arXiv version at retrieval: %s}") % ver))
    elif rec.get("url"):
        f.append(("url", "{" + rec["url"] + "}"))
    if rec.get("version") and rec["kind"] != "arxiv":
        f.append(("version", "{" + bib_escape(rec["version"]) + "}"))
    if rec["kind"] in ("hf", "hf-dataset"):
        f.append(("howpublished", "{Hugging Face %s repository, revision %s}" % (
            "dataset" if rec["kind"] == "hf-dataset" else "model", (rec.get("revision") or "")[:12])))
    if rec["kind"] == "github" and style != "biblatex":
        f.append(("howpublished", "{GitHub repository%s}" % (f", release {rec['version']}" if rec.get("version") else "")))
    if rec.get("accessed"):
        f.append(("urldate", "{%s}" % rec["accessed"]))
        if style != "biblatex":
            f.append(("note", "{Accessed %s}" % rec["accessed"]))
    if rec["kind"] == "arxiv" and et in ("misc", "online") and rec.get("venue"):
        f.append(("note", "{Published version reported by Semantic Scholar: %s (venue and year not verified)}" % bib_escape(rec["venue"])))
    if ov.get("verified"):
        f.append(("note", "{Venue details checked at %s}" % ov["verified"]))
    if ov.get("note"):
        f.append(("note", "{%s}" % bib_escape(ov["note"])))
    if rec.get("flags") and any("RETRACTED" in x for x in rec["flags"]):
        f.append(("note", "{Retracted; see the retraction notice before citing}"))
    seen, lines = set(), []
    for name, val in f:  # one value per field; a later note is appended to an earlier one
        if name in seen:
            i = next(j for j, l in enumerate(lines) if l.strip().startswith(name + " "))
            lines[i] = lines[i].rstrip("},") + "; " + val.strip("{}") + "},"
            continue
        seen.add(name)
        lines.append(f"  {name} = {val},")
    ids = ", ".join(rec.get("merged_ids", [rec["id"]]))
    return f"% {ids}\n@{et}{{{rec['key']},\n" + "\n".join(lines) + "\n}\n"


def with_published(records: list[dict], cache: dict) -> list[dict]:
    """Add the cached published-version record of every arXiv record, so dedupe can merge the two."""
    have = {r["id"] for r in records}
    extra = []
    for r in records:
        pd = r.get("published_doi")
        if pd and f"doi:{pd}" not in have and f"doi:{pd}" in cache["records"]:
            extra.append(cache["records"][f"doi:{pd}"])
            have.add(f"doi:{pd}")
    return records + extra


def write_bib(records: list[dict], style: str) -> tuple[str, list[str]]:
    entries, notes = dedupe(records)
    assign_keys(entries)
    entries.sort(key=lambda e: e["key"])
    head = (f"% Generated by code/research/phd/cite_tool.py bib on {TODAY} from {len(records)} records "
            f"-> {len(entries)} entries after dedupe.\n% Each entry's first comment line lists the identifiers it resolves from.\n\n")
    return head + "\n".join(bib_entry(e, style) for e in entries), notes


# ------------------------------------------------------------------------------------ parsing .bib
ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.S)


def parse_bib(text: str) -> list[dict]:
    """Small BibTeX reader: entry type, key, and brace- or quote-delimited fields (nested braces ok)."""
    entries = []
    for m in ENTRY_RE.finditer(text):
        etype, key = m.group(1).lower(), m.group(2)
        if etype in ("comment", "preamble", "string"):
            continue
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[m.end():i - 1]
        fields, j = {}, 0
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            if fm.start() < j:
                continue
            name, k = fm.group(1).lower(), fm.end()
            if k < len(body) and body[k] == "{":
                d, s = 0, k
                while k < len(body):
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                    if d == 0:
                        break
                val = body[s + 1:k - 1]
            elif k < len(body) and body[k] == '"':
                e = body.index('"', k + 1)
                val, k = body[k + 1:e], e + 1
            else:
                e = re.search(r"[,\n]|$", body[k:]).start() + k
                val, k = body[k:e].strip(), e
            fields[name] = re.sub(r"\s+", " ", val).strip()
            j = k
        entries.append({"type": etype, "key": key, "fields": fields})
    return entries


def bib_identifiers(entry: dict) -> list[dict]:
    """Every identifier an entry names, most specific first."""
    f = entry["fields"]
    ids = []
    eprint = f.get("eprint")
    if eprint and (f.get("archiveprefix", "").lower() == "arxiv" or f.get("eprinttype", "").lower() == "arxiv"
                   or ARXIV_ID_RE.match(eprint)):
        ids.append(parse_identifier(eprint))
    for fld in ("doi", "url", "howpublished"):
        val = f.get(fld)
        if not val:
            continue
        val = re.sub(r"^\\url\{|\}$", "", val)
        m = ARXIV_URL_RE.search(val)
        if m:
            ids.append({"kind": "arxiv", "value": m.group(1), "version": m.group(2), "raw": val})
            continue
        hf = re.match(r"https?://huggingface\.co/(datasets/)?([\w.-]+/[\w.-]+)(?:/tree/([\w.-]+))?", val)
        if hf:
            ids.append({"kind": "hf-dataset" if hf.group(1) else "hf", "value": hf.group(2), "rev": hf.group(3), "raw": val})
            continue
        gh = re.match(r"https?://github\.com/([\w.-]+)/([\w.-]+?)(?:/(?:releases/tag|tree)/([\w.+-]+))?/?$", val)
        if gh:
            ids.append({"kind": "github", "value": f"{gh.group(1)}/{gh.group(2)}", "rev": gh.group(3), "raw": val})
            continue
        p = parse_identifier(val if fld != "doi" else val.replace("https://doi.org/", ""))
        if p["kind"] in ("doi", "arxiv"):
            ids.append(p)
    return ids


# ------------------------------------------------------------------------------------ audit
CITE_TEX_RE = re.compile(r"\\(?:[a-zA-Z]*cite[a-zA-Z]*\*?|nocite)\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]*)\}")
PANDOC_BLOCK_RE = re.compile(r"\[([^\[\]]*@[^\[\]]*)\]")
PANDOC_KEY_RE = re.compile(r"(?<![\w.@])-?@([A-Za-z][\w:.#$%&+?<>~/-]*[A-Za-z0-9])")
DOI_IN_TEXT_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>\]\[)(`|]+(?:\([^\s)]*\)[^\s\"'<>\])(`|]*)*)")
ARXIV_TEXT_RE = re.compile(rf"\barXiv[:\s]\s*({NEW_ARXIV}|{OLD_ARXIV})(v\d+)?", re.I)
EXPLAINER_RE = re.compile(r"explainers/[\w.-]+?_(\d{4}\.\d{4,5})\.md")


def strip_code(text: str) -> str:
    return re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)


def find_citations(text: str, suffix: str) -> dict:
    """Return {"keys": [(key, line)], "ids": [(ident, line)]} found in Markdown or LaTeX text."""
    keys, ids = [], []
    body = strip_code(text) if suffix in (".md", ".markdown") else re.sub(r"(?<!\\)%.*", "", text)
    for ln, line in enumerate(body.splitlines(), 1):
        for m in CITE_TEX_RE.finditer(line):
            keys += [(k.strip(), ln) for k in m.group(1).split(",") if k.strip()]
        if suffix in (".md", ".markdown"):
            for b in PANDOC_BLOCK_RE.finditer(line):
                keys += [(k, ln) for k in PANDOC_KEY_RE.findall(b.group(1))]
        seen_line = set()
        for m in ARXIV_URL_RE.finditer(line):
            ids.append(({"kind": "arxiv", "value": m.group(1), "version": m.group(2), "raw": m.group(0)}, ln))
            seen_line.add((m.group(1).lower(), m.start()))
        for m in ARXIV_TEXT_RE.finditer(line):
            ids.append(({"kind": "arxiv", "value": m.group(1), "version": m.group(2), "raw": m.group(0)}, ln))
        for m in EXPLAINER_RE.finditer(line):
            ids.append(({"kind": "arxiv", "value": m.group(1), "version": None, "raw": m.group(0), "via": "explainer"}, ln))
        for m in DOI_IN_TEXT_RE.finditer(line):
            doi = m.group(1).rstrip(".,;:")
            ids.append((parse_identifier(doi), ln))
    return {"keys": keys, "ids": ids}


def audit(paths: list[Path], cache: dict, bib_paths: list[Path], offline: bool, log=print) -> dict:
    found = []
    for p in paths:
        c = find_citations(p.read_text(encoding="utf-8"), p.suffix.lower())
        found.append((p, c))
    bib = []
    for bp in bib_paths:
        for e in parse_bib(bp.read_text(encoding="utf-8")):
            e["file"] = str(bp)
            bib.append(e)
    bib_by_key = {e["key"]: e for e in bib}
    all_ids = [i for _, c in found for i, _ in c["ids"]] + [i for e in bib for i in bib_identifiers(e)]
    unique = {record_id(i): i for i in all_ids}
    _, errors = resolve_many(list(unique.values()), cache, offline, log=log)
    rep = {"files": [str(p) for p in paths], "bib": [str(b) for b in bib_paths], "unresolved": [], "duplicates": [],
           "drift": [], "unpinned": [], "retracted": [], "mismatch": [], "unused": [], "info": [], "counts": {}}
    failed = bool(errors) and not offline
    # 1. keys
    cited_keys = set()
    for p, c in found:
        for k, ln in c["keys"]:
            cited_keys.add(k)
            if bib_paths and k not in bib_by_key:
                rep["unresolved"].append(f"{p.name}:{ln} key `{k}` is not in {', '.join(b.name for b in bib_paths)}")
    if cited_keys:
        rep["unused"] = sorted(k for k in bib_by_key if k not in cited_keys)
    # 2. identifiers in text
    by_work: dict[str, set] = {}
    versions: dict[str, set] = {}
    seen_unpinned: set = set()
    seen_info: set = set()
    for p, c in found:
        for ident, ln in c["ids"]:
            rec = lookup(cache, ident)
            where = f"{p.name}:{ln}"
            if rec is None:
                why = " (offline: not in cache)" if offline else (" (lookup failed: see Lookup errors; rerun later)" if failed else "")
                rep["unresolved"].append(f"{where} `{ident['raw']}` does not resolve{why}")
                continue
            wid = rec["id"]
            forms = by_work.setdefault(wid, set())
            forms.add(ident.get("via_doi") or (f"{ident['kind']}:{ident['value']}{ident.get('version') or ''}"
                                                if ident.get("via") != "explainer" else "explainer link"))
            if ident["kind"] == "arxiv":
                v = ident.get("version")
                latest = rec.get("latest_version") or "v1"
                if not v and latest != "v1" and wid not in seen_unpinned:
                    seen_unpinned.add(wid)
                    rep["unpinned"].append(f"{where} `{ident['raw']}` has no version; it now resolves to {latest} "
                                           f"(updated {rec.get('updated')}); pin the version you read")
                if wid not in seen_info:
                    seen_info.add(wid)
                    pub = cache["records"].get(f"doi:{rec.get('published_doi')}")
                    if pub and pub.get("crossref_type") in ("journal-article", "proceedings-article"):
                        rep["info"].append(f"`{wid}` ({rec.get('year')}) has a published version: doi:{pub['doi']} "
                                           f"({pub.get('container', '')[:60]}, {pub.get('year')}); cite it, keep the eprint")
                    elif rec.get("venue"):
                        rep["info"].append(f"`{wid}`: Semantic Scholar reports a venue ({rec['venue']}); verify on the proceedings page")
                if v:
                    versions.setdefault(wid, set()).add(v)
                    latest = rec.get("latest_version")
                    if latest and int(v[1:]) < int(latest[1:]):
                        rep["drift"].append(f"{where} cites `{ident['value']}{v}`; latest is {latest} "
                                            f"(updated {rec.get('updated')}): check what changed between versions")
            for flag in rec.get("flags", []):
                rep["retracted"].append(f"{where} `{ident['raw']}`: {flag}")
    for wid, vs in versions.items():
        if len(vs) > 1:
            rep["drift"].append(f"`{wid}` is cited as {', '.join(sorted(vs))} in the same document")
    # the same work reached by two different identifiers (arXiv id and its published DOI)
    doi_cited = {wid for wid in by_work if wid.startswith("doi:") and by_work[wid]}
    for wid, forms in by_work.items():
        rec = cache["records"].get(wid) or {}
        pd = rec.get("published_doi")
        if pd and f"doi:{pd}" in doi_cited:
            rep["duplicates"].append(f"`{wid}` and `doi:{pd}` are the same work (preprint and published version)")
        if len({f.split('v')[0] if f.startswith('arxiv:') else f for f in forms}) > 1 and any("10.48550" in f for f in forms):
            rep["duplicates"].append(f"`{wid}` cited both as an arXiv id and as its arXiv DOI")
    # 3. bib entries
    seen_work: dict[str, str] = {}
    for e in bib:
        ids = bib_identifiers(e)
        title = e["fields"].get("title", "")
        if not ids:
            rep["unresolved"].append(f"bib `{e['key']}` has no identifier (eprint, doi or url) to resolve")
            continue
        rec = next((lookup(cache, i) for i in ids if lookup(cache, i)), None)
        if rec is None:
            rep["unresolved"].append(f"bib `{e['key']}` ({ids[0]['raw']}) does not resolve")
            continue
        sim = title_similarity(title, rec.get("title", "")) if title and rec.get("title") else 1.0
        if rec["kind"] in ("arxiv", "doi") and sim < 0.9:
            rep["mismatch"].append(f"bib `{e['key']}`: title \"{title[:70]}\" but {rec['id']} is \"{rec.get('title', '')[:70]}\" "
                                   f"(similarity {sim:.2f}): wrong identifier or invented reference")
        y = e["fields"].get("year")
        pub = cache["records"].get(f"doi:{rec.get('published_doi')}") or {}
        allowed = {str(rec.get("year")), str(pub.get("year"))} - {"None"}
        allowed |= {str((lookup(cache, i) or {}).get("year")) for i in ids if i["kind"] == "doi"} - {"None"}
        if y and rec["kind"] in ("arxiv", "doi") and y not in allowed:
            if e["type"] in ("inproceedings", "article") and (rec.get("venue") or e["fields"].get("booktitle")):
                rep["info"].append(f"bib `{e['key']}`: year {y} differs from the first public version ({rec.get('year')}); "
                                   "correct only if you verified the venue year")
            else:
                rep["drift"].append(f"bib `{e['key']}`: year {y}, record says {' or '.join(sorted(allowed))}")
        for i in ids:
            if i["kind"] == "arxiv" and i.get("version") and rec.get("latest_version") and int(i["version"][1:]) < int(rec["latest_version"][1:]):
                rep["drift"].append(f"bib `{e['key']}` pins {i['version']}; latest is {rec['latest_version']}")
                break
        for flag in rec.get("flags", []):
            rep["retracted"].append(f"bib `{e['key']}`: {flag}")
        wk = rec["id"]
        alt = f"doi:{rec['published_doi']}" if rec.get("published_doi") else None
        for k in filter(None, (wk, alt)):
            if k in seen_work and seen_work[k] != e["key"]:
                rep["duplicates"].append(f"bib `{seen_work[k]}` and `{e['key']}` resolve to the same work ({k})")
            seen_work.setdefault(k, e["key"])
        if rec["kind"] == "arxiv" and rec.get("venue") and e["type"] in ("misc", "online", "article") and "journal" not in e["fields"]:
            rep["info"].append(f"bib `{e['key']}` cites the preprint; Semantic Scholar reports a published version ({rec['venue']})")
    rep["errors"] = errors
    rep["counts"] = {"files": len(paths), "citation_keys": sum(len(c["keys"]) for _, c in found),
                     "identifiers": sum(len(c["ids"]) for _, c in found), "distinct_works": len(by_work),
                     "bib_entries": len(bib), **{k: len(rep[k]) for k in ("unresolved", "duplicates", "drift", "unpinned", "retracted", "mismatch", "unused", "info")}}
    return rep


def render_audit(rep: dict, offline: bool) -> str:
    c = rep["counts"]
    lines = [f"# Citation audit", "",
             f"Generated by `code/research/phd/cite_tool.py audit` on {TODAY}"
             f" ({'offline, cache only' if offline else 'online; missing records fetched'}).", "",
             "Files: " + ", ".join(f"`{f}`" for f in rep["files"]) + (("  \nBibliography: " + ", ".join(f"`{b}`" for b in rep["bib"])) if rep["bib"] else ""), "",
             "| measure | count |", "|---|---:|"]
    for k in ("citation_keys", "identifiers", "distinct_works", "bib_entries", "unresolved", "mismatch", "duplicates", "drift",
              "unpinned", "retracted", "unused", "info"):
        lines.append(f"| {k.replace('_', ' ')} | {c[k]} |")
    sections = [("Unresolved", "unresolved", "Each item must resolve to a record before submission."),
                ("Title mismatches", "mismatch", "The identifier points to a different paper: the commonest form of an invented reference."),
                ("Duplicates", "duplicates", "One work, two entries or two identifiers: keep one, prefer the published version, keep the eprint."),
                ("Version drift", "drift", "A pinned version older than the latest, two versions of one paper, or a year that matches neither version."),
                ("Unpinned multi-version preprints", "unpinned", "An unversioned arXiv link shows whatever the latest version says, which may not be what you read."),
                ("Retractions, corrections, withdrawals", "retracted", "Read the notice; cite it alongside the work or drop the work."),
                ("Unused bibliography entries", "unused", "Entries never cited in the audited files."),
                ("Notes", "info", "Not errors; decisions to make deliberately.")]
    for title, k, why in sections:
        lines += ["", f"## {title} ({len(rep[k])})", "", f"_{why}_", ""]
        lines += [f"- {x}" for x in rep[k]] or ["- none"]
    if rep.get("errors"):
        lines += ["", "## Lookup errors", ""] + [f"- {e}" for e in rep["errors"]]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------ graph
def load_lit_map():
    spec = importlib.util.spec_from_file_location("lit_map", HERE / "lit_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def local_graph(seed_arxiv: str, explainers: Path) -> dict:
    lm = load_lit_map()
    nodes, digest = lm.load_library(explainers)
    edges = lm.build_edges(nodes)
    by = {n["slug"]: n for n in nodes}
    seed = next((n for n in nodes if n["arxiv"] == seed_arxiv), None)
    if seed is None:
        raise SystemExit(f"{seed_arxiv} has no explainer in {explainers}")
    out_links = [e for e in edges if e["src"] == seed["slug"]]
    in_links = [e for e in edges if e["dst"] == seed["slug"]]
    return {"mode": "local explainer links (curated, not citations)", "seed": seed["slug"], "explainers_sha256": digest,
            "out_links": [{"slug": e["dst"], "year": by[e["dst"]]["year"], "direction": e["direction"]} for e in out_links],
            "in_links": [{"slug": e["src"], "year": by[e["src"]]["year"], "direction": e["direction"]} for e in in_links]}


def s2_graph(seed_arxiv: str, forward_sample: int = 100) -> dict:
    base = "https://api.semanticscholar.org/graph/v1/paper"
    p = fetch_json(f"{base}/arXiv:{seed_arxiv}?fields=title,year,venue,citationCount,referenceCount,influentialCitationCount,externalIds")
    refs, offset = [], 0
    while True:
        page = fetch_json(f"{base}/arXiv:{seed_arxiv}/references?fields=title,year,externalIds,citationCount&limit=1000&offset={offset}")
        refs += [r["citedPaper"] for r in page.get("data", []) if r.get("citedPaper")]
        if page.get("next") is None:
            break
        offset = page["next"]
    cites = fetch_json(f"{base}/arXiv:{seed_arxiv}/citations?fields=title,year,externalIds,citationCount&limit={forward_sample}")
    sample = [c["citingPaper"] for c in cites.get("data", []) if c.get("citingPaper")]
    return {"mode": "semantic scholar", "fetched": TODAY, "seed": {"arxiv": seed_arxiv, "title": p.get("title"), "year": p.get("year"),
            "venue": p.get("venue"), "citationCount": p.get("citationCount"), "referenceCount": p.get("referenceCount"),
            "influentialCitationCount": p.get("influentialCitationCount")},
            "references": [{"title": r.get("title"), "year": r.get("year"), "citationCount": r.get("citationCount"),
                            "arxiv": (r.get("externalIds") or {}).get("ArXiv"), "doi": (r.get("externalIds") or {}).get("DOI")}
                           for r in refs],
            "forward_sample": [{"title": r.get("title"), "year": r.get("year"), "citationCount": r.get("citationCount"),
                                "arxiv": (r.get("externalIds") or {}).get("ArXiv")} for r in sample]}


def library_citations(explainers: Path) -> dict:
    """For every explainer with an arXiv id, which other library papers does its reference list contain?"""
    lm = load_lit_map()
    nodes, digest = lm.load_library(explainers)
    arx = {n["arxiv"]: n["slug"] for n in nodes if n["arxiv"]}
    ids = sorted(arx)
    refs: dict[str, list[str] | None] = {}
    for i in range(0, len(ids), 400):
        chunk = ids[i:i + 400]
        data = fetch_json("https://api.semanticscholar.org/graph/v1/paper/batch?fields=referenceCount,references.externalIds",
                          {"ids": [f"arXiv:{x}" for x in chunk]})
        for aid, p in zip(chunk, data):
            if not p or not p.get("references"):  # an empty list means the index has no reference data
                refs[arx[aid]] = None
                continue
            got = {(r.get("externalIds") or {}).get("ArXiv") for r in p["references"]}
            refs[arx[aid]] = sorted(arx[a] for a in got if a in arx and arx[a] != arx[aid])
    edges = lm.build_edges(nodes)
    year = {n["slug"]: n["year"] for n in nodes}
    rows = []
    for e in edges:
        if e["src"] not in refs or e["dst"] not in {v for v in arx.values()}:
            continue
        r = refs[e["src"]]
        rows.append({**e, "cited": None if r is None else e["dst"] in r})
    real = sum(len(v) for v in refs.values() if v)
    linked = {(e["src"], e["dst"]) for e in edges}
    real_pairs = [(s, d) for s, v in refs.items() if v for d in v]
    return {"explainers_sha256": digest, "papers_with_arxiv": len(ids),
            "papers_with_reference_lists": sum(1 for v in refs.values() if v is not None),
            "edge_rows": rows, "real_citation_pairs": real,
            "real_pairs_with_explainer_link": sum(1 for p in real_pairs if p in linked),
            "years": year, "refs": refs}


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", ascii_fold(text).lower())


def pdf_check(lib: dict, explainers: Path, paper_dir: Path) -> dict:
    """For links the index did NOT confirm, look for the target's title in the source PDF's text.
    Estimates how often the index, not the curation, is wrong. Needs `pdftotext` (poppler)."""
    import shutil
    import subprocess
    if shutil.which("pdftotext") is None:
        return {"available": False}
    lm = load_lit_map()
    titles = {n["slug"]: n["title"] for n in lm.load_library(explainers)[0]}
    out = {"available": True}
    for direction in ("backward", "same-year"):
        rows = [r for r in lib["edge_rows"] if r["direction"] == direction and r["cited"] is False]
        found, checked, examples = 0, 0, []
        for r in rows:
            pdfs = list(paper_dir.glob(f"**/{r['src']}.pdf"))
            if not pdfs:
                continue
            text = subprocess.run(["pdftotext", "-q", str(pdfs[0]), "-"], capture_output=True, text=True).stdout
            needle = squash(titles.get(r["dst"], ""))[:40]
            if len(needle) < 15:
                continue
            checked += 1
            if needle in squash(text):
                found += 1
                examples.append(f"{r['src']} -> {r['dst']}")
        out[direction] = {"unconfirmed": len(rows), "pdf_checked": checked, "title_found_in_pdf": found,
                          "examples": examples[:5]}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarise_library(lib: dict) -> dict:
    out = {}
    for direction in ("backward", "same-year", "forward"):
        rows = [r for r in lib["edge_rows"] if r["direction"] == direction and r["cited"] is not None]
        k = sum(r["cited"] for r in rows)
        lo, hi = wilson(k, len(rows))
        out[direction] = {"edges": len(rows), "cited": k, "share": round(k / len(rows), 4) if rows else None,
                          "wilson95": [round(lo, 4), round(hi, 4)]}
    out["real_citation_pairs"] = lib["real_citation_pairs"]
    out["real_pairs_with_explainer_link"] = lib["real_pairs_with_explainer_link"]
    out["papers_with_arxiv"] = lib["papers_with_arxiv"]
    out["papers_with_reference_lists"] = lib["papers_with_reference_lists"]
    return out


def render_graph(g: dict, local: dict | None, lib: dict | None, top: int) -> str:
    L = ["# Citation neighbourhood", ""]
    if g.get("mode") == "semantic scholar":
        s = g["seed"]
        L += [f"Seed: **{s['title']}** (arXiv {s['arxiv']}; {s.get('venue') or 'no venue'}, {s.get('year')}). "
              f"Source: Semantic Scholar Graph API, fetched {g['fetched']}. Counts are a dated measurement of one index.", "",
              "| measure | value |", "|---|---:|",
              f"| citations (forward) | {s['citationCount']} |", f"| influential citations | {s['influentialCitationCount']} |",
              f"| references (backward), per index | {s['referenceCount']} |",
              f"| references returned with titles | {len(g['references'])} |",
              f"| references with an arXiv id | {sum(1 for r in g['references'] if r['arxiv'])} |", ""]
        lib_ids, lib_titles = set(), set()
        if local is not None:
            lib_ids = {sl.rsplit('_', 1)[-1] for sl in local.get("library_slugs", [])}
            lib_titles = {norm_title(t) for t in local.get("library_titles", [])}
        L += [f"## Backward: the {min(top, len(g['references']))} most-cited references", "",
              "| # | year | citations | in library | title |", "|---:|---:|---:|---|---|"]
        refs = sorted(g["references"], key=lambda r: -(r["citationCount"] or 0))
        for i, r in enumerate(refs[:top], 1):
            L.append(f"| {i} | {r['year']} | {r['citationCount']} | {'yes' if (r['arxiv'] in lib_ids or norm_title(r['title'] or '') in lib_titles) else ''} | {r['title']} |")
        L += ["", f"## Forward: a sample of {len(g['forward_sample'])} citing papers (as the API orders them)", "",
              f"Years in the sample: {min((r['year'] for r in g['forward_sample'] if r['year']), default='-')}–"
              f"{max((r['year'] for r in g['forward_sample'] if r['year']), default='-')}. A forward list this large must be "
              "filtered (by query, venue, year or influence) before it is a reading list.", ""]
    if local is not None:
        L += ["## Inside this library (explainer links, not citations)", "",
              f"Seed explainer `{local['seed']}`: links out to {len(local['out_links'])} explainers, "
              f"linked from {len(local['in_links'])}.", "",
              "| direction | out-links | in-links |", "|---|---:|---:|"]
        for d in ("backward", "same-year", "forward"):
            L.append(f"| {d} | {sum(e['direction'] == d for e in local['out_links'])} | {sum(e['direction'] == d for e in local['in_links'])} |")
        if local.get("seed_cited_by") is not None:
            L += ["", f"Library papers whose reference list (per Semantic Scholar) contains the seed: {len(local['seed_cited_by'])}; "
                  f"of those, explainers that link to the seed: {local['seed_cited_by_and_linked']}."]
    if lib is not None:
        s = summarise_library(lib)
        L += ["", "## Are explainer links real citations? (whole library)", "",
              f"{s['papers_with_reference_lists']} of {s['papers_with_arxiv']} arXiv papers in the library have reference lists in the index.", "",
              "| explainer link direction | links checked | in the source's reference list | share | Wilson 95% |", "|---|---:|---:|---:|---|"]
        for d in ("backward", "same-year", "forward"):
            r = s[d]
            L.append(f"| {d} | {r['edges']} | {r['cited']} | {r['share']} | {r['wilson95'][0]}–{r['wilson95'][1]} |")
        L += ["", f"Real within-library citation pairs: {s['real_citation_pairs']}; with an explainer link: "
              f"{s['real_pairs_with_explainer_link']}."]
        pc = lib.get("pdf_check")
        if pc and pc.get("available"):
            L += ["", "Unconfirmed links checked against the source PDF's text (target title found = the index missed a real citation):", "",
                  "| direction | unconfirmed | PDFs searched | title found in PDF |", "|---|---:|---:|---:|"]
            for d in ("backward", "same-year"):
                L.append(f"| {d} | {pc[d]['unconfirmed']} | {pc[d]['pdf_checked']} | {pc[d]['title_found_in_pdf']} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------ check
PLACEHOLDER_RE = re.compile(r"\{\{FILL[^}]*\}\}|\bTODO\b|_{4,}")


def paragraphs(text: str) -> list[str]:
    text = re.sub(r"<!--.*?-->", "", strip_code(text), flags=re.S)
    out = []
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if not b or b.startswith(("#", "|", ">", "- ", "* ", "1. ")):
            continue
        if len(b.split()) >= 40:
            out.append(b)
    return out


def shingles(text: str, n: int = 5) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def check(root: Path, min_entries: int = 15, min_paragraphs: int = 3, min_citations: int = 8) -> list[str]:
    d = root / READER_DIR
    bibp, rwp, cachep = d / "references.bib", d / "related_work.md", default_cache(root)
    fails = []
    for p in (bibp, rwp, cachep):
        if not p.exists():
            fails.append(f"missing {p.relative_to(root)}")
    if fails:
        return fails
    cache = load_cache(cachep)
    entries = parse_bib(bibp.read_text(encoding="utf-8"))
    keys = {e["key"] for e in entries}
    if len(entries) < min_entries:
        fails.append(f"references.bib has {len(entries)} entries; need >= {min_entries}")
    for e in entries:
        ids = bib_identifiers(e)
        rec = next((lookup(cache, i) for i in ids if lookup(cache, i)), None)
        if not ids:
            fails.append(f"bib `{e['key']}`: no eprint, doi or url to resolve")
        elif rec is None:
            fails.append(f"bib `{e['key']}`: {ids[0]['raw']} is not in the cache; run `cite_tool.py resolve --bib` (online)")
        elif rec["kind"] in ("arxiv", "doi") and e["fields"].get("title") and title_similarity(e["fields"]["title"], rec.get("title", "")) < 0.9:
            fails.append(f"bib `{e['key']}`: title does not match {rec['id']} (\"{rec.get('title', '')[:60]}\")")
    ref = root / REFERENCE_PART5 / "references.bib"
    if ref.exists() and ref.read_bytes() == bibp.read_bytes():
        fails.append("references.bib is identical to the author's reference; build yours from your own sources.txt")
    text = rwp.read_text(encoding="utf-8")
    if PLACEHOLDER_RE.search(text):
        fails.append("related_work.md still contains a template placeholder ({{FILL ...}}, TODO or ____)")
    paras = paragraphs(text)
    if len(paras) < min_paragraphs:
        fails.append(f"related_work.md has {len(paras)} prose paragraphs of >= 40 words; need >= {min_paragraphs}")
    cites = find_citations(text, ".md")["keys"]
    distinct = {k for k, _ in cites}
    if len(distinct) < min_citations:
        fails.append(f"related_work.md cites {len(distinct)} distinct keys; need >= {min_citations}")
    missing = sorted(distinct - keys)
    if missing:
        fails.append(f"related_work.md cites keys not in references.bib: {', '.join(missing)}")
    refrw = root / REFERENCE_PART5 / "related_work.md"
    if refrw.exists():
        mine, theirs = shingles(text), shingles(refrw.read_text(encoding="utf-8"))
        if mine and len(mine & theirs) / len(mine) > 0.5:
            fails.append(f"related_work.md: {len(mine & theirs) / len(mine):.0%} of its 5-word phrases copy the author's "
                         "reference draft; write your own")
    return fails


# ------------------------------------------------------------------------------------ CLI
def guard(path: Path, root: Path) -> Path:
    path = Path(path).resolve()
    ref = (root / "runs").resolve()
    if path == ref or path.is_relative_to(ref):
        raise SystemExit("cite_tool.py: refusing to write under runs/ (author evidence); "
                         "your work goes to work/phd/")
    return path


def rel(path: Path, root: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def resolve_path(root: Path, p: str | None, default: Path) -> Path:
    if p is None:
        return root / default
    q = Path(p)
    return q if q.is_absolute() else (root / q if not q.exists() else q.resolve())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="repository root (default: this checkout)")
    ap.add_argument("--cache", help="cache file (default work/phd/cite_cache.json)")
    ap.add_argument("--offline", action="store_true", default=os.environ.get("CITE_TOOL_OFFLINE") == "1",
                    help="use the cache only; never touch the network")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve", help="identifiers -> normalised records in the cache")
    r.add_argument("ids", nargs="*")
    r.add_argument("--from", dest="from_file", help="file with one identifier per line (# comments allowed)")
    r.add_argument("--bib", help="resolve every identifier named in this .bib file")
    r.add_argument("--no-s2", action="store_true", help="skip Semantic Scholar venue enrichment")
    r.add_argument("--json", action="store_true", help="print full records as JSON")
    b = sub.add_parser("bib", help="records -> BibTeX")
    b.add_argument("ids", nargs="*")
    b.add_argument("--from", dest="from_file", default=None, help="identifier list (default work/phd/sources.txt)")
    b.add_argument("--style", choices=("bibtex", "biblatex"), default="bibtex")
    b.add_argument("--out", help="default work/phd/references.bib; '-' prints")
    g = sub.add_parser("graph", help="backward/forward citation neighbourhood of a seed")
    g.add_argument("seed", help="arXiv id of the seed paper")
    g.add_argument("--top", type=int, default=15)
    g.add_argument("--forward-sample", type=int, default=100)
    g.add_argument("--library", action="store_true", help="also test which explainer links are real citations")
    g.add_argument("--pdf-check", action="store_true", help="with --library: search source PDFs for unconfirmed targets' titles")
    g.add_argument("--local", action="store_true", help="skip the API; explainer links only")
    g.add_argument("--explainers", default=None)
    g.add_argument("--out", help="default work/phd/cite_graph.md (+ .json)")
    a = sub.add_parser("audit", help="find unresolved, duplicate and drifting citations")
    a.add_argument("files", nargs="+")
    a.add_argument("--bib", action="append", default=[], help=".bib file(s) the draft cites from")
    a.add_argument("--out", help="default work/phd/cite_audit.md; '-' prints")
    a.add_argument("--strict", action="store_true", help="exit 1 if anything is unresolved, mismatched, duplicated or retracted")
    sub.add_parser("check", help="the PhD research 5 done-when")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    cachep = Path(args.cache).resolve() if args.cache else default_cache(root)
    if args.cmd == "check":
        fails = check(root)
        for f in fails:
            print(f"FAIL  {f}")
        if not fails:
            entries = parse_bib((root / READER_DIR / "references.bib").read_text(encoding="utf-8"))
            text = (root / READER_DIR / "related_work.md").read_text(encoding="utf-8")
            print(f"PASS  references.bib: {len(entries)} entries, all resolve against {cachep.relative_to(root) if cachep.is_relative_to(root) else cachep}")
            print(f"PASS  related_work.md: {len(paragraphs(text))} paragraphs, "
                  f"{len({k for k, _ in find_citations(text, '.md')['keys']})} distinct citations, all in references.bib")
        return 1 if fails else 0

    cache = load_cache(cachep)
    if args.cmd == "resolve":
        raw = list(args.ids)
        if args.from_file:
            raw += read_sources(resolve_path(root, args.from_file, READER_DIR / "sources.txt"))
        idents = [parse_source_line(x) for x in raw]
        if args.bib:
            for e in parse_bib(resolve_path(root, args.bib, READER_DIR / "references.bib").read_text(encoding="utf-8")):
                idents += bib_identifiers(e)[:1]
        if not idents:
            ap.error("give identifiers, --from FILE or --bib FILE")
        records, errors = resolve_many(idents, cache, args.offline, s2=not args.no_s2)
        if not args.offline:
            save_cache(cachep, cache, root)
        for rec in records:
            if args.json:
                print(json.dumps(rec, indent=1, ensure_ascii=False))
                continue
            auth = rec.get("authors") or [{}]
            who = auth[0].get("family", "?") + (" et al." if len(auth) > 1 else "")
            extra = []
            if rec.get("latest_version"):
                extra.append(f"latest {rec['latest_version']}" + (f", cited {rec['cited_version']}" if rec.get("cited_version") else ""))
            if rec.get("venue"):
                extra.append(f"venue per Semantic Scholar: {rec['venue']}")
            if rec.get("published_doi"):
                extra.append(f"doi {rec['published_doi']}")
            if rec.get("crossref_type") or rec.get("datacite_type"):
                extra.append(rec.get("crossref_type") or rec.get("datacite_type"))
            if rec.get("revision"):
                extra.append(f"revision {rec['revision'][:12]}")
            if rec.get("version") and rec["kind"] == "github":
                extra.append(f"release {rec['version']} ({rec.get('release_date', '?')})")
            for flag in rec.get("flags", []):
                extra.append(f"FLAG: {flag}")
            print(f"{rec['id']}  {who} {rec.get('year')}  \"{rec.get('title')}\"" + (f"  [{'; '.join(extra)}]" if extra else ""))
            for c in rec.get("title_candidates", []):
                print(f"    same title: {c}")
        for e in errors:
            print(f"UNRESOLVED  {e}")
        print(f"resolved {len(records)} of {len(idents)}; cache: {len(cache['records'])} records")
        return 1 if errors else 0

    if args.cmd == "bib":
        raw = list(args.ids)
        if args.from_file or not raw:
            raw += read_sources(resolve_path(root, args.from_file, READER_DIR / "sources.txt"))
        records, errors = resolve_many([parse_source_line(x) for x in raw], cache, args.offline)
        if not args.offline:
            save_cache(cachep, cache, root)
        text, notes = write_bib(with_published(records, cache), args.style)
        for n in notes:
            print(f"note: {n}", file=sys.stderr)
        for e in errors:
            print(f"UNRESOLVED  {e}", file=sys.stderr)
        if args.out == "-":
            print(text, end="")
        else:
            out = guard(resolve_path(root, args.out, READER_DIR / "references.bib"), root)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"wrote {rel(out, root)}: {text.count(chr(10) + '@') + text.startswith('@')} entries from {len(raw)} identifiers"
                  f" ({len(notes)} merge notes, {len(errors)} unresolved)", file=sys.stderr)
        return 1 if errors else 0

    if args.cmd == "graph":
        expl = Path(args.explainers) if args.explainers else (root / "paper/explainers" if (root / "paper/explainers").exists() else ROOT / "paper/explainers")
        seed = parse_identifier(args.seed)["value"]
        out = guard(resolve_path(root, args.out, READER_DIR / "cite_graph.md"), root)
        g, lib = {"mode": "local"}, None
        local = None
        try:
            local = local_graph(seed, expl)
            lm = load_lit_map()
            lib_nodes = lm.load_library(expl)[0]
            local["library_slugs"] = [n["slug"] for n in lib_nodes]
            local["library_titles"] = [n["title"] for n in lib_nodes]
        except SystemExit as e:
            print(f"note: {e}", file=sys.stderr)
        if not args.local and not args.offline:
            try:
                g = s2_graph(seed, args.forward_sample)
                if args.library:
                    lib = library_citations(expl)
                    if args.pdf_check:
                        lib["pdf_check"] = pdf_check(lib, expl, (root / "paper") if (root / "paper").exists() else ROOT / "paper")
                    if local is not None:
                        cited_by = [s for s, v in lib["refs"].items() if v and local["seed"] in v]
                        local["seed_cited_by"] = cited_by
                        local["seed_cited_by_and_linked"] = sum(1 for s in cited_by if s in {e["slug"] for e in local["in_links"]})
                cache.setdefault("graphs", {})[seed] = {"graph": g, "library": lib and summarise_library(lib)}
                save_cache(cachep, cache, root)
            except NetworkError as e:
                print(f"note: Semantic Scholar unreachable ({e}); using local explainer links only", file=sys.stderr)
                g = {"mode": "local"}
        elif args.offline and seed in cache.get("graphs", {}):
            g = cache["graphs"][seed]["graph"]
        if g.get("mode") == "local" and local is None:
            raise SystemExit("no API data and no local explainer for this seed")
        text = render_graph(g, local, lib, args.top)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        payload = {"graph": g, "local": local, "library_summary": lib and summarise_library(lib),
                   "library_edges": lib and lib["edge_rows"], "pdf_check": lib and lib.get("pdf_check")}
        out.with_suffix(".json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(text, end="")
        print(f"wrote {rel(out, root)} and {out.with_suffix('.json').name}", file=sys.stderr)
        return 0

    if args.cmd == "audit":
        files = [resolve_path(root, f, Path(f)) for f in args.files]
        bibs = [resolve_path(root, b_, Path(b_)) for b_ in args.bib]
        missing = [str(p) for p in files + bibs if not p.is_file()]
        if missing:
            print("ERROR: missing audit input: " + ", ".join(missing), file=sys.stderr)
            return 1
        rep = audit(files, cache, bibs, args.offline, log=lambda m: print(m, file=sys.stderr))
        show = lambda x: str(Path(x).resolve().relative_to(root)) if Path(x).resolve().is_relative_to(root) else str(x)  # noqa: E731
        rep["files"], rep["bib"] = [show(f) for f in rep["files"]], [show(b_) for b_ in rep["bib"]]
        if not args.offline:
            save_cache(cachep, cache, root)
        text = render_audit(rep, args.offline)
        if args.out == "-":
            print(text, end="")
        else:
            out = guard(resolve_path(root, args.out, READER_DIR / "cite_audit.md"), root)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            c = rep["counts"]
            print(f"wrote {rel(out, root)}: {c['identifiers']} identifiers, {c['citation_keys']} keys, {c['distinct_works']} works; "
                  f"unresolved {c['unresolved']}, mismatch {c['mismatch']}, duplicates {c['duplicates']}, "
                  f"drift {c['drift']}, unpinned {c['unpinned']}, retracted {c['retracted']}, unused {c['unused']}")
        bad = rep["counts"]["unresolved"] + rep["counts"]["mismatch"] + rep["counts"]["duplicates"] + rep["counts"]["retracted"]
        return 1 if (args.strict and bad) else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
