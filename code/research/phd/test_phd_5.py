"""PhD research 5: cite_tool.py on canned API responses (CPU, offline: no test touches the network).

  OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/phd/test_phd_5.py -q -p no:cacheprovider
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("cite_tool", HERE / "cite_tool.py")
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)

REF = ROOT / "runs/research/reference/phd/part5"
CHAPTER = ROOT / "tutorial/00_phd_research_5_citations_and_sources.md"

# ------------------------------------------------------------------------------------ canned responses
def atom(entries: list[dict]) -> bytes:
    body = []
    for e in entries:
        authors = "".join(f"<author><name>{a}</name></author>" for a in e.get("authors", ["Ann Author", "Bo van der Writer"]))
        extra = ""
        if e.get("doi"):
            extra += f"<arxiv:doi>{e['doi']}</arxiv:doi>"
        if e.get("jref"):
            extra += f"<arxiv:journal_ref>{e['jref']}</arxiv:journal_ref>"
        if e.get("comment"):
            extra += f"<arxiv:comment>{e['comment']}</arxiv:comment>"
        body.append(f"""<entry><id>http://arxiv.org/abs/{e['id']}{e.get('v', 'v1')}</id>
<title>{e['title']}</title><updated>{e.get('updated', '2020-02-02T00:00:00Z')}</updated>
<published>{e.get('published', '2019-01-01T00:00:00Z')}</published><summary>An abstract.</summary>
<arxiv:primary_category term="cs.LG"/>{authors}{extra}</entry>""")
    return ("<?xml version='1.0' encoding='UTF-8'?><feed xmlns='http://www.w3.org/2005/Atom' "
            "xmlns:arxiv='http://arxiv.org/schemas/atom'>" + "".join(body) + "</feed>").encode()


ARXIV = {
    "1901.00001": {"id": "1901.00001", "title": "Seeds Change Rankings", "v": "v3", "doi": "10.1234/conf.2019.7"},
    "1902.00002": {"id": "1902.00002", "title": "A Second Paper on Variance", "v": "v1"},
    "physics/0508025": {"id": "physics/0508025", "title": "An index to quantify output", "v": "v5",
                        "published": "2005-08-03T00:00:00Z", "authors": ["J. E. Hirsch"], "jref": "Proc.Nat.Acad.Sci.46:16569,2005"},
    "2412.99999": {"id": "2412.99999", "title": "A Withdrawn Result", "v": "v2", "comment": "This paper has been withdrawn by arXiv Admin"},
}
CROSSREF = {
    "10.1234/conf.2019.7": {"DOI": "10.1234/conf.2019.7", "type": "proceedings-article", "title": ["Seeds Change Rankings"],
                            "author": [{"given": "Ann", "family": "Author"}], "issued": {"date-parts": [[2020]]},
                            "container-title": ["Proceedings of the Fixture Conference"], "page": "1-9"},
    "10.9999/retracted.1": {"DOI": "10.9999/retracted.1", "type": "journal-article", "title": ["RETRACTED: A bad result"],
                            "author": [{"given": "C", "family": "Cee"}], "issued": {"date-parts": [[1998]]},
                            "container-title": ["Journal of Fixtures"],
                            "updated-by": [{"DOI": "10.9999/notice", "type": "retraction", "source": "retraction-watch",
                                            "updated": {"date-time": "2010-02-06T00:00:00Z"}}]},
}
DATACITE = {
    "10.5281/zenodo.1": {"data": {"attributes": {
        "doi": "10.5281/zenodo.1", "titles": [{"title": "org/tool: v1.2.0"}], "publicationYear": 2026,
        "creators": [{"name": "Lintang Sutawika", "nameType": "Personal", "familyName": "Lintang Sutawika"},
                     {"name": "Gao, Leo", "nameType": "Personal", "familyName": "Gao", "givenName": "Leo"}],
        "types": {"resourceTypeGeneral": "Software"}, "publisher": "Zenodo", "version": "v1.2.0",
        "url": "https://zenodo.org/doi/10.5281/zenodo.1",
        "relatedIdentifiers": [{"relationType": "IsVersionOf", "relatedIdentifierType": "DOI", "relatedIdentifier": "10.5281/zenodo.0"}]}}},
}


class FakeNet:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, url, accept=None, data=None, timeout=40, retries=4):
        self.calls.append(url)
        if "export.arxiv.org" in url:
            if "search_query" in url:
                return atom([ARXIV["1901.00001"]])
            ids = url.split("id_list=")[1].split(",")
            return atom([ARXIV[i] for i in ids if i in ARXIV])
        if "api.semanticscholar.org/graph/v1/paper/batch" in url:
            ids = json.loads(data)["ids"]
            if "references" in url:
                return json.dumps([{"references": [{"externalIds": {"ArXiv": "1409.0001"}}]} if i == "arXiv:1706.0002"
                                   else {"references": []} for i in ids]).encode()
            return json.dumps([{"paperId": "x", "year": 2019, "venue": "Fixture Conference", "externalIds": {}}
                               if i == "arXiv:1902.00002" else None for i in ids]).encode()
        if "api.crossref.org/works?" in url:
            items = [CROSSREF["10.1234/conf.2019.7"],
                     {**CROSSREF["10.1234/conf.2019.7"], "DOI": "10.5555/copy", "type": "posted-content", "issued": {"date-parts": [[2025]]}}]
            return json.dumps({"message": {"items": items}}).encode()
        if "api.crossref.org/works/" in url:
            doi = url.split("/works/")[1]
            if doi in CROSSREF:
                return json.dumps({"message": CROSSREF[doi]}).encode()
            raise ct.NetworkError(f"404 {url}")
        if "api.datacite.org/dois/" in url:
            doi = url.split("/dois/")[1]
            if doi in DATACITE:
                return json.dumps(DATACITE[doi]).encode()
            raise ct.NetworkError(f"404 {url}")
        if "api.github.com/repos/org/tool/releases/tags/v1.2.0" in url:
            return json.dumps({"published_at": "2026-01-05T00:00:00Z", "html_url": "https://github.com/org/tool/releases/tag/v1.2.0"}).encode()
        if "api.github.com/repos/org/tool" in url:
            return json.dumps({"name": "tool", "html_url": "https://github.com/org/tool", "owner": {"login": "org"},
                               "license": {"spdx_id": "MIT"}, "default_branch": "main"}).encode()
        if "raw.githubusercontent.com" in url:
            raise ct.NetworkError("404")
        if "huggingface.co/api/models/org/model" in url:
            return json.dumps({"sha": "abc123def4567890", "author": "org", "lastModified": "2025-03-01T00:00:00Z",
                               "tags": ["license:apache-2.0", "arxiv:1901.00001"]}).encode()
        raise ct.NetworkError(f"unexpected URL in test: {url}")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to use the network")
    monkeypatch.setattr(ct, "FETCH", refuse)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)


@pytest.fixture()
def net(monkeypatch):
    fake = FakeNet()
    monkeypatch.setattr(ct, "FETCH", fake)
    return fake


def empty_cache():
    return {"version": 1, "records": {}, "aliases": {}, "graphs": {}}


# ------------------------------------------------------------------------------------ identifiers
@pytest.mark.parametrize("text,kind,value,version", [
    ("1706.03762", "arxiv", "1706.03762", None),
    ("arXiv:1706.03762v5", "arxiv", "1706.03762", "v5"),
    ("https://arxiv.org/abs/2203.15556v1", "arxiv", "2203.15556", "v1"),
    ("https://arxiv.org/pdf/2203.15556", "arxiv", "2203.15556", None),
    ("physics/0508025", "arxiv", "physics/0508025", None),
    ("cond-mat/0212043v1", "arxiv", "cond-mat/0212043", "v1"),
    ("10.48550/arXiv.1706.03762", "arxiv", "1706.03762", None),
    ("https://doi.org/10.18653/v1/N19-1423", "doi", "10.18653/v1/n19-1423", None),
    ("doi:10.1016/S0140-6736(97)11096-0", "doi", "10.1016/s0140-6736(97)11096-0", None),
    ("title:Attention Is All You Need", "title", "Attention Is All You Need", None),
])
def test_parse_identifier(text, kind, value, version):
    p = ct.parse_identifier(text)
    assert (p["kind"], p["value"], p.get("version")) == (kind, value, version)


def test_parse_software_and_model_identifiers():
    g = ct.parse_identifier("github:vllm-project/vllm@v0.31.0")
    assert (g["kind"], g["value"], g["rev"]) == ("github", "vllm-project/vllm", "v0.31.0")
    h = ct.parse_identifier("hf-dataset:org/data@main")
    assert (h["kind"], h["value"], h["rev"]) == ("hf-dataset", "org/data", "main")
    line = ct.parse_source_line("2211.17192 | booktitle=Proc. ICML; year=2023; verified=https://x.org/a")
    assert line["overrides"] == {"booktitle": "Proc. ICML", "year": "2023", "verified": "https://x.org/a"}
    with pytest.raises(SystemExit):
        ct.parse_source_line("2211.17192 | colour=blue")


def test_name_splitting_handles_particles():
    assert ct.split_name("Aidan N. Gomez") == {"family": "Gomez", "given": "Aidan N."}
    assert ct.split_name("George van den Driessche")["family"] == "van den Driessche"
    assert ct.split_name("Diego de Las Casas")["family"] == "de Las Casas"
    assert ct.split_name("Hirsch, J. E.") == {"family": "Hirsch", "given": "J. E."}


# ------------------------------------------------------------------------------------ sources
def test_parse_arxiv_atom_versions_years_and_flags():
    recs = ct.parse_arxiv_atom(atom(list(ARXIV.values())))
    a = recs["arxiv:1901.00001"]
    assert (a["latest_version"], a["year"], a["published_doi"]) == ("v3", 2019, "10.1234/conf.2019.7")
    assert a["authors"][1]["family"] == "van der Writer"
    h = recs["arxiv:physics/0508025"]
    assert h["year"] == 2005 and h["journal_ref"].startswith("Proc.Nat.Acad.Sci.46")
    assert "withdrawn-or-retracted (arXiv comment)" in recs["arxiv:2412.99999"]["flags"]


def test_resolve_many_fetches_once_then_uses_cache(net):
    cache = empty_cache()
    ids = [ct.parse_identifier(x) for x in ("1901.00001v1", "1902.00002", "10.9999/retracted.1")]
    recs, errors = ct.resolve_many(ids, cache, offline=False, log=lambda m: None)
    assert errors == [] and len(recs) == 3
    assert recs[0]["cited_version"] == "v1"
    assert "doi:10.1234/conf.2019.7" in cache["records"]  # the published version was fetched too
    assert cache["records"]["arxiv:1902.00002"]["venue"] == "Fixture Conference"
    assert "published_year" not in cache["records"]["arxiv:1902.00002"]  # S2 years are not venue years
    assert "RETRACTED" in recs[2]["flags"]
    n = len(net.calls)
    recs2, errors2 = ct.resolve_many(ids, cache, offline=False, log=lambda m: None)
    assert len(net.calls) == n and errors2 == [] and len(recs2) == 3


def test_offline_reports_missing_and_never_fetches():
    recs, errors = ct.resolve_many([ct.parse_identifier("1901.00001")], empty_cache(), offline=True)
    assert recs == [] and "not in cache (offline)" in errors[0]


def test_unknown_arxiv_id_is_unresolved(net):
    recs, errors = ct.resolve_many([ct.parse_identifier("2401.00000")], empty_cache(), offline=False, log=lambda m: None)
    assert recs == [] and "did not resolve" in errors[0]


def test_datacite_software_record_and_malformed_names(net):
    rec = ct.resolve_doi("10.5281/zenodo.1")
    assert rec["type"] == "software" and rec["version"] == "v1.2.0" and rec["concept_doi"] == "10.5281/zenodo.0"
    assert rec["authors"][0] == {"family": "Sutawika", "given": "Lintang"}  # whole name had been put in familyName
    assert rec["authors"][1] == {"family": "Gao", "given": "Leo"}


def test_title_search_lists_lookalikes_and_prefers_original(net):
    rec = ct.resolve_title("Seeds Change Rankings")
    assert rec["id"] == "arxiv:1901.00001" and rec["match_score"] == 1.0
    assert any("10.5555/copy" in c and "posted-content" in c for c in rec["title_candidates"])


def test_github_and_hf_records(net):
    g = ct.resolve_github("org/tool", "v1.2.0")
    assert (g["type"], g["version"], g["year"], g["license"]) == ("software", "v1.2.0", 2026, "MIT")
    h = ct.resolve_hf("hf", "org/model", None)
    assert h["id"] == "hf:org/model@abc123def4567890" and h["papers"] == ["1901.00001"]
    assert h["url"].endswith("/tree/abc123def4567890")


# ------------------------------------------------------------------------------------ BibTeX
def _records(net, *ids):
    cache = empty_cache()
    recs, errors = ct.resolve_many([ct.parse_source_line(x) for x in ids], cache, offline=False, log=lambda m: None)
    assert errors == []
    return ct.with_published(recs, cache), cache


def test_preprint_and_published_version_become_one_entry(net):
    recs, _ = _records(net, "1901.00001")
    text, notes = ct.write_bib(recs, "bibtex")
    entries = ct.parse_bib(text)
    assert len(entries) == 1 and notes == ["merged doi:10.1234/conf.2019.7 into arxiv:1901.00001 (same work)"]
    e = entries[0]
    assert e["type"] == "inproceedings" and e["key"] == "author2019seeds"  # key year = first public version
    assert e["fields"]["year"] == "2020" and e["fields"]["eprint"] == "1901.00001"
    assert e["fields"]["booktitle"] == "Proceedings of the Fixture Conference"
    assert e["fields"]["pages"] == "1--9"


def test_unverified_venue_stays_a_preprint_until_overridden(net):
    recs, _ = _records(net, "1902.00002")
    e = ct.parse_bib(ct.write_bib(recs, "bibtex")[0])[0]
    assert e["type"] == "misc" and "not verified" in e["fields"]["note"]
    recs, _ = _records(net, "1902.00002 | booktitle=Proceedings of FC; year=2021; verified=https://fc.org/p")
    e = ct.parse_bib(ct.write_bib(recs, "bibtex")[0])[0]
    assert e["type"] == "inproceedings" and e["fields"]["year"] == "2021"
    assert "https://fc.org/p" in e["fields"]["note"]


def test_biblatex_style_and_software_model_entries(net):
    recs, _ = _records(net, "github:org/tool@v1.2.0", "hf:org/model", "10.5281/zenodo.1", "1902.00002")
    text, _ = ct.write_bib(recs, "biblatex")
    by = {e["key"]: e for e in ct.parse_bib(text)}
    assert by["tool2026"]["type"] == "software" and by["tool2026"]["fields"]["version"] == "v1.2.0"
    assert "urldate" in by["tool2026"]["fields"]
    model = next(e for e in by.values() if "huggingface.co" in e["fields"].get("url", ""))
    assert "revision abc123def456" in model["fields"]["howpublished"]
    assert by["sutawika2026org"]["type"] == "software" and by["sutawika2026org"]["fields"]["doi"] == "10.5281/zenodo.1"
    pre = by["author2019second"]
    assert pre["type"] == "online" and pre["fields"]["eprinttype"] == "arxiv" and pre["fields"]["eprintclass"] == "cs.LG"


def test_key_collisions_get_suffixes():
    recs = [{"id": f"arxiv:x{i}", "kind": "arxiv", "title": "Scaling things", "authors": [{"family": "Lee", "given": "A"}],
             "year": 2020, "arxiv": f"2001.0000{i}"} for i in (1, 2)]
    recs[1]["title"] = "Scaling other things"
    text, _ = ct.write_bib(recs, "bibtex")
    assert [e["key"] for e in ct.parse_bib(text)] == ["lee2020scalinga", "lee2020scalingb"]


def test_parse_bib_nested_braces_and_identifiers():
    text = ('@inproceedings{k1, title = {{BERT}: Pre-training}, author = "Devlin, J.", year = 2019,\n'
            '  eprint = {1810.04805}, archivePrefix = {arXiv}, doi = {10.18653/v1/n19-1423}}\n'
            '@misc{k2, title={A model}, url={https://huggingface.co/org/model/tree/abc}}\n@comment{ignored}\n')
    es = ct.parse_bib(text)
    assert [e["key"] for e in es] == ["k1", "k2"]
    assert es[0]["fields"]["title"] == "{BERT}: Pre-training" and es[0]["fields"]["year"] == "2019"
    kinds = [i["kind"] for i in ct.bib_identifiers(es[0])]
    assert kinds == ["arxiv", "doi"]
    assert ct.bib_identifiers(es[1])[0] == {"kind": "hf", "value": "org/model", "rev": "abc",
                                             "raw": "https://huggingface.co/org/model/tree/abc"}


# ------------------------------------------------------------------------------------ audit
DRAFT = """# Draft

Seeds matter [@author2019seeds; @ghost2023]. See https://arxiv.org/abs/1901.00001v1 and
arXiv:1901.00001v3, and the arXiv DOI 10.48550/arXiv.1901.00001, and the published DOI 10.1234/conf.2019.7.
A retracted study: https://doi.org/10.9999/retracted.1. The explainer: ../paper/explainers/x_1902.00002.md.
Email me at someone@example.org.

```bash
echo [@notacitation] arXiv:2401.00000
```
"""

BIB = """@inproceedings{author2019seeds, title={Seeds Change Rankings}, author={Author, Ann}, year={2020},
  booktitle={Proc}, eprint={1901.00001}, archivePrefix={arXiv}}
@misc{invented2023, title={Learning Rates Are All You Need for Small Transformers}, author={Smith, J.},
  year={2023}, eprint={1902.00002}, archivePrefix={arXiv}}
@misc{nohandle, title={Something}, author={Nobody}, year={2020}}
"""


def test_find_citations_markdown_and_latex():
    c = ct.find_citations(DRAFT, ".md")
    assert [k for k, _ in c["keys"]] == ["author2019seeds", "ghost2023"]  # code fence and email ignored
    raw = [i["raw"] for i, _ in c["ids"]]
    assert "https://arxiv.org/abs/1901.00001v1"[8:] in raw[0] and not any("2401.00000" in r for r in raw)
    tex = ct.find_citations("As shown~\\citep[p.~3]{a,b} and \\citet{c}. % \\cite{commented}\n", ".tex")
    assert [k for k, _ in tex["keys"]] == ["a", "b", "c"]


def test_audit_reports_every_defect_class(net, tmp_path):
    d = tmp_path / "draft.md"
    d.write_text(DRAFT)
    b = tmp_path / "refs.bib"
    b.write_text(BIB)
    cache = empty_cache()
    rep = ct.audit([d], cache, [b], offline=False, log=lambda m: None)
    joined = {k: "\n".join(v) for k, v in rep.items() if isinstance(v, list)}
    assert "`ghost2023` is not in refs.bib" in joined["unresolved"]
    assert "nohandle" in joined["unresolved"]
    assert "cites `1901.00001v1`; latest is v3" in joined["drift"]
    assert "cited as v1, v3 in the same document" in joined["drift"]
    assert "preprint and published version" in joined["duplicates"]
    assert "as an arXiv id and as its arXiv DOI" in joined["duplicates"]
    assert "invented2023" in joined["mismatch"]  # real identifier, wrong paper: the hallucination signature
    assert "RETRACTED" in joined["retracted"]
    assert rep["unused"] == ["invented2023", "nohandle"]
    md = ct.render_audit(rep, offline=False)
    assert md.startswith("# Citation audit") and "| unresolved |" in md


def test_audit_out_under_reference_is_refused(tmp_path, monkeypatch):
    d = tmp_path / "draft.md"
    d.write_text("No citations here.\n")
    with pytest.raises(SystemExit) as err:
        ct.main(["--root", str(tmp_path), "--offline", "audit", str(d), "--out", "runs/research/reference/phd/part5/x.md"])
    assert "refusing to write under runs/" in str(err.value)
    assert not (tmp_path / "runs/research/reference/phd/part5/x.md").exists()


def test_audit_default_output_goes_to_reader_dir(tmp_path):
    d = tmp_path / "draft.md"
    d.write_text("Nothing to cite.\n")
    assert ct.main(["--root", str(tmp_path), "--offline", "audit", str(d)]) == 0
    assert (tmp_path / "work/phd/cite_audit.md").exists()


# ------------------------------------------------------------------------------------ graph
def write_library(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rows = [("alpha_1409.0001", 2014, ["beta_1706.0002.md"]), ("beta_1706.0002", 2017, ["alpha_1409.0001.md"]),
            ("gamma_1906.0003", 2019, ["beta_1706.0002.md", "alpha_1409.0001.md"])]
    for slug, year, links in rows:
        (directory / f"{slug}.md").write_text(
            f"# {slug.split('_')[0].title()} paper\n**Ann Author, {year}** · arXiv {slug.split('_')[1]} · "
            f"`paper/01_foundations/{slug}.pdf`\n**Read this when you reach:** Chapter 05 · **Difficulty:** 2\n\n"
            "## The problem\n\nattention words here\n\n## What came after\n\n" + " ".join(f"[x]({t})" for t in links) + "\n")
    return directory


def test_graph_local_fallback(tmp_path):
    lib = write_library(tmp_path / "explainers")
    g = ct.local_graph("1706.0002", lib)
    assert [e["slug"] for e in g["out_links"]] == ["alpha_1409.0001"]
    assert sorted(e["slug"] for e in g["in_links"]) == ["alpha_1409.0001", "gamma_1906.0003"]
    assert ct.main(["--root", str(tmp_path), "graph", "1706.0002", "--local", "--explainers", str(lib)]) == 0
    assert "explainer links, not citations" in (tmp_path / "work/phd/cite_graph.md").read_text()


def test_library_citation_check(net, tmp_path):
    lib = write_library(tmp_path / "explainers")
    res = ct.library_citations(lib)
    s = ct.summarise_library(res)
    # only beta's reference list exists (it cites alpha); alpha and gamma have none in the fake index
    assert s["papers_with_reference_lists"] == 1
    assert s["backward"] == {"edges": 1, "cited": 1, "share": 1.0, "wilson95": [0.2065, 1.0]}
    assert s["real_citation_pairs"] == 1 and s["real_pairs_with_explainer_link"] == 1


def test_wilson_interval_known_values():
    lo, hi = ct.wilson(112, 140)
    assert (round(lo, 4), round(hi, 4)) == (0.7261, 0.8578)
    assert ct.wilson(0, 0) == (0.0, 1.0)


# ------------------------------------------------------------------------------------ the done-when
def reader_root(tmp_path: Path) -> Path:
    """A fresh clone: the reference directory exists, the reader directory does not."""
    (tmp_path / "runs/research/reference/phd/part5").mkdir(parents=True)
    for name in ("references.bib", "related_work.md"):
        shutil.copy(REF / name, tmp_path / "runs/research/reference/phd/part5" / name)
    return tmp_path


def simulate_reader(root: Path, n: int = 16) -> None:
    d = root / "work/phd"
    d.mkdir(parents=True, exist_ok=True)
    cache = empty_cache()
    bib = []
    for i in range(n):
        aid = f"2101.{10000 + i}"
        title = f"Study number {i} of evaluation variance in small models"
        cache["records"][f"arxiv:{aid}"] = {"id": f"arxiv:{aid}", "kind": "arxiv", "title": title,
                                            "authors": [{"family": f"Writer{i}", "given": "A"}], "year": 2021, "arxiv": aid}
        bib.append(f"@misc{{w{i}, title={{{title}}}, author={{Writer{i}, A}}, year={{2021}}, eprint={{{aid}}}, archivePrefix={{arXiv}}}}\n")
    (d / "cite_cache.json").write_text(json.dumps(cache))
    (d / "references.bib").write_text("".join(bib))
    para = ("My own paragraph about how evaluation choices change which local model looks better, and why "
            "the measured differences need their own error bars before any ranking is believed by me or anyone, "
            "including the people who will reuse my numbers when they choose a model for their own work. ")
    text = "# Related work\n\n" + "\n\n".join(
        para + " ".join(f"[@w{j}]" for j in range(k * 3, k * 3 + 3)) for k in range(3)) + "\n"
    (d / "related_work.md").write_text(text)


def test_done_when_fails_on_fresh_clone(tmp_path):
    root = reader_root(tmp_path)
    fails = ct.check(root)
    assert len(fails) == 3 and all(f.startswith("missing") for f in fails)
    assert ct.main(["--root", str(root), "check"]) == 1


def test_done_when_passes_after_reader_work(tmp_path, capsys):
    root = reader_root(tmp_path)
    simulate_reader(root)
    assert ct.check(root) == []
    assert ct.main(["--root", str(root), "check"]) == 0
    out = capsys.readouterr().out
    assert "PASS  references.bib: 16 entries" in out and "9 distinct citations" in out


def test_done_when_catches_each_shortcut(tmp_path):
    root = reader_root(tmp_path)
    simulate_reader(root, n=14)
    assert any("need >= 15" in f for f in ct.check(root))
    simulate_reader(root)
    d = root / "work/phd"
    bib = d / "references.bib"
    bib.write_text(bib.read_text() + "@misc{made_up, title={A Paper I Remember}, author={X, Y}, year={2024}}\n")
    assert any("made_up" in f and "no eprint" in f for f in ct.check(root))
    bib.write_text(bib.read_text().replace("Study number 3 of", "A completely different title for"))
    assert any("title does not match" in f for f in ct.check(root))
    simulate_reader(root)
    rw = d / "related_work.md"
    rw.write_text(rw.read_text() + "\nAnd [@missing_key] too.\n")
    assert any("missing_key" in f for f in ct.check(root))
    rw.write_text("# Related work\n\n{{FILL: paragraph}}\n")
    fails = ct.check(root)
    assert any("placeholder" in f for f in fails) and any("prose paragraphs" in f for f in fails)


def test_copy_of_reference_is_refused(tmp_path):
    root = reader_root(tmp_path)
    simulate_reader(root)
    shutil.copy(REF / "related_work.md", root / "work/phd/related_work.md")
    shutil.copy(REF / "references.bib", root / "work/phd/references.bib")
    fails = ct.check(root)
    assert any("identical to the author's reference" in f for f in fails)
    assert any("copy the author's" in f for f in fails)


def test_author_reference_is_complete(tmp_path):
    """The reference bib, cache and draft satisfy the check when placed in a reader directory."""
    d = tmp_path / "work/phd"
    d.mkdir(parents=True)
    for name in ("references.bib", "related_work.md", "cite_cache.json"):
        shutil.copy(REF / name, d / name)
    assert ct.check(tmp_path) == []
    entries = ct.parse_bib((REF / "references.bib").read_text())
    assert len(entries) >= 15
    assert {"software", "misc"} & {e["type"] for e in entries if "github.com" in e["fields"].get("url", "")}


def test_reference_bib_is_reproducible_offline(tmp_path):
    """Regenerating the bib from the reference sources.txt and cache, offline, gives the same entries."""
    d = tmp_path / "work/phd"
    d.mkdir(parents=True)
    shutil.copy(REF / "cite_cache.json", d / "cite_cache.json")
    shutil.copy(REF / "sources.txt", d / "sources.txt")
    assert ct.main(["--root", str(tmp_path), "--offline", "bib"]) == 0
    strip = lambda t: re.sub(r"^% Generated.*\n", "", t, flags=re.M)  # noqa: E731 - header carries the date
    assert strip((d / "references.bib").read_text()) == strip((REF / "references.bib").read_text())


# ------------------------------------------------------------------------------------ templates and chapter
def test_templates_have_placeholders_and_the_audit_checklist_covers_the_tool():
    rw = (HERE / "templates/related_work.md").read_text()
    assert "{{FILL" in rw
    assert len(ct.paragraphs(rw)) < 3  # the raw template cannot pass the check
    cl = (HERE / "templates/citation_audit_checklist.md").read_text()
    for word in ("unresolved", "version", "duplicate", "retract", "software", "access"):
        assert word in cl.lower()


@pytest.mark.skipif(not CHAPTER.exists(), reason="chapter not written yet")
def test_chapter_contract():
    text = CHAPTER.read_text()
    for block in ("### 🧠 Think", "### 🔬 Do", "### 🛠 Build", "### 🗣 Speak", "### 📓 Act"):
        assert text.count(block) == 1, block
    sections = re.split(r"\n## (?=P5\.\d+ )", text)[1:]
    assert sections
    for section in sections:
        opening = section.split("\n\n", 2)[1]
        assert opening.startswith("> **Mental model**"), section.splitlines()[0]
    # Count the questions in the Check-yourself section only: a later section
    # (## Sources) has its own numbered list.
    check = re.split(r"^## ", text.split("## ✅ Check yourself", 1)[1], flags=re.M)[0]
    assert len(re.findall(r"^\d+\. ", check, flags=re.M)) == 8
    assert "## Sources" in text and "**Primary sources**" in text.split("## Sources", 1)[1]
    assert text.rstrip().endswith("Next: [Chapter 64: AI research as science →](64_ai_research_as_science.md)")
    for target in re.findall(r"\]\((?!https?://|#)([^)#\s]+)", text):
        assert (CHAPTER.parent / target).resolve().exists(), target
    for stale in ("the owner", "this assignment", "executor", "concurrently", "another agent"):
        assert stale not in text.lower(), stale
