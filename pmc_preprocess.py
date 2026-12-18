"""Rebuild Evidence Desk's passage file from the project's original XML.

Put beside pmc_phase1.py, PMC_RAG_Raw_Sources and PMC_RAG_Ready_data.
Run: python pmc_preprocess.py
Optional read-only database comparison: python pmc_preprocess.py --check-db
Unit tests: python -m unittest -v pmc_preprocess

AI assistance: script and tests generated with OpenAI ChatGPT. Retain the
prompt and response, check the results and document your own contributions.
Source: https://github.com/jayded/evidence-inference (Evidence Inference).
Each XML file's origin, author attribution and licence are in source_manifest.csv.
This script targets the supplied JATS snapshot, not arbitrary XML downloads.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
QA = "PMC_Question_Answers_5MB.jsonl"
DIALOGUES = "PMC_Dialogues_5MB.jsonl"
PASSAGES = "PMC_Passages.jsonl"
# These containers need their own extraction rules. We use narrative prose only.
SKIP = {"fig", "fig-group", "table-wrap", "table-wrap-group", "supplementary-material",
        "ref-list", "boxed-text", "fn-group", "app", "graphic", "inline-graphic",
        "media", "disp-formula", "tex-math"}


def find_file(root, folder, name):
    """Allow an extra folder level from Windows ZIP extraction."""
    matches = [f for top in root.iterdir() if top.name.casefold() == folder.casefold()
               and top.is_dir() for f in top.rglob(name) if f.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} in {root / folder}. Found {len(matches)}.")
    return matches[0]


def clean(node):
    """Retain inline formatting text, numbers, punctuation, case and symbols."""
    if node is None:
        return ""
    return " ".join("".join(node.itertext()).split())


def walk(node, section):
    if node is None or node.tag in SKIP:
        return
    if node.tag == "sec":
        section = clean(node.find("title")) or section
    if node.tag == "p" and not any(child.tag in SKIP for child in node.iter()):
        yield section, clean(node)
        return
    for child in node:
        yield from walk(child, section)


def transform(article):
    """Remove blanks and exact repetitions within one article and section."""
    seen, rows = set(), []
    counts = dict(candidates=0, empty=0, duplicates=0)
    regions = [(article.find("./front/article-meta/abstract"), "Abstract"),
               (article.find("./body"), "Body")]
    for region, heading in regions:
        for section, text in walk(region, heading):
            counts["candidates"] += 1
            if not text:
                counts["empty"] += 1
            elif (section, text) in seen:
                counts["duplicates"] += 1
            else:
                seen.add((section, text))
                rows.append((section, text))
    return rows, counts


def read_article(folder, ref):
    pmc = ref["pmcid"]
    path = (folder / ref["local_xml"]).resolve()
    if (not re.fullmatch(r"PMC[0-9]+", pmc) or path.name != pmc + ".nxml"
            or not path.is_relative_to(folder.resolve())):
        raise ValueError(f"Invalid XML path for {pmc}.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"{pmc} failed SHA-256 verification. Check the original ZIP.")
    article = ET.fromstring(data)
    ids = {clean(n).upper().removeprefix("PMC")
           for n in article.findall("./front/article-meta/article-id")
           if n.get("pub-id-type") in {"pmc", "pmcid"}}
    title = clean(article.find("./front/article-meta/title-group/article-title"))
    if pmc[3:] not in ids or not title or title != ref["title"]:
        raise ValueError(f"Article ID or title mismatch for {pmc}.")
    return article, title


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def selection(ready):
    """Use the context lists to preserve the original selection and passage IDs.

    The text for the output will come from XML. Questions, answers and study
    labels do not go into the search corpus.
    """
    lookup, by_id = {}, {}
    for filename in (QA, DIALOGUES):
        for row in read_jsonl(ready / filename):
            pmc = row["source"]["pmcid"]
            for item in row["passages"]:
                key = (pmc, item["section"], item["text"])
                pid = item["id"]
                if (not re.fullmatch(re.escape(pmc) + r"-p[0-9]+", pid)
                        or lookup.setdefault(key, pid) != pid or by_id.setdefault(pid, key) != key):
                    raise ValueError(f"Inconsistent source passage ID: {pid}")
    return lookup


def process(root):
    manifest = find_file(root, "PMC_RAG_Raw_Sources", "source_manifest.csv")
    ready = find_file(root, "PMC_RAG_Ready_data", PASSAGES).parent
    wanted = selection(ready)
    report = dict(articles=0, candidates=0, empty=0, duplicates=0)
    articles, all_rows, selected = set(), [], []
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        for ref in csv.DictReader(file):
            pmc = ref["pmcid"]
            if pmc in articles:
                raise ValueError(f"Duplicate article in manifest: {pmc}")
            article, title = read_article(manifest.parent, ref)
            articles.add(pmc)
            rows, counts = transform(article)
            for k, n in counts.items():
                report[k] += n
            for section, text in rows:
                pid = wanted.get((pmc, section, text))
                base = dict(pmcid=pmc, title=title, section=section, text=text,
                            url=ref["pmc_url"], license=ref["article_license_url"])
                all_rows.append(dict(**base, authors=ref["authors"], xml_url=ref["article_xml_url"],
                                     word_count=len(text.split()), passage_id=pid))
                if pid:
                    selected.append(dict(id=pid, **base))

    selected.sort(key=lambda row: row["id"])
    expected = sorted(read_jsonl(ready / PASSAGES), key=lambda row: row["id"])
    if not articles or not selected or len(selected) != len(wanted) or selected != expected:
        raise ValueError(f"Passage check failed. XML matched {len(selected)} of {len(wanted)} "
                         f"context IDs. The reference file has {len(expected)} records. "
                         "Use the same versions of both datasets.")
    report.update(articles=len(articles), clean_paragraphs=len(all_rows),
                  selected_passages=len(selected), other_clean_paragraphs=len(all_rows)-len(selected),
                  reference_match=True, database_match=None)
    return all_rows, selected, report


def check_db(rows):
    """Check all four columns in public.passages, with no writes to PostgreSQL."""
    import getpass
    import psycopg
    from postgres_db import local_settings
    try:
        with psycopg.connect(**local_settings(), connect_timeout=6,
                             password=getpass.getpass("PostgreSQL password (hidden): "),
                             options="-c default_transaction_read_only=on -c statement_timeout=15000") as db:
            actual = db.execute("SELECT id, pmcid, section, text FROM public.passages").fetchall()
    except psycopg.Error as error:
        raise ValueError("Check PostgreSQL, the connection settings and your password.") from error
    expected = [(p["id"], p["pmcid"], p["section"], p["text"]) for p in rows]
    if sorted(actual) != sorted(expected):
        raise ValueError(f"Database differs from the extraction ({len(actual)} vs {len(rows)} rows). "
                         "No database changes made.")


def save(folder, all_rows, selected, report):
    folder.mkdir(parents=True, exist_ok=True)
    # Prepare a complete run before replacing earlier generated output files.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        for name, rows in [("clean_paragraphs.jsonl", all_rows), (PASSAGES, selected)]:
            with (stage / name).open("w", encoding="utf-8", newline="\n") as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        report["passages_sha256"] = hashlib.sha256((stage / PASSAGES).read_bytes()).hexdigest()
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in ("clean_paragraphs.jsonl", PASSAGES, "report.json"):
            (stage / name).replace(folder / name)


class PreprocessTests(unittest.TestCase):
    def test_inline_text(self):
        node = ET.fromstring("<p>  Speed\n was <italic>0.04</italic>   m/s. </p>")
        self.assertEqual(clean(node), "Speed was 0.04 m/s.")

    def test_no_loss_of_symbols(self):
        self.assertEqual(clean(ET.fromstring("<p>n ≥ 25, p &lt; 0.05</p>")), "n ≥ 25, p < 0.05")

    def test_blanks_and_repeated_whitespace(self):
        root = ET.fromstring("<article><body><p>  </p><p>A B</p><p>A   B</p></body></article>")
        rows, counts = transform(root)
        self.assertEqual(rows, [("Body", "A B")])
        self.assertEqual(counts, {"candidates": 3, "empty": 1, "duplicates": 1})

    def test_distinct_sections_and_exclusions(self):
        root = ET.fromstring("<article><front><article-meta><abstract><p>A</p></abstract>"
                             "</article-meta></front><body><sec><title>Results</title><p>A</p>"
                             "<fig><caption><p>Skip</p></caption></fig></sec></body>"
                             "<back><p>Skip</p></back></article>")
        self.assertEqual(transform(root)[0], [("Abstract", "A"), ("Results", "A")])

    def test_wrong_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "PMC1.nxml").write_bytes(b"<article/>")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_article(Path(tmp), dict(pmcid="PMC1", local_xml="PMC1.nxml", sha256="wrong"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process the PMC project XML and check the corpus.")
    parser.add_argument("--check-db", action="store_true", help="Also compare to local PostgreSQL.")
    args = parser.parse_args()
    try:
        paragraphs, corpus, summary = process(ROOT)
        if args.check_db:
            check_db(corpus)
            summary["database_match"] = True
        output = ROOT / "phase2_output" / "preprocessing"
        save(output, paragraphs, corpus, summary)
        print("Verified XML articles:", summary["articles"])
        print("Blank paragraphs removed:", summary["empty"])
        print("Duplicate paragraphs removed:", summary["duplicates"])
        print("Clean paragraphs:", len(paragraphs))
        print("Matched search passages:", len(corpus))
        print("Reference file: MATCH")
        print("PostgreSQL:", "MATCH" if args.check_db else "not checked (optional --check-db)")
        print("Output:", output)
    except (OSError, ValueError, ImportError, KeyError, ET.ParseError, EOFError) as error:
        parser.exit(1, f"Could not finish: {error}\n")
