r"""PMC RAG | Step 6 | Local FastAPI service for PostgreSQL.

Keep this file beside postgres_db.py. With the virtual environment active:
    python .\pmc_api.py
    python .\pmc_api.py --port 8001    (if port 8000 is occupied)

Open /api/health for table counts and /docs to try the endpoints.
Only public research data is read. No LLM, chat storage or external API calls.
For local development only. Use a dedicated restricted account before deployment.
"""
import argparse
import getpass
import re
import sys
import warnings

import psycopg
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, RedirectResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from postgres_db import local_settings


# 1. Startup and health checks read live database counts.
COUNTS = """
    SELECT current_database() AS database,
           (SELECT count(*) FROM public.articles) AS articles,
           (SELECT count(*) FROM public.passages) AS passages,
           (SELECT count(*) FROM public.qa_pairs) AS qa_pairs,
           (SELECT count(*) FROM public.dialogues) AS dialogues
"""

# 2. Research search uses the text index created by pmc_rag.sql.
# Bound query parameters keep questions and identifiers separate from SQL.
SEARCH = """
    WITH terms AS (SELECT plainto_tsquery('english', %s) AS query)
    SELECT p.id, p.pmcid, p.section, p.text, a.title, a.year, a.journal,
           a.pmc_url AS url, a.doi, a.article_license_url AS license,
           ts_rank_cd(to_tsvector('english', p.text), t.query, 32) AS score
    FROM public.passages AS p
    JOIN public.articles AS a ON a.pmcid = p.pmcid
    CROSS JOIN terms AS t
    WHERE to_tsvector('english', p.text) @@ t.query
      AND (%s::text IS NULL OR p.pmcid = %s)
    ORDER BY score DESC, p.id
    LIMIT %s
"""

ARTICLE_ID = re.compile(r"PMC[0-9]{1,14}", re.I)
PASSAGE_ID = re.compile(r"(PMC[0-9]{1,14})-[pP]([0-9]{1,9})", re.I)
FILLERS = frozenset(
    "a an the did how study trial compare compared versus for with of in to was were "
    "does do what effect on outcome this that about between is are please tell me "
    "find show results report reported affect impact research articles".split()
)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    pmcid: str | None = Field(default=None, max_length=17)
    limit: int = Field(default=5, ge=1, le=20)


def article_id(raw):
    if not ARTICLE_ID.fullmatch(raw):
        raise HTTPException(422, "Use a PMCID such as PMC4737200.")
    return raw.upper()


def keywords(question):
    # Drop common question words, leaving English terms for PostgreSQL to stem.
    words = re.findall(r"[^\W_]+", question.casefold())
    terms = list(dict.fromkeys(word for word in words if word not in FILLERS))
    if not terms:
        raise HTTPException(422, "Enter research keywords such as barefoot walking speed.")
    return " ".join(terms)


# 3. One local read-only database connection is shared for this small demo.
# Psycopg serializes calls on that connection. Each request gets its own cursor.
def create_app(db):
    app = FastAPI(
        title="PMC Research API",
        description="Read articles and find source paragraphs in the imported PostgreSQL dataset.",
        version="1.0",
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(psycopg.Error)
    async def database_error(request, exc):
        return JSONResponse(status_code=503, content={
            "detail": "Database unavailable. Check PostgreSQL and restart pmc_api.py."
        })

    def one(sql, args=()):
        with db.cursor() as cur:
            row = cur.execute(sql, args).fetchone()
        if row is None:
            raise HTTPException(404, "No matching record in this collection.")
        return row

    def many(sql, args):
        with db.cursor() as cur:
            return cur.execute(sql, args).fetchall()

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/api/health")

    @app.get("/api/health", tags=["Database"])
    def health():
        """Check the current PostgreSQL connection and report live row counts."""
        return {"status": "ok", **one(COUNTS)}

    @app.get("/api/articles", tags=["Articles"])
    def articles(limit: int = Query(10, ge=1, le=50), offset: int = Query(0, ge=0, le=1000000)):
        """List articles in a consistent order, one page at a time."""
        return many("""
            SELECT pmcid, title, journal, year, doi, pmc_url
            FROM public.articles ORDER BY pmcid LIMIT %s OFFSET %s
        """, (limit, offset))

    @app.get("/api/articles/{pmcid}", tags=["Articles"])
    def article(pmcid: str):
        """Show article sources and passage IDs. Try PMC4737200."""
        aid = article_id(pmcid)
        details = one("""
            SELECT pmcid, title, authors, journal, year, doi, pmid, pmc_url,
                   article_license_url, article_xml_url, source_prompts_url, source_labels_url
            FROM public.articles WHERE pmcid = %s
        """, (aid,))
        details["passages"] = many("""
            SELECT id, section FROM public.passages WHERE pmcid = %s
            ORDER BY length(id), id
        """, (aid,))
        return details

    @app.get("/api/passages/{passage_id}", tags=["Articles"])
    def passage(passage_id: str):
        """Read a single original paragraph and its citation. Try PMC4737200-p22."""
        match = PASSAGE_ID.fullmatch(passage_id)
        if not match:
            raise HTTPException(422, "Use a passage ID such as PMC4737200-p22.")
        pid = match[1].upper() + "-p" + match[2]
        return one("""
            SELECT p.id, p.pmcid, p.section, p.text, a.title, a.year, a.authors, a.journal,
                   a.pmc_url AS url, a.doi, a.article_license_url AS license
            FROM public.passages AS p
            JOIN public.articles AS a ON p.pmcid = a.pmcid
            WHERE p.id = %s
        """, (pid,))

    def search_rows(question, pmcid, limit):
        target = article_id(pmcid) if pmcid else None
        terms = keywords(question)
        hits = many(SEARCH, (terms, target, target, limit))
        return {"count": len(hits), "hits": hits,
                "message": "" if hits else "No matching passages. Try fewer English keywords."}

    @app.get("/api/search", tags=["Search"])
    def search(q: str = Query("barefoot walking speed", min_length=1, max_length=500),
               pmcid: str | None = Query(None, max_length=17),
               limit: int = Query(5, ge=1, le=20)):
        """Find passages containing all searchable terms. Optionally filter by PMCID."""
        return search_rows(q, pmcid, limit)

    @app.post("/api/search", tags=["Search"])
    def search_from_app(request: SearchRequest):
        """Use a JSON request from a future chatbot interface."""
        return search_rows(request.question, request.pmcid, request.limit)

    @app.get("/api/qa/{example_id}", tags=["Evaluation"])
    def example(example_id: str):
        """Inspect a saved evaluation example with its evidence. Try EI-1686."""
        if not re.fullmatch(r"EI-[0-9]{1,12}", example_id, re.I):
            raise HTTPException(422, "Use an example ID such as EI-1686.")
        row = one("""
            SELECT q.id, q.question, q.answer AS saved_answer, q.evidence_passage_id,
                   p.text AS evidence, p.pmcid, a.pmc_url
            FROM public.qa_pairs AS q
            JOIN public.passages AS p ON p.id = q.evidence_passage_id AND p.pmcid = q.pmcid
            JOIN public.articles AS a ON a.pmcid = p.pmcid
            WHERE q.id = %s
        """, (example_id.upper(),))
        return {"type": "saved_evaluation_example", **row}

    return app


# 4. Start from the VS Code terminal. Credentials stay out of files and URLs.
def connect_local():
    settings = local_settings()
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        password = getpass.getpass(f"PostgreSQL password for {settings['user']} (hidden): ")
    if not password:
        raise ValueError("Password was empty. Run the command again.")
    return psycopg.connect(
        **settings, password=password, autocommit=True, connect_timeout=6,
        row_factory=dict_row, application_name="pmc_local_api",
        options="-c default_transaction_read_only=on -c statement_timeout=6000",
    )


def main():
    parser = argparse.ArgumentParser(description="Run the local PMC Research API.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535.")
    with connect_local() as db:
        with db.cursor() as cur:
            stats = cur.execute(COUNTS).fetchone()
        print(f"Connected to {stats['database']} | {stats['articles']} articles | "
              f"{stats['passages']} passages", flush=True)
        address = f"http://127.0.0.1:{args.port}"
        print(f"Database check: {address}/api/health")
        print(f"API documentation: {address}/docs")
        print("Keep this terminal open. Press Ctrl+C to stop.", flush=True)
        uvicorn.run(create_app(db), host="127.0.0.1", port=args.port,
                    proxy_headers=False, access_log=False)


if __name__ == "__main__":
    try:
        main()
    except (getpass.GetPassWarning, EOFError, KeyboardInterrupt):
        sys.exit("Stopped. Use the VS Code terminal to enter the password privately.")
    except psycopg.errors.UndefinedTable:
        sys.exit("Missing tables. Check that the pmc_rag.sql import completed.")
    except psycopg.errors.InsufficientPrivilege:
        sys.exit("The database account needs permission to read the project tables.")
    except psycopg.OperationalError:
        sys.exit("Cannot connect. Check the PostgreSQL service, password and port.")
    except psycopg.Error as error:
        sys.exit(f"PostgreSQL error. SQLSTATE: {error.sqlstate or 'unknown'}")
    except (ValueError, OSError) as error:
        sys.exit(f"Setup error: {error}")
