r"""PMC RAG | Step 5.4 | PostgreSQL connection check.

Place this file next to pmc_rag.sql and run: python .\postgres_db.py
Requires psycopg[binary] and python-dotenv. No database rows are changed.
"""
import getpass
import sys
import warnings
from pathlib import Path

import psycopg
from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().with_name(".env")
DEFAULTS = {
    "PMC_DB_HOST": "localhost",
    "PMC_DB_PORT": "5432",
    "PMC_DB_NAME": "pmc_rag",
    "PMC_DB_USER": "postgres",
}
EXPECTED = (345, 3542, 961, 801)
COUNT_SQL = """
    SELECT current_database(),
           (SELECT count(*) FROM public.articles),
           (SELECT count(*) FROM public.passages),
           (SELECT count(*) FROM public.qa_pairs),
           (SELECT count(*) FROM public.dialogues)
"""


def local_settings():
    """Create non-secret settings on first use. Never overwrite an existing .env."""
    try:
        with ENV_FILE.open("x", encoding="utf-8") as file:
            file.write("# Local PostgreSQL connection. The test asks for your password.\n")
            for name, value in DEFAULTS.items():
                file.write(f"{name}={value}\n")
        print("Created .env with local connection settings only.")
    except FileExistsError:
        pass

    values = dotenv_values(ENV_FILE, encoding="utf-8-sig", interpolate=False)
    cfg = {key: values.get(key) or value for key, value in DEFAULTS.items()}
    if cfg["PMC_DB_HOST"] not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("This test is for your local PostgreSQL server. Check PMC_DB_HOST.")
    port = cfg["PMC_DB_PORT"]
    if not port.isdecimal() or len(port) > 5 or not 1 <= int(port) <= 65535:
        raise ValueError("Check PMC_DB_PORT in .env. The default is 5432.")
    if cfg["PMC_DB_NAME"] != "pmc_rag":
        raise ValueError("Set PMC_DB_NAME to pmc_rag for this test.")
    return dict(host=cfg["PMC_DB_HOST"], port=int(port),
                dbname=cfg["PMC_DB_NAME"], user=cfg["PMC_DB_USER"])


def read_counts(settings, password):
    """Connect, run one read-only query and close the connection."""
    with psycopg.connect(**settings, password=password, connect_timeout=6,
                         application_name="pmc_rag_check") as conn:
        conn.read_only = True
        return conn.execute(COUNT_SQL).fetchone()


def main():
    settings = local_settings()
    print(f"Checking {settings['dbname']} on {settings['host']}:{settings['port']}")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        password = getpass.getpass(f"PostgreSQL password for {settings['user']} (hidden): ")
    if not password:
        raise ValueError("Password was empty. Run the command again.")
    database, *counts = read_counts(settings, password)
    print(f"Connected to {database}")
    for table, count in zip(("articles", "passages", "qa_pairs", "dialogues"), counts):
        print(f"{table}: {count}")
    if tuple(counts) != EXPECTED:
        print("Connected, but counts differ from the original Phase 1 import.")
        return 2
    print("Connection and dataset counts: OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (getpass.GetPassWarning, EOFError, KeyboardInterrupt):
        sys.exit("Check cancelled. Run in the VS Code terminal for hidden password entry.")
    except psycopg.errors.UndefinedTable:
        sys.exit("Connected, but a project table is missing. Check the pmc_rag.sql import.")
    except psycopg.errors.InsufficientPrivilege:
        sys.exit("The database user needs permission to read the project tables.")
    except psycopg.OperationalError:
        sys.exit("Login failed or server unavailable. Check the password, server and port.")
    except psycopg.Error as error:
        sys.exit(f"PostgreSQL error. SQLSTATE: {error.sqlstate or 'unknown'}")
    except (OSError, ValueError) as error:
        sys.exit(f"Setup error: {error}")
