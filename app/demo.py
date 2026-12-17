"""Local synthetic reports only. Run from the repository root with python -m app.demo."""

import argparse
import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pgserver
import psycopg
from huggingface_hub.constants import HF_HUB_CACHE

from alembic import command
from alembic.config import Config
from app.core.config import AppEnvironment, get_settings
from app.run import main as serve


def _start_database(db: Path) -> pgserver.PostgresServer:
    # After an unclean stop (window closed), crash recovery can outlast pgserver's 10 s
    # pg_ctl timeout; PostgreSQL keeps starting in the background, so retry until it answers.
    for attempt in range(12):
        try:
            server = pgserver.get_server(str(db), cleanup_mode="stop")
            break
        except (subprocess.TimeoutExpired, AssertionError):
            # Timeout, or pgserver asserting "ready" while recovery is still running. It caches
            # the half-started instance; drop it so the retry re-reads the server's state.
            pgserver.PostgresServer._instances.pop(db.resolve(), None)
            if attempt == 11:
                raise
            print("Database is still recovering; retrying in 5 seconds...", flush=True)
            time.sleep(5)
    # A server found mid-recovery refuses connections until it is ready.
    for _ in range(120):
        try:
            psycopg.connect(server.get_uri()).close()
            return server
        except psycopg.OperationalError:
            time.sleep(1)
    raise RuntimeError("The embedded database did not become ready; see .cache/document-demo.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external-ai",
        action="store_true",
        help="Allow privacy-approved external reasoning for synthetic reports",
    )
    external = parser.parse_args().external_ai
    if get_settings().app_env != AppEnvironment.DEVELOPMENT:
        raise RuntimeError("The synthetic demo requires a development environment.")
    root = Path(".cache/document-demo").resolve()
    db = root / "postgres"
    db.mkdir(parents=True, exist_ok=True)
    server = _start_database(db)
    try:
        uri = server.get_uri()
        os.environ.update(
            DATABASE_URL=uri.replace("postgresql://", "postgresql+psycopg://", 1),
            DOCUMENT_STORAGE_DIRECTORY=str(root / "uploads"),
            EMBEDDING_MODEL_DIRECTORY=str(HF_HUB_CACHE),
            PRIVACY_LOCAL_ONLY=str(not external),
            EXTERNAL_LLM_ENABLED=str(external),
        )
        get_settings.cache_clear()
        with psycopg.connect(uri, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            command.upgrade(Config("alembic.ini"), "head")
            # S01-S06 are the synthetic replay patients: same ID links reports to sepsis risk.
            for patient_id in ("demo-a", "S01", "S02", "S03", "S04", "S05", "S06"):
                conn.execute(
                    "INSERT INTO patient_grants (id, user_id, patient_id, created_at) "
                    "VALUES (%s, %s, %s, now()) ON CONFLICT DO NOTHING",
                    (uuid4(), "local-demo", patient_id),
                )
        serve()
    finally:
        server.cleanup()


if __name__ == "__main__":
    main()
