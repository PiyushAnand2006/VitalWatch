"""Local synthetic reports only. Run from the repository root with python -m app.demo."""

import argparse
import os
from pathlib import Path
from uuid import uuid4

import pgserver
import psycopg
from huggingface_hub.constants import HF_HUB_CACHE

from alembic import command
from alembic.config import Config
from app.core.config import AppEnvironment, get_settings
from app.run import main as serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-ai", action="store_true", help="Allow privacy-approved external reasoning for synthetic reports")
    external = parser.parse_args().external_ai
    if get_settings().app_env != AppEnvironment.DEVELOPMENT:
        raise RuntimeError("The synthetic demo requires a development environment.")
    root = Path(".cache/document-demo").resolve()
    db = root / "postgres"
    db.mkdir(parents=True, exist_ok=True)
    server = pgserver.get_server(str(db), cleanup_mode="stop")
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
            conn.execute(
                "INSERT INTO patient_grants (id, user_id, patient_id, created_at) "
                "VALUES (%s, %s, %s, now()) ON CONFLICT DO NOTHING",
                (uuid4(), "local-demo", "demo-a"),
            )
        serve()
    finally:
        server.cleanup()


if __name__ == "__main__":
    main()

