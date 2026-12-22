"""PostgreSQL configuration shared by Alembic and Python."""
import os
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import URL, create_engine, text
from sqlalchemy.orm import Session


def database_url():
    settings = {**dotenv_values(Path(__file__).resolve().parents[1] / ".env"), **os.environ}
    for key in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"):
        if not settings.get(key):
            raise ValueError(f"Set {key} in the project .env or environment")

    return URL.create(
        "postgresql+psycopg",
        username=settings["POSTGRES_USER"],
        password=settings["POSTGRES_PASSWORD"],
        host=settings.get("POSTGRES_HOST") or "127.0.0.1",
        port=int(settings.get("POSTGRES_PORT", 55432)),
        database=settings["POSTGRES_DB"],
        query={"sslmode": settings["POSTGRES_SSLMODE"]} if settings.get("POSTGRES_SSLMODE") else {},
    )


def get_engine():
    return create_engine(database_url(), pool_pre_ping=True, connect_args={"connect_timeout": 5})


if __name__ == "__main__":
    with Session(get_engine()) as session:
        print(session.execute(text("SELECT current_database(), current_user, version()")).one())
