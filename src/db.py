"""Database layer (PostgreSQL in Docker, SQLite fallback locally) using SQLAlchemy Core."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

customers = Table(
    "customers",
    metadata,
    Column("customer_id", Integer, primary_key=True),
    Column("country", String(64)),
    Column("recency_days", Float),
    Column("frequency", Integer),
    Column("monetary_total", Float),
    Column("monetary_avg", Float),
    Column("clv_historical", Float),
    Column("engagement_score", Float),
    Column("value_tier", String(16)),
    Column("features_json", String),  # full feature vector for explanation requests
)
transactions = Table(
    "transactions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("invoice", String(32)),
    Column("stock_code", String(32)),
    Column("description", String(255)),
    Column("quantity", Integer),
    Column("invoice_date", DateTime),
    Column("price", Float),
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), nullable=True),
    Column("country", String(64)),
    Column("line_total", Float),
    Column("is_return", Integer),
)
predictions = Table(
    "predictions",
    metadata,
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), primary_key=True),
    Column("churn_probability", Float),
    Column("churn_flag", Integer),
    Column("clv_pred", Float),
    Column("anomaly_score", Float),
    Column("is_anomaly", Integer),
    Column("risk_score", Float),
    Column("scored_at", DateTime),
)
segments = Table(
    "segments",
    metadata,
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), primary_key=True),
    Column("segment_id", Integer),
    Column("segment_label", String(96)),
)


def get_engine(url: str) -> Engine:
    """Create an engine for ``url``."""
    return create_engine(url, future=True, pool_pre_ping=True)


def reset_schema(engine: Engine) -> None:
    """Drop and recreate all tables."""
    metadata.drop_all(engine)
    metadata.create_all(engine)


def write_table(engine: Engine, name: str, df: pd.DataFrame) -> None:
    """Append a frame to an existing table (columns must match the schema)."""
    cols = [c.name for c in metadata.tables[name].columns if c.name in df.columns]
    df[cols].to_sql(name, engine, if_exists="append", index=False, chunksize=2000)


def read_sql(engine: Engine, query: str, **params) -> pd.DataFrame:
    """Run a SQL query and return a DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)
