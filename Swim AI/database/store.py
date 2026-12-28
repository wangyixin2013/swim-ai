"""Keep metadata in SQL. Uploaded bytes stay on disk."""

from sqlalchemy import (
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    select,
)
from sqlalchemy.engine import URL

meta = MetaData()
videos = Table(
    "videos",
    meta,
    Column("id", String(32), primary_key=True),
    Column("name", String(255), nullable=False),
    Column("mode", String(24), nullable=False),
    Column("created", String(40), nullable=False),
    Column("size", Integer, nullable=False),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("fps", Float, nullable=False),
    Column("frames", Integer, nullable=False),
    Column("duration", Float, nullable=False),
)


class Store:
    def __init__(self, root, url=None):
        self.engine = create_engine(
            url or URL.create("sqlite", database=str(root / "library.db"))
        )

    def initialize(self):
        meta.create_all(self.engine)

    def add(self, row):
        with self.engine.begin() as conn:
            conn.execute(videos.insert().values(**row))

    def all(self):
        with self.engine.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    select(videos).order_by(videos.c.created.desc())
                ).mappings()
            ]

    def get(self, key):
        with self.engine.connect() as conn:
            row = (
                conn.execute(select(videos).where(videos.c.id == key))
                .mappings()
                .first()
            )
            return dict(row) if row else None

    def remove(self, key):
        with self.engine.begin() as conn:
            conn.execute(videos.delete().where(videos.c.id == key))
