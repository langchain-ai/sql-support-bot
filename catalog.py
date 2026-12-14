"""Build and query a customer-scoped snapshot of the Chinook sample store."""

import sqlite3
from contextlib import closing

import requests

CHINOOK_SQL_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/"
    "4a944a942426e1f3263fe539155fb7ef92b04b4a/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)
DEMO_CUSTOMER_ID = 5
CATALOG_TABLES = (
    "Album",
    "Artist",
    "Genre",
    "MediaType",
    "Playlist",
    "PlaylistTrack",
    "Track",
)
TABLES = (*CATALOG_TABLES, "MyInvoice", "MyInvoiceLine", "TrackSales")
SQL_FUNCTIONS = frozenset(
    [
        "abs",
        "avg",
        "coalesce",
        "count",
        "date",
        "datetime",
        "glob",
        "ifnull",
        "instr",
        "julianday",
        "length",
        "like",
        "lower",
        "ltrim",
        "max",
        "min",
        "nullif",
        "replace",
        "round",
        "rtrim",
        "strftime",
        "substr",
        "sum",
        "total",
        "trim",
        "upper",
        "group_concat",
        "row_number",
        "rank",
        "dense_rank",
    ]
)
MAX_ROWS = 25


def authorize(action, arg1, arg2, database, source):
    if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}:
        return sqlite3.SQLITE_OK
    if (
        action == sqlite3.SQLITE_READ
        and arg1 in TABLES
        and (database == "main" or (database is None and arg2 == ""))
    ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2 in SQL_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def scoped_snapshot(source: sqlite3.Connection) -> bytes:
    """Project public data and only the signed-in demo customer's purchases."""
    source.execute("ATTACH DATABASE ':memory:' AS scoped")
    for table in CATALOG_TABLES:
        source.execute(f"CREATE TABLE scoped.{table} AS SELECT * FROM main.{table}")
    source.execute(
        """CREATE TABLE scoped.MyInvoice AS
        SELECT InvoiceId, InvoiceDate, Total FROM main.Invoice WHERE CustomerId = ?""",
        (DEMO_CUSTOMER_ID,),
    )
    source.execute(
        """CREATE TABLE scoped.MyInvoiceLine AS
        SELECT InvoiceId, TrackId, UnitPrice, Quantity FROM main.InvoiceLine
        WHERE InvoiceId IN (SELECT InvoiceId FROM scoped.MyInvoice)"""
    )
    source.execute(
        """CREATE TABLE scoped.TrackSales AS
        SELECT TrackId, SUM(Quantity) AS UnitsSold FROM main.InvoiceLine GROUP BY TrackId"""
    )
    return source.serialize(name="scoped")


class Catalog:
    def __init__(self):
        response = requests.get(CHINOOK_SQL_URL, timeout=30)
        response.raise_for_status()
        with closing(sqlite3.connect(":memory:")) as source:
            source.executescript(response.content.decode("utf-8-sig"))
            self.snapshot = scoped_snapshot(source)
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(self.snapshot)
            self.schema = {
                table: [
                    f"{name} {kind}".strip()
                    for _, name, kind, *_ in db.execute(f"PRAGMA table_info({table})")
                ]
                for table in TABLES
            }
            self.invoice_ids = frozenset(
                row[0] for row in db.execute("SELECT InvoiceId FROM MyInvoice")
            )

    def query(self, sql: str, params: tuple = ()) -> dict:
        """Run one bounded read-only SQLite query."""
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(self.snapshot)
            db.execute("PRAGMA query_only = ON")
            db.set_authorizer(authorize)
            db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 4_000)
            db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 20)
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16_000)
            db.text_factory = lambda data: data.decode("utf-8", errors="replace")
            budget = iter(range(200))
            db.set_progress_handler(lambda: next(budget, None) is None, 1_000)
            try:
                cursor = db.execute(sql, params)
                columns = [col[0][:80] for col in cursor.description]
                rows = cursor.fetchmany(MAX_ROWS + 1)
            except (sqlite3.Error, ValueError) as exc:
                return {"error": str(exc)}
        return {
            "columns": columns,
            "rows": [
                [value[:200] if isinstance(value, str) else value for value in row]
                for row in rows[:MAX_ROWS]
            ],
            "truncated": len(rows) > MAX_ROWS,
        }
