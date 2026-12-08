"""A music store support agent backed by the Chinook sample database."""

import os
import sqlite3
from uuid import uuid4

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent as create_langchain_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

CHINOOK_SQL_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/"
    "4a944a942426e1f3263fe539155fb7ef92b04b4a/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)

SYSTEM_PROMPT = """You are a helpful support representative for a sample music store.

Use the catalog tools to find tracks and albums. Searches return partial matches;
if several artists or songs could match the request, clarify or offer the options.
For sample account lookups, ask for the customer ID if it hasn't been provided.
Use the tools as the source of truth. If no records match, say so. You can look up
sample information, but you cannot change records or perform account actions.
"""


def load_catalog() -> sqlite3.Connection:
    """Load an in-memory, read-only copy of the Chinook sample database."""
    response = requests.get(CHINOOK_SQL_URL, timeout=30)
    response.raise_for_status()

    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript(response.content.decode("utf-8-sig"))
    db.execute("PRAGMA query_only = ON")
    return db


def create_agent(*, model: BaseChatModel | None = None):
    """Create a support agent with four read-only tools and thread memory."""
    load_dotenv()
    if model is None:
        model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0)
    db = load_catalog()

    def query(sql: str, value: str | int) -> dict:
        return {"matches": [dict(row) for row in db.execute(sql, (value,))]}

    @tool
    def get_albums_by_artist(artist: str) -> dict:
        """Find up to 20 albums by full or partial artist name."""
        return query(
            """SELECT Album.Title AS album, Artist.Name AS artist
            FROM Album JOIN Artist ON Album.ArtistId = Artist.ArtistId
            WHERE instr(lower(Artist.Name), lower(?)) > 0
            ORDER BY Artist.Name, Album.Title, Album.AlbumId LIMIT 20""",
            artist,
        )

    @tool
    def get_tracks_by_artist(artist: str) -> dict:
        """Find up to 20 tracks by full or partial artist name."""
        return query(
            """SELECT Track.Name AS track, Artist.Name AS artist, Album.Title AS album
            FROM Track JOIN Album ON Track.AlbumId = Album.AlbumId
            JOIN Artist ON Album.ArtistId = Artist.ArtistId
            WHERE instr(lower(Artist.Name), lower(?)) > 0
            ORDER BY Artist.Name, Track.Name, Track.TrackId LIMIT 20""",
            artist,
        )

    @tool
    def check_for_songs(song_title: str) -> dict:
        """Find up to 20 tracks by full or partial song title."""
        return query(
            """SELECT Track.Name AS track, Artist.Name AS artist, Album.Title AS album
            FROM Track JOIN Album ON Track.AlbumId = Album.AlbumId
            JOIN Artist ON Album.ArtistId = Artist.ArtistId
            WHERE instr(lower(Track.Name), lower(?)) > 0
            ORDER BY Track.Name, Artist.Name, Track.TrackId LIMIT 20""",
            song_title,
        )

    @tool
    def get_customer_info(customer_id: int) -> dict:
        """Look up the name and email of a sample customer by numeric ID."""
        return query(
            """SELECT FirstName AS first_name, LastName AS last_name, Email AS email
            FROM Customer WHERE CustomerId = ?""",
            customer_id,
        )

    return create_langchain_agent(
        model=model,
        tools=[
            get_albums_by_artist,
            get_tracks_by_artist,
            check_for_songs,
            get_customer_info,
        ],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )


def main():
    agent = create_agent()
    config = {"configurable": {"thread_id": str(uuid4())}}
    print("SQL Support Bot. Type 'quit' to exit.")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in {"quit", "exit", "q"}:
            break
        if not user_input:
            continue
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
        )
        print(f"\nAssistant: {result['messages'][-1].text}\n")


if __name__ == "__main__":
    main()
