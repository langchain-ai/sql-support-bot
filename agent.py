"""A music store support agent backed by the Chinook sample database."""

import json
import os
import re
from threading import Lock
from uuid import uuid4

from catalog import DEMO_CUSTOMER_ID, Catalog
from dotenv import load_dotenv
from langchain.agents import create_agent as create_langchain_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

SYSTEM_PROMPT = """You are a support agent for the Chinook demo music store.

Use the catalog tools for common searches. For other questions, inspect the exposed
schema and use read-only SQLite to answer questions about the catalog, popularity,
playlists, and the signed-in demo customer's purchases. MyInvoice and MyInvoiceLine
contain only their data; TrackSales contains aggregate store-wide units sold.
There is no access to other accounts. Never ask for or accept another customer ID.

Ground answers in tool results. If a query fails, use the error to revise it. Narrow
queries when results are truncated rather than claiming the results are exhaustive.
If a request is ambiguous, clarify it or offer a few grounded options.

When asked to update the demo email or request a refund, confirm any missing details
and call the relevant tool so the application can ask for approval. Do not claim an
update or request succeeded unless the tool confirms it. A refund request is only
recorded in the demo session; no payment is issued. Use sample data only.
"""


def create_agent(*, model: BaseChatModel | None = None, local: bool = True):
    """Create the support agent with local or Agent Server persistence."""
    load_dotenv()
    if model is None:
        model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0)
    catalog = Catalog()
    refund_lock = Lock()

    @tool
    def list_tables() -> list[str]:
        """List the available catalog, sales aggregate, and scoped purchase tables."""
        return list(catalog.schema)

    @tool
    def describe_table(table_name: str) -> dict:
        """Show the columns of a table returned by list_tables."""
        columns = catalog.schema.get(table_name)
        return {"columns": columns} if columns else {"error": "Unknown table."}

    @tool
    def query_store(sql: str) -> dict:
        """Run a read-only SQLite SELECT over the listed tables; returns up to 25 rows."""
        return catalog.query(sql)

    @tool
    def get_albums_by_artist(artist: str) -> dict:
        """Find albums by full or partial artist name."""
        return catalog.query(
            """SELECT Album.Title AS album, Artist.Name AS artist
            FROM Album JOIN Artist ON Album.ArtistId = Artist.ArtistId
            WHERE instr(lower(Artist.Name), lower(?)) > 0
            ORDER BY Artist.Name, Album.Title, Album.AlbumId""",
            (artist,),
        )

    @tool
    def get_tracks_by_artist(artist: str) -> dict:
        """Find tracks by full or partial artist name."""
        return catalog.query(
            """SELECT Track.Name AS track, Artist.Name AS artist, Album.Title AS album
            FROM Track JOIN Album ON Track.AlbumId = Album.AlbumId
            JOIN Artist ON Album.ArtistId = Artist.ArtistId
            WHERE instr(lower(Artist.Name), lower(?)) > 0
            ORDER BY Artist.Name, Track.Name, Track.TrackId""",
            (artist,),
        )

    @tool
    def check_for_songs(song_title: str) -> dict:
        """Find tracks by full or partial song title."""
        return catalog.query(
            """SELECT Track.Name AS track, Artist.Name AS artist, Album.Title AS album
            FROM Track JOIN Album ON Track.AlbumId = Album.AlbumId
            JOIN Artist ON Album.ArtistId = Artist.ArtistId
            WHERE instr(lower(Track.Name), lower(?)) > 0
            ORDER BY Track.Name, Artist.Name, Track.TrackId""",
            (song_title,),
        )

    def namespace(runtime: ToolRuntime) -> tuple[str, str]:
        return ("demo_account", runtime.config["configurable"]["thread_id"])

    @tool
    def get_my_account(runtime: ToolRuntime) -> dict:
        """Read the signed-in demo customer's account email."""
        item = runtime.store.get(namespace(runtime), "email")
        return {
            "customer_id": DEMO_CUSTOMER_ID,
            "email": item.value["email"] if item else "demo@example.com",
        }

    @tool
    def update_email(email: str, runtime: ToolRuntime) -> dict:
        """Update this demo customer's email for the current session after approval."""
        email = email.strip()
        if len(email) > 254 or not re.fullmatch(
            r"[^\s@]+@[^\s@.]+(?:\.[^\s@.]+)+", email
        ):
            return {"error": "Provide a valid demo email address."}
        runtime.store.put(namespace(runtime), "email", {"email": email})
        return {"email": email, "status": "updated"}

    @tool
    def request_refund(invoice_id: int, reason: str, runtime: ToolRuntime) -> dict:
        """Record a demo refund request for one of your invoices after approval."""
        if invoice_id not in catalog.invoice_ids:
            return {"error": "That invoice does not belong to the demo account."}
        reason = reason.strip()
        if not 0 < len(reason) <= 500:
            return {"error": "Provide a reason no longer than 500 characters."}
        key = f"refund-{invoice_id}"
        store_namespace = namespace(runtime)
        with refund_lock:
            if item := runtime.store.get(store_namespace, key):
                return {**item.value, "status": "already requested"}
            request = {"invoice_id": invoice_id, "reason": reason}
            runtime.store.put(store_namespace, key, request)
            return {**request, "status": "requested, not paid"}

    return create_langchain_agent(
        model=model,
        tools=[
            list_tables,
            describe_table,
            query_store,
            get_albums_by_artist,
            get_tracks_by_artist,
            check_for_songs,
            get_my_account,
            update_email,
            request_refund,
        ],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            ModelCallLimitMiddleware(run_limit=8),
            ToolCallLimitMiddleware(run_limit=16),
            HumanInTheLoopMiddleware(
                interrupt_on={
                    name: {"allowed_decisions": ["approve", "reject"]}
                    for name in ("update_email", "request_refund")
                }
            ),
        ],
        checkpointer=InMemorySaver() if local else None,
        store=InMemoryStore() if local else None,
    )


def studio_agent():
    """Build the graph with Agent Server supplying checkpoints and store."""
    return create_agent(local=False)


def chat_config() -> dict:
    return {"configurable": {"thread_id": str(uuid4())}, "recursion_limit": 40}


def chat_turn(agent, config: dict, question: str) -> str:
    """Run one chat turn and handle approval prompts locally."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    while result.get("__interrupt__"):
        resumes = {}
        for pending in result["__interrupt__"]:
            decisions = []
            for action in pending.value["action_requests"]:
                answer = input(
                    f"Approve {action['name']} {json.dumps(action['args'])}? [y/N] "
                )
                decisions.append(
                    {"type": "approve" if answer.strip().lower() == "y" else "reject"}
                )
            resumes[pending.id] = {"decisions": decisions}
        result = agent.invoke(Command(resume=resumes), config)
    return result["messages"][-1].text


def main():
    agent = create_agent()
    config = chat_config()
    print(
        f"SQL Support Bot. Signed in as demo customer {DEMO_CUSTOMER_ID}. Type 'quit' to exit."
    )

    while True:
        try:
            question = input("You: ").strip()
            if question.lower() in {"quit", "exit", "q"}:
                break
            if question:
                print(f"\nAssistant: {chat_turn(agent, config, question)}\n")
        except (EOFError, KeyboardInterrupt):
            print()
            break


if __name__ == "__main__":
    main()
