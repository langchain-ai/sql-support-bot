import unittest
from unittest.mock import Mock, patch

from agent import chat_config, create_agent
from catalog import Catalog
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.types import Command

SAMPLE = b"""
CREATE TABLE Album (AlbumId INT, Title TEXT, ArtistId INT);
CREATE TABLE Artist (ArtistId INT, Name TEXT);
CREATE TABLE Genre (GenreId INT, Name TEXT);
CREATE TABLE MediaType (MediaTypeId INT, Name TEXT);
CREATE TABLE Playlist (PlaylistId INT, Name TEXT);
CREATE TABLE PlaylistTrack (PlaylistId INT, TrackId INT);
CREATE TABLE Track (TrackId INT, Name TEXT, AlbumId INT, GenreId INT);
CREATE TABLE Customer (CustomerId INT, Email TEXT);
CREATE TABLE Invoice (InvoiceId INT, CustomerId INT, InvoiceDate TEXT, Total REAL);
CREATE TABLE InvoiceLine (InvoiceId INT, TrackId INT, UnitPrice REAL, Quantity INT);
INSERT INTO Genre VALUES (1, 'Rock');
INSERT INTO Track VALUES (1, 'Track One', 1, 1);
INSERT INTO Invoice VALUES (10, 5, '2025-01-01', 1.99), (20, 42, '2025-02-01', 9.99);
INSERT INTO InvoiceLine VALUES (10, 1, 1.99, 1), (20, 1, 9.99, 2);
"""


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def propose(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])


class SupportBotTest(unittest.TestCase):
    def setUp(self):
        download = patch("catalog.requests.get", return_value=Mock(content=SAMPLE))
        download.start()
        self.addCleanup(download.stop)

    def test_catalog_supports_joins_without_exposing_other_accounts(self):
        catalog = Catalog()
        result = catalog.query(
            """SELECT Track.Name, TrackSales.UnitsSold
            FROM Track JOIN TrackSales USING (TrackId) JOIN Genre USING (GenreId)
            WHERE Genre.Name = 'Rock'"""
        )
        self.assertEqual(result["rows"], [["Track One", 3]])
        self.assertEqual(catalog.query("SELECT COUNT(*) FROM Track")["rows"], [[1]])
        self.assertEqual(
            catalog.query("SELECT InvoiceId FROM MyInvoice")["rows"], [[10]]
        )
        self.assertEqual(
            catalog.query("SELECT InvoiceId FROM MyInvoiceLine")["rows"], [[10]]
        )
        for statement in (
            "SELECT * FROM Customer",
            "SELECT * FROM Invoice",
            "SELECT * FROM sqlite_schema",
            "DELETE FROM Track",
        ):
            self.assertIn("error", catalog.query(statement))

    def test_query_output_is_bounded(self):
        result = Catalog().query("""WITH RECURSIVE seq(n) AS (
            SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 30
        ) SELECT n FROM seq""")
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["rows"]), 25)

    def test_email_and_refund_actions_require_approval_and_scope(self):
        model = ScriptedModel(
            messages=iter(
                [
                    propose("update_email", email="listener@example.com"),
                    AIMessage(content="Updated."),
                    propose("request_refund", invoice_id=10, reason="Wrong track"),
                    AIMessage(content="Rejected."),
                    propose("request_refund", invoice_id=20, reason="Wrong track"),
                    AIMessage(content="Unavailable."),
                    propose("request_refund", invoice_id=10, reason="Wrong track"),
                    AIMessage(content="Requested."),
                    propose("request_refund", invoice_id=10, reason="Changed reason"),
                    AIMessage(content="Already requested."),
                ]
            )
        )
        bot = create_agent(model=model)
        config = chat_config()
        scope = ("demo_account", config["configurable"]["thread_id"])

        def decide(question, decision, before):
            result = bot.invoke(
                {"messages": [{"role": "user", "content": question}]}, config
            )
            (interrupt,) = result["__interrupt__"]
            before()
            return bot.invoke(
                Command(resume={interrupt.id: {"decisions": [{"type": decision}]}}),
                config,
            )

        decide(
            "Change my demo email",
            "approve",
            lambda: self.assertIsNone(bot.store.get(scope, "email")),
        )
        self.assertEqual(
            bot.store.get(scope, "email").value["email"], "listener@example.com"
        )
        self.assertIsNone(bot.store.get(("demo_account", "other-thread"), "email"))

        def no_refund():
            self.assertIsNone(bot.store.get(scope, "refund-10"))
            self.assertIsNone(bot.store.get(scope, "refund-20"))

        decide("Reject this refund", "reject", no_refund)
        decide("Refund another customer's invoice", "approve", no_refund)
        decide("Request my refund", "approve", no_refund)
        result = decide("Request it again", "approve", lambda: None)
        self.assertIn("already requested", result["messages"][-2].text)
        self.assertEqual(
            bot.store.get(scope, "refund-10").value,
            {"invoice_id": 10, "reason": "Wrong track"},
        )
        self.assertIsNone(bot.store.get(scope, "refund-20"))
