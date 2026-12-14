# SQL Support Bot

A LangChain support agent for the Chinook sample music store. It can search the catalog, answer questions about sales and playlists, and help the signed-in demo customer with purchases and account requests.

## Set up

Install dependencies with [uv](https://docs.astral.sh/uv/). Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Set `OPENAI_MODEL` to override the default model, `gpt-4o`.

```bash
uv sync
cp .env.example .env
```

## Run the bot

- **Terminal:** Run `uv run python agent.py`. Type a question and press Enter. Type `quit` to exit.
- **Notebook:** Run `uv run jupyter notebook`, then open [`agent.ipynb`](agent.ipynb).
- **LangSmith Studio:** Run `uv run --locked --with 'langgraph-cli[inmem]==0.5.1' langgraph dev` and open the Studio URL it prints. The command installs the optional LangGraph CLI in an isolated environment; terminal and notebook users do not need it.

The bot downloads the sample database from GitHub at startup.

Try asking:

- “What are the top-selling rock tracks?”
- “What did I buy on my most recent invoice?”
- “Recommend three tracks in the same genre as my last purchase.”
- “Change my demo email to listener@example.com.”
- “Request a refund for my latest invoice because I bought the wrong track.”

## How it works

- LangChain's [`create_agent`](https://docs.langchain.com/oss/python/langchain/agents) gives the model catalog shortcuts and tools to inspect tables and run bounded, read-only SQLite queries. The database includes public catalog data, aggregated sales, and only demo customer 5's invoices and line items.
- Email changes and refund requests pause for explicit approval. Both are scoped to the chat session; a refund request never moves money.
- LangGraph checkpoints retain the conversation and pending approvals. The terminal and notebook keep state in memory; Studio uses the local dev server's persistence.

This is a local demo, not a production support service. It uses a fixed sample account, not real authentication. Do not connect it to real customer data.
