# SQL Support Bot

A LangChain chatbot for a sample music store. It searches the Chinook catalog for tracks, albums, and artists, and looks up sample customer names and emails by customer ID.

## Set up

Install dependencies with [uv](https://docs.astral.sh/uv/) and set your OpenAI API key:

```bash
uv sync
export OPENAI_API_KEY="your-key-here"
```

You can also copy `.env.example` to `.env` and set the key there. Set `OPENAI_MODEL` to override the default model, `gpt-4o`.

## Run the bot

```bash
uv run python agent.py
```

Type a question and press Enter. Type `quit` to exit. To use the same agent from a notebook, run `uv run jupyter notebook` and open [`agent.ipynb`](agent.ipynb).

Try asking:

- "What albums does Pink Floyd have?"
- "Can you find a track called 'The Trooper'?"
- "What's the email for customer ID 5?"

## How it works

- LangChain's [`create_agent`](https://docs.langchain.com/oss/python/langchain/agents) lets the model choose among four tools: album search, track search by artist, track search by title, and customer lookup.
- On startup the bot loads a pinned copy of the Chinook sample dataset into an in-memory SQLite database. Tools use parameterized, read-only queries.
- A LangGraph in-memory checkpointer keeps the conversation and tool results together for each chat session. History is lost when the process exits or the notebook kernel restarts.

The bot is a demo. A customer ID is a lookup key, not proof of identity. Do not connect it to real customer data without authentication and authorization.
