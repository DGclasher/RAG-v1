# PDF Question Answering Demo

A small retrieval-augmented generation (RAG) demo. It searches a persistent
Chroma vector store for relevant document chunks, sends those chunks to a chat
model, and prints an answer with citations and a source list containing document
filenames and page numbers.

## Requirements

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/)
- API keys for [Groq](https://console.groq.com/keys) and
  [OpenRouter](https://openrouter.ai/keys)

## Setup

Run these commands from the project root:

```powershell
uv sync
```

Create a `.env` file in the project root with your API keys:

```dotenv
GROQ_API_KEY=your-groq-api-key
OPENROUTER_API_KEY=your-openrouter-api-key
```

Keep `.env` private; it is excluded from Git. Groq is used for chat completions
and OpenRouter is used for embeddings.

## Run

From the project root:

```powershell
uv run demo
```

Alternatively, run the app module:

```powershell
uv run python -m demo.app
```

The question is currently set in `src/demo/app.py` as `query_text`. Edit that
value to ask a different question. The app retrieves up to five chunks by
default and prints the answer followed by its sources. Citation page numbers
are shown starting at 1.

## Documents and vector store

The app searches the Chroma collection `my_collection` in the root-level
`chroma_db/` directory. That store must already contain embedded document
chunks for answers to be grounded in your documents.

PDF loading and text chunking helpers are available in `src/demo/`, and PDFs
are expected under `src/demo/knowledgebase/`. However, the current run command
does not automatically load, chunk, or index those PDFs. Add documents to the
Chroma collection before running the app if you are starting with an empty
vector store.

## Configuration

Settings can be provided as environment variables or in the root `.env` file.
The following defaults are defined in `src/demo/settings.py`:

| Setting | Default | Purpose |
| --- | --- | --- |
| `CHAT_MODEL_NAME` | `qwen/qwen3.8-27b` | Chat model requested through Groq |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-minilm-l6-v2` | Embedding model requested through OpenRouter |
| `TEMPERATURE` | `0.7` | Chat response temperature |
| `MAX_TOKENS` | `1000` | Maximum chat response tokens |
| `TOP_K` | `5` | Number of matching chunks retrieved |

`GROQ_API_KEY` and `OPENROUTER_API_KEY` are required. `CHUNK_SIZE` and
`CHUNK_OVERLAP` also have defaults in the settings, but are used only when the
chunking helper is used.
