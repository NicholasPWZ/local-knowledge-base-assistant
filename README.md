# Local Knowledge Base Assistant

A local RAG (Retrieval-Augmented Generation) app that answers questions from your own documents.

Supports `.md`, `.txt`, and `.pdf` files. Embeddings are stored locally in Chroma.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy and fill in your config
cp .env.example .env

# 3. Drop your documents into data/docs/

# 4. Ingest documents (builds the vector store)
python -m app.cli.main ingest

# 5. Ask a question
python -m app.cli.main ask "What is the refund policy?"
```

## Project Layout

```
app/
  ingestion/    load raw documents from disk
  processing/   chunk documents into smaller pieces
  embeddings/   convert text to vectors
  vectorstore/  persist and search Chroma
  retrieval/    find relevant chunks for a query
  generation/   build prompts and call the LLM
  cli/          command-line interface
  api/          FastAPI web interface (added later)
  core/         shared config and models
  eval/         retrieval and answer quality evaluation

data/
  docs/         put your source documents here
  chroma/       auto-generated vector store files
```

## RAG Pipeline (high level)

```
docs/ → load → chunk → embed → Chroma
                                  ↓
question → embed → vector search → top-k chunks → LLM → answer + citations
```
