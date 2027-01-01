# Simple RAG Chatbot

A chatbot that answers questions using your own documents. It uses Retrieval-Augmented Generation (RAG): the question is converted to an embedding, the most similar text chunks are retrieved from a ChromaDB vector database, and those chunks are passed to Claude so it can answer from them.

## Features

- Retrieval from a local knowledge base (`backend/knowledge.txt`)
- Toggle RAG on or off to compare grounded and general answers
- Conversation history sent with each request
- Returns the retrieved source chunks with each answer
- Persistent vector database stored on disk

## Tech stack

- **Backend:** Python, FastAPI
- **Vector database:** ChromaDB
- **LLM:** Anthropic Claude API
- **Frontend:** HTML and JavaScript

## Limitations

- Knowledge base is a single text file, split by blank lines
- Conversation history is stored in the browser, not on the server
- No authentication or rate limiting
- Evaluation is manual (see `docs/evaluation.md` if added)