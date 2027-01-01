import chromadb
from pathlib import Path
from anthropic import Anthropic
from fastapi import FastAPI
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_FILE = BASE_DIR.parent / "frontend" / "index.html"
MODEL = "claude-haiku-5-5"


app = FastAPI()
llm = Anthropic()  # reads ANTHROPIC_API_KEY from your environment

# Vector database. Chroma turns text into embeddings automatically
# using a free local model, so you don't need an embedding API key.
# chroma = chromadb.Client()
# collection = chroma.create_collection("knowledge")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("knowledge")
print(client.list_collections())
print(collection.count())

def load_knowledge(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    collection.add(
        documents=chunks,
        ids=[f"chunk-{i}" for i in range(len(chunks))],
    )


load_knowledge(BASE_DIR / "knowledge.txt")

class ChatRequest(BaseModel):
    history: list[dict]  # [{"role": "user" | "assistant", "content": "..."}]


@app.post("/chat")
def chat(req: ChatRequest, use_rag: bool = True):
    question = req.history[-1]["content"]

    # 1. Retrieve the most relevant chunks from the vector DB
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])

    system_prompt = (
            "You are a helpful assistant. Use the context below when it is relevant. "
            "If the answer is not in the context, say so and answer from general knowledge.\n\n"
            f"Context:\n{context}"
        ) if use_rag else "You are a helpful assistant."


    # 2. Ask the LLM, giving it the retrieved context
    response = llm.messages.create(
        model=MODEL,
        max_tokens=500,
        system=system_prompt,
        messages=req.history,  # full conversation so far
    )

    reply_text = next(
        (block.text for block in response.content if block.type == "text"),
        ""
    )

    return {
            "reply": reply_text,
            "sources": results["documents"][0],  # chunks retrieved from the vector DB
        }   


@app.get("/")
def index():
    return FileResponse(FRONTEND_FILE)

@app.get("/debug/chunks")
def debug_chunks():
    return {"count": collection.count(), "chunks": collection.get()["documents"]}