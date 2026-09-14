from fastapi import FastAPI

app = FastAPI(title="Web-Grounded RAG Assistant")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
