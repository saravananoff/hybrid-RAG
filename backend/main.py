from fastapi import FastAPI
from pydantic import BaseModel
from rag_pipeline import run_hybrid_rag

app = FastAPI(title="TNAU Hybrid RAG Backend")

class QueryRequest(BaseModel):
    query: str
    use_vector: bool = True
    use_kg: bool = True

@app.get("/")
def health_check():
    return {"status": "ok", "service": "tnau-rag-backend"}

@app.post("/ask")
def ask_scheme(req: QueryRequest):
    return run_hybrid_rag(req.query, use_vector=req.use_vector, use_kg=req.use_kg)