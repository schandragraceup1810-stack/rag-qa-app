"""FastAPI entrypoint for the RAG Q&A service."""
import io

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

from . import db, rag  # noqa: E402  (import after load_dotenv so env is set)

app = FastAPI(title="RAG Q&A", description="Ask your documents — FastAPI + pgvector + Claude")


@app.on_event("startup")
def _startup() -> None:
    db.init_db()


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


class IngestTextRequest(BaseModel):
    source: str
    text: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(
    file: UploadFile | None = File(default=None),
    source: str | None = Form(default=None),
    text: str | None = Form(default=None),
) -> dict:
    """Ingest either an uploaded PDF or raw text."""
    if file is not None:
        raw = await file.read()
        reader = PdfReader(io.BytesIO(raw))
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        name = source or file.filename or "upload.pdf"
        count = rag.ingest(name, extracted)
    elif text:
        count = rag.ingest(source or "pasted-text", text)
    else:
        raise HTTPException(status_code=400, detail="Provide a file or text.")

    if count == 0:
        raise HTTPException(status_code=422, detail="No extractable text found.")
    return {"ingested_chunks": count}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return rag.answer(req.question, top_k=req.top_k)


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse("static/index.html")
