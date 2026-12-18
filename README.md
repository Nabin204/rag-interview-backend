# Document RAG + Interview Booking API

A FastAPI backend with two features:

1. **Document Ingestion API**: upload PDF/TXT, extract text, chunk it (fixed-size or recursive), embed it with Gemini, store vectors in Qdrant and metadata in SQLite.
2. **Conversational RAG API**: ask questions about the uploaded documents (retrieval, prompt building and generation are written by hand), with multi-turn memory in Redis, plus **interview booking through chat**.

No FAISS, no Chroma, no RetrievalQAChain, no LangChain, no UI.

## Tech stack

| Part | Choice |
|---|---|
| API | FastAPI (Python 3.11+) |
| LLM | Gemini `gemini-2.5-flash` |
| Embeddings | Gemini `gemini-embedding-001` (768 dimensions) |
| Vector DB | Qdrant (Docker) |
| Metadata + bookings | SQLite via SQLAlchemy |
| Chat memory | Redis (Docker) |

## Project structure

```
app/
  main.py                 FastAPI app, error handler, /health
  api/
    deps.py               builds clients/services for each request
    documents.py          POST /api/documents/upload, GET /api/documents
    chat.py               POST /api/chat, history, bookings
  core/
    config.py             settings from .env
    exceptions.py         custom errors -> HTTP status codes
  db/session.py           SQLAlchemy engine/session
  models/                 Document and Booking tables
  schemas/                Pydantic request/response models
  services/
    text_extraction.py    PDF/TXT -> text
    chunking.py           fixed + recursive chunking
    embeddings.py         Gemini embeddings
    vector_store.py       Qdrant add/search/delete
    llm.py                Gemini text + JSON generation
    memory.py             Redis chat history + booking state
    rag.py                manual retrieval + prompt + generation
    booking.py            field validation + saving bookings
    chat.py               decides: answer a question or continue a booking
    ingestion.py          the full upload pipeline
tests/                    51 tests (no internet/Docker/API key needed)
docker-compose.yml        Qdrant + Redis
```

## How it works (simple version)

**Upload:** file -> extract text -> split into chunks -> Gemini turns each chunk into a vector -> vectors go to Qdrant, document info goes to SQLite.

**Chat:** each message first goes through one small LLM call that detects the intent (question / book interview / cancel) and extracts booking details. Then:
- **Question:** embed the question -> Qdrant returns the 4 most similar chunks -> we build a prompt (instructions + last 10 messages + chunks + question) -> Gemini answers.
- **Booking:** details are validated in Python (email format, date not in the past, HH:MM time) and stored in Redis. The bot asks for the first missing field only (name -> email -> date -> time). When all four are present, the booking is saved to SQLite and confirmed.

## Setup on Windows (VS Code)

1. Install Python 3.11+ (tick "Add Python to PATH") and start Docker Desktop.
2. Open this folder in VS Code, then open a terminal (**Terminal > New Terminal**, PowerShell).
3. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```
   If PowerShell blocks activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
4. Install packages:
   ```powershell
   pip install -r requirements.txt
   ```
5. Create your `.env` file and add your key:
   ```powershell
   copy .env.example .env
   ```
   Open `.env` and set **`GEMINI_API_KEY`** (free key from https://aistudio.google.com). Everything else already has a working default.
6. Start Qdrant and Redis:
   ```powershell
   docker compose up -d
   ```
7. Run the API:
   ```powershell
   uvicorn app.main:app --reload
   ```
8. Open http://127.0.0.1:8000/docs. You can try every endpoint from this page.

### Environment variables

| Variable | You must fill? | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | **Yes** | Your Google AI Studio key |
| `GEMINI_CHAT_MODEL` | No | Chat model name |
| `GEMINI_EMBEDDING_MODEL` | No | Embedding model name |
| `EMBEDDING_DIMENSION` | No | Vector size (768). Do not change after uploading documents |
| `QDRANT_URL` / `QDRANT_API_KEY` / `QDRANT_COLLECTION` | No | Local Docker defaults |
| `REDIS_URL` | No | Local Docker default |
| `DATABASE_URL` | No | `sqlite:///./app.db` (change to a PostgreSQL URL later if wanted) |
| `RETRIEVAL_TOP_K`, `HISTORY_MAX_MESSAGES`, `SESSION_TTL_SECONDS`, `MAX_UPLOAD_MB` | No | Tuning |

## API reference

### `POST /api/documents/upload` (multipart form)

| Field | Type | Default |
|---|---|---|
| `file` | .pdf or .txt | required |
| `chunking_strategy` | `fixed` or `recursive` | `recursive` |
| `chunk_size` | 50-4000 | 800 |
| `chunk_overlap` | 0-1000, must be smaller than `chunk_size` | 100 |

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/documents/upload -F "file=@sample.pdf" -F "chunking_strategy=fixed" -F "chunk_size=800" -F "chunk_overlap=100"
```
Response `201`:
```json
{
  "id": "6f1c0e5a-8a64-4a1f-9d57-0d1d2c8d9e11",
  "filename": "sample.pdf",
  "content_type": "application/pdf",
  "chunking_strategy": "fixed",
  "chunk_size": 800,
  "chunk_overlap": 100,
  "chunk_count": 12,
  "character_count": 8450,
  "created_at": "2027-01-10T09:30:00"
}
```
Errors: `400` wrong file type, `422` empty/invalid parameters/too large, `502` Gemini or Qdrant problem.

### `GET /api/documents` and `GET /api/documents/{id}`
List or fetch document metadata.

### `POST /api/chat`
```json
{ "message": "What is the refund policy?", "session_id": null, "document_id": null }
```
Response:
```json
{
  "session_id": "3f9c2b7a1d4e4c0e9a6b5d2c1e8f7a10",
  "answer": "Refunds are available within 30 days of purchase.",
  "intent": "question",
  "sources": [
    { "document_id": "6f1c...", "filename": "sample.pdf", "chunk_index": 3, "score": 0.8123, "text_preview": "Refunds are available..." }
  ],
  "booking_id": null
}
```
**Send the returned `session_id` in every following message** to keep the conversation going.

Booking conversation example (same `session_id` each time):

| You | Bot |
|---|---|
| I want to book an interview | Happy to help you book an interview. What is your full name? |
| Ram Sharma | What is your email address? |
| ram@example.com | What date would you like for the interview? ... |
| next Monday | What time works for you? ... |
| 3 pm | Your interview is booked! Booking #1: Ram Sharma (ram@example.com) on 2027-01-18 at 15:00. |

### `GET /api/chat/{session_id}/history`
Messages stored in Redis for that session (last 10).

### `DELETE /api/chat/{session_id}`
Clears history and any unfinished booking. Returns `204`.

### `GET /api/bookings`
All bookings saved in SQLite.

## Running the tests

```powershell
python -m pytest -v
```
The tests use fake Gemini/Redis, in-memory Qdrant and in-memory SQLite, so they need no API key and no Docker.

## Testing checklist (with the real services running)

**Setup**
- [ ] `docker compose up -d` shows `qdrant` and `redis` running (`docker compose ps`)
- [ ] http://127.0.0.1:8000/health returns `{"status":"ok"}`
- [ ] `python -m pytest` passes

**Document ingestion**
- [ ] Upload a `.txt` with `fixed` -> 201, `chunk_count` > 0
- [ ] Upload a `.pdf` with `recursive` -> 201
- [ ] Upload the same file with different `chunk_size` -> `chunk_count` changes
- [ ] Upload a `.png` -> 400
- [ ] `chunk_overlap` >= `chunk_size` -> 422
- [ ] `GET /api/documents` lists the uploads (metadata in SQL)
- [ ] http://localhost:6333/dashboard shows the `documents` collection with points (vectors in Qdrant)

**Conversational RAG**
- [ ] Ask something that is in your document -> correct answer plus `sources`
- [ ] Ask something that is NOT in the document -> the bot says it could not find it
- [ ] Ask a follow-up using "it"/"that" with the same `session_id` -> bot understands the context
- [ ] `GET /api/chat/{session_id}/history` shows the messages
- [ ] Use a new session (no `session_id`) -> no memory of the old one

**Interview booking**
- [ ] "I want to book an interview" -> asks for name only
- [ ] Bot asks email, then date, then time, one per message
- [ ] An invalid email or a past date is rejected and asked again
- [ ] Giving two details in one message (name + email) is accepted and the bot asks for the next missing one
- [ ] After the last detail, you get a confirmation with a booking number
- [ ] `GET /api/bookings` shows the saved booking
- [ ] Asking a document question mid-booking gets an answer and the booking continues afterwards
- [ ] "Cancel" stops the booking and nothing is saved

## Troubleshooting

| Message | Fix |
|---|---|
| `GEMINI_API_KEY is not set` | Fill it in `.env`, then restart uvicorn |
| `Cannot reach Redis / Qdrant` | Start Docker Desktop, then `docker compose up -d` |
| `Embedding request failed ... 429` | Free-tier rate limit: wait a minute or upload a smaller file |
| Vector size mismatch error | You changed `EMBEDDING_DIMENSION` after creating the collection: delete the collection at http://localhost:6333/dashboard or run `docker compose down -v` |
| Gemini model not found | Update `GEMINI_CHAT_MODEL` / `GEMINI_EMBEDDING_MODEL` in `.env` |

## Limitations

- Scanned (image-only) PDFs are not supported (no OCR).
- Relative dates like "next Monday" are resolved using the server's date.
- There is no authentication; this is an assignment project, not production hardened.
