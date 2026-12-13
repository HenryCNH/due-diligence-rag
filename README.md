# Henry's RAG

Local, single-process PDF RAG with grade-based document libraries, versioned ingestion, dense retrieval, and cited answers — built as a production-minded AI systems portfolio.

<img width="1311" height="873" alt="workspace screenshot" src="https://github.com/user-attachments/assets/9a60d85f-60d4-45ce-b4df-97dbd7c44c74" />

**Stack:** Streamlit · SQLite · Docling (CUDA/EasyOCR) · BGE-M3 · Qdrant · Ollama (Qwen2.5)  
**Setup & ops:** [USAGE.md](USAGE.md)

---

## Architecture at a glance

```text
PDF upload → validate → Docling OCR parse → HybridChunker
        → BGE-M3 embed (GPU) → Qdrant (version-scoped)
        → dense retrieve (auth filter pre-rank) → Ollama answer + [S#] citations
```

Access control sits in the catalog **and** in the vector query path — not only in the UI.

---

## Access control (grade libraries)

- Each **grade** is one shared document library; visibility is `seniority <= actor.seniority`.
- **Admin** can manage accounts/grades but does **not** bypass document visibility.
- Sessions live in Streamlit state (no persistent login cookies): idle/absolute timeouts, lockout after failed logins, and `session_revision` invalidation on password/grade/disable/admin changes.
- Uploads land in the uploader’s library; later versions keep the original library even if a superior uploads.

**Design point:** authorization is enforced again inside Qdrant filters (active version IDs) before ranking, then rechecked after generation so a permission or version change discards the whole answer — not a stale half-response.

---

## Ingestion & versioning

- PDF-only path with signature/size validation → durable job queue → one background worker.
- States: `queued` → `validating` → `parsing / chunking` → `indexing` → `ready` (plus `failed` / `interrupted` with retry).
- A version becomes searchable **only** after parse + chunk + index succeed; the previous active version stays live on failure.
- Content identity is SHA-256; libraries stay isolated even for identical PDFs. Optimistic concurrency prevents stale updates from overwriting a newer current version.

---

## Retrieval & generation

| Layer | Choice | Why it matters |
|---|---|---|
| Chunking | Docling `HybridChunker` | Structure-aware passages (tables/headers), token-bounded to the embedder |
| Embeddings | `BAAI/bge-m3` on **CUDA** | Dense cosine vectors; model/dimension frozen in workspace metadata |
| Store | Embedded Qdrant | Payload filter on version IDs before `limit` — empty scopes short-circuit |
| Generation | Ollama `qwen2.5` on **CPU** (`num_gpu=0`) | Separates GPU OCR/embed from answer latency; loopback-only API |
| Grounding | Bounded prompt + JSON schema + `[S#]` validation | Invalid/missing citations → unavailable; no evidence → abstain without calling the model |

Not hybrid search (no BM25/rerank): “hybrid” here refers to Docling’s chunker. Prompt budgeting truncates ranked excerpts to fit context; long questions are rejected rather than silently shortened.

---

## Systems engineering (GPU & process model)

- **GPU:** Docling EasyOCR + BGE-M3 on CUDA; generation deliberately CPU-bound for a small-VRAM box (e.g. GTX 1650 / 8 GB RAM class).
- **Serialization:** shared model lock so ingestion embeddings and answering do not fight the GPU; Qdrant I/O on a dedicated single-thread executor.
- **Single owner:** OS-level workspace lock; one app process per root — no “add Streamlit workers” scaling on SQLite/local Qdrant.
- **Recovery:** interrupted jobs become retryable on startup; staged vectors stay unsearchable until the catalog activates an authorized version.

---

## What this demonstrates

For AI Engineer / AI Architect conversations, this project is less “chat over PDFs” and more:

1. **Trust boundaries** — grade libraries, admin vs data access, auth in the retriever  
2. **RAG reliability** — version gates, citation validation, abstention, post-gen scope checks  
3. **Local ML ops** — CUDA ingest/embed, CPU generation, locks, frozen embedding identity  
4. **Product surface** — Streamlit workspace with live processing status and inspectable source passages  

---

## Quick start

```powershell
uv sync --python 3.12
Copy-Item .env.example .env
# configure RAG_UI_WORKSPACE_ROOT, then bootstrap admin + Ollama models
uv run streamlit run src/due_diligence_rag/ui/app.py
```

Full install, model provisioning, backup, and verification steps: **[USAGE.md](USAGE.md)**.
