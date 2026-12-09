# Loan Desk Assistant — Design and Study Notes
![Complete system flow](docs/assessment_pipeline.svg)
Editable diagram: [Draw.io source](docs/assessment_pipeline.drawio) · Detailed walkthrough: [STUDY_GUIDE.md](STUDY_GUIDE.md)
- Ingestion: 9 documents → section/table/FAQ/OCR loaders → 45 cited chunks → local embeddings + BM25 → persistent Chroma.
- Policy decisions: hybrid evidence is untrusted; the newest effective circular wins, D08 injection is removed, and only supporting filenames are returned.
- Application decisions: app ID → read-only `loans.db` → effective rate → Decimal EMI → DBR → every eligibility/security rule → exact failures.
- The chat model chooses tools and writes grounded bilingual answers, but deterministic loan results override any model arithmetic or decision drift.
- `POST /ask` returns only `answer`, `citations`, and `answered|not_found`; missing evidence never falls back to model memory.
- Study first: `app/main.py` → `service.py` → `router.py`/`agent.py` → `loan_domain.py`; ingestion lives in `loaders.py`, `ocr.py`, and `vector_store.py`.
- Verification: 38/38 tests and 11/11 live API cases; use `evaluate.py`, with the LLM judge run separately and last.
