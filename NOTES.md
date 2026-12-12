# Loan Desk Assistant — Design and Study Notes
![Complete system flow](docs/assessment_pipeline.svg)
Editable diagram: [Draw.io source](docs/assessment_pipeline.drawio) · Detailed walkthrough: [STUDY_GUIDE.md](STUDY_GUIDE.md)
- Ingestion: 9 documents → section/table/FAQ/OCR loaders → cited chunks → embeddings + BM25 → persistent Chroma.
- Policy evidence: D08's known injection block is removed during loading. Document answering attempts to use relevant source text, but retrieval and circular precedence are not guaranteed.
- Application decisions: app ID → read-only `loans.db` → coded rate → Decimal EMI → DBR → implemented eligibility/security checks → failures.
- Direct loan and document paths avoid an LLM tool-selection step; broader agent paths use model-selected tools. Verified loan results take priority over model-written arithmetic or decisions.
- `POST /ask` returns only `answer`, `citations`, and `answered|not_found`. The application instructs the model to use source evidence, but cannot guarantee that every response is grounded.
- Study first: `app/main.py` → `service.py` → `router.py`/`agent.py` → `loan_domain.py`; ingestion lives in `loaders.py`, `ocr.py`, and `vector_store.py`.
- Historical study notes: earlier verification figures are not current. See `DESIGN_NOTE.md` and `benchmark_results.json` for the recorded router comparison and its limits; use `evaluate.py` to run the public API cases.
