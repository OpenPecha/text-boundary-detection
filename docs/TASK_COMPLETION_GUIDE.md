# Text Boundary Detection — Task Guide

This document summarizes the project goal, completion criteria, and subtasks. It is derived from `00_START_HERE.md` and `README.md`.

---

## 1. Task description

**Goal:** Use this repository to **detect structural boundaries** in book or page content—classifying text segments into section types such as title, header, body, intro, footer, sidebar, and similar labels.

**Context:** The repo provides **two complementary methods**:

- **Approach A (semi-rule-based + advanced metrics):** Ten features (eight statistical plus PHD and MLE on RoBERTa embeddings with a sliding window), trained with a RandomForest classifier. Suited to production when you want speed, no API cost, and enough labeled data (roughly 50+ examples).
- **Approach B (fully AI, Gemini):** Few-shot LLM classification. Suited when you want strong accuracy with very few labeled examples (about 3–5) and can use an API key and pay per call.

**Unified workflow:** Generate or label data in CSV form, run `book_boundary_benchmark.py` to train or evaluate Approach A and optionally Approach B, and compare metrics (accuracy, precision, recall, F1) to choose what fits your use case.

---

## 2. Completion criteria

- [ ] **Approach A** is built and evaluated (benchmark runs end-to-end; metrics recorded).
- [ ] **Approach B** is built and evaluated (API key set; benchmark runs end-to-end; metrics recorded).
- [ ] **Decision:** Either pick the better fit from the two (speed, cost, accuracy) **or** treat both as production-ready options and choose per use case—both paths are valid because both implementations are ready in-repo.

---

## 3. Subtasks checklist

1. **Approach A — build and test**  
   - [ ] Install deps (`requirements.txt`; optional `skdim`).  
   - [ ] `python create_book_dataset_example.py` then `python book_boundary_benchmark.py --csv example_book_data.csv --approaches semi-ai`.

2. **Approach B — build and test**  
   - [ ] Install `google-generativeai`, set `GOOGLE_API_KEY`.  
   - [ ] `python book_boundary_benchmark.py --csv example_book_data.csv` (both approaches) or `--approaches fully-ai` if you only run B.

3. **Report and documentation — both approaches**  
   - [ ] Capture metrics / outputs (e.g. `--output-csv results.csv`) and a short note: which approach you recommend and why—or that both remain available for different needs.  
   - [ ] Point readers to existing docs (`README.md`, `APPROACH_COMPARISON.md`, `BOOK_BOUNDARY_QUICKSTART.md`) as the canonical write-up.

---

*End of task guide.*
