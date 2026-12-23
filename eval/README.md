# RAG eval set

`rag_qa.jsonl` holds one question per line (format in `src/lineguard/rag/evaluate.py`).
Gold answers are labelled with a doc id and page range.

The questions in `rag_qa.jsonl` were written while reading the passages, so many reuse the
documents' words, which makes keyword search look better than it is.

`rag_qa_rephrased.csv` asks 30 of them again in an engineer's own words. Each row keeps the
answer and gold pages of `source_id`, so the two wordings are scored on the same labels.
Rows with an empty `rephrased_question` are skipped.

Rules for rephrasing:

- Write it the way someone on the line would ask, without looking at the source document.
- Keep the meaning: the same reference answer must still be correct.
- Avoid the document's distinctive words. Defect names (scale, scratches, crazing) are fine,
  because people use them; phrases like "header filters" or "spray overlap" are not.
- Describing the symptom instead of naming the term is good ("rough spots that only show up
  after pickling" instead of "over-pickling pits").
- Vary the style: short, long, informal. A typo here and there is realistic.
