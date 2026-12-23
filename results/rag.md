# Maintenance assistant (RAG) results

A detection or a question goes to hybrid retrieval over maintenance documents; an open LLM
then answers or writes a maintenance report, citing the passages it used.

- Corpus: 26 documents, 805 chunks of about 600 tokens ([manifest](../corpus/manifest.csv))
- Vector database: Qdrant, one collection with a BM25 sparse vector and a bge-m3 dense vector
  per chunk. Hybrid search is a single Query API call with RRF fusion (k = 60).
- Reranker: bge-reranker-v2-m3 on the top 20 fused candidates
- Generator: Qwen2.5-7B-Instruct (fp16, greedy), top 5 passages as context
- Eval set: 101 questions ([eval/rag_qa.jsonl](../eval/rag_qa.jsonl)), 91 answerable
  (64 factual, 20 procedural, 7 multi-section) and 10 the corpus cannot answer
- Two T4 GPUs on Kaggle. Notebooks: [03_rag_qwen7b](../notebooks/03_rag_qwen7b.ipynb) (run 1),
  [03_rag_v2_citations_rephrased](../notebooks/03_rag_v2_citations_rephrased.ipynb) (run 2),
  [03_rag_v3_query_rewrite](../notebooks/03_rag_v3_query_rewrite.ipynb) (run 3)

## Corpus

| Source | Documents | Chunks | License |
|---|---|---|---|
| FAA inspection/repair and corrosion manuals, OSHA lockout/tagout | 3 | 627 | US government work |
| Paper on surface defect evolution in hot rolling (Nioi et al. 2017) | 1 | 16 | CC BY-NC-ND 4.0 |
| US patents: scale, descaling, roll cracks, pinch rolls, pickling, casting | 12 | 152 | public domain |
| SOPs written for this project, one per NEU-DET class plus 4 procedures | 10 | 10 | synthetic, marked as such |

The real documents rarely say what to do about a specific strip defect, so the synthetic SOPs
fill that gap. 43 of the 91 answerable questions have their answer in an SOP, 43 in a real
document and 5 need both. Results are reported for both groups below.

## Retrieval

hit@5: the gold section is in the top 5. MRR@10 and nDCG@10 reward ranking it first. Gold
labels are page ranges, so the same labels score every chunk size.

| Mode | Chunk tokens | hit@5 | MRR@10 | nDCG@10 | Gold sections in top 5 |
|---|---|---|---|---|---|
| BM25 | 600 | 0.967 | 0.790 | 0.768 | 0.934 |
| Dense (bge-m3) | 600 | 0.890 | 0.747 | 0.743 | 0.879 |
| Hybrid (Qdrant RRF) | 600 | 0.967 | 0.819 | 0.813 | 0.934 |
| **Hybrid + reranker** | 600 | **0.978** | **0.875** | **0.848** | **0.951** |

Chunk size, same four modes (hit@5 / MRR@10):

| Mode | 300 tokens (1602 chunks) | 600 tokens (805) | 1000 tokens (486) |
|---|---|---|---|
| BM25 | 0.912 / 0.782 | 0.967 / 0.790 | 0.956 / 0.817 |
| Dense | 0.912 / 0.765 | 0.890 / 0.747 | 0.934 / 0.782 |
| Hybrid | 0.934 / 0.817 | 0.967 / 0.819 | 0.989 / 0.829 |
| Hybrid + reranker | 0.978 / 0.890 | 0.978 / 0.875 | 0.978 / 0.891 |

- The reranker is the step that matters: it moves the right passage to first place far more
  often (MRR 0.82 to 0.88-0.89) at every chunk size.
- Hybrid is never worse than its better half. Dense alone is the weakest mode here.
- Chunk size changes little once the reranker is on. 600 tokens is used for generation: the
  same hit@5 as the others, and five 600-token passages fit the LLM context on a T4.
- hit@5 by answer source (hybrid + reranker, 600): 0.977 on real documents, 0.977 on SOPs.

**Caveat.** I wrote the questions while reading the passages, so many reuse the documents'
words. That favours BM25 and probably overstates all scores. Run 2 below tests 30 of them
rewritten the way an engineer on the line would ask.

## Generation

| | |
|---|---|
| Correct, judged by the LLM against the reference answer | 81.3% (74 / 91) |
| Correct after my review of the 17 judged wrong (see below) | 89.0% (81 / 91) |
| Answerable questions refused | 3.3% (3 / 91) |
| Unanswerable questions refused | **100% (10 / 10)** |
| Answers that cite a gold passage | 73.9% |
| Answers without any citation | 0% |
| Answers citing a passage that was not retrieved | 6.9% (7 / 101) |

Judged correct by answer source: 86% for real documents, 79% for SOPs, 60% for the 5 mixed
questions.

The judge is the same Qwen model that wrote the answers, so the 81% is a rough signal. I read
all 17 answers it marked wrong:

| | Questions | |
|---|---|---|
| Correct, judge too strict | 7 | q018, q037, q045, q051, q056, q059, q090 |
| Partly right: true but incomplete, or right answer with a format error | 6 | q004, q035, q041, q069, q085, q091 |
| Wrong | 4 | q020, q025, q031, q052 |

The four wrong ones:

- **q025** (which residual elements cause hot shortness): the SOP with the answer was
  retrieved, but the model replied NOT_FOUND.
- **q031** (how much to grind after fire cracks): the SOP was not in the top 5 (one of only
  two retrieval misses), so the model answered from a patent's eddy-current thresholds instead.
- **q052** (why descaling headers are offset in US5661884): a plausible but wrong reason; the
  patent's reason (one pump for both headers) is in the retrieved passage.
- **q020** (PPE for acid sampling): the answer was only a citation, no text.

Two patterns behind the citation and refusal errors:

- **Invented chunk ids.** 5 of the 7 invalid citations name the right document with a section
  number as the chunk number (`sop_rolled_in_scale#0003` instead of `#0000`): the SOPs are one
  chunk each but have numbered sections. Numbering the passages 1-5 in the prompt and mapping
  them back would remove this.
- **NOT_FOUND inside an answer.** q041 and q085 give a correct answer and then append
  NOT_FOUND, so they count as refusals. A refusal should be the whole reply, and the check
  should test for that.

## Maintenance reports

Three detections with the NEU-DET classes as input ([reports.json](rag/reports.json)):

| Detection | Confidence | Report |
|---|---|---|
| scratches | 0.81 | Causes and steps match the scratches SOP, but no inline citations |
| rolled-in scale | 0.76 | 5 causes, 7 steps, safety note; every item cited to the SOP |
| crazing | 0.35 | Correct causes (roll fire cracks, hot shortness), no citations; low-confidence warning added |

All three parsed as JSON. Two of three left out the citations the prompt asks for, which is
the main weakness of the report step. The citation fix above applies here too, and a report
without citations should be rejected rather than shown.

## Run 2: numbered citations and rephrased questions

Changes after run 1, all in generation:

- Passages are numbered [1]-[5] in the prompt and the model cites the numbers; the code maps
  them back to chunk ids. A number outside 1-5 is kept as invalid.
- A reply counts as a refusal only when it is NOT_FOUND and nothing else. The prompt also
  tells the model to answer the covered part and say what is missing.
- A report with an unparseable answer or uncited list items is retried once, then rejected.

30 questions were rewritten by hand without looking at the documents
([eval/rag_qa_rephrased.csv](../eval/rag_qa_rephrased.csv)), e.g. "What are the likely causes
of scratches on hot strip?" became "what usually leaves drag lines on hot coil". Each keeps
the reference answer and gold pages of its original. Results in [rag/v2](rag/v2/).

### Retrieval, same 30 questions in both wordings (600 tokens)

| Mode | Documents' wording (run 1) hit@5 / MRR@10 | Own wording hit@5 / MRR@10 |
|---|---|---|
| BM25 | 0.933 / 0.800 | **0.400** / 0.372 |
| Dense (bge-m3) | 0.967 / 0.806 | 0.767 / 0.519 |
| Hybrid (Qdrant RRF) | 1.000 / 0.864 | 0.767 / 0.498 |
| Hybrid + reranker | 1.000 / 0.883 | **0.867** / 0.594 |

Keyword search collapses when the question does not share the documents' words. Dense
retrieval keeps most of it and the reranker recovers more, so the run 1 scores were inflated
mainly for BM25. Hybrid here is no better than dense alone: the BM25 half adds noise.

### Generation

| | Run 1 | Run 2, original 101 | Run 2, rephrased 30 |
|---|---|---|---|
| Correct (LLM judge) | 81.3% | 79.1% | 33.3% |
| Answerable questions refused | 3.3% | 8.8% | **43.3%** |
| Unanswerable questions refused | 100% | 100% | - |
| Answers that cite a gold passage | 73.9% | 75.9% | 76.5% |
| Answers citing a passage that was not retrieved | 6.9% | **3.0%** | 0% |
| Reports with every item cited | 1 / 3 | 2 / 3 | |

- **Citations.** No invented chunk ids any more. The three invalid citations left are
  passage numbers above 5 (q024, q028, q061) and are reported as invalid.
- **Reports.** The rolled-in scale and crazing reports cite every item. The scratches report
  had 11 uncited items after the retry and was rejected with that reason instead of shown.
- **Refusals.** The stricter wording made the model refuse more. On the original set it now
  refuses 8 answerable questions, 4 of which it answered correctly in run 1 (q006, q014, q029,
  q034).
- **Rephrased questions.** 13 of 30 were refused, 9 of them with the gold passage in the top 5
  and 3 with it ranked first (e.g. q007r "drag lines on hot coil", q011r "tiny non-metallic specks"). The model
  does not link informal words to the documents' terms and decides the passage does not
  cover the question. By my reading 12 of 30 answers are correct (40%); the judge missed
  q017r and q023r.

Run 3 tries to fix this.

Run 2 took 45 min on two T4s: 8 min for the four retrieval modes on the rephrased set,
36 min for 131 answers, 121 judge calls and 3 reports.

## Run 3: query rewriting (tried, not kept)

Qwen first rewrote each question in the documents' technical terms; retrieval used the
question plus the rewrite, and the answer prompt was told to treat shop-floor words as the
documents' terms. Code: commit d3e0688, results in [rag/v3](rag/v3/).

| | Run 2, original 101 | Run 3, original 101 | Run 2, rephrased 30 | Run 3, rephrased 30 |
|---|---|---|---|---|
| Gold passage in top 5 | 0.978 | 0.956 | 0.867 | **0.667** |
| Correct (LLM judge) | 79.1% | 72.5% | 33.3% | 43.3% |
| Answerable questions refused | 8.8% | 12.1% | 43.3% | 36.7% |

Qwen does not know the plant vocabulary either ("drag lines" became "streaking defects",
"blotchy areas" became "mottling"), so the rewrites pulled in wrong passages: 8 rephrased
questions lost their gold passage from the top 5 and 2 gained it. Refusals on the original
set went up. Run 2's setup stays. Mapping plant words to document terms needs a glossary,
not a general 7B rewrite.

## Speed

Run 1 wall time on two T4s, from the notebook's execution log (69 min in total):

| Step | Time |
|---|---|
| Corpus download and chunking | 24 s |
| 12 retrieval runs (3 chunk sizes x 4 modes, embeddings included) | 37 min |
| Building the on-disk Qdrant collection (805 points) and a test query | 29 s |
| 101 answers, 91 judge calls and 3 reports, model load included | 30 min |

Generation works out to about 18 s per question including the judge call.

## Reproduce

```bash
pip install -e ".[rag]"
python scripts/download_corpus.py
python -m lineguard.rag.ingest
python -m lineguard.rag.evaluate --chunk-sizes 300 600 1000
python -m lineguard.rag.eval_generation          # needs a GPU with ~16 GB in total
```
