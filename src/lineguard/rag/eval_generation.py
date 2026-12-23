"""Answer the whole eval set with retrieval + LLM and score the answers.

Correctness is judged by the same LLM against the reference answer, so treat it as a rough
signal and check a sample of answers/answers.jsonl by hand.

    python -m lineguard.rag.eval_generation          # original + rephrased questions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lineguard.config import load_config
from lineguard.paths import CONFIGS_DIR, REPO_ROOT, results_dir
from lineguard.rag.evaluate import load_eval, overlaps

JUDGE_SYSTEM = """You grade answers. Reply with only "yes" or "no"."""
JUDGE_USER = """Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}
Does the candidate answer contain the key facts of the reference answer without
contradicting it?"""

EXAMPLE_DETECTIONS = [
    ("scratches", 0.81, 0.75, 0.0, 0.88, 1.0),
    ("rolled_in_scale", 0.76, 0.1, 0.55, 0.5, 0.95),
    ("crazing", 0.35, 0.05, 0.1, 0.95, 0.6),
]


def rate(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    answered = [r for r in ans if not r["refused"]]
    return {
        "answerable": len(ans),
        "unanswerable": len(una),
        "correct_rate": rate(r["correct"] for r in ans),
        "false_refusal_rate": rate(r["refused"] for r in ans),
        "refusal_rate_unanswerable": rate(r["refused"] for r in una),
        "retrieval_hit@5": rate(r["gold_in_top5"] for r in ans if "gold_in_top5" in r),
        "cites_gold_rate": rate(r["cites_gold"] for r in answered),
        "uncited_answer_rate": rate(not r["citations"] for r in answered),
        "invalid_citation_rate": rate(bool(r["invalid_citations"]) for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "rag.yaml")
    ap.add_argument("--eval", type=Path, action="append", help="repeat for several files")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    import numpy as np

    from lineguard.rag.generate import Generator, search_query
    from lineguard.rag.ingest import chunks_path, embeddings_path, load_chunks
    from lineguard.rag.report import Detection, generate_report
    from lineguard.rag.retriever import HybridRetriever

    path = chunks_path(cfg["chunking"]["max_tokens"])
    emb = embeddings_path(path, cfg["embedding_model"])
    retriever = HybridRetriever(
        load_chunks(path),
        cfg["embedding_model"],
        cfg["reranker_model"],
        cfg["retrieval"]["candidates"],
        cfg["retrieval"]["rrf_k"],
        embeddings=np.load(emb) if emb.exists() else None,
        location=":memory:",
    )
    gen = Generator(cfg["generation"]["model"], cfg["generation"]["max_new_tokens"])
    k = cfg["retrieval"]["top_k"]
    rewrite = cfg["generation"].get("rewrite_query", False)

    out_dir = results_dir() / "rag"
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / "answers.jsonl"
    done = {}
    if answers_path.exists():  # resume after a crash
        with answers_path.open(encoding="utf-8") as f:
            done = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    eval_files = args.eval or [
        REPO_ROOT / "eval" / "rag_qa.jsonl",
        REPO_ROOT / "eval" / "rag_qa_rephrased.csv",
    ]
    questions = []
    for path in eval_files:
        if path.exists():
            name = "rephrased" if path.suffix == ".csv" else "original"
            questions += [{**q, "set": name} for q in load_eval(path)]
    rows = []
    out = answers_path.open("a", encoding="utf-8")
    for q in questions:
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        rewritten = gen.rewrite(q["question"]) if rewrite else None
        chunks = retriever.search(search_query(q["question"], rewritten), k=k)
        res = gen.answer(q["question"], chunks, rewritten)
        row = {"id": q["id"], "set": q["set"], "type": q["type"], "question": q["question"], **res}
        if rewritten:
            row["rewritten"] = rewritten
        if "source_id" in q:
            row["source_id"] = q["source_id"]
        row["retrieved"] = [c.chunk_id for c in chunks]
        if q["type"] != "unanswerable":
            row["gold_in_top5"] = any(overlaps(vars(c), g) for c in chunks for g in q["gold"])
            cited = [c for c in chunks if c.chunk_id in res["citations"]]
            row["cites_gold"] = any(overlaps(vars(c), g) for c in cited for g in q["gold"])
            verdict = gen.chat(
                JUDGE_SYSTEM,
                JUDGE_USER.format(
                    question=q["question"], reference=q["answer"], candidate=res["answer"]
                ),
            )
            row["correct"] = (not res["refused"]) and verdict.strip().lower().startswith("yes")
        rows.append(row)
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        print(row["id"], "refused" if res["refused"] else row.get("correct"))
    out.close()

    summary = {
        "generator": cfg["generation"]["model"],
        "judge": cfg["generation"]["model"],
        "rewrite_query": rewrite,
        "sets": {name: summarize([r for r in rows if r["set"] == name]) for name in
                 dict.fromkeys(r["set"] for r in rows)},
    }
    (out_dir / "generation.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))

    reports = [
        generate_report(Detection(*d), retriever, gen, k=k) for d in EXAMPLE_DETECTIONS
    ]
    (out_dir / "reports.json").write_text(json.dumps(reports, indent=1, ensure_ascii=False))
    summary["reports_accepted"] = sum(r["accepted"] for r in reports)
    summary["reports"] = len(reports)
    (out_dir / "generation.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
