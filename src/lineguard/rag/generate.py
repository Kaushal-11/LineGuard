"""Answer questions and write maintenance reports from retrieved chunks with an open LLM."""

from __future__ import annotations

import json
import re

from lineguard.rag.ingest import Chunk
from lineguard.rag.report import validate_citations

NOT_FOUND = "NOT_FOUND"

ANSWER_SYSTEM = f"""You are a maintenance assistant for a hot strip steel mill.
Answer the question using only the context passages. Cite the passage id in square
brackets after each statement, e.g. [us5235840#0003]. Be concise.
If the context does not contain the answer, reply with exactly: {NOT_FOUND}"""

REPORT_SYSTEM = """You are a maintenance assistant for a hot strip steel mill.
Write a maintenance report for the detected defect using only the context passages.
Reply with a JSON object with these keys:
  "defect": string,
  "probable_causes": list of strings,
  "maintenance_steps": list of strings,
  "safety_notes": list of strings,
  "citations": list of passage ids used
End every list item with the passage id it comes from in square brackets.
Leave a list empty if the context says nothing about it."""

CITATION = re.compile(r"\[([A-Za-z0-9_]+#\d{4})\]")


CHUNK_TOKENS = 900
DOT_LEADER = re.compile(r"(?:\s?\.){4,}")


def compact(text: str) -> str:
    """Drop table-of-contents dot leaders, which cost the LLM thousands of tokens."""
    return re.sub(r"[ \t]{2,}", " ", DOT_LEADER.sub(" ... ", text))


def format_context(chunks: list[Chunk], tokenizer=None, max_tokens: int = CHUNK_TOKENS) -> str:
    parts = []
    for c in chunks:
        text = compact(c.text)
        if tokenizer is not None:
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if len(ids) > max_tokens:
                text = tokenizer.decode(ids[:max_tokens]) + " [...]"
        parts.append(f"[{c.chunk_id}] {c.title} (pages {c.page_start}-{c.page_end})\n{text}")
    return "\n\n".join(parts)


def extract_citations(text: str) -> list[str]:
    return list(dict.fromkeys(CITATION.findall(text)))


def gpu_memory_budget(headroom_gib: float = 3.5) -> dict | None:
    """Per-GPU weight budget that keeps room for activations on every card.

    Without it, device_map="auto" fills GPU 0 first, which also holds the embedding and
    reranker models, and long prompts then run out of memory there.
    """
    import torch

    if not torch.cuda.is_available():
        return None
    budget = {}
    for i in range(torch.cuda.device_count()):
        free_gib = torch.cuda.mem_get_info(i)[0] / 2**30
        budget[i] = f"{max(1, int(free_gib - headroom_gib))}GiB"
    return budget


class Generator:
    def __init__(self, model_name: str, max_new_tokens: int = 800):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map="auto",
            max_memory=gpu_memory_budget(),
        )
        self.max_new_tokens = max_new_tokens

    def chat(self, system: str, user: str) -> str:
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    def answer(self, question: str, chunks: list[Chunk]) -> dict:
        import torch

        try:
            text = self._answer(question, chunks)
        except torch.OutOfMemoryError:  # rare very long prompt: retry with the top 3 passages
            torch.cuda.empty_cache()
            chunks = chunks[:3]
            text = self._answer(question, chunks)
        cited = extract_citations(text)
        return {
            "answer": text,
            "refused": NOT_FOUND in text,
            "citations": cited,
            "invalid_citations": validate_citations(cited, [c.chunk_id for c in chunks]),
        }

    def _answer(self, question: str, chunks: list[Chunk]) -> str:
        user = f"Context:\n{format_context(chunks, self.tokenizer)}\n\nQuestion: {question}"
        return self.chat(ANSWER_SYSTEM, user)

    def report(self, query: str, chunks: list[Chunk]) -> dict:
        context = format_context(chunks, self.tokenizer)
        text = self.chat(REPORT_SYSTEM, f"Context:\n{context}\n\nDetection: {query}")
        m = re.search(r"\{.*\}", text, re.S)
        try:
            report = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            report = {}
        cited = extract_citations(text)
        report["citations"] = cited
        report["invalid_citations"] = validate_citations(cited, [c.chunk_id for c in chunks])
        report["parsed"] = bool(m) and "defect" in report
        return report
