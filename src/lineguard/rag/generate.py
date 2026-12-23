"""Answer questions and write maintenance reports from retrieved chunks with an open LLM."""

from __future__ import annotations

import json
import re

from lineguard.rag.ingest import Chunk

NOT_FOUND = "NOT_FOUND"

ANSWER_SYSTEM = f"""You are a maintenance assistant for a hot strip steel mill.
Answer the question using only the numbered context passages. After each statement, cite
the passage number in square brackets, e.g. [2] or [1][3]. Be concise.
People on the line describe defects, equipment and processes in their own words. Treat
those words as the passages' terms for the same thing.
If the passages answer only part of the question, answer that part and say what is missing.
Reply with only {NOT_FOUND} and nothing else only if no passage is about the question's topic."""

REWRITE_SYSTEM = """You turn questions from steel mill workers into search queries.
Rewrite the question in the technical terms used in hot rolling and maintenance documents
(defect names, equipment, processes). Keep its meaning and do not answer it.
Reply with the rewritten question only, on one line."""

REPORT_SYSTEM = """You are a maintenance assistant for a hot strip steel mill.
Write a maintenance report for the detected defect using only the numbered context passages.
Reply with a JSON object with these keys:
  "defect": string,
  "probable_causes": list of strings,
  "maintenance_steps": list of strings,
  "safety_notes": list of strings
End every list item with the number of the passage it comes from in square brackets,
e.g. "Check the descaler pressure [2]". Leave a list empty if the passages say nothing about it."""

REPORT_REMINDER = """Your last report had list items without a passage number. Write it again:
every list item must end with the passage number it comes from, e.g. [1]."""

REPORT_LISTS = ("probable_causes", "maintenance_steps", "safety_notes")

CITATION = re.compile(r"\[([A-Za-z0-9_]+#\d{4})\]")  # [doc#0003], kept for old outputs
NUMBERED = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [2] or [1, 3]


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
        n = len(parts) + 1
        parts.append(f"[{n}] {c.title} (pages {c.page_start}-{c.page_end})\n{text}")
    return "\n\n".join(parts)


def extract_citations(text: str) -> list[str]:
    return list(dict.fromkeys(CITATION.findall(text)))


def resolve_citations(text: str, chunk_ids: list[str]) -> tuple[str, list[str], list[str]]:
    """Map passage numbers back to chunk ids.

    Returns the text with [n] replaced by [chunk_id], the cited chunk ids, and the citations
    that point to no retrieved passage (a number out of range, or an unknown chunk id).
    """
    cited, invalid = [], []

    def sub(m: re.Match) -> str:
        out = []
        for num in re.split(r"\s*,\s*", m.group(1)):
            i = int(num)
            if 1 <= i <= len(chunk_ids):
                cited.append(chunk_ids[i - 1])
                out.append(f"[{chunk_ids[i - 1]}]")
            else:
                invalid.append(f"[{i}]")
                out.append(f"[{i}?]")
        return "".join(out)

    resolved = NUMBERED.sub(sub, text)
    for cid in CITATION.findall(text):  # the model copied a chunk id instead of a number
        (cited if cid in chunk_ids else invalid).append(cid)
    return resolved, list(dict.fromkeys(cited)), list(dict.fromkeys(invalid))


def is_refusal(text: str) -> bool:
    """A refusal is a reply that is NOT_FOUND and nothing else (citations and punctuation aside)."""
    upper = text.upper()
    rest = CITATION.sub("", NUMBERED.sub("", upper)).replace(NOT_FOUND, "")
    return NOT_FOUND in upper and not re.search(r"[A-Z0-9]", rest)


def clean_rewrite(text: str, question: str) -> str:
    """First line of the model's rewrite, without a label or quotes; the question if unusable."""
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"^(rewritten( question)?|query|search query)\s*:\s*", "", line, flags=re.I)
    line = line.strip().strip('"\'').strip()
    if not line or len(line) > 4 * max(len(question), 50):
        return question
    return line


def search_query(question: str, rewritten: str | None) -> str:
    """Retrieve on both wordings, so a bad rewrite cannot lose the original words."""
    if not rewritten or rewritten == question:
        return question
    return f"{question}\n{rewritten}"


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

    def chat(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    def rewrite(self, question: str) -> str:
        return clean_rewrite(self.chat(REWRITE_SYSTEM, question, max_new_tokens=64), question)

    def answer(self, question: str, chunks: list[Chunk], rewritten: str | None = None) -> dict:
        import torch

        try:
            text = self._answer(question, chunks, rewritten)
        except torch.OutOfMemoryError:  # rare very long prompt: retry with the top 3 passages
            torch.cuda.empty_cache()
            chunks = chunks[:3]
            text = self._answer(question, chunks, rewritten)
        resolved, cited, invalid = resolve_citations(text, [c.chunk_id for c in chunks])
        return {
            "answer": resolved,
            "raw_answer": text,
            "refused": is_refusal(text),
            "citations": cited,
            "invalid_citations": invalid,
        }

    def _answer(self, question: str, chunks: list[Chunk], rewritten: str | None = None) -> str:
        user = f"Context:\n{format_context(chunks, self.tokenizer)}\n\nQuestion: {question}"
        if rewritten and rewritten != question:
            user += f"\nIn technical terms: {rewritten}"
        return self.chat(ANSWER_SYSTEM, user)

    def report(self, query: str, chunks: list[Chunk]) -> dict:
        """Write a report; retry once if it is unreadable or items lack citations, then reject."""
        user = f"Context:\n{format_context(chunks, self.tokenizer)}\n\nDetection: {query}"
        report = self._report(self.chat(REPORT_SYSTEM, user), chunks)
        if not report["parsed"] or report["uncited_items"]:
            report = self._report(self.chat(REPORT_SYSTEM, f"{user}\n\n{REPORT_REMINDER}"), chunks)
            report["retried"] = True
        report["accepted"] = report["parsed"] and not report["uncited_items"]
        if not report["accepted"]:
            report["rejected_reason"] = (
                "could not parse the report"
                if not report["parsed"]
                else f"{report['uncited_items']} list items without a citation"
            )
        return report

    def _report(self, text: str, chunks: list[Chunk]) -> dict:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            report = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            report = {}
        if not isinstance(report, dict):
            report = {}
        report.pop("citations", None)
        ids = [c.chunk_id for c in chunks]
        cited, invalid, uncited = [], [], 0
        for key in REPORT_LISTS:
            items = report.get(key) if isinstance(report.get(key), list) else []
            resolved_items = []
            for item in items:
                resolved, c, bad = resolve_citations(str(item), ids)
                resolved_items.append(resolved)
                cited += c
                invalid += bad
                uncited += not c
            report[key] = resolved_items
        report["citations"] = list(dict.fromkeys(cited))
        report["invalid_citations"] = list(dict.fromkeys(invalid))
        report["uncited_items"] = uncited
        report["parsed"] = "defect" in report
        return report
