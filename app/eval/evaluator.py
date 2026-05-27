"""
Evaluation module for the RAG pipeline.

Two metrics are measured:
  - Retrieval hit rate: did the expected chunks appear in the top-k results?
  - Keyword score:     do expected keywords appear in the generated answer?

These are intentionally simple — they require no external LLM judge and can
run offline. For production, replace keyword_score with an LLM-as-judge call.
"""

from dataclasses import dataclass, field

from app.core.models import Chunk
from app.generation.generator import generate_answer
from app.retrieval.retriever import retrieve


@dataclass
class EvalCase:
    """A single evaluation question with expected outputs."""
    question: str
    expected_keywords: list[str] = field(default_factory=list)
    # chunk_ids that SHOULD appear in the retrieval results (optional)
    relevant_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    question: str
    answer: str
    retrieved_chunk_ids: list[str]
    keyword_hits: int
    keyword_total: int
    retrieval_hits: int
    retrieval_total: int

    @property
    def keyword_score(self) -> float:
        """Fraction of expected keywords found in the answer (0.0 – 1.0)."""
        if self.keyword_total == 0:
            return 1.0
        return self.keyword_hits / self.keyword_total

    @property
    def retrieval_score(self) -> float:
        """Fraction of expected chunks that appeared in top-k results (0.0 – 1.0)."""
        if self.retrieval_total == 0:
            return 1.0
        return self.retrieval_hits / self.retrieval_total


def evaluate(cases: list[EvalCase], top_k: int | None = None) -> list[EvalResult]:
    """
    Runs every eval case through the full RAG pipeline and returns scored results.
    Calls the LLM for each case — make sure GEMINI_API_KEY is set in .env.
    """
    results: list[EvalResult] = []

    for case in cases:
        chunks: list[Chunk] = retrieve(case.question, top_k=top_k)
        gen = generate_answer(case.question, chunks)

        retrieved_ids = [c.chunk_id for c in chunks]
        answer_lower = gen.answer.lower()

        keyword_hits = sum(
            1 for kw in case.expected_keywords if kw.lower() in answer_lower
        )
        retrieval_hits = sum(
            1 for cid in case.relevant_chunk_ids if cid in retrieved_ids
        )

        results.append(
            EvalResult(
                question=case.question,
                answer=gen.answer,
                retrieved_chunk_ids=retrieved_ids,
                keyword_hits=keyword_hits,
                keyword_total=len(case.expected_keywords),
                retrieval_hits=retrieval_hits,
                retrieval_total=len(case.relevant_chunk_ids),
            )
        )

    return results


def print_report(results: list[EvalResult]) -> None:
    """Prints a human-readable evaluation report to stdout."""
    total = len(results)
    if total == 0:
        print("No evaluation results.")
        return

    avg_keyword = sum(r.keyword_score for r in results) / total
    avg_retrieval = sum(r.retrieval_score for r in results) / total

    print("\n" + "=" * 60)
    print(f"  EVALUATION REPORT  ({total} questions)")
    print("=" * 60)
    print(f"  Avg keyword score:   {avg_keyword:.1%}")
    print(f"  Avg retrieval score: {avg_retrieval:.1%}")
    print("=" * 60)

    for i, result in enumerate(results, 1):
        status = "✓" if result.keyword_score >= 0.5 else "✗"
        print(f"\n[{i}] {status} {result.question}")
        print(f"    Keyword score:   {result.keyword_score:.1%} "
              f"({result.keyword_hits}/{result.keyword_total})")
        print(f"    Retrieval score: {result.retrieval_score:.1%} "
              f"({result.retrieval_hits}/{result.retrieval_total})")
        print(f"    Retrieved:       {', '.join(result.retrieved_chunk_ids) or 'none'}")
        print(f"    Answer snippet:  {result.answer[:120]}...")
