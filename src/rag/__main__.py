"""Command line entry point: python -m rag {ingest,ask,eval}"""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="rebuild the vector index from the documents")
    p_ingest.add_argument("--docs", type=Path, default=Path("data/docs"))

    p_ask = sub.add_parser("ask", help="answer a question from the indexed documents")
    p_ask.add_argument("question")
    p_ask.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder")
    p_ask.add_argument("--top", type=int, default=5, help="chunks passed to the LLM")
    p_ask.add_argument(
        "--min-score", type=float, default=None,
        help="abstain below this re-ranker score (default: ABSTAIN_MIN_SCORE)",
    )

    p_eval = sub.add_parser("eval", help="compare dense retrieval with and without re-ranking")
    p_eval.add_argument("--dataset", type=Path, default=Path("eval/questions.jsonl"))
    p_eval.add_argument("--docs", type=Path, default=Path("data/docs"))
    p_eval.add_argument("--unanswerable", type=Path, default=Path("eval/unanswerable.jsonl"))
    p_eval.add_argument("-k", type=int, default=5)
    p_eval.add_argument("--candidates", type=int, default=20)

    args = parser.parse_args()

    if args.command == "ingest":
        from .ingest import ingest

        print(f"Indexed {ingest(args.docs)} chunks from {args.docs}")

    elif args.command == "ask":
        from .config import settings
        from .pipeline import ask
        from .trace import write

        min_score = settings.abstain_min_score if args.min_score is None else args.min_score
        trace = ask(args.question, use_rerank=not args.no_rerank, top=args.top, min_score=min_score)
        print(trace.answer)
        print("\nSources:")
        for hit in trace.context:
            print(f"  [{hit['chunk_id']}] score={hit['score']:.3f}")
        if trace.abstained:
            print(f"\nAbstained ({trace.abstained}).")
        if trace.invalid_citations:
            print(f"\nWarning: cited chunks that were not in the context: {trace.invalid_citations}")
        path = write(trace, settings.trace_dir)
        timings = ", ".join(f"{stage} {ms:.0f} ms" for stage, ms in trace.timings_ms.items())
        print(f"\nTrace {trace.id} -> {path} ({timings})")

    elif args.command == "eval":
        from .evaluate import run_abstention_eval, run_eval

        report = run_eval(args.dataset, args.docs, k=args.k, candidates=args.candidates)
        print(f"{report.questions} questions, top-{report.candidates} candidates re-ranked to top-{report.k}")
        print(f"First-stage Recall@{report.candidates}: {report.candidate_recall:.3f}\n")
        print(report.table())

        if args.unanswerable.exists():
            sweep = run_abstention_eval(args.dataset, args.unanswerable, candidates=args.candidates)
            print(f"\nAbstention gate: {sweep.answerable} answerable vs {sweep.unanswerable} unanswerable questions")
            print("(answered = top re-ranked score >= threshold; the LLM is skipped below it)\n")
            print(sweep.table())
            print(f"\nSuggested ABSTAIN_MIN_SCORE={sweep.best.threshold:.2f}")


if __name__ == "__main__":
    main()
