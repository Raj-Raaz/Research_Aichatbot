import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import RateLimitError
from langchain_groq import ChatGroq
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference
from ragas.run_config import RunConfig

from eval.retrieval_eval import QUESTIONS_FILE, is_match
from src.config import JUDGE_MODEL
from src.generator import answer

load_dotenv()

EVAL_DIR = Path(__file__).parent
RESULTS_FILE = EVAL_DIR / "results.json"
SETTINGS = {"hybrid": False, "rerank": True}


def citation_scores(results: list[dict], questions: list[dict]) -> tuple[float, float]:
    questions_hit = 0
    correct = total = 0

    for result, item in zip(results, questions):
        flags = [is_match(c, item) for c in result["citations"]]
        questions_hit += any(flags)
        correct += sum(flags)
        total += len(flags)

    precision = correct / total if total else 0.0
    return questions_hit / len(questions), precision


def generate(question: str, use_reranker: bool) -> dict:
    while True:
        try:
            return answer(question, use_cache=False, use_reranker=use_reranker)
        except RateLimitError:
            print("Rate limit reached, waiting 5 minutes...")
            time.sleep(300)


def generate_all(name: str, questions: list[dict]) -> list[dict]:
    progress_file = EVAL_DIR / f"progress_{name}.json"
    done = json.loads(progress_file.read_text()) if progress_file.exists() else {}

    results = []
    for q in questions:
        key = q["question"]
        if key not in done:
            done[key] = generate(key, SETTINGS[name])
            progress_file.write_text(json.dumps(done))
        results.append(done[key])
    return results


def save_outputs(name: str, questions: list[dict], results: list[dict]) -> None:
    rows = [
        {
            "question": q["question"],
            "labeled": f"{q['paper_id']}.pdf pages {q['pages']}",
            "cited": [f"{c['paper']} p.{c['page']}" for c in r["citations"]],
            "answer": r["answer"],
        }
        for q, r in zip(questions, results)
    ]
    path = EVAL_DIR / f"outputs_{name}.json"
    path.write_text(json.dumps(rows, indent=2))


def save_scores(name: str, scores: dict[str, float]) -> None:
    saved = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
    saved[name] = scores
    RESULTS_FILE.write_text(json.dumps(saved, indent=2))


def run(name: str, limit: int | None = None) -> dict[str, float]:
    questions = json.loads(QUESTIONS_FILE.read_text())[:limit]
    results = generate_all(name, questions)
    save_outputs(name, questions, results)

    citation_hit, citation_precision = citation_scores(results, questions)

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": q["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
            }
            for q, r in zip(questions, results)
        ]
    )
    judge = LangchainLLMWrapper(ChatGroq(model=JUDGE_MODEL, temperature=0))
    report = evaluate(
        dataset,
        metrics=[Faithfulness(), LLMContextPrecisionWithoutReference()],
        llm=judge,
        run_config=RunConfig(max_workers=2, timeout=180),
    )
    ragas_scores = report.to_pandas().select_dtypes("number").mean().to_dict()

    return {
        "citation_hit": citation_hit,
        "citation_precision": citation_precision,
        **ragas_scores,
    }


if __name__ == "__main__":
    names = [sys.argv[1]] if len(sys.argv) > 1 else list(SETTINGS)
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None

    for name in names:
        scores = {k: round(v, 2) for k, v in run(name, limit).items()}
        print(f"{name}: {scores}")
        save_scores(name, scores)
        (EVAL_DIR / f"progress_{name}.json").unlink(missing_ok=True)
