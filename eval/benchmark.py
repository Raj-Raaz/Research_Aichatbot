import json
import time
from statistics import mean

from eval.retrieval_eval import QUESTIONS_FILE
from src.cache import store
from src.generator import answer

questions = json.loads(QUESTIONS_FILE.read_text())[:5]

fresh_times = []
cached_times = []

for item in questions:
    question = item["question"]

    start = time.perf_counter()
    result = answer(question, use_cache=False)
    fresh_time = time.perf_counter() - start

    if not result["citations"]:
        continue

    store(question, result)

    start = time.perf_counter()
    cached_result = answer(question, use_cache=True)
    cached_time = time.perf_counter() - start

    if cached_result["cached"]:
        fresh_times.append(fresh_time)
        cached_times.append(cached_time)

        print(
            f"Fresh: {fresh_time:.3f}s | "
            f"Cached: {cached_time:.3f}s"
        )

if fresh_times:
    fresh_avg = mean(fresh_times)
    cached_avg = mean(cached_times)

    reduction = (1 - cached_avg / fresh_avg) * 100

    print(f"\nSuccessful pairs: {len(fresh_times)}")
    print(f"Average fresh latency: {fresh_avg:.3f}s")
    print(f"Average cached latency: {cached_avg:.3f}s")
    print(f"Latency reduction: {reduction:.2f}%")
    print(f"Speedup: {fresh_avg / cached_avg:.2f}x")
else:
    print("No successful cache hits to benchmark.")