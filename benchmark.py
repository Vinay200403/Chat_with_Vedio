"""Usage: python benchmark.py <youtube_url>
questions.csv needs: question,expected_seconds (the moment YOU found by watching)."""
import csv
import math
import re
import statistics
import sys
import time

import core

video_id = core.extract_video_id(sys.argv[1])
collection = core.index_video_transcript(video_id)
starts = sorted(m["start_seconds"] for m in collection.get()["metadatas"])


def covers(cited, expected):
    """True if the expected moment falls in the cited section (10 s slack)."""
    if cited not in starts:
        return False
    end = next((s for s in starts if s > cited), float("inf"))
    return cited - 10 <= expected <= end + 10


rows, failed = [], 0
for item in csv.DictReader(open("questions.csv", encoding="utf-8")):
    try:
        r = core.query_video(collection, item["question"])
    except Exception as e:
        failed += 1
        print("FAILED:", item["question"], e)
        continue
    cited = [int(n) for block in re.findall(r"\[([\d\ss,]+)\]", r["llm_answer"])
             for n in re.findall(r"\d+", block)]
    hit = any(covers(c, int(item["expected_seconds"])) for c in cited)
    rows.append({"question": item["question"], "hit": int(hit), "cited": cited,
                 **{k: round(v, 3) for k, v in r["timings"].items()}})
    print(f"{'HIT ' if hit else 'MISS'} {r['timings']['total']:.2f}s  {item['question']}")
    time.sleep(30)  # stay under free-tier rate limits

if not rows:
    sys.exit("No successful questions.")

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

totals = sorted(r["total"] for r in rows)
hits = sum(r["hit"] for r in rows)
p95 = totals[math.ceil(0.95 * len(totals)) - 1]
print(f"\nAnswered {len(rows)}, failed {failed}")
print(f"Timestamp accuracy: {hits}/{len(rows)} = {100 * hits / len(rows):.0f}%")
print(f"Latency: average {statistics.mean(totals):.2f}s, p95 {p95:.2f}s")
