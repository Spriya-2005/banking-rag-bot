import csv, time
from rag import ask

def normalize(text):
    return text.lower().replace(",", "").replace("₹", "").replace("/-", "")

rows, results = list(csv.DictReader(open("eval_questions.csv", encoding="utf-8-sig"))), []

for i, r in enumerate(rows, 1):
    answer, pages = ask(r["question"])
    ans = normalize(answer)

    # Answer check
    if r["must_contain"] == "NOT_FOUND":
        correct = "couldn't find" in ans or "could not find" in ans
    else:
        correct = all(normalize(k) in ans for k in r["must_contain"].split("|"))

    # Retrieval check (skipped for NOT_FOUND questions)
    expected = {int(p) for p in r["expected_pages"].split("|") if p}
    hit = bool(expected & set(pages)) if expected else None

    results.append({**r, "answer": answer.replace("\n", " "), "pages": pages,
                    "retrieval_hit": hit, "correct": correct})
    print(f"{i}. {'✅' if correct else '❌'} | retrieval: {hit} | {r['question']}")
    time.sleep(4)   # stay under the free-tier per-minute limit

# Scores
n = len(results)
acc = sum(x["correct"] for x in results) / n * 100
ret = [x["retrieval_hit"] for x in results if x["retrieval_hit"] is not None]
print(f"\nAnswer accuracy: {acc:.0f}%  ({sum(x['correct'] for x in results)}/{n})")
print(f"Retrieval hit rate: {sum(ret) / len(ret) * 100:.0f}%")

# Save for review (and for the dashboard later)
with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)
print("Saved details to eval_results.csv")