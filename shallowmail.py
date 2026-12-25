"""Show what the reranker sees for the paraphrase and no-match test queries.

    python debug_rerank.py > rerank_debug.txt
"""
import json
import re
import sqlite3

import shallowmail as sm

# For each paraphrase target: a pattern for the sentence that should match.
KEY_SENTENCE = {
    "0110": r"moved to paris",
    "0395": r"bathroom painting",
    "0435": r"dial",
}


def main():
    cases = [json.loads(line) for line in
             (sm.ROOT / "tests" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    db = sqlite3.connect(sm.DB)
    reranker = sm.Model(sm.RERANKER)

    def score(query, sender, passage):
        pair = (query, f"From: {sender}\n{passage}")
        tokens = len(reranker.tokenizer.encode(*pair).ids)
        return float(reranker.run([pair])[0][0, 0]), tokens

    for case in cases:
        if case["category"] not in ("paraphrase", "no_match"):
            continue
        trace = []
        sm.search(case["query"], case["top_k"], trace)
        fused_rank = {item[0]: i for i, item in enumerate(trace, 1)}  # before reranking
        trace.sort(key=lambda item: -item[1])
        query = " ".join(sm.tokenize(case["query"]))
        targets = case["expected_ids"]
        print(f"\n{'=' * 78}\n{case['case_id']}: {case['query']!r}  "
              f"(cut-off {sm.MIN_RERANK}, {len(trace)} candidates)")
        for rank, (n, logit, chunk) in enumerate(trace, 1):
            mail_id = db.execute("SELECT id FROM mails WHERE n=?", [n]).fetchone()[0]
            if rank <= 5 or mail_id in targets:
                mark = "  <-- TARGET" if mail_id in targets else ""
                print(f"\n#{rank} id={mail_id} logit={logit:.2f} "
                      f"(rank before reranking: {fused_rank[n]}){mark}")
                print("   | " + " ".join(chunk.split()))

        for mail_id in targets:
            n, sender, subject, body = db.execute(
                "SELECT n, sender, subject, body FROM mails WHERE id=?",
                [mail_id]).fetchone()
            if n not in {item[0] for item in trace}:
                print(f"\nTarget {mail_id} never reached the reranker.")
            print(f"\nChunking check for {mail_id}:")
            for i, chunk in enumerate(sm.chunks(subject, body), 1):
                logit, tokens = score(query, sender, chunk)
                print(f"   chunk {i}: logit={logit:.2f}, {tokens} tokens (limit 512)")
            flat = " ".join(body.split())
            for sentence in re.split(r"(?<=[.!?])\s+", flat):
                if re.search(KEY_SENTENCE.get(mail_id, r"(?!)"), sentence, re.I):
                    logit, _ = score(query, sender, sentence)
                    print(f"   key sentence alone: logit={logit:.2f}: {sentence[:200]}")
                    break


if __name__ == "__main__":
    main()
