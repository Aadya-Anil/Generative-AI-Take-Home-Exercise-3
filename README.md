# Exercise 3: ShallowMail- Build your drawing

Each line of `data/mails.jsonl` is one mail: `id`, `subject`, `from`, `to`, `body`.

## AI Model Used
- **Claude Code** - test design, one-shot implementation, debugging, and Step 4 reranker evaluation.

## Setup 
1. Create and activate a virtual environment, then install dependencies:
```
   pip install -r requirements.txt

```

2. Generate your local mailbox (`data/mails.jsonl`):

```
python get_mailbox.py 12611119
```

3. Download the local models (`bge-reranker-base` and the local embedding model):

```
python setup_models.py

```

1. Build the local search index from `data/mails.jsonl`:

```
python shallowmail.py index

```

## Running Offline

Disconnect from the internet and run:

- **Run the 15-case test suite:**

```
python tests/run_tests.py

```

- **Run the reranker diagnostic (original + fresh cases):**

```
python debug_rerank.py > rerank_debug.txt

```


## Development Process & Results

### Step 1: How Will You Test It?

- **Goal:** Agree on the CLI/search interface and build a 15-case test suite (`tests/cases.jsonl` and `tests/run_tests.py`) before building the system or sharing the architecture.
- **What we did:** Defined 5 test categories (3 cases each): `exact`, `field`, `paraphrase`, `no_match`, and `robustness`. Committed the test suite before implementation.

### Step 2: One-Shot Build

* **Goal:** Build a working first version of ShallowMail in one pass from the Exercise 2 architecture sketch and test interface.
* **What we did:** Generated `shallowmail.py` and `setup_models.py` and committed the one-shot build. (The initial build used `ms-marco-MiniLM` as the reranker with a `0.0` score cut-off instead of `bge-reranker`.)

### Step 3: Test It (Offline Verification & Pushback)

* **Goal:** Run the test suite offline, inspect failures, push back on assumptions, and verify whether simple parameter tweaks could fix them.
* **Initial Test Result (12/15 passed, 0 errors):**
  * `exact`: 3/3, `field`: 3/3, `no_match`: 3/3, `robustness`: 3/3
  * `paraphrase`: **0/3** (all three returned `[]`)
* **Pushback to Claude:** Rather than immediately swapping out the reranker, I pushed back and asked for a debug trace (`debug_rerank.py`) printing the top 5 candidates, their raw reranker scores, and the exact text chunks seen by the reranker for the 3 paraphrase queries vs. the 3 no-match queries—to check whether the `0.0` cut-off or email chunking was causing the misses.
* **Debug Result (** **ms-marco-MiniLM** **):**
  * Chunking was **not** the issue (all chunks were under the 512-token limit).
  * Scores overlapped completely: the 3 paraphrase targets scored **\-9.27** **to** **\-10.88**, while the best no-match candidates scored **\-7.70** **to** **\-10.12** (e.g., `"wedding cake tasting"` scored `-7.70`, beating every true paraphrase target). No single cut-off could separate them.

### Step 4: Improve One Thing (`bge-reranker-base` + Fresh Holdout Cases)

* **Goal:** Swap in `bge-reranker-base` (from the original Exercise 2 design) as a single focused change, and add fresh holdout cases (`tests/cases_fresh.jsonl`: `paraphrase-04` to `06` and `no_match-04` to `05`) before tuning any cut-off so we wouldn't overfit to the original 6 queries.
* **Diagnostic Result (** **debug_rerank.py** **, run offline in &lt;5 mins for 11 queries):**
  * **Better ordering:** Retrieved targets ranked 9th, 2nd, 1st, and 2nd.
  * **Original set:** Lowest target `-5.35`, highest no-match `-5.19` (overlap `-0.15`). A cut-off of `-4.8` separates 2/3 paraphrases from all 3 no-matches.
  * **Fresh holdout set:** Lowest target `-5.34`, highest no-match `-3.76` (overlap `-1.58`). Both fresh no-matches (`-3.76`, `-3.86`) scored higher than all three fresh paraphrases (`-3.91`, `-5.04`, `-5.34`).
  * **Uncovered bugs:** `paraphrase-04` and `paraphrase-06` were never retrieved into the top 30 candidates (`rank=None`), and the spellchecker mangled valid words (`nearer -> bearer`, `dentist -> dentists`).
* **Pushback to Claude:** Pointed out that while `-4.8` passes the original suite, the fresh no-match queries still outscore the fresh paraphrases—asking whether to record a cut-off run or conclude that the reranker alone cannot solve rejection.
* **Final Step 4 Result ( **MIN_RERANK = -4.8** , run offline):**
  * **Original suite (** **python tests/run_tests.py** **):** **14/15 (** **SUITE PASSED** **)** — `exact` 3/3, `field` 3/3, `paraphrase` 2/3, `no_match` 3/3, `robustness` 3/3, 0 errors.
 
  * **Honest takeaway:** `bge-reranker-base` improved candidate ordering and brought the original suite to 14/15, but the `-4.8` cut-off is fitted to the original cases (fresh set: `1/3` paraphrase, `0/2` no-match). Fixing the remaining misses would require addressing initial retrieval/spelling and adding a local LLM relevance check for no-match rejection.
