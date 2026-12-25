"""ShallowMail: offline hybrid search over data/mails.jsonl.

    python shallowmail.py index
    python shallowmail.py search "query" --top-k 5 --json

Pipeline: SQLite FTS5 (BM25) + e5 embeddings -> reciprocal rank fusion ->
cross-encoder reranking. Nothing in this file opens a network connection.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mails.jsonl"
DB = ROOT / ".shallowmail" / "index.db"
EMBEDDER = ROOT / "models" / "e5"
RERANKER = ROOT / "models" / "reranker"

CANDIDATES = 30       # taken from each retriever, and reranked after fusion
RRF_K = 60
MIN_RERANK = 0.0      # reranker logit below this counts as "not relevant"
SHORT_QUERY = 3       # up to this many terms, a full keyword match is enough
CHUNK_WORDS, CHUNK_OVERLAP, MAX_CHUNKS = 180, 30, 10

STOPWORDS = set(
    "a an the of to in on at for and or is are was were be been am i my me we our "
    "you your he she it its they their this that these those with about from who "
    "what when where which why how do does did can could would will there some any "
    "email emails mail mails message messages sent subject find show me please".split()
)


def tokenize(text):
    return re.findall(r"[^\W_]+", text.lower())


def log(message):
    print(message, file=sys.stderr)


class Model:
    """An ONNX model plus its tokenizer, loaded from a local folder."""

    def __init__(self, folder):
        import onnxruntime
        from tokenizers import Tokenizer

        if not (folder / "model.onnx").exists():
            raise SystemExit(f"Model missing in {folder}. Run: python setup_models.py")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.no_padding()
        self.session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, items):
        """Run a batch of strings or (query, passage) pairs."""
        import numpy as np

        encoded = self.tokenizer.encode_batch(items)
        width = max(len(e.ids) for e in encoded)
        feed = {name: np.zeros((len(encoded), width), dtype=np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")}
        for row, e in enumerate(encoded):
            feed["input_ids"][row, :len(e.ids)] = e.ids
            feed["attention_mask"][row, :len(e.ids)] = e.attention_mask
            feed["token_type_ids"][row, :len(e.ids)] = e.type_ids
        output = self.session.run(
            None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        return output, feed["attention_mask"]


def embed(model, texts):
    import numpy as np

    vectors = []
    for start in range(0, len(texts), 8):
        hidden, mask = model.run(texts[start:start + 8])
        mask = mask[..., None]
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.vstack(vectors).astype(np.float32)


def fingerprint():
    return hashlib.sha256(DATA.read_bytes()).hexdigest()


def chunks(subject, body):
    words = body.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    starts = range(0, max(len(words) - CHUNK_OVERLAP, 1), step)
    return [f"{subject}\n{' '.join(words[s:s + CHUNK_WORDS])}"
            for s in list(starts)[:MAX_CHUNKS]]


def build_index():
    mails = [json.loads(line) for line in
             DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    model = Model(EMBEDDER)
    DB.parent.mkdir(exist_ok=True)
    temp = DB.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    db = sqlite3.connect(temp)
    db.executescript("""
        CREATE TABLE meta(fingerprint TEXT);
        CREATE TABLE mails(n INTEGER PRIMARY KEY, id TEXT UNIQUE,
                           subject TEXT, sender TEXT, recipients TEXT, body TEXT);
        CREATE VIRTUAL TABLE fts USING fts5(
            subject, sender, recipients, body, tokenize='unicode61');
        CREATE VIRTUAL TABLE vocab USING fts5vocab(fts, 'row');
        CREATE TABLE chunks(n INTEGER, text TEXT, vector BLOB);
    """)
    pending = []
    for n, mail in enumerate(mails, 1):
        fields = [mail.get(k) or "" for k in ("subject", "from", "to", "body")]
        db.execute("INSERT INTO mails VALUES(?,?,?,?,?,?)", [n, mail["id"], *fields])
        db.execute("INSERT INTO fts(rowid,subject,sender,recipients,body) "
                   "VALUES(?,?,?,?,?)", [n, *fields])
        pending += [(n, text) for text in chunks(fields[0], fields[3])]
    pending.sort(key=lambda item: len(item[1]))  # similar lengths, less padding
    for start in range(0, len(pending), 64):
        batch = pending[start:start + 64]
        vectors = embed(model, [f"passage: {text}" for _, text in batch])
        db.executemany("INSERT INTO chunks VALUES(?,?,?)",
                       [(n, text, v.tobytes()) for (n, text), v in zip(batch, vectors)])
        log(f"embedded {start + len(batch)}/{len(pending)} chunks")
    db.execute("INSERT INTO meta VALUES(?)", [fingerprint()])
    db.commit()
    db.close()
    os.replace(temp, DB)
    log(f"indexed {len(mails)} mails")


def open_index():
    if not DB.exists():
        raise SystemExit("No index. Run: python shallowmail.py index")
    db = sqlite3.connect(DB)
    if db.execute("SELECT fingerprint FROM meta").fetchone()[0] != fingerprint():
        raise SystemExit("mails.jsonl has changed. Run: python shallowmail.py index")
    return db


def parse(db, query):
    """Split off 'from <sender>' and 'subject <words>' filters.

    Returns (allowed row numbers or None, remaining tokens).
    """
    tokens, allowed = tokenize(query), None
    if "from" in tokens:
        senders = [(n, set(tokenize(s)))
                   for n, s in db.execute("SELECT n, sender FROM mails")]
        start = tokens.index("from")
        end, matches = start + 1, None
        while end < len(tokens) and tokens[end] not in STOPWORDS:
            wanted = set(tokens[start + 1:end + 1])
            found = {n for n, names in senders if wanted <= names}
            if not found:
                break
            matches, end = found, end + 1
        if matches:
            allowed = matches
            del tokens[start:end]
    if "subject" in tokens:
        start = tokens.index("subject")
        wanted = {t for t in tokens[start + 1:] if t not in STOPWORDS}
        found = {n for n, s in db.execute("SELECT n, subject FROM mails")
                 if wanted and wanted <= set(tokenize(s))}
        if found:
            allowed = found if allowed is None else allowed & found
            tokens = tokens[:start]
    return allowed, tokens


def one_edit(a, b):
    """True if b is one insertion, deletion, substitution or swap from a."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) != len(b):
        short, long = sorted((a, b), key=len)
        return short[i:] == long[i + 1:]
    return a[i + 1:] == b[i + 1:] or (
        a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:])


def correct(db, token):
    """Replace a word absent from the mailbox with its commonest near neighbour."""
    if len(token) < 5 or not token.isalpha():
        return token
    if db.execute("SELECT 1 FROM vocab WHERE term=?", [token]).fetchone():
        return token
    rows = db.execute("SELECT term, doc FROM vocab WHERE length(term) BETWEEN ? AND ?",
                      [len(token) - 1, len(token) + 1])
    near = [(doc, term) for term, doc in rows if one_edit(token, term)]
    if not near:
        return token
    best = max(near)[1]
    log(f"spelling: {token} -> {best}")
    return best


def keyword(db, expression, allowed):
    """Row numbers and BM25 strength for an FTS5 expression, best first."""
    rows = db.execute(
        "SELECT rowid, -bm25(fts, 3.0, 2.0, 1.0, 1.0) FROM fts "
        "WHERE fts MATCH ? ORDER BY 2 DESC, rowid", [expression])
    return [(n, s) for n, s in rows if allowed is None or n in allowed]


def search(query, top_k):
    if not tokenize(query) or top_k < 1:
        return []
    db = open_index()
    allowed, tokens = parse(db, query)
    tokens = [t if t in STOPWORDS else correct(db, t) for t in tokens]
    terms = list(dict.fromkeys(t for t in tokens if t not in STOPWORDS))
    ids = dict(db.execute("SELECT n, id FROM mails"))

    def output(ranked):
        return [{"id": ids[n], "score": round(float(s), 4)} for n, s in ranked[:top_k]]

    if not terms:  # nothing but a filter, e.g. "email from jane doe"
        return output([(n, 1.0) for n in sorted(allowed or [])])

    # Tier 1: literal keyword matches. Phrase hits score 2-3, other full hits 1-2.
    quoted = [f'"{t}"' for t in terms]
    phrase = (keyword(db, '"' + " ".join(tokens) + '"', allowed)
              if len(tokens) > 1 else [])
    exact = [(n, 2 + s / (1 + s)) for n, s in phrase]
    if len(terms) <= SHORT_QUERY:
        seen = {n for n, _ in exact}
        exact += [(n, 1 + s / (1 + s))
                  for n, s in keyword(db, " AND ".join(quoted), allowed)
                  if n not in seen]
        if exact:
            return output(exact)

    # Tier 2: hybrid retrieval, then the reranker decides what is relevant.
    import numpy as np

    text = " ".join(tokens)
    rows = [r for r in db.execute("SELECT n, text, vector FROM chunks")
            if allowed is None or r[0] in allowed]
    if not rows:
        return []
    matrix = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32)
    matrix = matrix.reshape(len(rows), -1)
    similarity = matrix @ embed(Model(EMBEDDER), [f"query: {text}"])[0]
    best_chunk = {}
    for i in np.argsort(-similarity, kind="stable"):
        best_chunk.setdefault(rows[i][0], rows[i][1])
    dense = list(best_chunk)[:CANDIDATES]
    lexical = [n for n, _ in keyword(db, " OR ".join(quoted), allowed)][:CANDIDATES]

    fused = {}
    for ranking in (lexical, dense):
        for rank, n in enumerate(ranking, 1):
            fused[n] = fused.get(n, 0) + 1 / (RRF_K + rank)
    found = {n for n, _ in exact}
    candidates = [n for n in sorted(fused, key=lambda n: (-fused[n], n))
                  if n not in found][:CANDIDATES]
    if not candidates:
        return output(exact)

    senders = dict(db.execute("SELECT n, sender FROM mails"))
    pairs = [(text, f"From: {senders[n]}\n{best_chunk[n]}") for n in candidates]
    reranker = Model(RERANKER)
    logits = []
    for start in range(0, len(pairs), 8):
        logits += reranker.run(pairs[start:start + 8])[0][:, 0].tolist()
    relevant = sorted(((n, s) for n, s in zip(candidates, logits) if s >= MIN_RERANK),
                      key=lambda pair: (-pair[1], pair[0]))
    return output(exact + [(n, 1 / (1 + math.exp(-s))) for n, s in relevant])


def main():
    parser = argparse.ArgumentParser(prog="shallowmail.py")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="build the local index")
    find = commands.add_parser("search", help="search the mailbox")
    find.add_argument("query")
    find.add_argument("--top-k", type=int, default=5)
    find.add_argument("--json", action="store_true", help="output is always JSON")
    args = parser.parse_args()
    if args.command == "index":
        build_index()
    else:
        print(json.dumps(search(args.query, args.top_k)))


if __name__ == "__main__":
    main()
