"""Cosine / BM25+RRF; child search -> optional parent expansion."""

import collections, json, math, re, time
from pathlib import Path
import numpy as np
from .index import load

CONFIGS = ("baseline", "hybrid", "parent", "hybrid_parent")


def tokens(text):
    return re.findall(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)*", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [collections.Counter(tokens(t)) for t in texts]
        self.lengths = [sum(x.values()) for x in self.docs]
        self.avg = sum(self.lengths) / len(self.docs)
        self.k1 = k1
        self.b = b
        df = collections.Counter(w for d in self.docs for w in d)
        self.idf = {
            w: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5))
            for w, n in df.items()
        }

    def score(self, query):
        scores = []
        for d, length in zip(self.docs, self.lengths):
            score = 0
            for w in set(tokens(query)):
                f = d.get(w, 0)
                if f:
                    score += (
                        self.idf[w]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
                    )
            scores.append(score)
        return np.array(scores)


def rrf(dense, lexical, limit=20, constant=60):
    values = np.zeros(len(dense))
    for order in [
        np.argsort(-dense, kind="stable")[:limit],
        np.argsort(-lexical, kind="stable")[:limit],
    ]:
        for rank, i in enumerate(order, 1):
            values[i] += 1 / (constant + rank)
    return np.argsort(-values, kind="stable"), values


class Retriever:
    def __init__(self, root, encoder):
        self.root = Path(root)
        self.encoder = encoder
        self.meta, self.vectors = load(root)
        self.children = self.meta["children"]
        self.parents = {x["id"]: x for x in self.meta["parents"]}
        self.bm25 = BM25(
            [f'{x["title"]} {x["heading"]} {x["text"]}' for x in self.children]
        )
        path = self.root / "data/calibration.json"
        self.threshold = (
            json.loads(path.read_text())["threshold"] if path.exists() else None
        )

    def search(self, query, config="hybrid_parent", k=3, *, gating=True):
        if (
            config not in CONFIGS
            or not isinstance(query, str)
            or not query.strip()
            or len(query) > 2000
            or type(k) != int
            or not 1 <= k <= 5
        ):
            raise ValueError("invalid search arguments")
        start = time.perf_counter()
        v = self.encoder.encode([query])[0]
        embedding_s = time.perf_counter() - start
        return self.rank(
            query, v, config, k, gating=gating, embedding_seconds=embedding_s
        )

    def rank(self, query, v, config, k=3, *, gating=True, embedding_seconds=0):
        start = time.perf_counter()
        dense = self.vectors @ v
        lexical = self.bm25.score(query)
        if config in ["hybrid", "hybrid_parent"]:
            order, scores = rrf(dense, lexical)
        else:
            order = np.argsort(-dense, kind="stable")
            scores = dense
        selected = []
        seen = set()
        # Для всех конфигураций три разных раздела: parent не вытесняет дублями другие источники.
        for i in order:
            c = self.children[int(i)]
            sid = c["section_id"]
            if sid in seen:
                continue
            seen.add(sid)
            selected.append(
                {
                    "child": c,
                    "dense_score": float(dense[i]),
                    "bm25_score": float(lexical[i]),
                    "ranking_score": float(scores[i]),
                }
            )
            if len(selected) >= k:
                break
        best = float(dense.max())
        rejected = bool(gating and self.threshold is not None and best < self.threshold)
        contexts = []
        if not rejected:
            for item in selected:
                c = item["child"]
                source = (
                    self.parents[c["section_id"]]
                    if config in ["parent", "hybrid_parent"]
                    else c
                )
                contexts.append(
                    {
                        k: source[k]
                        for k in [
                            "id",
                            "section_id",
                            "doc_id",
                            "title",
                            "heading",
                            "path",
                            "version",
                            "text",
                        ]
                    }
                )
        # JSON serialization overhead included in measured context and prompt volume.
        context = json.dumps(contexts, ensure_ascii=False)
        from .evidence import payload

        answer_payload = json.dumps(payload(contexts), ensure_ascii=False)
        return {
            "config": config,
            "query": query,
            "k": k,
            "ranked_sections": [x["child"]["section_id"] for x in selected],
            "hits": [
                {
                    "child_id": x["child"]["id"],
                    "section_id": x["child"]["section_id"],
                    "dense_score": x["dense_score"],
                    "bm25_score": x["bm25_score"],
                    "ranking_score": x["ranking_score"],
                }
                for x in selected
            ],
            "contexts": contexts,
            "context_chars": len(context),
            "context_e5_tokens": self.encoder.count(context),
            "answer_payload_chars": 0 if rejected else len(answer_payload),
            "answer_payload_e5_tokens": (
                0 if rejected else self.encoder.count(answer_payload)
            ),
            "dense_max": best,
            "gate_threshold": self.threshold,
            "rejected": rejected,
            "embedding_seconds": embedding_seconds,
            "ranking_context_seconds": time.perf_counter() - start,
            "retrieval_seconds": embedding_seconds + time.perf_counter() - start,
        }


def calibrate(retriever, dev):
    rows = []
    for case in dev:
        r = retriever.search(case["query"], "baseline", gating=False)
        rows.append({**case, "dense_max": r["dense_max"]})
    scores = sorted({x["dense_max"] for x in rows})
    thresholds = [
        scores[0] - 0.0001,
        *[(a + b) / 2 for a, b in zip(scores, scores[1:])],
        scores[-1] + 0.0001,
    ]

    def quality(t):
        pos = [r for r in rows if r["answerable"]]
        neg = [r for r in rows if not r["answerable"]]
        return 0.5 * (
            sum(r["dense_max"] >= t for r in pos) / len(pos)
            + sum(r["dense_max"] < t for r in neg) / len(neg)
        )

    best = max(thresholds, key=lambda t: (quality(t), t))
    return {
        "method": "maximize balanced accuracy on disjoint dev; tie -> more conservative threshold",
        "threshold": best,
        "balanced_accuracy": quality(best),
        "dev_rows": rows,
        "fixed_before_test": True,
    }
