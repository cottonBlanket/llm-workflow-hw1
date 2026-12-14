"""Абзац — child; раздел документа — parent; стабильные идентификаторы и provenance."""

from pathlib import Path
import hashlib, json, re, time
import numpy as np
from .embeddings import REVISION, REPO


def corpus_hash(root):
    root = Path(root)
    m = json.loads((root / "knowledge/manifest.json").read_text())
    h = hashlib.sha256()
    h.update((root / "knowledge/manifest.json").read_bytes())
    for d in m:
        path = (root / d["path"]).resolve()
        if not path.is_relative_to((root / "knowledge").resolve()):
            raise ValueError("unsafe document path")
        h.update(path.read_bytes())
    return h.hexdigest()


def chunks(root):
    root = Path(root)
    parents = []
    children = []
    for doc in json.loads((root / "knowledge/manifest.json").read_text()):
        path = (root / doc["path"]).resolve()
        if not path.is_relative_to((root / "knowledge").resolve()):
            raise ValueError("unsafe document path")
        sections = re.split(r"^## ", path.read_text(), flags=re.M)[1:]
        for section in sections:
            heading, body = section.split("\n", 1)
            sid, title = heading.split(" — ", 1)
            paras = [p.strip() for p in body.strip().split("\n\n") if p.strip()]
            meta = {
                "section_id": sid,
                "doc_id": doc["id"],
                "title": doc["title"],
                "heading": title,
                "path": doc["path"],
                "version": doc["version"],
                "updated": doc["updated"],
            }
            parent = {**meta, "id": sid, "text": "\n\n".join(paras)}
            parents.append(parent)
            for i, para in enumerate(paras, 1):
                # Длинные абзацы делятся по словам (120 слов, overlap 20); текущие короче.
                words = para.split()
                start = 0
                part = 1
                while start < len(words):
                    end = min(start + 120, len(words))
                    children.append(
                        {
                            **meta,
                            "id": f"{sid}:p{i}.{part}",
                            "parent_id": sid,
                            "paragraph": i,
                            "word_start": start,
                            "word_end": end,
                            "text": " ".join(words[start:end]),
                        }
                    )
                    if end == len(words):
                        break
                    start = end - 20
                    part += 1
    if len({c["id"] for c in children}) != len(children):
        raise ValueError("duplicate ids")
    return parents, children


def build(root, encoder):
    root = Path(root)
    start = time.perf_counter()
    parents, children = chunks(root)
    texts = [f'{x["title"]}. {x["heading"]}. {x["text"]}' for x in children]
    if any(encoder.count("passage: " + t) > 512 for t in texts):
        raise ValueError("child exceeds E5 limit")
    vectors = encoder.encode(texts, "passage")
    folder = root / "data/rag_index"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "vectors.npz", vectors=vectors)
    meta = {
        "format_version": 1,
        "corpus_sha256": corpus_hash(root),
        "embedding_repository": REPO,
        "embedding_revision": REVISION,
        "embedding_file": "model_quantized.onnx",
        "dimensions": int(vectors.shape[1]),
        "vectors_sha256": hashlib.sha256(
            (folder / "vectors.npz").read_bytes()
        ).hexdigest(),
        "parents": parents,
        "children": children,
        "build_seconds": time.perf_counter() - start,
    }
    (folder / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return {k: v for k, v in meta.items() if k not in ["parents", "children"]} | {
        "parent_count": len(parents),
        "child_count": len(children),
    }


def load(root):
    root = Path(root)
    folder = root / "data/rag_index"
    meta = json.loads((folder / "chunks.json").read_text())
    if meta["corpus_sha256"] != corpus_hash(root):
        raise ValueError("stale index: rebuild required")
    if meta["embedding_revision"] != REVISION:
        raise ValueError("embedding revision mismatch")
    if (
        hashlib.sha256((folder / "vectors.npz").read_bytes()).hexdigest()
        != meta["vectors_sha256"]
    ):
        raise ValueError("index checksum mismatch")
    with np.load(folder / "vectors.npz", allow_pickle=False) as data:
        vectors = data["vectors"].copy()
    if (
        vectors.shape != (len(meta["children"]), meta["dimensions"])
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("invalid vectors")
    return meta, vectors
