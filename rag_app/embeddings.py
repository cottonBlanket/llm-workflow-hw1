"""Pinned ONNX E5: mean pooling с attention mask и L2 normalization."""

from pathlib import Path
import hashlib, json, os, urllib.request
import numpy as np

REPO = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(root):
    root = Path(root)
    manifest = json.loads((Path(__file__).parent / "model_files.json").read_text())
    root.mkdir(parents=True, exist_ok=True)
    for name, item in manifest.items():
        target = root / name
        if target.exists() and sha256(target) == item["sha256"]:
            continue
        temp = target.with_suffix(".partial")
        try:
            with urllib.request.urlopen(
                f'https://huggingface.co/{REPO}/resolve/{REVISION}/{item["remote"]}',
                timeout=120,
            ) as src, temp.open("wb") as dst:
                while block := src.read(1024 * 1024):
                    dst.write(block)
            if sha256(temp) != item["sha256"]:
                raise ValueError("model checksum mismatch")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return root


class E5:
    def __init__(self, root):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(root)
        manifest = json.loads((Path(__file__).parent / "model_files.json").read_text())
        for name, item in manifest.items():
            if not (root / name).is_file() or sha256(root / name) != item["sha256"]:
                raise ValueError(
                    "Run python app.py download-model: missing/invalid " + name
                )
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(root / "model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {x.name for x in self.session.get_inputs()}

    def count(self, text):
        # Величина контекста в токенах именно E5 tokenizer, не tokenizer генератора.
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        n = len(self.tokenizer.encode(text).ids)
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=512)
        return n

    def encode(self, texts, kind="query", batch_size=8):
        if kind not in ["query", "passage"]:
            raise ValueError("prefix")
        vectors = []
        for i in range(0, len(texts), batch_size):
            encoded = self.tokenizer.encode_batch(
                [kind + ": " + t for t in texts[i : i + batch_size]]
            )
            feed = {
                name: np.array(
                    [
                        getattr(
                            e,
                            {
                                "input_ids": "ids",
                                "attention_mask": "attention_mask",
                                "token_type_ids": "type_ids",
                            }[name],
                        )
                        for e in encoded
                    ],
                    dtype=np.int64,
                )
                for name in self.inputs
            }
            output = self.session.run(None, feed)[0]
            mask = feed["attention_mask"][..., None].astype(np.float32)
            pooled = (output * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1, None)
            pooled = pooled / np.clip(
                np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None
            )
            vectors.extend(pooled.astype(np.float32))
        return np.array(vectors, dtype=np.float32)
