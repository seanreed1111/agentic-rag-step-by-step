"""Turns text into vectors with a small model that runs on the CPU."""

import hashlib
import tarfile
from pathlib import Path
from typing import Protocol

import httpx2
import numpy as np
import onnxruntime
from tokenizers import Padding, Tokenizer, Truncation

# all-MiniLM-L6-v2 in ONNX form (Apache 2.0), from the public bucket the Chroma database uses.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_TOKENS = 256


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """One unit-length row per text."""
        ...


class MiniLmEmbedder:
    def __init__(self, folder: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()
        self.session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer.encode_batch(
            texts, padding=Padding(), truncation=Truncation(max_length=MAX_TOKENS)
        )
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        output = self.session.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        )
        tokens = np.asarray(output[0])
        summed = (tokens * mask[..., None]).sum(axis=1)
        return summed / np.linalg.norm(summed, axis=1, keepdims=True)


async def fetch_model(folder: Path) -> Path:
    """Download the model once, about 80 MB, and refuse a file that isn't the expected one."""
    model = folder / "onnx"
    if not (model / "model.onnx").exists():
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / "onnx.tar.gz"
        async with (
            httpx2.AsyncClient(timeout=120.0) as client,
            client.stream("GET", MODEL_URL) as response,
        ):
            response.raise_for_status()
            with archive.open("wb") as file:
                async for block in response.aiter_bytes():
                    file.write(block)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != MODEL_SHA256:
            archive.unlink()
            raise RuntimeError("the downloaded model isn't the expected file")
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")
        archive.unlink()
    return model
