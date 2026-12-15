"""Local cross-encoder that reads the question and a chunk together and scores how well they match."""
import hashlib
from pathlib import Path

from .embedding import model_dir

FILES = ["config.json", "onnx/model.onnx", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]


def is_downloaded(cfg: dict) -> bool:
    return all((model_dir(cfg) / f).exists() for f in FILES)


def ensure_model(cfg: dict) -> Path:
    """Download the pinned revision once (about 90 MB) and check the weights."""
    folder = model_dir(cfg)
    if not is_downloaded(cfg):
        from huggingface_hub import snapshot_download
        print("Downloading the reranker model (first run only)...")
        snapshot_download(cfg["repo"], revision=cfg["revision"], allow_patterns=FILES, local_dir=folder, token=False)
    if hashlib.sha256((folder / "onnx/model.onnx").read_bytes()).hexdigest() != cfg["onnx_sha256"]:
        raise RuntimeError(f"Reranker model checksum mismatch in {folder}. Delete that folder and try again.")
    return folder


class Reranker:
    def __init__(self, cfg: dict):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model = TextCrossEncoder(cfg["model"], specific_model_path=str(ensure_model(cfg)))

    def scores(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(question, texts)]


def rerank(reranker, question: str, candidates: list[int], texts: list[str]) -> list[tuple[int, float]]:
    """Order candidates by cross-encoder score, best first. Ties keep the fused order."""
    if not candidates:
        return []
    scored = zip(candidates, reranker.scores(question, texts), strict=True)
    return sorted(scored, key=lambda pair: -pair[1])
