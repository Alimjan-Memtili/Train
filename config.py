from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value is not None and value != "" else default


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 60.0


@dataclass(frozen=True)
class Paths:
    root: Path
    data_dir: Path
    data_raw_dir: Path
    models_dir: Path
    meta_path: Path


def get_paths() -> Paths:
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    return Paths(
        root=root,
        data_dir=root / "data",
        data_raw_dir=root / "data_raw",
        models_dir=models_dir,
        meta_path=models_dir / "meta.json",
    )


def get_llm_config() -> LLMConfig:
    # 支持 DeepSeek/Qwen 等 OpenAI 兼容接口
    return LLMConfig(
        base_url=_env("OPENAI_BASE_URL", _env("LLM_BASE_URL", "https://api.deepseek.com")),
        api_key=_env("OPENAI_API_KEY", _env("LLM_API_KEY", "")),
        model=_env("OPENAI_MODEL", _env("LLM_MODEL", "deepseek-chat")),
        timeout_s=float(_env("LLM_TIMEOUT_S", "60")),
    )


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    batch_size: int = 128  # RTX 4060 8GB 显存优化：从 64 提升到 128
    epochs: int = 20  # 默认训练轮次提升到 20
    lr: float = 1e-3
    num_workers: int = 6  # 8核 CPU 优化：设置为 4，平衡速度和稳定性
    device: str = "auto"   # 自动检测：优先使用 CUDA，不可用时回退到 CPU
