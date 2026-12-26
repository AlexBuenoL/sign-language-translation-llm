"""Process-level helpers of the Sign2Text entry points: logging, seeding, mixed precision, device transfer."""
import argparse
import logging
import random
import sys

import numpy as np
import torch


def setup_logging() -> None:
    """Log to stdout. Every entry point calls this first, before it parses its arguments."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])


def quiet_http_logs() -> None:
    """Hide the per-request log lines of the Hugging Face Hub client."""
    for name in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.WARNING)


def seed_all(seed: int) -> None:
    """Seed the Python, numpy and torch generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def use_bf16(args: argparse.Namespace) -> bool:
    """bf16 autocast is used on GPUs that support it, unless --no_bf16."""
    return (not args.no_bf16) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def autocast(device: torch.device, enabled: bool) -> torch.autocast:
    """bf16 autocast context for the device."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def to_device(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pose tensor and attention mask of a collated batch on the device."""
    return batch["poses"].to(device, non_blocking=True), batch["pose_attention_mask"].to(device, non_blocking=True)
