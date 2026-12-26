"""Process-level helpers of the Sign2Text entry points: logging, seeding, mixed precision, device transfer."""
import logging
import random
import sys

import numpy as np
import torch


def setup_logging():
    """Log to stdout. Every entry point calls this first, before it parses its arguments."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])


def quiet_http_logs():
    for name in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.WARNING)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def use_bf16(args):
    return (not args.no_bf16) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def to_device(batch, device):
    return batch["poses"].to(device, non_blocking=True), batch["pose_attention_mask"].to(device, non_blocking=True)
