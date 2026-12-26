"""Text-to-gloss inference with the fine-tuned M2M100, as used by the stitching and synthetic stages."""
import sys
from pathlib import Path

from lsc_slt.utils.io import load_json


def resolve_t2g_checkpoint(base: str | Path) -> tuple[Path, float | None]:
    """Best M2M100 T2G checkpoint: models/m2m_t2g itself if it holds a saved model, else the
    best_model_checkpoint of trainer_state.json in the latest checkpoint-*, else the latest checkpoint."""
    root = Path(base) / "models" / "m2m_t2g"
    if (root / "config.json").exists():
        return root, None

    def step(p):
        tail = p.name.rsplit("-", 1)[-1]
        return int(tail) if tail.isdigit() else -1

    ckpts = sorted(root.glob("checkpoint-*"), key=step)
    if not ckpts:
        sys.exit(f"No M2M100 T2G checkpoint under {root}; pass --t2g_ckpt.")
    state_file = ckpts[-1] / "trainer_state.json"
    if state_file.exists():
        state = load_json(state_file)
        best = state.get("best_model_checkpoint")
        if best:
            for cand in (Path(best), root / Path(best).name):
                if (cand / "config.json").exists():
                    return cand, state.get("best_metric")
    print(f"WARNING: no usable best_model_checkpoint in {state_file}; using the latest {ckpts[-1]}")
    return ckpts[-1], None


def to_gloss_tokens(decoded: str) -> list[str]:
    """Decoded T2G string -> uppercase clean gloss tokens, consecutive duplicates collapsed."""
    toks = decoded.upper().split()
    return [t for k, t in enumerate(toks) if k == 0 or t != toks[k - 1]]


class T2G:
    """Catalan text -> clean LSC glosses with the fine-tuned M2M100 of t2g/train_m2m.py
    (src_lang 'ca', forced BOS '__lsc__', lowercased targets -> uppercased by to_gloss_tokens)."""

    def __init__(self, ckpt: str | Path, device: str | None = None, num_beams: int = 5, batch_size: int = 16,
                 max_new_tokens: int = 128):
        import torch
        from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        self.torch, self.ckpt = torch, str(ckpt)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = M2M100Tokenizer.from_pretrained(ckpt)
        self.tok.src_lang = "ca"
        self.lsc_id = self.tok.convert_tokens_to_ids("__lsc__")
        assert self.lsc_id is not None and self.lsc_id != self.tok.unk_token_id, \
            f"{ckpt}: tokenizer has no '__lsc__' token (not the M2M100 T2G checkpoint?)"
        self.model = M2M100ForConditionalGeneration.from_pretrained(ckpt).to(self.device).eval()
        self.model.generation_config.forced_bos_token_id = self.lsc_id
        self.num_beams, self.batch_size, self.max_new_tokens = num_beams, batch_size, max_new_tokens
        print(f"T2G: {self.ckpt} on {self.device} (num_beams={num_beams})")

    def translate(self, texts: list[str]) -> list[str]:
        """Raw decoded (lowercase) gloss strings."""
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i:i + self.batch_size], return_tensors="pt", padding=True,
                           truncation=True, max_length=128).to(self.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, forced_bos_token_id=self.lsc_id, num_beams=self.num_beams,
                                          max_new_tokens=self.max_new_tokens)
            out += [s.strip() for s in self.tok.batch_decode(gen, skip_special_tokens=True)]
        return out

    def __call__(self, texts):
        return [to_gloss_tokens(s) for s in self.translate(texts)]
