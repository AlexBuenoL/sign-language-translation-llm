"""Public stitching API: Catalan sentence, or clean glosses -> stitched canonical (T, 76, 3) pose sequence."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from lsc_slt.stitching.clip_bank import ClipBank
from lsc_slt.stitching.config import StitchConfig
from lsc_slt.stitching.render import render
from lsc_slt.stitching.selection import public, select_clips
from lsc_slt.t2g.inference import T2G, resolve_t2g_checkpoint
from lsc_slt.utils.paths import BASE_DIR

if TYPE_CHECKING:
    import numpy as np


def stitch_glosses(tokens: list[str], bank: ClipBank, mode: str = "interp_butterworth", cfg: StitchConfig | None = None,
                   rng: np.random.Generator | None = None, top_k: int = 3, anchor: str | None = None) -> dict:
    """Clean gloss tokens -> stitched canonical sequence + selection metadata (select_clips + render)."""
    plan = select_clips(tokens, bank, rng=rng, top_k=top_k, anchor=anchor)
    poses, labels = render(plan, mode, cfg or bank.cfg)
    return {**public(plan), "mode": mode, "poses": poses, "frame_labels": labels}


class StitchContext:
    """Lazily built, cached T2G model + clip bank for repeated stitch_catalan_sentence() calls."""

    def __init__(self, base_dir: str | Path = BASE_DIR, t2g_ckpt: str | Path | None = None,
                 cfg: StitchConfig | None = None, device: str | None = None, num_beams: int = 5, batch_size: int = 16):
        self.base, self.cfg = Path(base_dir), cfg or StitchConfig()
        self.t2g_ckpt, self.device, self.num_beams, self.batch_size = t2g_ckpt, device, num_beams, batch_size
        self._bank = self._t2g = None

    @property
    def bank(self) -> ClipBank:
        """Clip bank, built on first use."""
        if self._bank is None:
            self._bank = ClipBank(self.base, self.cfg)
        return self._bank

    @property
    def t2g(self) -> T2G:
        """T2G model, loaded on first use."""
        if self._t2g is None:
            ckpt = self.t2g_ckpt or resolve_t2g_checkpoint(self.base)[0]
            self._t2g = T2G(ckpt, device=self.device, num_beams=self.num_beams, batch_size=self.batch_size)
        return self._t2g


_DEFAULT_CTX = None


def stitch_catalan_sentence(ca_text: str, mode: str = "interp_butterworth", ctx: StitchContext | None = None,
                            rng: np.random.Generator | None = None) -> dict:
    """End-to-end: Catalan sentence -> T2G glosses -> stitched canonical (T, 76, 3) float32 pose sequence.

    Returns a dict with: ca, glosses (predicted, uppercase), lemmas (stitched, in order),
    oov [(token, reason)], coverage, anchor_signer, clips (lemma / raw_gloss / signer / pose_path / trim of
    each stitched sign), mode, poses (T, 76, 3) and frame_labels (T,) (clip index, -1 = transition frame).
    Pass rng=np.random.default_rng(seed) for stochastic variants (synthetic data augmentation).
    """
    global _DEFAULT_CTX
    if ctx is None:
        _DEFAULT_CTX = _DEFAULT_CTX or StitchContext()
        ctx = _DEFAULT_CTX
    glosses = ctx.t2g([ca_text])[0]
    return {"ca": ca_text, **stitch_glosses(glosses, ctx.bank, mode=mode, cfg=ctx.cfg, rng=rng)}
