"""
Sign2Text models: 3D pose encoder (projector) + text backbone.

Pose encoders  (input (B, T, 228) + bool mask (B, T); output (B, T', d_model) + bool mask (B, T'), padded
positions zeroed, so the valid outputs of a sequence do not depend on how much padding the batch adds).
With standardize=True both first apply (x - feat_mean) / feat_std (training-set statistics, persistent buffers
saved in pose_encoder.pt; set with set_feature_stats) and re-zero the padded frames:
  linear      : optional frame decimation (x[:, ::stride], Zhang et al. 2024) -> Linear(228, d) -> LayerNorm -> Dropout
  conv1d_mlp  : Conv1d(k5, s2, p2) -> GELU -> Conv1d(k5, s2, p2) -> GELU (4x downsampling; length -> ceil(ceil(T/2)/2))
                -> LayerNorm -> Linear(d, d) -> GELU -> Linear(d, d) -> Dropout

Backbones:
  byt5 (encoder-decoder, Zhang et al. 2024 Fig. 2a): encoder inputs_embeds = [prompt bytes | pose], full fine-tune.
  qwen (decoder-only + LoRA): inputs_embeds = [chat prefix incl. prompt | pose | chat suffix | target + eos];
       labels = -100 on everything but the target tokens. The chat suffix ('<|im_end|>\n<|im_start|>assistant\n')
       is part of the masked prompt, so the instruct model sees its usual turn structure.

Checkpoint layout (save_s2t / load_s2t):  pose_encoder.pt, s2t_config.json, tokenizer/,
  byt5: backbone/ (full HF model)     qwen: lora_adapter/ (PEFT adapter; base weights from s2t_config.base_model)
  + norm_stats.pt (with --standardize; written by s2t/train.py): the training feature mean / std, identical to the
    pose encoder's feat_mean / feat_std buffers. Stage 2 (--init_from) reuses it instead of recomputing the stats,
    and evaluation (s2t/evaluate.py) loads it from the checkpoint directory (apply_checkpoint_norm_stats).
load_init_weights(): pose encoder + LoRA adapter (qwen) | full backbone (byt5) of a checkpoint -> a freshly built
  model (Stage-2 fine-tuning; the optimizer / scheduler are not part of a checkpoint and always start fresh).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    import numpy as np
    from peft import PeftModel
    from transformers import PreTrainedTokenizerBase

FEAT_DIM = 228
PROMPTS = {
    "byt5": "tradueix LSC a català: ",
    "qwen": "Tradueix la següent seqüència de llengua de signes catalana (LSC) al català:\n",
}
DEFAULT_MODELS = {"byt5": "google/byt5-base", "qwen": "Qwen/Qwen2.5-3B-Instruct"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_POSE_PLACEHOLDER = "<<<LSC_POSE>>>"
NORM_STATS = "norm_stats.pt"
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pose encoders
# --------------------------------------------------------------------------- #
class FeatureNormMixin:
    """Optional per-dimension input standardization; a no-op (and no buffers, so older checkpoints load) when off."""

    def _init_feature_norm(self, in_dim, standardize):
        self.standardize = bool(standardize)
        if self.standardize:
            self.register_buffer("feat_mean", torch.zeros(in_dim))
            self.register_buffer("feat_std", torch.ones(in_dim))

    @torch.no_grad()
    def set_feature_stats(self, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor) -> None:
        """Store the training-set mean / std in the encoder's buffers."""
        assert self.standardize, "pose encoder was built with standardize=False"
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std = torch.as_tensor(std, dtype=torch.float32)
        assert mean.shape == std.shape == self.feat_mean.shape, (mean.shape, std.shape)
        assert torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)

    def _normalize(self, x, mask):
        if not self.standardize:
            return x
        x = (x.float() - self.feat_mean) / self.feat_std
        return x.masked_fill(~mask.unsqueeze(-1), 0.0)          # padding stays exactly 0


class LinearPoseEncoder(FeatureNormMixin, nn.Module):
    """Every frame_stride-th frame -> Linear + LayerNorm (Zhang et al. 2024)."""
    def __init__(self, d_model: int, in_dim: int = FEAT_DIM, frame_stride: int = 2, dropout: float = 0.1,
                 standardize: bool = False):
        super().__init__()
        self.config = {"type": "linear", "d_model": d_model, "in_dim": in_dim,
                       "frame_stride": frame_stride, "dropout": dropout, "standardize": bool(standardize)}
        self._init_feature_norm(in_dim, standardize)
        self.frame_stride = max(1, int(frame_stride))
        self.proj = nn.Linear(in_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def out_lengths(lengths: torch.Tensor, frame_stride: int) -> torch.Tensor:
        """Valid output length of each sequence."""
        return (lengths + frame_stride - 1) // frame_stride            # x[::s] keeps ceil(n / s) frames

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, in_dim) + mask -> (B, T', d_model) + mask; padded outputs are 0."""
        x = self._normalize(x, mask)
        if self.frame_stride > 1:
            x, mask = x[:, ::self.frame_stride], mask[:, ::self.frame_stride]   # padding is at the end
        h = self.drop(self.norm(self.proj(x)))
        return h * mask.unsqueeze(-1).to(h.dtype), mask


class Conv1dMLPPoseEncoder(FeatureNormMixin, nn.Module):
    """Two strided convolutions (4x shorter) + LayerNorm + MLP."""
    def __init__(self, d_model: int, in_dim: int = FEAT_DIM, dropout: float = 0.1, kernel_size: int = 5,
                 standardize: bool = False):
        super().__init__()
        self.config = {"type": "conv1d_mlp", "d_model": d_model, "in_dim": in_dim, "dropout": dropout,
                       "kernel_size": kernel_size, "standardize": bool(standardize)}
        self._init_feature_norm(in_dim, standardize)
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_dim, d_model, kernel_size, stride=2, padding=pad)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size, stride=2, padding=pad)
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_model, d_model))
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def out_lengths(lengths: torch.Tensor, n_convs: int = 2) -> torch.Tensor:
        """Valid output length of each sequence after n_convs strided convolutions."""
        for _ in range(n_convs):                     # k=5, s=2, p=2: L_out = floor((L - 1) / 2) + 1 = ceil(L / 2)
            lengths = (lengths + 1) // 2
        return lengths

    @staticmethod
    def _mask(lengths, T):
        return torch.arange(T, device=lengths.device)[None, :] < lengths[:, None]

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, in_dim) + mask -> (B, T', d_model) + mask; padding never leaks into valid frames."""
        x = self._normalize(x, mask)
        lengths = mask.sum(1)
        h = x.masked_fill(~mask.unsqueeze(-1), 0.0).transpose(1, 2)           # (B, 228, T), padding = 0
        h = F.gelu(self.conv1(h))
        lengths = self.out_lengths(lengths, 1)
        m1 = self._mask(lengths, h.size(-1))
        h = h * m1.unsqueeze(1).to(h.dtype)          # GELU(bias) != 0 on padding: re-zero before the next conv
        h = F.gelu(self.conv2(h)).transpose(1, 2)    # (B, T', d)
        lengths = self.out_lengths(lengths, 1)
        m2 = self._mask(lengths, h.size(1))
        h = self.drop(self.mlp(self.norm(h)))
        return h * m2.unsqueeze(-1).to(h.dtype), m2


def build_pose_encoder(cfg: dict) -> LinearPoseEncoder | Conv1dMLPPoseEncoder:
    """Pose encoder from its config dict ('type' + constructor arguments)."""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "linear":
        return LinearPoseEncoder(**cfg)
    if kind == "conv1d_mlp":
        return Conv1dMLPPoseEncoder(**cfg)
    raise ValueError(f"unknown pose encoder {kind!r}")


def pose_out_lengths(cfg: dict, lengths: torch.Tensor) -> torch.Tensor:
    """Valid output lengths of the encoder described by cfg."""
    if cfg["type"] == "linear":
        return LinearPoseEncoder.out_lengths(lengths, max(1, int(cfg["frame_stride"])))
    return Conv1dMLPPoseEncoder.out_lengths(lengths)


# --------------------------------------------------------------------------- #
# S2T wrappers
# --------------------------------------------------------------------------- #
class S2TBase(nn.Module):
    """Pose encoder + language-model backbone; subclasses define how pose, prompt and target are combined."""
    kind = None

    def __init__(self, backbone: nn.Module, tokenizer: PreTrainedTokenizerBase, pose_encoder: nn.Module, prompt: str,
                 max_target_length: int):
        super().__init__()
        self.backbone, self.tokenizer, self.pose_encoder = backbone, tokenizer, pose_encoder
        self.prompt, self.max_target_length = prompt, int(max_target_length)

    @property
    def device(self) -> torch.device:
        """Device of the model's parameters."""
        return next(self.pose_encoder.parameters()).device

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings of the backbone."""
        return self.backbone.get_input_embeddings()(ids)

    @property
    def embed_dtype(self) -> torch.dtype:
        """Dtype of the backbone's token embeddings."""
        return self.backbone.get_input_embeddings().weight.dtype

    def param_groups(self, lr_pose: float, lr_backbone: float, weight_decay: float) -> list[dict]:
        """Optimizer groups: pose encoder / trainable backbone weights x with / without weight decay (norms, biases)."""
        groups = []
        for module, lr in ((self.pose_encoder, lr_pose), (self.backbone, lr_backbone)):
            decay, no_decay = [], []
            for _, p in module.named_parameters():
                if p.requires_grad:
                    (decay if p.ndim >= 2 else no_decay).append(p)
            groups += [{"params": decay, "lr": lr, "weight_decay": weight_decay},
                       {"params": no_decay, "lr": lr, "weight_decay": 0.0}]
        return [g for g in groups if g["params"]]


class ByT5S2T(S2TBase):
    """ByT5 encoder-decoder: the encoder reads [prompt | pose] embeddings."""
    kind = "byt5"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        ids = self.tokenizer(self.prompt, add_special_tokens=False).input_ids
        self.register_buffer("prompt_ids", torch.tensor(ids, dtype=torch.long), persistent=False)

    def encoder_inputs(self, poses: torch.Tensor,
                       pose_attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[prompt | pose] encoder embeddings and their attention mask."""
        B = poses.size(0)
        prompt = self.embed(self.prompt_ids).unsqueeze(0).expand(B, -1, -1)
        h, m = self.pose_encoder(poses, pose_attention_mask)
        x = torch.cat([prompt, h.to(prompt.dtype)], dim=1)
        am = torch.cat([torch.ones(B, prompt.size(1), dtype=torch.long, device=x.device), m.long()], dim=1)
        return x, am

    def tokenize_targets(self, texts: list[str]) -> torch.Tensor:
        """Target bytes + </s>, padding = -100."""
        enc = self.tokenizer(list(texts), max_length=self.max_target_length, truncation=True, padding=True,
                             return_tensors="pt")             # ByT5 appends </s> inside max_length
        labels = enc.input_ids.to(self.device)
        return labels.masked_fill(enc.attention_mask.to(self.device) == 0, -100)

    def forward(self, poses: torch.Tensor, pose_attention_mask: torch.Tensor,
                texts: list[str]) -> tuple[torch.Tensor, dict]:
        """Teacher-forced loss and a dict with logits, labels and the attention mask."""
        x, am = self.encoder_inputs(poses, pose_attention_mask)
        labels = self.tokenize_targets(texts)
        out = self.backbone(inputs_embeds=x, attention_mask=am, labels=labels)
        return out.loss, {"logits": out.logits, "labels": labels, "attention_mask": am}

    @torch.no_grad()
    def generate(self, poses: torch.Tensor, pose_attention_mask: torch.Tensor, num_beams: int = 1,
                 max_new_tokens: int | None = None, no_repeat_ngram_size: int = 0, repetition_penalty: float = 1.0,
                 return_ids: bool = False) -> list[str] | tuple[list[str], torch.Tensor]:
        """Beam / greedy decoding (repetition controls off by default) -> texts, with return_ids also the token ids."""
        x, am = self.encoder_inputs(poses, pose_attention_mask)
        ids = self.backbone.generate(inputs_embeds=x, attention_mask=am, num_beams=num_beams, do_sample=False,
                                     max_new_tokens=max_new_tokens or self.max_target_length,
                                     no_repeat_ngram_size=no_repeat_ngram_size, repetition_penalty=repetition_penalty)
        texts = [s.strip() for s in self.tokenizer.batch_decode(ids, skip_special_tokens=True)]
        return (texts, ids) if return_ids else texts


def split_chat_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str) -> tuple[str, str]:
    """Chat-formatted text before / after the pose block, e.g. for Qwen2.5-Instruct:
    '<|im_start|>system\\n...<|im_end|>\\n<|im_start|>user\\n{prompt}'  |  '<|im_end|>\\n<|im_start|>assistant\\n'."""
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt + _POSE_PLACEHOLDER}],
                                             tokenize=False, add_generation_prompt=True)
        prefix, suffix = text.split(_POSE_PLACEHOLDER)
        return prefix, suffix
    return prompt, "\n"


class QwenS2T(S2TBase):
    """Decoder-only Qwen + LoRA: [chat prompt | pose | chat suffix | target] embeddings."""
    kind = "qwen"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        prefix, suffix = split_chat_prompt(self.tokenizer, self.prompt)
        tok = lambda s: torch.tensor(self.tokenizer(s, add_special_tokens=False).input_ids, dtype=torch.long)
        self.register_buffer("prefix_ids", tok(prefix), persistent=False)
        self.register_buffer("suffix_ids", tok(suffix), persistent=False)
        self.eos_id = self.tokenizer.eos_token_id
        assert self.eos_id is not None, "tokenizer has no eos token"
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos_id

    def context_embeds(self, poses: torch.Tensor, pose_attention_mask: torch.Tensor) -> list[torch.Tensor]:
        """Per sample: [prefix | valid pose frames | suffix] embeddings (variable length)."""
        h, m = self.pose_encoder(poses, pose_attention_mask)
        dtype = self.embed_dtype
        pre, suf = self.embed(self.prefix_ids), self.embed(self.suffix_ids)
        lens = m.sum(1).tolist()
        return [torch.cat([pre, h[i, :n].to(dtype), suf], dim=0) for i, n in enumerate(lens)]

    def tokenize_targets(self, texts: list[str]) -> list[list[int]]:
        """Target token ids + end-of-turn token of every text."""
        out = []
        for t in texts:
            ids = self.tokenizer(t, add_special_tokens=False, truncation=True,
                                 max_length=self.max_target_length - 1).input_ids
            out.append(ids + [self.eos_id])          # eos always kept: the model must learn to stop
        return out

    def forward(self, poses: torch.Tensor, pose_attention_mask: torch.Tensor,
                texts: list[str]) -> tuple[torch.Tensor, dict]:
        """Teacher-forced loss on the target tokens only, and a dict with logits, labels and context lengths."""
        ctx = self.context_embeds(poses, pose_attention_mask)
        tgts = self.tokenize_targets(texts)
        B, d, dev = len(ctx), ctx[0].size(-1), self.device
        L = max(c.size(0) + len(t) for c, t in zip(ctx, tgts))
        x = torch.zeros(B, L, d, dtype=ctx[0].dtype, device=dev)           # right padding
        am = torch.zeros(B, L, dtype=torch.long, device=dev)
        labels = torch.full((B, L), -100, dtype=torch.long, device=dev)
        ctx_lens = []
        for i, (c, t) in enumerate(zip(ctx, tgts)):
            t = torch.tensor(t, dtype=torch.long, device=dev)
            n_c, n = c.size(0), c.size(0) + t.numel()
            x[i, :n_c], x[i, n_c:n] = c, self.embed(t)
            am[i, :n] = 1
            labels[i, n_c:n] = t                     # loss only on target tokens (+ eos)
            ctx_lens.append(n_c)
        # 2D padding mask; the model combines it with its own causal mask.
        out = self.backbone(inputs_embeds=x, attention_mask=am, labels=labels, use_cache=False)
        return out.loss, {"logits": out.logits, "labels": labels, "attention_mask": am, "ctx_lens": ctx_lens,
                          "target_ids": tgts}

    @torch.no_grad()
    def generate(self, poses: torch.Tensor, pose_attention_mask: torch.Tensor, num_beams: int = 1,
                 max_new_tokens: int | None = None, no_repeat_ngram_size: int = 0, repetition_penalty: float = 1.0,
                 return_ids: bool = False) -> list[str] | tuple[list[str], torch.Tensor]:
        """Beam / greedy decoding. Repetition controls (off by default = the original decoding) apply to the
        generated tokens only (with inputs_embeds there are no prompt ids):
          no_repeat_ngram_size N  : no token N-gram may occur twice in an output (stops 'sí, sí, sí, ...' loops)
          repetition_penalty  r>1 : logits of already generated tokens are divided by r (CTRL-style)"""
        ctx = self.context_embeds(poses, pose_attention_mask)
        B, d, dev = len(ctx), ctx[0].size(-1), self.device
        L = max(c.size(0) for c in ctx)
        x = torch.zeros(B, L, d, dtype=ctx[0].dtype, device=dev)           # left padding for generation
        am = torch.zeros(B, L, dtype=torch.long, device=dev)
        for i, c in enumerate(ctx):
            x[i, L - c.size(0):], am[i, L - c.size(0):] = c, 1
        eos = {self.eos_id}
        gen_eos = getattr(getattr(self.backbone, "generation_config", None), "eos_token_id", None)
        eos |= set(gen_eos if isinstance(gen_eos, (list, tuple)) else ([gen_eos] if gen_eos is not None else []))
        ids = self.backbone.generate(inputs_embeds=x, attention_mask=am, num_beams=num_beams, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
                                     max_new_tokens=max_new_tokens or self.max_target_length,
                                     eos_token_id=sorted(eos), pad_token_id=self.pad_id, use_cache=True)
        # with inputs_embeds only, generate() returns just the new tokens
        texts = [s.strip() for s in self.tokenizer.batch_decode(ids, skip_special_tokens=True)]
        return (texts, ids) if return_ids else texts


# --------------------------------------------------------------------------- #
# Construction / checkpointing
# --------------------------------------------------------------------------- #
def make_tiny_checkpoint(kind: str, tokenizer_name: str, out_dir: str | Path) -> str:
    """Write a randomly initialised 2-layer model of the real class + the real tokenizer to out_dir, so that a
    dry run exercises the normal from_pretrained / LoRA / save / reload path without downloading weights."""
    tokenizer = load_tokenizer(kind, tokenizer_name)
    if kind == "byt5":
        from transformers import T5Config, T5ForConditionalGeneration
        cfg = T5Config(vocab_size=len(tokenizer), d_model=64, d_kv=16, d_ff=128, num_layers=2, num_decoder_layers=2,
                       num_heads=4, feed_forward_proj="gated-gelu", tie_word_embeddings=False,
                       pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                       decoder_start_token_id=tokenizer.pad_token_id)
        model = T5ForConditionalGeneration(cfg)
    else:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cfg = Qwen2Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                          tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id,
                          pad_token_id=tokenizer.pad_token_id)
        model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return str(out_dir)


def _dtype_kwarg(dtype):
    """transformers >= 4.56 renamed from_pretrained(torch_dtype=) to dtype=."""
    import transformers
    major, minor = (int(v) for v in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def load_tokenizer(kind: str, name: str) -> PreTrainedTokenizerBase:
    """Tokenizer of the backbone (the ByT5 one can be built without network)."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception:
        if kind == "byt5":                   # the ByT5 tokenizer has no vocab files: build it offline
            from transformers import ByT5Tokenizer
            return ByT5Tokenizer()
        raise


def apply_lora(backbone: nn.Module, lora_cfg: dict) -> PeftModel:
    """Freeze the backbone and add LoRA adapters."""
    from peft import LoraConfig, get_peft_model
    for p in backbone.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"], lora_dropout=lora_cfg["dropout"],
                     target_modules=lora_cfg.get("target_modules", LORA_TARGETS), bias="none", task_type="CAUSAL_LM")
    return get_peft_model(backbone, cfg)     # adapters are created in float32 (peft autocast_adapter_dtype)


def build_s2t(kind: str, model_name: str, pose_cfg: dict, max_target_length: int, lora_cfg: dict | None = None,
              backbone_dtype: torch.dtype = torch.float32, gradient_checkpointing: bool = False,
              prompt: str | None = None) -> S2TBase:
    """pose_cfg: {'type', 'frame_stride', 'dropout', 'standardize'} (d_model is filled in from the backbone).
    With standardize, call model.pose_encoder.set_feature_stats(mean, std) before training."""
    tokenizer = load_tokenizer(kind, model_name)
    if kind == "byt5":
        from transformers import AutoModelForSeq2SeqLM
        backbone = AutoModelForSeq2SeqLM.from_pretrained(model_name)        # fp32 master weights (+ bf16 autocast)
    else:
        from transformers import AutoModelForCausalLM
        backbone = AutoModelForCausalLM.from_pretrained(model_name, **_dtype_kwarg(backbone_dtype),
                                                        attn_implementation="sdpa")
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.config.use_cache = False
    if kind == "qwen":
        backbone = apply_lora(backbone, lora_cfg)
    d_model = backbone.get_input_embeddings().weight.size(-1)
    pose_cfg = {**pose_cfg, "d_model": d_model}
    if pose_cfg["type"] != "linear":
        pose_cfg.pop("frame_stride", None)
    pose_encoder = build_pose_encoder(pose_cfg).float()      # always full precision
    cls = ByT5S2T if kind == "byt5" else QwenS2T
    return cls(backbone, tokenizer, pose_encoder, prompt or PROMPTS[kind], max_target_length)


def save_s2t(model: S2TBase, out_dir: str | Path, meta: dict) -> None:
    """meta must hold base_model (HF id or path) and lora settings; written to s2t_config.json with the model setup."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.pose_encoder.state_dict(), "config": model.pose_encoder.config},
               out / "pose_encoder.pt")
    if model.kind == "byt5":
        model.backbone.save_pretrained(out / "backbone")
    else:
        model.backbone.save_pretrained(out / "lora_adapter")          # adapter weights only
    model.tokenizer.save_pretrained(out / "tokenizer")
    cfg = {**meta, "backbone": model.kind, "prompt": model.prompt, "max_target_length": model.max_target_length,
           "pose_encoder": model.pose_encoder.config}
    (out / "s2t_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def load_s2t(out_dir: str | Path, backbone_dtype: torch.dtype = torch.float32,
             device: str | torch.device = "cpu") -> tuple[S2TBase, dict]:
    """Rebuild the model of a save_s2t() directory in eval mode -> (model, s2t_config)."""
    out = Path(out_dir)
    cfg = json.loads((out / "s2t_config.json").read_text(encoding="utf-8"))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(out / "tokenizer")
    if cfg["backbone"] == "byt5":
        from transformers import AutoModelForSeq2SeqLM
        backbone = AutoModelForSeq2SeqLM.from_pretrained(out / "backbone")
        cls = ByT5S2T
    else:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **_dtype_kwarg(backbone_dtype),
                                                    attn_implementation="sdpa")
        backbone = PeftModel.from_pretrained(base, out / "lora_adapter")
        cls = QwenS2T
    ck = torch.load(out / "pose_encoder.pt", map_location="cpu")
    pose_encoder = build_pose_encoder(ck["config"]).float()
    pose_encoder.load_state_dict(ck["state_dict"])
    model = cls(backbone, tokenizer, pose_encoder, cfg["prompt"], cfg["max_target_length"]).to(device)
    return model.eval(), cfg


# --------------------------------------------------------------------------- #
# Standardization statistics (norm_stats.pt) and Stage-2 initialisation
# --------------------------------------------------------------------------- #
def save_norm_stats(out_dir: str | Path, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor,
                    info: dict) -> None:
    """Write <out_dir>/norm_stats.pt."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": torch.as_tensor(mean, dtype=torch.float32).cpu(),
                "std": torch.as_tensor(std, dtype=torch.float32).cpu(), "info": dict(info)}, out / NORM_STATS)


def load_norm_stats(ckpt_dir: str | Path, fallback_to_encoder: bool = False) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """-> (mean, std, info) float32 tensors from <ckpt_dir>/norm_stats.pt. Checkpoints written before norm_stats.pt
    existed (e.g. the sweep runs) keep the same numbers only as pose_encoder.pt buffers: with
    fallback_to_encoder they are read from there (info['source'] says so)."""
    ck = Path(ckpt_dir)
    if (ck / NORM_STATS).exists():
        d = torch.load(ck / NORM_STATS, map_location="cpu")
        return d["mean"].float(), d["std"].float(), {**d.get("info", {}), "file": str(ck / NORM_STATS)}
    if not fallback_to_encoder:
        raise FileNotFoundError(f"{ck / NORM_STATS} missing")
    sd = torch.load(ck / "pose_encoder.pt", map_location="cpu")["state_dict"]
    if "feat_mean" not in sd:
        raise FileNotFoundError(f"{ck / NORM_STATS} missing and {ck / 'pose_encoder.pt'} has no standardization buffers")
    logger.warning(f"{ck / NORM_STATS} missing (older checkpoint): using the feat_mean / feat_std buffers of "
                   f"{ck / 'pose_encoder.pt'}")
    return sd["feat_mean"].float(), sd["feat_std"].float(), {"source": "pose_encoder.pt buffers", "file": str(ck)}


def apply_checkpoint_norm_stats(model: S2TBase, ckpt_dir: str | Path, fallback_to_encoder: bool = True,
                                atol: float = 1e-6) -> dict:
    """Evaluation of a standardized checkpoint: load <ckpt_dir>/norm_stats.pt, check it against the pose encoder's
    stored buffers (they must agree: a mismatch means the checkpoint directory was mixed up) and apply it."""
    pe = model.pose_encoder
    assert pe.standardize, "checkpoint pose encoder was built without standardization"
    mean, std, info = load_norm_stats(ckpt_dir, fallback_to_encoder=fallback_to_encoder)
    dm = (mean - pe.feat_mean.cpu()).abs().max().item()
    ds = (std - pe.feat_std.cpu()).abs().max().item()
    if dm > atol or ds > atol:
        raise ValueError(f"{ckpt_dir}: norm_stats.pt disagrees with pose_encoder.pt buffers "
                         f"(max |d mean| {dm:.2e}, |d std| {ds:.2e})")
    pe.set_feature_stats(mean.to(pe.feat_mean.device), std.to(pe.feat_std.device))
    return info


def _cmp_cfg(cfg):
    return {k: v for k, v in cfg.items() if k != "dropout"}      # dropout may change between stages


def load_init_weights(model: S2TBase, ckpt_dir: str | Path) -> dict:
    """Copy a save_s2t() checkpoint's trained weights into a freshly built model of the same architecture:
    pose encoder (incl. its standardization buffers; strict) + LoRA adapter (qwen) | full backbone (byt5).
    Every copied tensor is compared with its source afterwards. -> summary dict."""
    ck = Path(ckpt_dir)
    pe_ck = torch.load(ck / "pose_encoder.pt", map_location="cpu")
    if _cmp_cfg(pe_ck["config"]) != _cmp_cfg(model.pose_encoder.config):
        raise ValueError(f"--init_from {ck}: pose encoder config {pe_ck['config']} != {model.pose_encoder.config}")
    model.pose_encoder.load_state_dict(pe_ck["state_dict"], strict=True)
    for k, v in model.pose_encoder.state_dict().items():
        assert torch.equal(v.cpu(), pe_ck["state_dict"][k]), f"pose encoder tensor {k} not loaded"
    summary = {"init_from": str(ck), "pose_encoder_tensors": len(pe_ck["state_dict"])}
    if model.kind == "qwen":
        from peft import get_peft_model_state_dict, load_peft_weights, set_peft_model_state_dict
        w = load_peft_weights(str(ck / "lora_adapter"), device="cpu")
        res = set_peft_model_state_dict(model.backbone, w)
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        assert not unexpected, f"LoRA keys not in the model: {unexpected[:5]}"
        now = get_peft_model_state_dict(model.backbone)
        assert set(now) == set(w), f"LoRA key mismatch: {sorted(set(now) ^ set(w))[:5]}"
        for k, v in w.items():
            assert torch.equal(now[k].detach().cpu().to(v.dtype), v), f"LoRA tensor {k} not loaded"
        summary.update(lora_tensors=len(w), lora_params=int(sum(v.numel() for v in w.values())))
    else:
        from transformers import AutoModelForSeq2SeqLM
        src = AutoModelForSeq2SeqLM.from_pretrained(ck / "backbone").state_dict()
        model.backbone.load_state_dict(src, strict=True)
        summary["backbone_tensors"] = len(src)
        del src
    return summary
