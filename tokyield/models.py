# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Models (Section V-A): LlamaGen VQ-16 decoding at 384 px (24 x 24 tokens), Halton-MaskGIT-L-384 as the receiver's
generative repair g(.) (unconditional, 4 rounds), nearest-neighbor copying, and the judges: DINOv2-S for the semantic
damage (5), CLIP ViT-B/32 for the BS-side costs (7) (and its zero-shot ImageNet class for the integrated gradients of
importance.py), LPIPS-AlexNet for the row Gain (LPIPS) of Table I. The networks of LlamaGen and Halton-MaskGIT are in
third_party/ (MIT, see SOURCE.md there).
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import einops  # noqa: F401
except ImportError:  # the transformer uses einops only for proj > 1, which the released models do not use
    def _needs_einops(*args, **kwargs):
        raise RuntimeError("einops is required for proj > 1")
    sys.modules["einops"] = types.SimpleNamespace(rearrange=_needs_einops)
from third_party.maskgit.transformer import Transformer  # noqa: E402
from third_party.llamagen.vq_model import VQ_models  # noqa: E402

V = 16384
MASK = V
G = 24          # token grid side at 384 px
N_TOK = G * G   # 576
UNCOND = 1000   # MaskGIT label for the unconditional prior

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IN_MEAN = (0.485, 0.456, 0.406)
IN_STD = (0.229, 0.224, 0.225)


def _state_dict(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt["model"] if "model" in ckpt else ckpt.get("module", ckpt.get("state_dict", ckpt))


def load_vq(weights_dir, device="cuda"):
    vq = VQ_models["VQ-16"](codebook_size=V, codebook_embed_dim=8)
    vq.load_state_dict(_state_dict(Path(weights_dir) / "vq_ds16_c2i.pt"))
    return vq.to(device).eval()


@torch.no_grad()
def vq_decode(vq, tokens, half=True, bs=32):
    """token indices (B, 576) -> uint8 images (B, 384, 384, 3) as a torch tensor on the GPU."""
    dev = next(vq.parameters()).device
    out = []
    for i in range(0, len(tokens), bs):
        t = tokens[i:i + bs]
        tok = (t if torch.is_tensor(t) else torch.as_tensor(np.asarray(t))).to(device=dev, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            img = vq.decode_code(tok, [tok.shape[0], 8, G, G])
        out.append(((img.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1))
    return torch.cat(out)


def load_maskgit(weights_dir, device="cuda", half=True):
    model = Transformer(input_size=G, hidden_dim=1024, codebook_size=V, depth=24, heads=16, mlp_dim=4096,
                        dropout=0.0, nclass=1000, register=1, proj=1)
    ckpt = torch.load(Path(weights_dir) / "ImageNet_384_large.pth", map_location="cpu", weights_only=True)
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    model.half_mode = half
    return model


@torch.no_grad()
def masked_logits(model, tokens, visible):
    """tokens (B, 576) long, visible (B, 576) bool -> (B, 576, V) float32 logits of p(z_t | visible tokens),
    unconditional (label 1000)."""
    B, n = tokens.shape
    x = torch.where(visible, tokens, MASK).view(B, G, G)
    y = torch.full((B,), UNCOND, device=tokens.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.float16, enabled=getattr(model, "half_mode", False)):
        out = model(x, y, y == model.nclass)
    return out[..., :V].float()


@torch.no_grad()
def complete(model, tokens, known, rounds=4):
    """Generative repair g(.): positions not in `known` are filled with the most probable token over `rounds` rounds,
    most confident first, conditioning on every known position."""
    B, n = tokens.shape
    pos = torch.arange(n, device=tokens.device)
    tok, known = tokens.clone(), known.clone()
    erased0 = (~known).sum(1)
    for r in range(rounds):
        if bool(known.all()):
            break
        conf, arg = torch.softmax(masked_logits(model, tok, known), -1).max(-1)
        conf = conf.masked_fill(known, -1.0)
        k = torch.ceil(erased0.float() * (r + 1) / rounds).long() - (erased0 - (~known).sum(1))
        rank = torch.empty_like(pos).expand(B, n).clone()
        rank.scatter_(1, conf.argsort(-1, descending=True), pos.expand(B, n).contiguous())
        accept = (rank < k[:, None]) & ~known
        tok, known = torch.where(accept, arg, tok), known | accept
    return tok


def nn_conceal(tokens, known):
    """Nearest-neighbor copying: every erased token copies the nearest received token on the grid (Manhattan
    distance, ties to the smaller index). tokens, known: numpy (B, 576)."""
    yy, xx = np.divmod(np.arange(N_TOK), G)
    dist = np.abs(yy[:, None] - yy[None]) + np.abs(xx[:, None] - xx[None])  # (576, 576)
    out = tokens.copy()
    for b in range(len(tokens)):
        miss = np.where(~known[b])[0]
        if len(miss) == 0 or known[b].sum() == 0:
            continue
        have = np.where(known[b])[0]
        src = have[dist[np.ix_(miss, have)].argmin(1)]
        out[b, miss] = tokens[b, src]
    return out


class Judges:
    """DINOv2-S CLS embedding, CLIP ViT-B/32 image embedding and zero-shot ImageNet class, LPIPS-AlexNet."""

    def __init__(self, clip_dir, dino_dir, device="cuda"):
        import lpips
        from transformers import AutoModel, CLIPModel, CLIPTokenizer
        from torchvision.models._meta import _IMAGENET_CATEGORIES
        self.dev = device
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.clip = CLIPModel.from_pretrained(clip_dir).to(device).eval()
        self.dino = AutoModel.from_pretrained(dino_dir).to(device).eval()
        tk = CLIPTokenizer.from_pretrained(clip_dir)
        with torch.no_grad():
            t = tk([f"a photo of a {c}." for c in _IMAGENET_CATEGORIES], padding=True, return_tensors="pt").to(device)
            te = self.clip.text_projection(self.clip.text_model(**t).pooler_output)
            self.text = F.normalize(te.float(), dim=-1)
        self.cm = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.cs = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        self.im = torch.tensor(IN_MEAN, device=device).view(1, 3, 1, 1)
        self.is_ = torch.tensor(IN_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, u8):
        """uint8 (B, 384, 384, 3) GPU tensor -> dict of DINOv2 and CLIP unit embeddings, CLIP top-1, the [-1, 1] image."""
        x = u8.permute(0, 3, 1, 2).float() / 255.0
        x224 = F.interpolate(x, size=224, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        d = self.dino(pixel_values=(x224 - self.im) / self.is_).pooler_output
        o = self.clip.vision_model(pixel_values=(x224 - self.cm) / self.cs)
        c = F.normalize(self.clip.visual_projection(o.pooler_output).float(), dim=-1)
        return {"dino": F.normalize(d.float(), dim=-1), "clip": c, "top1": (c @ self.text.T).argmax(-1),
                "img": x * 2 - 1}

    @torch.no_grad()
    def damage(self, u8, ref):
        """Per-image damage of decoded images against the reference embeddings `ref` (same batch order): DINOv2 and
        CLIP cosine distances and LPIPS."""
        e = self.embed(u8)
        return {"dino": (1 - (e["dino"] * ref["dino"]).sum(-1)).cpu().numpy(),
                "clip": (1 - (e["clip"] * ref["clip"]).sum(-1)).cpu().numpy(),
                "lpips": self.lp(e["img"], ref["img"]).flatten().cpu().numpy()}
