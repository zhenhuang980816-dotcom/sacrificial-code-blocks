# Halton-MaskGIT

`transformer.py` is `Network/transformer.py` of https://github.com/valeoai/Maskgit-pytorch (Halton-MaskGIT) at commit
f61b0a1314717004dc7487531fd16a8bb71e1888, copied unchanged (MIT License, see `LICENSE`, which is the license file of
that repository as published). Parts of the file follow NanoGPT and DiT, as noted in its header.

Weights: `ImageNet_384_large.pth` from https://huggingface.co/llvictorll/Halton-MaskGIT (MIT, revision
b4f213da55030c94ef8bb96a32df549a2ddfaab5). Configuration of the released class-to-image model: mask value 16384,
1 register token, proj 1, codebook 16384, 1000 classes (label 1000 = unconditional), large size (hidden 1024, depth 24,
16 heads, MLP 4096). This code uses it as an unconditional masked prior over LlamaGen VQ-16 tokens at 384 x 384.
