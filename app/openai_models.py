"""Install pinned OpenAI Whisper checkpoints for CTranslate2 and optionally whisper.cpp.

The release tool records tensor offsets and tokenizer data. Setup never imports
PyTorch, deserializes a pickle, extracts an archive, or trusts remote metadata.
"""
from __future__ import annotations

import hashlib
import json
import math
import ssl
import struct
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from model_integrity import file_sha256


@dataclass(frozen=True)
class Checkpoint:
    name: str
    size: int
    digest: str

    @property
    def url(self) -> str:
        return f"https://openaipublic.azureedge.net/main/whisper/models/{self.digest}/{self.name}.pt"

    @property
    def model_id(self) -> str:
        return f"openai/whisper-{self.name}"


# https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py
TURBO = Checkpoint("large-v3-turbo", 1617941637, "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a")
SMALL = Checkpoint("small.en", 483615683, "f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872")
CHECKPOINTS = {c.model_id: c for c in (TURBO, SMALL)}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Unexpected download redirect. Check your network policy.")


def download(checkpoint: Checkpoint, path: Path, progress: Callable[[int], None], ca_bundle=None) -> None:
    download_exact(checkpoint.url, checkpoint.size, path, progress, ca_bundle)


def download_exact(url: str, expected: int, path: Path, progress: Callable[[int], None], ca_bundle=None) -> None:
    context = ssl.create_default_context()
    if ca_bundle:
        context.load_verify_locations(cafile=str(ca_bundle))
    opener = urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler(context=context))
    with opener.open(url, timeout=60) as response:
        size = response.headers.get("Content-Length")
        if response.status != 200 or (size and int(size) != expected):
            raise RuntimeError("Unexpected download size or status. Check your network policy.")
        count = 0
        with path.open("xb") as out:
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > expected:
                    raise RuntimeError("Download exceeds its approved size.")
                out.write(block)
                progress(count)
        if count != expected:
            raise RuntimeError("Incomplete download. Please retry.")


def check_source(checkpoint: Checkpoint, path: Path) -> None:
    if path.stat().st_size != checkpoint.size or file_sha256(path) != checkpoint.digest:
        raise RuntimeError("OpenAI checkpoint size or SHA-256 mismatch. Refusing to convert.")


def _populate(spec, arrays, np, wait_if_paused):
    """Map OpenAI attention projections to the fused QKV / KV layers used by CT2."""
    def linear(layer, prefix):
        layer.weight = arrays.pop(prefix + ".weight")
        layer.bias = arrays.pop(prefix + ".bias")

    def norm(layer, prefix):
        layer.gamma = arrays.pop(prefix + ".weight")
        layer.beta = arrays.pop(prefix + ".bias")

    def attention(layer, prefix, cross):
        norm(layer.layer_norm, prefix + "_ln")
        groups = (("query",), ("key", "value")) if cross else (("query", "key", "value"),)
        for target, names in zip(layer.linear[:-1], groups, strict=True):
            weights, biases = [], []
            for name in names:
                base = f"{prefix}.{name}"
                weight = arrays.pop(base + ".weight")
                weights.append(weight)
                biases.append(np.zeros(weight.shape[0], dtype=weight.dtype) if name == "key"
                              else arrays.pop(base + ".bias"))
            target.weight = np.concatenate(weights)
            target.bias = np.concatenate(biases)
        linear(layer.linear[-1], prefix + ".out")

    linear(spec.encoder.conv1, "encoder.conv1")
    linear(spec.encoder.conv2, "encoder.conv2")
    spec.decoder.embeddings.weight = arrays.pop("decoder.token_embedding.weight")
    spec.decoder.projection.weight = spec.decoder.embeddings.weight
    for name, module in (("encoder", spec.encoder), ("decoder", spec.decoder)):
        module.position_encodings.encodings = arrays.pop(name + ".positional_embedding")
        norm(module.layer_norm, "encoder.ln_post" if name == "encoder" else "decoder.ln")
        for i, layer in enumerate(module.layer):
            wait_if_paused()
            prefix = f"{name}.blocks.{i}"
            attention(layer.self_attention, prefix + ".attn", False)
            if name == "decoder":
                attention(layer.attention, prefix + ".cross_attn", True)
            norm(layer.ffn.layer_norm, prefix + ".mlp_ln")
            linear(layer.ffn.linear_0, prefix + ".mlp.0")
            linear(layer.ffn.linear_1, prefix + ".mlp.2")
    if arrays:
        raise ValueError("Unexpected tensors in Whisper conversion recipe")


def _write_ggml(path: Path, filters: Path, data: dict, arrays: dict, np, wait_if_paused) -> None:
    """Write whisper.cpp's FP16 format using the same verified tensor map as the CPU model."""
    if file_sha256(filters) != "7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c":
        raise RuntimeError("Whisper mel filter resource failed verification.")
    dims = data["dims"]
    fields = ("n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer",
              "n_text_ctx", "n_text_state", "n_text_head", "n_text_layer", "n_mels")
    # Reverse the byte-level mapping in packaging/lock_openai_models.py, excluding special tokens.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(i): i for i in visible}
    decoder.update((chr(256 + j), i) for j, i in enumerate(i for i in range(256) if i not in visible))
    vocab = json.loads(data["tokenizer"])["model"]["vocab"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(struct.pack("<12i", 0x67676D6C, *(dims[key] for key in fields), 1))
        with np.load(filters, allow_pickle=False) as archive:
            mel = archive[f"mel_{dims['n_mels']}"]
            out.write(struct.pack("<ii", *mel.shape))
            out.write(mel.astype("<f4").tobytes())
        out.write(struct.pack("<i", len(vocab)))
        for token in sorted(vocab, key=vocab.get):
            raw = bytes(decoder[c] for c in token)
            out.write(struct.pack("<i", len(raw)))
            out.write(raw)
        for name, tensor in arrays.items():
            wait_if_paused()
            bias = name in ("encoder.conv1.bias", "encoder.conv2.bias")
            if bias:
                tensor = tensor.reshape(-1, 1)
            half = tensor.ndim >= 2 and not bias and not name.endswith(".positional_embedding")
            out.write(struct.pack("<iii", tensor.ndim, len(name), int(half)))
            out.write(struct.pack(f"<{tensor.ndim}i", *reversed(tensor.shape)))
            out.write(name.encode("ascii"))
            np.ascontiguousarray(tensor, dtype="<f2" if half else "<f4").tofile(out)


def convert(checkpoint: Checkpoint, source: Path, output: Path, recipe: Path, expected_recipe: str,
            *, vulkan: bool = False, wait_if_paused: Callable[[], None] = lambda: None) -> None:
    wait_if_paused()
    check_source(checkpoint, source)
    wait_if_paused()
    raw = recipe.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_recipe:
        raise RuntimeError("Whisper conversion resource failed SHA-256 verification. Reinstall the launcher.")
    import numpy as np
    from ctranslate2.specs import WhisperSpec
    from tokenizers import Tokenizer

    data = json.loads(zlib.decompress(raw))
    if data["source"] != checkpoint.digest:
        raise RuntimeError("Wrong Whisper conversion resource for this checkpoint.")
    dims = data["dims"]
    spec = WhisperSpec(dims["n_audio_layer"], dims["n_audio_head"], dims["n_text_layer"], dims["n_text_head"])
    # Memory-map only reviewed half-precision tensor slices. No archive paths or instructions are read.
    mapped = np.memmap(source, dtype=np.uint8, mode="r")
    arrays = {}
    for name, (offset, shape, stride) in data["tensors"].items():
        length = math.prod(shape) * 2
        if offset < 0 or offset + length > checkpoint.size:
            raise ValueError("Invalid tensor bounds")
        arrays[name] = np.ndarray(shape, dtype="<f2", buffer=mapped, offset=offset,
                                  strides=tuple(s * 2 for s in stride))
    if vulkan:
        _write_ggml(output / "vulkan" / "ggml.bin", recipe.with_name("mel_filters.npz"), data, arrays, np,
                    wait_if_paused)
    _populate(spec, arrays, np, wait_if_paused)
    tokenizer = Tokenizer.from_str(data["tokenizer"])
    spec.register_vocabulary([tokenizer.id_to_token(i) for i in range(dims["n_vocab"])])
    for key, value in data["config"].items():
        setattr(spec.config, key, value)
    spec.validate()
    wait_if_paused()
    spec.optimize(quantization="int8")
    wait_if_paused()
    output.mkdir(parents=True, exist_ok=True)
    spec.save(str(output))
    (output / "tokenizer.json").write_bytes(data["tokenizer"].encode("utf-8"))
    (output / "preprocessor_config.json").write_bytes(
        json.dumps({"feature_size": dims["n_mels"], "sampling_rate": 16000}).encode("ascii")
    )
