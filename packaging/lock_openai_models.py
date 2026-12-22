"""Developer-only. Build reviewed conversion recipes and pin CTranslate2 and whisper.cpp hashes.

Use the app's locked dependencies plus torch 2.16.0, tiktoken 0.14.0 and
openai-whisper 20250625. Pass a directory containing the two official .pt files.
No downloaded model weights are distributed with the application.
"""
import argparse
import base64
import gzip
import json
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from model_integrity import file_sha256
from openai_models import CHECKPOINTS, check_source, convert


def tokenizer_json(encoding):
    """Recover the BPE merge pairs from OpenAI's byte token ranks."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    mapping = {i: chr(i) for i in visible}
    mapping.update((i, chr(256 + j)) for j, i in enumerate(i for i in range(256) if i not in visible))
    ranks = encoding._mergeable_ranks
    names = {token: "".join(mapping[i] for i in token) for token in ranks}
    vocab = {names[token]: rank for token, rank in ranks.items()}
    merges = []
    for token, rank in sorted(ranks.items(), key=lambda item: item[1]):
        if len(token) <= 1:  # The multilingual vocabulary reserves ID 50256 for an empty entry.
            continue
        # Replay just the earlier merges to determine the final two parts.
        parts = [bytes([b]) for b in token]
        while len(parts) > 2:
            cost, i = min((ranks.get(a + b, rank), i) for i, (a, b) in enumerate(zip(parts, parts[1:])))
            if cost >= rank:
                raise ValueError(f"Cannot decompose rank {rank}")
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        merges.append((names[parts[0]], names[parts[1]]))
    tokenizer = Tokenizer(models.BPE(vocab, merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(sorted(encoding._special_tokens, key=encoding._special_tokens.get))
    for i in range(encoding.n_vocab):
        expected = names.get(encoding.decode_single_token_bytes(i), encoding.decode_single_token_bytes(i).decode("utf8", "replace"))
        if tokenizer.id_to_token(i) != expected:
            raise ValueError(f"Token mismatch at {i}")
    for text in (" Hello, meeting team.", "They're on call at 8:15.", "東京 café español", "  Ready?\n"):
        if tokenizer.encode(text).ids != encoding.encode(text):
            raise ValueError("BPE test failed")
    return tokenizer.to_str()


def make_recipe(checkpoint, source):
    check_source(checkpoint, source)
    import numpy as np
    import torch
    import whisper
    from torch._subclasses.fake_tensor import FakeTensorMode

    if whisper._MODELS[checkpoint.name] != checkpoint.url:
        raise ValueError("OpenAI release does not match pinned URL")
    with FakeTensorMode():
        model = torch.load(source, map_location="cpu", weights_only=True)
    dims = model["dims"]
    tensors = {}
    for name, tensor in model["model_state_dict"].items():
        if tensor.dtype != torch.float16 or tensor.storage_offset():
            raise ValueError(f"Unsupported layout for {name}")
        extent = 1
        for step, length in sorted(zip(tensor.stride(), tensor.shape)):
            if step != extent:
                raise ValueError(f"Non-dense storage for {name}")
            extent *= length
        tensors[name] = [tensor.untyped_storage()._checkpoint_offset, list(tensor.shape), list(tensor.stride())]
    multilingual = dims["n_vocab"] >= 51865
    tok = whisper.tokenizer.get_tokenizer(multilingual, num_languages=100 if multilingual else 99, language="en")
    heads = gzip.decompress(base64.b85decode(whisper._ALIGNMENT_HEADS[checkpoint.name]))
    alignment = np.frombuffer(heads, dtype=np.bool_).reshape(dims["n_text_layer"], dims["n_text_head"])
    config = {
        "suppress_ids": sorted(set(tok.non_speech_tokens) | {tok.transcribe, tok.translate, tok.sot,
                                                             tok.sot_prev, tok.sot_lm, tok.no_speech}),
        "suppress_ids_begin": [tok.encode(" ")[0], tok.eot],
        "lang_ids": sorted(tok.all_language_tokens) if multilingual else [],
        "alignment_heads": np.argwhere(alignment).tolist(),
    }
    data = dict(source=checkpoint.digest, dims=dims, tensors=tensors,
                tokenizer=tokenizer_json(tok.encoding), config=config)
    return zlib.compress(json.dumps(data, sort_keys=True, separators=(",", ":")).encode(), 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--recipes-only", action="store_true", help="Prepare tensor maps in the developer environment")
    parser.add_argument("--lock-only", action="store_true", help="Convert and lock with the app's exact runtime")
    args = parser.parse_args()
    resources = ROOT / "resources"
    path = resources / "model_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for checkpoint in CHECKPOINTS.values():
        source = args.directory / (checkpoint.name + ".pt")
        recipe = resources / (checkpoint.name + ".zlib")
        if not args.lock_only:
            recipe.write_bytes(make_recipe(checkpoint, source))
        if args.recipes_only:
            continue
        digest = file_sha256(recipe)
        with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
            output = Path(tmp)
            convert(checkpoint, source, output, recipe, digest, vulkan=True)
            files = {f.name: file_sha256(f) for f in output.iterdir() if f.is_file()}
            ggml = file_sha256(output / "vulkan" / "ggml.bin")
        manifest[checkpoint.model_id] = dict(revision=checkpoint.digest, recipe_sha256=digest,
                                              vulkan_sha256=ggml, files=files)
        print(checkpoint.name, files)
    if not args.recipes_only:
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
