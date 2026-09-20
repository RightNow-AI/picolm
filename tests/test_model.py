import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def string(value):
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def model_bytes(dimension=8, alignment=32, overrides=None):
    metadata = {
        "llama.embedding_length": dimension,
        "llama.feed_forward_length": 4,
        "llama.attention.head_count": 1,
        "llama.attention.head_count_kv": 1,
        "llama.block_count": 1,
        "llama.context_length": 2,
        "llama.vocab_size": 4,
        "general.alignment": alignment,
    }
    metadata.update(overrides or {})
    tensors = [
        ("token_embd.weight", (dimension, 4), 1.0),
        ("output_norm.weight", (dimension,), 1.0),
        ("output.weight", (dimension, 4), 0.0),
    ]
    for name in ("attn_norm", "ffn_norm"):
        tensors.append((f"blk.0.{name}.weight", (dimension,), 1.0))
    for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
        tensors.append((f"blk.0.{name}.weight", (dimension, dimension), 0.0))
    for name, shape in [
        ("ffn_gate", (dimension, 4)),
        ("ffn_up", (dimension, 4)),
        ("ffn_down", (4, dimension)),
    ]:
        tensors.append((f"blk.0.{name}.weight", shape, 0.0))
    header = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata)))
    for name, value in metadata.items():
        header += string(name) + struct.pack("<II", 4, value)
    data = bytearray()
    for name, shape, value in tensors:
        data += bytes(-len(data) % alignment)
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *shape)
        header += struct.pack("<IQ", 0, len(data))
        data += struct.pack("<f", value) * math.prod(shape)
    header += bytes(-len(header) % alignment)
    return header + data


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.probe = Path(cls.directory.name) / "model-probe"
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-D_GNU_SOURCE",
                "-O1",
                "-g",
                "-no-pie",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-I",
                str(ROOT / "picolm"),
                str(ROOT / "tests/model_probe.c"),
                *[
                    str(ROOT / "picolm" / name)
                    for name in ("model.c", "tensor.c", "quant.c")
                ],
                "-lm",
                "-lpthread",
                "-o",
                str(cls.probe),
            ],
            check=True,
        )

    def run_model(self, **options):
        path = Path(self.directory.name) / "model.gguf"
        path.write_bytes(model_bytes(**options))
        return subprocess.run(
            [str(self.probe), str(path)], capture_output=True, text=True
        )

    def test_supported_alignment_and_head_sizes(self):
        for dimension, alignment in [(8, 32), (8, 48), (512, 32)]:
            with self.subTest(dimension=dimension, alignment=alignment):
                result = self.run_model(dimension=dimension, alignment=alignment)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_layer_and_attention_dimensions_are_rejected(self):
        for overrides in [
            {"llama.block_count": 65},
            {"llama.feed_forward_length": 0},
            {"llama.attention.head_count_kv": 2},
            {"llama.attention.head_count": 4, "llama.attention.head_count_kv": 3},
        ]:
            with self.subTest(overrides=overrides):
                result = self.run_model(overrides=overrides)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("Invalid", result.stderr)
                self.assertNotIn("Sanitizer", result.stderr)


if __name__ == "__main__":
    unittest.main()
