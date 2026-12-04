from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "PyTorch and safetensors are required",
)
class QwenLoadingTests(unittest.TestCase):
    def test_local_quantized_weights_preserve_values_and_requested_device(self) -> None:
        import torch
        from safetensors.torch import save_file
        from src.captioners.qwen_files import _dequantize, load_state_dict

        spec = {"convrot": True, "convrot_groupsize": 4}
        weight = torch.tensor([[1, 2, 3, 4], [-4, -3, -2, -1]], dtype=torch.int8)
        scale = torch.tensor([0.25, 0.5])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "qwen.safetensors"
            save_file({
                "model.layers.0.mlp.down_proj.weight": weight,
                "model.layers.0.mlp.down_proj.weight_scale": scale,
                "model.layers.0.mlp.down_proj.comfy_quant": torch.tensor(
                    list(json.dumps(spec).encode()), dtype=torch.uint8
                ),
                "visual.norm.weight": torch.ones(2),
            }, str(path))
            expected = _dequantize(weight, scale, spec)
            for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
                with self.subTest(device=device):
                    loaded = load_state_dict(path, device=device)
                    self.assertEqual(len(loaded), 2)
                    converted = loaded["model.language_model.layers.0.mlp.down_proj.weight"]
                    self.assertEqual(converted.device.type, device)
                    self.assertEqual(converted.dtype, torch.bfloat16)
                    torch.testing.assert_close(converted.cpu(), expected)
                    self.assertEqual(loaded["model.visual.norm.weight"].device.type, device)


if __name__ == "__main__":
    unittest.main()
