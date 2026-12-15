"""Single-image/folder inference, latency benchmarking, and ONNX export for Jetson Orin Nano."""

import argparse
import inspect
from pathlib import Path
import time
from typing import Dict

import numpy as np
from PIL import Image
import torch

from config import ModelConfig
from model import build_model, count_parameters
from preprocessing import load_rgb_image, normalize_image_tensor, resize_image_and_mask


@torch.no_grad()
def predict_image(
    model: torch.nn.Module,
    image_path: Path,
    device: torch.device,
    image_size: tuple = (352, 352),
) -> Dict[str, object]:
    """Predict binary polyp mask and neoplasm probability on one RGB frame."""
    model.eval()
    raw = load_rgb_image(str(image_path))
    orig_h, orig_w = raw.shape[:2]
    resized, _ = resize_image_and_mask(raw, None, image_size)
    inp = normalize_image_tensor(resized).unsqueeze(0).to(device)

    out = model(inp, m_cls=None)
    prob_mask = torch.sigmoid(out["seg_logits"]).squeeze().cpu().numpy()
    cls_probs = torch.softmax(out["cls_logits"], dim=1).squeeze(0).cpu().numpy()

    mask_orig = np.array(
        Image.fromarray((prob_mask >= 0.5).astype(np.uint8) * 255).resize(
            (orig_w, orig_h), resample=Image.NEAREST
        )
    )
    return {
        "mask": mask_orig,
        "prob_non_neoplastic": float(cls_probs[0]),
        "prob_neoplastic": float(cls_probs[1]),
        "pred_class": "neoplastic" if cls_probs[1] >= 0.5 else "non_neoplastic",
    }


def export_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    image_size: tuple = (352, 352),
    opset: int = 17,
) -> Path:
    """Export static-shape (1, 3, H, W) ONNX graph ready for TensorRT trtexec on Jetson Orin Nano."""
    model.eval()
    cpu_model = model.to("cpu")
    dummy = torch.randn(1, 3, image_size[0], image_size[1], dtype=torch.float32)

    class _ExportWrapper(torch.nn.Module):
        def __init__(self, net: torch.nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, x: torch.Tensor):
            out = self.net(x, m_cls=None)
            return torch.sigmoid(out["seg_logits"]), torch.softmax(out["cls_logits"], dim=1)

    wrapper = _ExportWrapper(cpu_model)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "input_names": ["image"],
        "output_names": ["seg_prob", "cls_prob"],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy, str(onnx_path), **export_kwargs)
    return onnx_path


@torch.no_grad()
def benchmark_latency(
    model: torch.nn.Module,
    device: torch.device,
    image_size: tuple = (352, 352),
    warmup: int = 20,
    iters: int = 100,
    fp16: bool = False,
) -> Dict[str, float]:
    """Measure average inference latency (ms) and FPS."""
    model.eval().to(device)
    x = torch.randn(1, 3, image_size[0], image_size[1], device=device)
    use_half = fp16 and device.type == "cuda"
    if use_half:
        model = model.half()
        x = x.half()

    for _ in range(warmup):
        _ = model(x, m_cls=None)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x, m_cls=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms = (elapsed / iters) * 1000.0
    return {"latency_ms": ms, "fps": 1000.0 / ms}


def main() -> None:
    parser = argparse.ArgumentParser(description="WDM-MTNet inference, benchmark, and ONNX export.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--variant", choices=["wdm_mtnet", "wdm_mtnet_lite"], default="wdm_mtnet")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--out-mask", type=Path, default=Path("outputs/pred_mask.png"))
    parser.add_argument("--export-onnx", type=Path, default=None)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--image-size", type=int, default=352)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        cfg = ckpt.get("model_cfg", ModelConfig())
        cfg.pretrained_backbone = False
        model = build_model(cfg)
        model.load_state_dict(ckpt["model_state"])
    else:
        cfg = ModelConfig.lite() if args.variant == "wdm_mtnet_lite" else ModelConfig()
        cfg.pretrained_backbone = False
        model = build_model(cfg)

    model.to(device)
    print("Parameters:", count_parameters(model))

    if args.image is not None:
        pred = predict_image(model, args.image, device, (args.image_size, args.image_size))
        args.out_mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred["mask"]).save(args.out_mask)
        print(
            f"Saved mask -> {args.out_mask} | Class={pred['pred_class']} "
            f"(p_neo={pred['prob_neoplastic']:.3f})"
        )

    if args.export_onnx is not None:
        exported = export_onnx(model, args.export_onnx, (args.image_size, args.image_size))
        print(f"Exported ONNX model -> {exported}")

    if args.benchmark:
        stats = benchmark_latency(model, device, (args.image_size, args.image_size))
        print(f"Benchmark ({device}): {stats['latency_ms']:.2f} ms/frame ({stats['fps']:.2f} FPS)")


if __name__ == "__main__":
    main()
