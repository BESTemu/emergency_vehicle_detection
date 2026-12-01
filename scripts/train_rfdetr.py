
"""
Trenuje RF-DETR Small (512x512) 

Użycie:
  python scripts/train_rfdetr.py --dataset data/upper_half_coco --epochs 15
  # Tylko eksport:
  python scripts/train_rfdetr.py --export-only runs/rfdetr_small_lightbar/checkpoint_best_total.pth
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from rfdetr import RFDETRNano, RFDETRSmall

RFDETR_IR_DIR = Path("models/rfdetr_ir")


def pick_batch_config(vram_gb: float):
    if vram_gb >= 22:
        return 8, 2
    if vram_gb >= 11:
        return 4, 4
    return 2, 8


def get_model_cls(variant: str):
    if variant == "nano":
        return RFDETRNano, 384
    return RFDETRSmall, 512


def export_to_openvino(checkpoint_path: Path, variant: str, resolution: int, output_name: str) -> Path:
    RFDETR_IR_DIR.mkdir(parents=True, exist_ok=True)
    model_cls, _ = get_model_cls(variant)

    print(f"\n[EXPORT] Ładowanie checkpointu: {checkpoint_path}")
    model = model_cls(pretrain_weights=str(checkpoint_path), resolution=resolution)

    onnx_work_dir = RFDETR_IR_DIR / "_onnx_tmp"
    if onnx_work_dir.exists():
        shutil.rmtree(onnx_work_dir)
    onnx_work_dir.mkdir(parents=True, exist_ok=True)

    # Wbudowany eksporter rfdetr (z fallbackiem parametrów pod różne wersje biblioteki)
    try:
        model.export(
            output_dir=str(onnx_work_dir),
            shape=(resolution, resolution),
            batch_size=1,
            dynamic_batch=False,
            opset_version=17,
        )
    except TypeError:
        model.export(output_dir=str(onnx_work_dir))

    onnx_files = list(onnx_work_dir.glob("*.onnx"))
    if not onnx_files:
        raise RuntimeError(f"Nie znaleziono wyeksportowanego pliku .onnx w {onnx_work_dir}")
    onnx_path = onnx_files[0]
    print(f"[EXPORT] Wygenerowano ONNX: {onnx_path}")

    # Konwersja ONNX -> OpenVINO IR 
    ov_model = ov.convert_model(str(onnx_path), input=[1, 3, resolution, resolution])
    ir_xml = RFDETR_IR_DIR / f"{output_name}.xml"
    ov.save_model(ov_model, str(ir_xml), compress_to_fp16=True)

    # Sprzątanie ONNX
    shutil.rmtree(onnx_work_dir, ignore_errors=True)
    print(f"[OK] Zapisano OpenVINO IR (FP16): {ir_xml}")

    # Inspekcja tensorów + smoke test na CPU 
    core = ov.Core()
    loaded = core.read_model(str(ir_xml))
    for inp in loaded.inputs:
        print(f"  INPUT  | name={inp.get_any_name()} | shape={inp.partial_shape} | type={inp.element_type}")
    for out in loaded.outputs:
        print(f"  OUTPUT | names={list(out.get_names())} | shape={out.partial_shape} | type={out.element_type}")

    compiled = core.compile_model(loaded, "CPU")
    req = compiled.create_infer_request()
    dummy = np.zeros(list(compiled.inputs[0].shape), dtype=np.float32)
    res = req.infer({compiled.inputs[0].get_any_name(): dummy})
    shapes = [v.shape for v in res.values()]
    print(f"[OK] Kształty wyjść: {shapes}")
    return ir_xml


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening + eksport OpenVINO IR dla RF-DETR")
    parser.add_argument("--dataset", type=Path, default=Path("data/upper_half_coco"))
    parser.add_argument("--variant", choices=["nano", "small"], default="small")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/rfdetr_small_lightbar"))
    parser.add_argument("--export-only", type=Path, default=None, help="Pomiń trening i wyeksportuj gotowy .pth")
    args = parser.parse_args()

    model_cls, default_res = get_model_cls(args.variant)
    res = args.resolution or default_res
    output_name = f"rfdetr_{args.variant}"

    if args.export_only:
        export_to_openvino(args.export_only, args.variant, res, output_name)
        return

    if not torch.cuda.is_available():
        print("[UWAGA] Brak GPU NVIDIA (CUDA)! Trening RF-DETR na CPU zajmie kilkadziesiąt godzin.")
        print("        Przerwij (Ctrl+C) i odpal ten skrypt na maszynie z NVIDIA lub w Google Colab.")
        batch_size = args.batch_size or 2
        grad_accum = args.grad_accum or 8
    else:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        auto_bs, auto_ga = pick_batch_config(vram_gb)
        batch_size = args.batch_size or auto_bs
        grad_accum = args.grad_accum or auto_ga
        print(f"[GPU] {gpu_name} ({vram_gb:.1f} GB VRAM) -> batch_size={batch_size}, grad_accum_steps={grad_accum}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = model_cls(resolution=res)

    print(f"[TRAIN] Start RF-DETR-{args.variant} ({res}x{res}), epochs={args.epochs}, dataset={args.dataset}")
    model.train(
        dataset_dir=str(args.dataset),
        epochs=args.epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=args.lr,
        output_dir=str(args.output_dir),
        early_stopping=True,
        early_stopping_patience=5,
    )

    # Znajdź najlepszy checkpoint po treningu
    candidates = [
        args.output_dir / "checkpoint_best_total.pth",
        args.output_dir / "checkpoint_best_ema.pth",
        args.output_dir / "checkpoint_best_regular.pth",
    ]
    best_ckpt = next((p for p in candidates if p.exists()), None)
    if best_ckpt is None:
        raise FileNotFoundError(f"Trening zakończony, ale nie znaleziono checkpointu w {args.output_dir}")

    export_to_openvino(best_ckpt, args.variant, res, output_name)


if __name__ == "__main__":
    main()