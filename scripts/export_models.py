import argparse
import shutil
from pathlib import Path

import numpy as np
import openvino as ov
from ultralytics import YOLO

YOLO_OUT_DIR = Path("models/yolo26_ir")


def export_yolo(weights: str, imgsz: int, fp16: bool, output_name: str) -> Path:
    YOLO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)

    exported_dir = Path(
        model.export(
            format="openvino",
            imgsz=imgsz,
            batch=1,
            dynamic=False,
            half=fp16,
        )
    )

    xml_src = next(exported_dir.glob("*.xml"))
    bin_src = next(exported_dir.glob("*.bin"))

    xml_dst = YOLO_OUT_DIR / f"{output_name}.xml"
    bin_dst = YOLO_OUT_DIR / f"{output_name}.bin"
    shutil.copy2(xml_src, xml_dst)
    shutil.copy2(bin_src, bin_dst)

    meta_src = exported_dir / "metadata.yaml"
    if meta_src.exists():
        shutil.copy2(meta_src, YOLO_OUT_DIR / "metadata.yaml")

    print(f"[OK] Zapisano model OpenVINO IR: {xml_dst}")
    return xml_dst


def inspect_ir(xml_path: Path) -> None:
    core = ov.Core()
    print(f"\nDostępne urządzenia: {core.available_devices}")

    model = core.read_model(str(xml_path))
    for inp in model.inputs:
        print(f"  INPUT  | name={inp.get_any_name()} | shape={inp.partial_shape} | type={inp.element_type}")
    for out in model.outputs:
        print(f"  OUTPUT | names={list(out.get_names())} | shape={out.partial_shape} | type={out.element_type}")

    # weryfikuje, że wyeksportowany graf działa end-to-end
    compiled = core.compile_model(model, "CPU")
    req = compiled.create_infer_request()
    dummy = np.zeros(list(compiled.inputs[0].shape), dtype=np.float32)
    res = req.infer({compiled.inputs[0].get_any_name(): dummy})
    first_out = next(iter(res.values()))
    print(f"[OK] Smoke test. wyjście: {first_out.shape}, dtype: {first_out.dtype}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolo26n.pt", help="Ścieżka lub nazwa modelu YOLO26")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fp32", action="store_true", help="Użyj FP32 zamiast domyślnego FP16")
    parser.add_argument("--name", default="yolo26n", help="Nazwa plików wyjściowych (.xml/.bin)")
    args = parser.parse_args()

    xml_path = export_yolo(args.weights, args.imgsz, fp16=not args.fp32, output_name=args.name)
    inspect_ir(xml_path)


if __name__ == "__main__":
    main()