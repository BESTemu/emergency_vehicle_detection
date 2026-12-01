import shutil
from pathlib import Path

import openvino as ov
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

#config, keep oly vehicle classes
WEIGHTS = "yolo26n.pt"
OUT_DIR = Path("models/yolo26_ir")
OUT_NAME = "yolo26n" 
KEEP = [2,3,5,7]
IMGSZ = 640


def classes(model: YOLO, keep_ids: list[int]) -> None:
    det = model.model
    head = det.model[-1]
    old_nc = head.nc

    # Slice both standard (cv3) and end-to-end (one2one_cv3) classification branches if present
    for attr in ("cv3", "one2one_cv3"):
        for branch in getattr(head, attr, ()):
            conv = branch[-1]
            if isinstance(conv, nn.Conv2d) and conv.out_channels == old_nc:
                new_conv = nn.Conv2d(
                    conv.in_channels,
                    len(keep_ids),
                    conv.kernel_size,
                    conv.stride,
                    conv.padding,
                    bias=conv.bias is not None,
                )
                with torch.no_grad():
                    new_conv.weight.copy_(conv.weight[keep_ids])
                    if conv.bias is not None:
                        new_conv.bias.copy_(conv.bias[keep_ids])
                branch[-1] = new_conv

    # Update class count and remap class names to 0..N-1 metadata.yaml
    new_nc = len(keep_ids)
    head.nc = new_nc
    head.no = new_nc + head.reg_max * 4
    det.nc = new_nc
    det.names = {i: det.names[cid] for i, cid in enumerate(keep_ids)}

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(WEIGHTS)
    classes(model, KEEP)
    
    exported_dir = Path(
        model.export(format="openvino",imgsz=IMGSZ,batch=1,dynamic=False,half=True)
        )
    
    xml_src = next(exported_dir.glob("*.xml"))
    bin_src = next(exported_dir.glob("*.bin"))
    
    xml_dst = OUT_DIR / f"{OUT_NAME}.xml"
    bin_dst = OUT_DIR / f"{OUT_NAME}.bin"
    
    shutil.copy2(xml_src, xml_dst)
    shutil.copy2(bin_src, bin_dst)
    
    meta_src = exported_dir / "metadata.yaml"
    if meta_src.exists():
        shutil.copy2(meta_src, OUT_DIR / "metadata.yaml")

    ov_model = ov.Core().read_model(str(xml_dst))
    print(f"[OK] {xml_dst} | in={ov_model.inputs[0].partial_shape} | out={ov_model.outputs[0].partial_shape}")



if __name__ == "__main__":
    main()