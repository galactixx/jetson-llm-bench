#!/usr/bin/env python3
from typing import Literal

import onnx
import torch
from onnx import shape_inference
from onnxsim import simplify
from transformers import AutoModelForVision2Seq, AutoProcessor


def encoder_export(
    export_path: str,
    precision: Literal["fp16", "fp32"],
    batch_size: int = 1,
) -> None:
    model_id = "HuggingFaceTB/SmolVLM-Instruct"
    print("Loading model...")

    torch_dtype = torch.float16 if precision == "fp16" else torch.float32

    # load in tokenizer and model
    model = AutoModelForVision2Seq.from_pretrained(model_id, torch_dtype=torch_dtype)
    model.eval().to("cpu")

    # wrap just the vision encoder
    class VisionModelWrapper(torch.nn.Module):
        def __init__(self, model: AutoModelForVision2Seq) -> None:
            super().__init__()
            self.vision = model.model.vision_model

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            out = self.vision(pixel_values=pixel_values)
            return out.last_hidden_state

    vision_model = VisionModelWrapper(model).eval().to("cpu")

    # dummy pixel input which matches the real resolution
    dummy_pixel = torch.zeros(batch_size, 3, 384, 384, dtype=torch_dtype)

    # export to ONNX
    torch.onnx.export(
        vision_model,
        (dummy_pixel,),
        export_path,
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        opset_version=17,
        do_constant_folding=True,
    )

    model = onnx.load(export_path)
    model_simplified, check = simplify(model)
    assert check, "Simplified ONNX model could not be validated"
    onnx.save(model_simplified, export_path)
    print("Successfully simplified and exported onnx")

    model = onnx.load(export_path)
    model_shaped = shape_inference.infer_shapes(model)
    onnx.save(model_shaped, export_path)
    print("Successfully applied shape inference and exported onnx")