#!/usr/bin/env python3
import gc
import argparse
import contextlib
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Generator

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from PIL.Image import Image
from transformers import AutoModelForVision2Seq, AutoProcessor
from transformers.image_utils import load_image
from transformers.modeling_outputs import BaseModelOutput

from build_int_cache import build_int8_calibration_cache
from smol_onnx_encoder_export import encoder_export

MAX_BATCH = 64


@dataclass(frozen=True)
class Latency:
    batch: int
    latency: float


model_id = "HuggingFaceTB/SmolVLM-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"

# load in image of Abraham Lincoln and son looking at a book
url = "https://cdn.britannica.com/56/70656-050-02822B8B/Abraham-Lincoln-Tad.jpg"
image = load_image(url)

print("Loading model...")


def clear_memory(session: ort.InferenceSession) -> None:
    del session
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextlib.contextmanager
def silence_stderr(silence: bool) -> Generator[Any, Any, Any]:
    if silence:
        yield
        return
    saved = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


class OnnxVisionModel(torch.nn.Module):
    def __init__(
        self,
        encoder_sess: ort.InferenceSession,
        ftype: Literal["float16", "float32"],
    ) -> None:
        super().__init__()
        self.encoder_sess = encoder_sess
        self.ftype = ftype

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        pixel_values = pixel_values.numpy().astype(self.ftype)
        input_name = self.encoder_sess.get_inputs()[0].name

        ort_items = []
        batch_size = len(pixel_values)
        for i in range(batch_size):
            ort_item_inputs = {input_name: pixel_values[i : i + 1]}

            hidden = self.encoder_sess.run(None, ort_item_inputs)[0]
            ort_items.append(hidden)

        hidden = np.concatenate(ort_items)
        hidden = torch.from_numpy(hidden)
        hidden = hidden.to(device)
        return BaseModelOutput(last_hidden_state=hidden)


def smol_instruct_proc(
    image: Image,
    batch_size: int,
    resolution: int,
    baseline: bool,
) -> Dict[str, Any]:
    single_conv = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe this image in one sentence."},
            ],
        }
    ]

    prompt_str = processor.apply_chat_template(
        single_conv,
        add_generation_prompt=True,
        tokenize=False,
    )

    texts: List[str] = [prompt_str] * batch_size
    images_batch = [[image] for _ in range(batch_size)]

    inputs = processor(
        text=texts,
        images=images_batch,
        return_tensors="pt",
        padding=True,
        size={"height": resolution, "width": resolution},
    )

    for k, v in inputs.items():
        if baseline or k != "pixel_values":
            inputs[k] = v.to(device)
    return inputs


def plot_latencies(
    base_latencies: Sequence[Latency],
    opt_latencies: Sequence[Latency],
    *,
    save_path: str,
    title: str = "Latency vs Batch Size",
    y_label: str = "Latency (ms)",
    x_label: str = "Batch size",
    show: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.25), dpi=140)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    for method, latencies in (
        ("baseline", base_latencies),
        ("optimized", opt_latencies),
    ):
        pts = sorted(latencies, key=lambda z: z.batch)
        xs = [p.batch for p in pts]
        ys = [p.latency for p in pts]

        ax.scatter(xs, ys, marker="o", label=method)
        ax.plot(xs, ys, linestyle="--", linewidth=1.5)

    ax.grid(True, which="major", linestyle="--", linewidth=0.8, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(title="Method", frameon=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def batch_benchmark(
    model: AutoModelForVision2Seq,
    args: argparse.Namespace,
    baseline: bool = True,
) -> List[Latency]:
    with torch.inference_mode():
        _ = model.generate(
            **smol_instruct_proc(
                image=image,
                batch_size=1,
                resolution=args.resolution,
                baseline=baseline,
            ),
            max_new_tokens=128,
            synced_gpus=False,
        )

    results: List[Latency] = []

    batch_size = 1
    while batch_size <= MAX_BATCH:
        batch_latencies: List[float] = []
        for _ in range(args.iterations):
            inputs = smol_instruct_proc(
                image=image,
                batch_size=batch_size,
                resolution=args.resolution,
                baseline=baseline,
            )

            with torch.inference_mode():
                start_time = time.perf_counter()
                outputs = model.generate(
                    **inputs, max_new_tokens=128, synced_gpus=False
                )
                batch_latencies.append(time.perf_counter() - start_time)

        infer_time = np.mean(batch_latencies)

        generated_text = processor.batch_decode(outputs, skip_special_tokens=True)

        latency = Latency(batch=batch_size, latency=infer_time)
        results.append(latency)

        print(f"Latency for Batch {batch_size} = {infer_time:.3f}s")
        print(f"Prompt Response: {generated_text[0]}...")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~")

        batch_size *= 2

    return results


def init_onnx_session(
    args: argparse.Namespace, cache_file: Optional[str]
) -> ort.InferenceSession:
    trt_options = {
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": "./trt_engine_cache",
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": "./trt_engine_cache",
        "trt_build_heuristics_enable": True,
        "trt_builder_optimization_level": 1,
        "trt_dla_enable": False,
        "trt_layer_norm_fp32_fallback": True,
        "trt_fp16_enable": True
}

    if args.quantization:
        trt_options["trt_int8_enable"] = True
        trt_options["trt_int8_use_native_calibration_table"] = True
        trt_options["trt_int8_calibration_table_name"] = cache_file

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.log_severity_level = 4

    providers = [
        ("TensorrtExecutionProvider", trt_options),
        ("CUDAExecutionProvider", {}),
    ]
    onnx_vision_encoder = ort.InferenceSession(
        args.onnxpath, sess_options=so, providers=providers
    )
    return onnx_vision_encoder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="A cli to benchmark the performance of SmolVLM-Instruct"
    )
    parser.add_argument(
        "--precision",
        choices=["fp16", "fp32"],
        default="fp16",
        type=str,
        required=False,
        help="The floating point precision of the model weights",
    )
    parser.add_argument(
        "--onnxpath",
        default="smol_instruct_encoder.onnx",
        type=str,
        required=False,
        help="The export path of the onnx encoder graph.",
    )
    parser.add_argument(
        "--iterations",
        default=10,
        type=int,
        required=False,
        help="The number of iterations to use when computing the latency.",
    )
    parser.add_argument(
        "--resolution",
        choices=[384, 768, 1536],
        required=False,
        default=384,
        type=int,
        help="The resolution that the images will internally be resized to.",
    )
    parser.add_argument(
        "--path",
        default=os.getcwd(),
        required=False,
        type=str,
        help="The path in which the benchmark plots will be saved.",
    )
    parser.add_argument(
        "--quantization",
        action="store_true",
        help="Enable INT8 (TensorRT calibration + INT8 engine).",
    )
    parser.add_argument(
        "--silence",
        action="store_true",
        help="Whether to silence errors and warnings from the stdout..",
    )

    args = parser.parse_args()
    if args.quantization:
        args.precision = "fp32"

    if not os.path.exists(args.path):
        raise ValueError("path to save graphs must exist")
    if not os.path.isdir(args.path):
        raise NotADirectoryError("path to save graphs must be a directory")

    print(args.silence)
    with silence_stderr(args.silence):

        # load in tokenizer and model
        torch_dtype = torch.float16 if args.precision == "fp16" else torch.float32
        ftype = "float16" if args.precision == "fp16" else "float32"

        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map=device,
        )
        model.eval()

        # run the baseline performance benchmark first
        print("------------ Baseline Batch Benchmarks  ------------")
        base_latencies = batch_benchmark(model=model, args=args)

        # run the encoder-optimized performance benchmark
        print("----------- Encoder-Optimized Benchmarks -----------")
        encoder_export(
            export_path=args.onnxpath,
            batch_size=1,
            precision=args.precision,
        )

        cache_dir = "./trt_engine_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = None
        if args.quantization:
            cache_file = "smol_int8.cache"
            build_int8_calibration_cache(
                onnx_path=args.onnxpath,
                resolution=args.resolution,
                cache_path=os.path.join(cache_dir, cache_file),
            )

        onnx_vision_session = init_onnx_session(args=args, cache_file=cache_file)

        model.model.vision_model = OnnxVisionModel(onnx_vision_session, ftype)
        opt_latencies = batch_benchmark(model=model, args=args, baseline=False)
        clear_memory(onnx_vision_session)

        # plot and save a scatter plot of all the benchmark results
        save_path = os.path.join(args.path, "smol-vlm-instruct-latencies-scatter.png")
        plot_latencies(base_latencies, opt_latencies, save_path=save_path)                                                       