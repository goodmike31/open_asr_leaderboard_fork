"""Evaluate ASR models on Polish BIGOS v2 dataset.

This script evaluates Transformers-based ASR models on the BIGOS v2 Polish
speech recognition benchmark, compatible with the Open ASR Leaderboard format.

Usage:
    python run_eval_polish.py \
        --model_id openai/whisper-large-v3 \
        --config all \
        --split validation \
        --batch_size 16
"""

import argparse
import os
import time

import evaluate
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from tqdm import tqdm
from transformers import (
    MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING,
    AutoConfig,
    AutoModelForCTC,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
)

# Add parent to path for normalizer imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from normalizer import data_utils
from normalizer.polish_utils import (
    BIGOS_SUBSETS,
    get_duration,
    get_file_name,
    get_text_column,
    load_bigos_dataset,
    polish_normalizer,
)

wer_metric = evaluate.load("wer")
torch.set_float32_matmul_precision("high")


def main(args):
    config = AutoConfig.from_pretrained(args.model_id)
    cls_model = (
        AutoModelForSpeechSeq2Seq
        if type(config) in MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING
        else AutoModelForCTC
    )
    model = cls_model.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device)
    processor = AutoProcessor.from_pretrained(args.model_id)
    model_input_name = processor.model_input_names[0]

    if model.can_generate():
        gen_kwargs = {"max_new_tokens": args.max_new_tokens}
        # Set Polish language for multilingual models
        if getattr(model.generation_config, "is_multilingual", False):
            gen_kwargs["language"] = "pl"
            gen_kwargs["task"] = "transcribe"

    if args.torch_compile:
        model.forward = torch.compile(
            model.forward, mode=args.compile_mode, fullgraph=True
        )
        if model.can_generate():
            model.generation_config.cache_implementation = "static"

    def benchmark(batch):
        """Benchmark a batch of audio samples."""
        audios = [audio["array"] for audio in batch["audio"]]
        minibatch_size = len(audios)

        start_time = time.time()

        # Padding for torch compile
        padding_size = None
        if minibatch_size != args.batch_size and args.torch_compile:
            padding_size = args.batch_size - minibatch_size
            padding_audios = [audios[-1] for _ in range(padding_size)]
            audios.extend(padding_audios)

        if not model.can_generate():
            inputs = processor(
                audios,
                sampling_rate=16_000,
                truncation=False,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
            )
        else:
            inputs = processor(
                audios, sampling_rate=16_000, return_tensors="pt", device=args.device
            )

        inputs = inputs.to(args.device)
        inputs[model_input_name] = inputs[model_input_name].to(torch.bfloat16)

        with sdpa_kernel(
            SDPBackend.MATH if args.torch_compile else SDPBackend.FLASH_ATTENTION
        ):
            if model.can_generate():
                pred_ids = model.generate(**inputs, **gen_kwargs)
            else:
                with torch.no_grad():
                    logits = model(**inputs).logits
                    pred_ids = logits.argmax(-1)

        pred_text = processor.batch_decode(pred_ids, skip_special_tokens=True)

        # Remove padding predictions
        if padding_size:
            pred_text = pred_text[:-padding_size]

        runtime = time.time() - start_time

        batch["transcription_time_s"] = minibatch_size * [runtime / minibatch_size]

        # Use Polish normalizer (preserves diacritics)
        batch["predictions"] = [polish_normalizer(pred) for pred in pred_text]
        batch["references"] = batch["norm_text"]
        batch["audio_length_s"] = [
            len(audio) / 16000 for audio in batch["audio_array"]
        ]

        return batch

    # Load BIGOS dataset
    print(f"Loading BIGOS v2 dataset: config={args.config}, split={args.split}")
    dataset = load_bigos_dataset(
        config=args.config,
        split=args.split,
        streaming=args.streaming,
        max_samples=args.max_eval_samples if args.max_eval_samples > 0 else None,
    )

    # Prepare dataset with normalized text
    def prepare_sample(sample):
        sample["original_text"] = get_text_column(sample)
        sample["norm_text"] = polish_normalizer(sample["original_text"])
        sample["duration"] = get_duration(sample)
        sample["file_name"] = get_file_name(sample)
        sample["audio_array"] = sample["audio"]["array"]
        return sample

    dataset = dataset.map(prepare_sample)

    # Filter empty references
    def is_valid(sample):
        return len(sample["norm_text"].strip()) > 0

    dataset = dataset.filter(is_valid)

    # Warmup
    if args.warmup_steps:
        print(f"Running {args.warmup_steps} warmup steps...")
        warmup_data = dataset.take(args.warmup_steps * args.batch_size)
        warmup_data = warmup_data.map(
            benchmark, batch_size=args.batch_size, batched=True
        )
        for _ in tqdm(warmup_data, desc="Warmup", total=args.warmup_steps):
            pass

    # Full evaluation
    print("Running evaluation...")
    dataset = dataset.map(benchmark, batch_size=args.batch_size, batched=True)

    # Collect results
    all_references = []
    all_predictions = []
    all_audio_lengths = []
    all_transcription_times = []

    for sample in tqdm(dataset, desc="Evaluating"):
        all_references.append(sample["references"])
        all_predictions.append(sample["predictions"])
        all_audio_lengths.append(sample["audio_length_s"])
        all_transcription_times.append(sample["transcription_time_s"])

    # Calculate metrics
    wer = wer_metric.compute(references=all_references, predictions=all_predictions)
    wer = round(100 * wer, 2)

    total_audio_time = sum(all_audio_lengths)
    total_transcription_time = sum(all_transcription_times)
    rtfx = round(total_audio_time / total_transcription_time, 2) if total_transcription_time > 0 else 0

    # Write manifest
    manifest_path = data_utils.write_manifest(
        all_references,
        all_predictions,
        args.model_id,
        "amu-cai/pl-asr-bigos-v2",
        f"bigos_{args.config}",
        args.split,
        audio_length=all_audio_lengths,
        transcription_time=all_transcription_times,
    )

    print("\n" + "=" * 60)
    print(f"Model: {args.model_id}")
    print(f"Dataset: BIGOS v2 ({args.config})")
    print(f"Split: {args.split}")
    print(f"Samples: {len(all_references)}")
    print(f"WER: {wer}%")
    print(f"RTFx: {rtfx}")
    print(f"Results: {os.path.abspath(manifest_path)}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ASR on Polish BIGOS v2")

    parser.add_argument(
        "--model_id",
        type=str,
        required=True,
        help="HuggingFace model ID (e.g., openai/whisper-large-v3)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="all",
        choices=BIGOS_SUBSETS,
        help="BIGOS v2 subset to evaluate on",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["validation", "test"],
        help="Dataset split",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device to run on",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=-1,
        help="Max samples to evaluate (-1 for all)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Max tokens for generation",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=2,
        help="Warmup batches before timing",
    )
    parser.add_argument(
        "--torch_compile",
        action="store_true",
        help="Use torch.compile for faster inference",
    )
    parser.add_argument(
        "--compile_mode",
        type=str,
        default="reduce-overhead",
        help="torch.compile mode",
    )
    parser.add_argument(
        "--no-streaming",
        dest="streaming",
        action="store_false",
        help="Download full dataset instead of streaming",
    )
    parser.set_defaults(streaming=True)

    args = parser.parse_args()
    main(args)
