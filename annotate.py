import argparse
import gzip
import json
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


# From https://github.com/facebookresearch/flashy/blob/3881ba496437cbbc34aea21c6ea42453d298e006/flashy/utils.py#L41
@contextmanager
def write_and_rename(path: Path, mode: str = "wb", suffix: str = ".tmp", pid=False):
    """
    Write to a temporary file with the given suffix, then rename it
    to the right filename. As renaming a file is usually much faster
    than writing it, this removes (or highly limits as far as I understand NFS)
    the likelihood of leaving a half-written checkpoint behind, if killed
    at the wrong time.
    """
    tmp_path = str(path) + suffix
    if pid:
        tmp_path += f".{os.getpid()}"
    with open(tmp_path, mode) as f:
        yield f
    os.rename(tmp_path, path)


def load_audio_paths(egs_path: Path) -> list[Path]:
    """Load audio paths from a JSONL egs file.

    Args:
        egs_path (Path): Path to JSONL file, might be gzipped.
    Returns:
        list of paths
    """
    open_fn = gzip.open if str(egs_path).lower().endswith(".gz") else open
    with open_fn(egs_path, "rb") as fp:  # type: ignore
        lines = fp.readlines()
    paths: list[Path] = []
    for line in lines:
        d = json.loads(line)
        paths.append(Path(d["path"]))
    return paths


class CohereAsrV2:
    def __init__(
        self,
        model_name: str = "CohereLabs/cohere-transcribe-2.0",
        language: str = "en",
    ):
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name, device_map="auto")
        self.language = language

    @torch.inference_mode()
    def __call__(self, input_values: np.ndarray) -> list[dict[str, Any]]:
        inputs = self.processor.apply_transcription_request(
            input_values,
            language=self.language,
        ).to(self.model.device, dtype=self.model.dtype)

        outputs = self.model.generate(**inputs, return_alignment_logits=True)
        text = self.processor.decode(outputs.sequences, skip_special_tokens=True)

        timestamps = self.processor.align_word_timestamps(
            text,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=self.language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )

        return timestamps[0]["chunks"]


def process_one(
    in_file: Path,
    out_file: Path,
    model,
    channel: int = 0,
):
    x, sr = torchaudio.load(in_file)
    x = x.cuda()
    vocals = x[channel][None]
    vocals = torchaudio.functional.resample(vocals, sr, SAMPLE_RATE)

    vocals = vocals.cpu()
    vocals = vocals.numpy()[0]

    chunks = model(vocals)

    outputs = {"alignments": [[chunk["text"], chunk["timestamp"], "SPEAKER_MAIN"] for chunk in chunks]}
    with write_and_rename(out_file, "w", pid=True) as f:
        json.dump(outputs, f, ensure_ascii=False)


def run(params: "Params", shard: int = 0):
    logger.info("Hello, world, this is shard %d / %d.", shard, params.shards)
    params.shard = shard

    model = CohereAsrV2(language=params.lang)

    logger.info("Loading egs %s.", params.egs)
    paths = load_audio_paths(params.egs)
    kept_paths = paths[shard :: params.shards]
    logger.info("Processing % 8d files out of % 8d.", len(kept_paths), len(paths))

    for path in kept_paths:
        out_file = path.with_suffix(".json")
        if out_file.exists():
            continue

        process_one(path, out_file, channel=0, model=model)


@dataclass
class Params:
    egs: Path
    lang: str
    shards: int
    shard: int = 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("egs", type=Path, help="Path to egs jsonl.gz file")
    parser.add_argument("--shards", type=int, default=1, help="Number of shards to schedule.")
    parser.add_argument("--lang", default="en", help="Force the language.")

    args = parser.parse_args()

    kwargs = dict(args.__dict__)
    params = Params(**kwargs)

    params.shards = 1
    run(params)
