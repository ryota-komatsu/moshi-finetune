import argparse
import json
import math
import os

import safetensors
import sphn
import torch
import transformers
from moshi.models import loaders
from moshi.models.lm import LMModel
from moshi.models.loaders import CheckpointInfo, _is_safetensors
from torch import nn
from transformers import TrainerCallback, TrainingArguments

from finetune.args import TrainArgs
from finetune.data.interleaver import InterleavedTokenizer, Interleaver
from finetune.loss import compute_loss_with_mask
from finetune.mixed_precision import downcast_mixed_precision, prepare_mixed_precision, upcast_mixed_precision
from finetune.wrapped_model import initialize_lora_parameters


class MixedPrecisionCallback(TrainerCallback):
    def __init__(self, param_dtype: str = "bfloat16"):
        self.param_dtype = getattr(torch, param_dtype)

    def on_train_begin(self, args, state, control, model, **kwargs):
        prepare_mixed_precision(model.parameters(), param_dtype=self.param_dtype, optim_dtype=torch.float32)

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        upcast_mixed_precision(model.parameters(), optim_dtype=torch.float32)

    def on_optimizer_step(self, args, state, control, model, **kwargs):
        downcast_mixed_precision(model.parameters(), param_dtype=self.param_dtype)


class Trainer(transformers.Trainer):
    def __init__(
        self,
        *args,
        text_padding_weight: float = 0.5,
        first_codebook_weight_multiplier: float = 100.0,
        lm_config,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.text_padding_weight = text_padding_weight
        self.first_codebook_weight_multiplier = first_codebook_weight_multiplier
        self.lm_config = lm_config

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor]:
        condition_tensors = None
        if inputs.get("condition_attributes") is not None:
            condition_tensors = model.condition_provider.prepare(inputs["condition_attributes"])

        # forward / backward
        outputs = model(codes=inputs["codes"], condition_tensors=condition_tensors)
        text_loss = compute_loss_with_mask(
            outputs.text_logits,
            inputs["codes"][:, : model.audio_offset],
            outputs.text_mask,
            mode="text",
            text_padding_weight=self.text_padding_weight,
            text_padding_ids={
                model.text_padding_token_id,
                model.end_of_text_padding_id,
            },
        )
        audio_loss = compute_loss_with_mask(
            outputs.logits,
            inputs["codes"][:, model.audio_offset : model.audio_offset + model.dep_q],
            outputs.mask,
            mode="audio",
            first_codebook_weight_multiplier=self.first_codebook_weight_multiplier,
        )

        loss = text_loss + audio_loss

        return (loss, outputs) if return_outputs else loss

    def _save(self, output_dir: str | None = None, state_dict: dict | None = None) -> None:
        output_dir = output_dir if output_dir is not None else self.args.output_dir

        # Non-writer ranks only stay when the model was sharded at load time, to join the collective gathers below.
        if not self.args.should_save and not self.is_distributed_loading_by_transformers:
            return

        if self.args.should_save:
            os.makedirs(output_dir, exist_ok=True)

        # extract all modules with only trainable weights
        modules = {k: m for k, m in self.model.named_modules() if all(p.requires_grad for p in m.parameters())}

        states = {}
        for key, module in modules.items():
            parent_prefix = key.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
            states.update({f"{parent_prefix}.{k}": v.clone() for k, v in module.state_dict().items()})

        safetensors.torch.save_file(states, os.path.join(output_dir, "lora.safetensors"))

        params_path = os.path.join(output_dir, "config.json")
        with open(params_path, "w") as f:
            f.write(json.dumps(self.lm_config, indent=4))


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        jsonl_file: str,
        instruct_tokenizer: InterleavedTokenizer,
    ):
        self.instruct_tokenizer = instruct_tokenizer

        self.dataset = sphn.dataset_jsonl(
            jsonl_file,
            duration_sec=instruct_tokenizer.duration_sec,
            num_threads=4,
            sample_rate=instruct_tokenizer.mimi.sample_rate,
            pad_last_segment=True,
        )

        with open(jsonl_file) as f:
            self.length = sum(math.ceil(json.loads(line)["duration"] / instruct_tokenizer.duration_sec) for line in f)

    def __len__(self):
        return self.length

    def __getitem__(self, index: int):
        example = next(iter(self.dataset.seq(skip=index, step_by=self.length)))
        wav = example["data"][..., : example["unpadded_len"]]
        return {"codes": self.instruct_tokenizer(wav, example["start_time_sec"], example["path"]).codes[0]}


def get_model(args: TrainArgs, checkpointer_info: CheckpointInfo) -> LMModel:
    if args.param_dtype == "bfloat16":
        param_dtype = torch.bfloat16
    elif args.param_dtype == "float32":
        param_dtype = torch.float32

    with torch.device("meta"):
        model = checkpointer_info.get_moshi(
            device="meta",
            dtype=param_dtype,
            lm_kwargs_overrides={
                "gradient_checkpointing": args.gradient_checkpointing,
                "lora": args.lora.enable,
                "lora_rank": args.lora.rank,
                "lora_scaling": args.lora.scaling,
            },
            load_weight=False,
        )

    moshi_weight = checkpointer_info.moshi_weights

    assert _is_safetensors(moshi_weight), "Model is not safetensors"
    model_state_dict = safetensors.torch.load_file(moshi_weight)

    for k, v in model_state_dict.items():
        model_state_dict[k] = v.to(param_dtype)

    model.load_state_dict(model_state_dict, strict=False, assign=True)

    if args.lora.enable and not args.full_finetuning:
        initialize_lora_parameters(model, param_dtype)

    assert not any(p.is_meta for p in model.parameters()), "All parameters should be initialized by now"
    assert all(p.dtype == param_dtype for p in model.parameters()), f"All parameters should be on {param_dtype}"

    # only finetune LoRA parameters and freeze before wrapping
    if args.lora.enable and not args.full_finetuning:
        for name, param in model.named_parameters():
            if "lora" in name:
                param.requires_grad = True
            # elif args.lora.ft_embed and "emb" in name:
            #     param.requires_grad = True
            else:
                param.requires_grad = False
    else:
        for param in model.parameters():
            param.requires_grad = True

    return model


def train(config: str):
    args: TrainArgs = TrainArgs.load(config, drop_extra_fields=False)

    # 1. Initial setup and checks
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # 2.1 Load function calling audio encoder and tokenizer
    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(
        hf_repo=args.moshi_paths.hf_repo_id,
        moshi_weights=args.moshi_paths.moshi_path,
        mimi_weights=args.moshi_paths.mimi_path,
        tokenizer=args.moshi_paths.tokenizer_path,
        config_path=args.moshi_paths.config_path,
    )

    lm_config = loaders._lm_kwargs if checkpoint_info.raw_config is None else checkpoint_info.raw_config
    lm_config["lora"] = args.lora.enable
    lm_config["lora_rank"] = args.lora.rank
    lm_config["lora_scaling"] = args.lora.scaling

    mimi = checkpoint_info.get_mimi(device="cuda")
    mimi.eval()
    for p in mimi.parameters():
        p.requires_grad = False

    # 2.2 Load and shard model, prepare interleaver for audio/text tokens.
    model = get_model(args, checkpoint_info)

    spm = checkpoint_info.get_text_tokenizer()

    interleaver = Interleaver(
        spm,
        mimi.frame_rate,
        model.text_padding_token_id,
        model.end_of_text_padding_id,
        model.zero_token_id,
        keep_main_only=True,
    )
    interleaved_tokenizer = InterleavedTokenizer(mimi, interleaver, duration_sec=args.duration_sec)

    # 3. Load dataset
    train_dataset = Dataset(args.data.train_data, instruct_tokenizer=interleaved_tokenizer)

    # 4. train!
    training_args = TrainingArguments(
        output_dir=args.run_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.optim.lr,
        weight_decay=args.optim.weight_decay,
        adam_beta1=0.9,
        adam_beta2=0.95,
        max_grad_norm=args.max_norm,
        max_steps=args.max_steps,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=100,
        logging_steps=args.log_freq,
        save_steps=args.ckpt_freq,
        save_total_limit=1,
        bf16=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        optim="adamw_torch_fused",
        report_to="tensorboard",
        ddp_find_unused_parameters=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        callbacks=[MixedPrecisionCallback(args.param_dtype)],
        text_padding_weight=args.text_padding_weight,
        first_codebook_weight_multiplier=args.first_codebook_weight_multiplier,
        lm_config=lm_config,
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="example/moshi_7B.yaml")
    args = parser.parse_args()
    train(args.config)
