# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import torch
import torch.distributed
import torch.optim as optim
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import wandb
except ImportError:
    wandb = None

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from transformers.models.gpt2.modeling_gpt2 import GPT2Block

from coconut import Coconut, CoconutGPT_Same_Word_Embedding
from dataset import (
    get_dataset,
    get_question_latent_dataset,
    get_cot_latent_dataset,
    get_cot_with_explainable_latent_dataset,
    MyCollator,
    MyExplainableCollator,
)

from tqdm import tqdm
from copy import copy
import itertools
import os, sys
import yaml
import json
import gc
import argparse
import functools
from utils import Config, set_seed

def resolve_data_path(path):
    candidates = [
        path,
        os.path.join(os.path.dirname(__file__), path),
        os.path.join(os.path.dirname(__file__), "..", path),
    ]
    for candidate in candidates:
        candidate = os.path.abspath(os.path.expanduser(candidate))
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(os.path.expanduser(path))

def check_requires_grad(model):
    for name, param in model.named_parameters():
        print(name)
        if param.requires_grad:
            print(f"{name} requires gradient")

def save_jsonl_line(filepath, data):
    if not isinstance(data, dict):
        raise ValueError("data 必须是一个字典")

    with open(filepath, "a", encoding="utf-8") as f:
        json_line = json.dumps(data, ensure_ascii=False)
        f.write(json_line + "\n")

def normalize_answer_text(text):
    text = str(text).replace(",", "").strip()
    try:
        return str(float(text))
    except ValueError:
        return text

def get_position_step_ratios(configs, epoch, step, steps_per_epoch):
    if not (
        getattr(configs, "use_vq", False)
        and getattr(configs, "vq_type", "ema") in {"position", "positional", "positionwise"}
    ):
        return None

    c_thought = int(getattr(configs, "c_thought", 0))
    if c_thought <= 0:
        return None

    num_positions = int(getattr(configs, "vq_num_positions", 0))
    if num_positions <= 0:
        num_positions = int(configs.max_latent_stage) * c_thought

    epochs_per_stage = max(1, int(configs.epochs_per_stage))
    steps_per_epoch = max(1, int(steps_per_epoch))
    stage_steps = epochs_per_stage * steps_per_epoch
    current_step = epoch * steps_per_epoch + step + 1

    ratios = []
    for position_id in range(num_positions):
        intro_stage = position_id // c_thought + 1
        intro_step = intro_stage * epochs_per_stage * steps_per_epoch
        ratios.append(max(0.0, (current_step - intro_step) / stage_steps))
    return ratios

def evaluate_coconut_generation(
    parallel_model,
    tokenizer,
    collator,
    configs,
    eval_path,
    eval_name,
    local_rank,
    rank,
    world_size,
    start_id,
    latent_id,
    end_id,
    max_new_tokens,
    scheduled_stage,
    wandb_run=None,
    epoch=None,
):
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if rank == 0:
        print(f"Running generation eval on {eval_name} with left padding")

    question_val = [d["question"] for d in json.load(open(eval_path, encoding="utf-8"))]
    answers_val = [
        normalize_answer_text(d["answer"]) for d in json.load(open(eval_path, encoding="utf-8"))
    ]
    cot_val = ["\n".join(d.get("steps", [])) for d in json.load(open(eval_path, encoding="utf-8"))]
    base_dataset_valid = get_dataset(eval_path, tokenizer, max_size=32 if configs.debug else 100000000)
    dataset_gen_val = get_question_latent_dataset(
        scheduled_stage,
        base_dataset_valid,
        configs,
        start_id,
        latent_id,
        end_id,
        no_special_marker=configs.cot or configs.no_cot or configs.no_thoughts,
    )
    valid_gen_dataloader = torch.utils.data.DataLoader(
        dataset_gen_val,
        num_workers=1,
        pin_memory=True,
        batch_size=1,
        collate_fn=collator,
        sampler=DistributedSampler(dataset_gen_val, shuffle=False),
    )

    cor, cor_cot, total = (
        torch.tensor(0, device=local_rank),
        torch.tensor(0, device=local_rank),
        torch.tensor(0, device=local_rank),
    )
    with torch.no_grad():
        parallel_model.module.eval()
        for idx, batch in enumerate(valid_gen_dataloader):
            test_idx = batch["idx"][0]
            batch = {
                k: v.to(local_rank)
                for k, v in batch.items()
                if v is not None and k not in ["idx", "position_ids"]
            }
            assert len(batch["input_ids"]) == 1
            answer = answers_val[test_idx.cpu().item()]
            answer_cot = cot_val[test_idx.cpu().item()]
            total += 1
            outputs = parallel_model.module.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                synced_gpus=not configs.only_eval,
            )
            text_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer_output = normalize_answer_text(text_output.split("#")[-1])
            cot_output = ("\n".join(text_output.split("\n")[1:])).split("#")[0].strip()
            if idx < 3 and rank == 0:
                print(f"[{eval_name}] Question {test_idx}: Answer = '{answer}' CoT = '{answer_cot}'")
                print(f"[{eval_name}] Full output: '{tokenizer.decode(outputs[0])}'")
                print(f"[{eval_name}] Extracted Output: '{answer_output}'")
            cor += answer_output == answer
            cor_cot += cot_output == answer_cot

    dist.all_reduce(cor_cot, op=dist.ReduceOp.SUM)
    dist.all_reduce(cor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    cor_cot = cor_cot.item()
    cor = cor.item()
    total = total.item()
    acc = cor / max(1, total)
    cot_em = cor_cot / max(1, total)
    if rank == 0:
        print(f"{eval_name} accuracy: {cor} / {total} = {acc}")
        print(f"{eval_name} CoT match: {cor_cot} / {total} = {cot_em}")
        if wandb_run:
            log_dict = {f"eval/{eval_name}_acc": acc, f"eval/{eval_name}_cot_em": cot_em}
            if epoch is not None:
                log_dict["eval/epoch"] = epoch + 1
            wandb_run.log(log_dict)
    tokenizer.padding_side = old_padding_side
    return acc

def main():

    parser = argparse.ArgumentParser(description="coconut")
    parser.add_argument("config_file")
    args = parser.parse_args()

    # init distributed environment
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)

    # load the configuration file
    with open(args.config_file) as f:
        config_dict = yaml.safe_load(f)

    if rank == 0:
        print("Config:", config_dict)

    configs = Config(config_dict)
    configs.save_path = os.environ.get("SAVE_PATH", configs.save_path)
    configs.model_id = os.environ.get("MODEL_ID", configs.model_id)
    configs.load_model_path = os.environ.get("LOAD_MODEL_PATH", configs.load_model_path)
    if "DATA_DIR" in os.environ:
        data_dir = os.path.abspath(os.path.expanduser(os.environ["DATA_DIR"]))
        configs.train_path = os.path.join(data_dir, os.path.basename(configs.train_path))
        configs.val_path = os.path.join(data_dir, os.path.basename(configs.val_path))
    configs.train_path = os.environ.get("TRAIN_PATH", configs.train_path)
    configs.val_path = os.environ.get("VAL_PATH", configs.val_path)
    if "RESUME" in os.environ:
        configs.resume = int(os.environ["RESUME"])
    if "ONLY_EVAL" in os.environ:
        configs.only_eval = os.environ["ONLY_EVAL"].lower() in {"1", "true", "yes"}
    if "USE_VQ" in os.environ:
        configs.use_vq = os.environ["USE_VQ"].lower() in {"1", "true", "yes"}
    if "VQ_CODEBOOK_SIZE" in os.environ:
        configs.vq_codebook_size = int(os.environ["VQ_CODEBOOK_SIZE"])
    if "VQ_TYPE" in os.environ:
        configs.vq_type = os.environ["VQ_TYPE"]
    if "VQ_NUM_CODEBOOKS" in os.environ:
        configs.vq_num_codebooks = int(os.environ["VQ_NUM_CODEBOOKS"])
    if "VQ_NUM_POSITIONS" in os.environ:
        configs.vq_num_positions = int(os.environ["VQ_NUM_POSITIONS"])
    if "VQ_WARMUP_RATIO" in os.environ:
        configs.vq_warmup_ratio = float(os.environ["VQ_WARMUP_RATIO"])
    if "RUN_NAME_SUFFIX" in os.environ:
        configs.name = f"{configs.name}{os.environ['RUN_NAME_SUFFIX']}"
    if (
        getattr(configs, "use_vq", False)
        and getattr(configs, "vq_type", "ema") in {"position", "positional", "positionwise"}
        and int(getattr(configs, "vq_num_positions", 0)) <= 0
    ):
        configs.vq_num_positions = int(configs.max_latent_stage) * int(configs.c_thought)
    configs.train_path = resolve_data_path(configs.train_path)
    configs.val_path = resolve_data_path(configs.val_path)
    set_seed(configs.seed)
    save_dir = os.path.join(configs.save_path, configs.name)

    if not os.path.exists(save_dir) and rank == 0:
        os.makedirs(save_dir)

    torch.distributed.barrier()
    cur_ckpts = os.listdir(save_dir)

    # check if the job is preempted and resumed.

    if len(cur_ckpts) > 0 and not configs.only_eval:
        # if there are previous checkpoints, and only_eval is False
        # it means the previous run was preempted and the program is restarted.
        # need to find the latest checkpoint and resume from that.

        if rank == 0:
            print(
                f"Warning: found previous run and gonna resume from that. the inputted `resume` argument is ignored!"
            )

        checkpoints = [f for f in cur_ckpts if f.startswith("checkpoint_")]
        checkpoints.sort(key=lambda x: int(x.split("_")[1]))

        # Get the last item in the sorted list
        latest_checkpoint = checkpoints[-1] if checkpoints else None
        configs.resume = int(latest_checkpoint.split("_")[1])
        load_dir = os.path.join(configs.save_path, configs.name, latest_checkpoint)

        configs.load_model_path = load_dir
        print(f"Loading from previous run epoch_{configs.resume}!")

    elif configs.resume != 0:
        # by setting `resume`, we can skip a few epoches at the beginning.
        if configs.load_model_path == "None":
            print(
                f"Warning: you want to skip the first {configs.resume} but you are not loading any existing checkpoint!"
            )
            # not an intended use case at this point
        print(
            f"Loading from {configs.load_model_path} and skip the first {configs.resume} epochs"
        )

    model = AutoModelForCausalLM.from_pretrained(configs.model_id)
    model.to(local_rank)

    if configs.mode != "coconut_baseline":
        explainable_model = AutoModelForCausalLM.from_pretrained(configs.model_id)
        explainable_model.to(local_rank)

    tokenizer = AutoTokenizer.from_pretrained(configs.model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens("<|start-latent|>")
    tokenizer.add_tokens("<|end-latent|>")
    tokenizer.add_tokens("<|latent|>")
    latent_id = tokenizer.convert_tokens_to_ids("<|latent|>")
    start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")

    loaded = False

    if configs.load_model_path != "None":
        saved_weights = torch.load(
            configs.load_model_path, map_location="cpu"
        )

        if configs.coconut and not any(
            [k.startswith("base_causallm") for k in saved_weights.keys()]
        ):
            # we are loading a base model into coconut model
            # e.g., for GSM8k, we used a SFTed model to skip the stage 0
            loaded = True
            print(model.load_state_dict(saved_weights, strict=False))

        elif not configs.coconut and any(
            [k.startswith("base_causallm") for k in saved_weights.keys()]
        ):
            raise ValueError("Cannot load coconut model weights into a causallm model")

        elif configs.coconut and any(
            [k.startswith("base_causallm") for k in saved_weights.keys()]
        ):
            # loading from preempted run
            # will handle later
            pass

        else:
            # resume or evaluate sft model
            loaded = True
            print(model.load_state_dict(saved_weights, strict=False))

    if not (configs.cot or configs.no_thoughts or configs.no_cot):
        # if we need new tokens, initialize their embeddings and lm heads
        model.resize_token_embeddings(len(tokenizer))
        embeddings = model.get_input_embeddings()
        target_id = tokenizer.convert_tokens_to_ids("<<")
        # initialize the new token embeddings with a known token
        # it helps stablize the training
        for token_id in [latent_id, start_id, end_id]:
            target_embedding = embeddings.weight.data[target_id]
            embeddings.weight.data[token_id] = target_embedding
            # The input embeddings and lm heads are tied in GPT2. So the code below is not necessary
            lm_head = model.lm_head
            lm_head.weight.data[token_id] = lm_head.weight.data[target_id]

    if configs.no_thoughts:
        configs.c_thought = 0
        configs.coconut = False

    if configs.coconut:
        if configs.mode == 'coconutgpt_same_word_embedding':
            model = CoconutGPT_Same_Word_Embedding(model, explainable_model, tokenizer, latent_id, start_id, end_id, tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<<"), configs.c_thought, configs)
        elif configs.mode == 'coconut_baseline':
            model = Coconut(model, latent_id, start_id, end_id, tokenizer.eos_token_id, configs)
        else:
            raise ValueError(f"don't support model {configs.mode=}")

    if configs.load_model_path != "None" and not loaded:
        print(model.load_state_dict(saved_weights, strict=False))

    print(f"Running FSDP on rank = {rank}, world size = {world_size}")
    model = model.to(local_rank)

    llama_auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={
            # GPT2Block,       # for GPT2, we don't need to shard layers (it becomes DDP)
            LlamaDecoderLayer  # only shard llama's layers.
        },
    )

    if configs.bf16:
        model.to(torch.bfloat16)

    # if only eval, use ddp (to avoid bugs in fsdp)
    if configs.only_eval:
        parallel_model = DDP(model, device_ids=[local_rank])

    else:
        parallel_model = FSDP(
            model, auto_wrap_policy=llama_auto_wrap_policy, device_id=local_rank, use_orig_params=True
        )

    del model

    if rank == 0:
        print(parallel_model)
    check_requires_grad(parallel_model.module)

    # prepare the ground truth answer and cot for evaluation
    question_val = [d["question"] for d in json.load(open(configs.val_path))]
    answers_val = [
        d["answer"].replace(",", "").strip() for d in json.load(open(configs.val_path))
    ]
    cot_val = ["\n".join(d["steps"]) for d in json.load(open(configs.val_path))]

    base_dataset_valid = get_dataset(
        configs.val_path, tokenizer, max_size=32 if configs.debug else 100000000
    )

    if not configs.only_eval:
        base_dataset_train = get_dataset(
            configs.train_path, tokenizer, max_size=5000 if configs.debug else 100000000
        )

    if "gsm" in configs.val_path:
        max_new_tokens = 64
    else:
        max_new_tokens = 128

    total_train_steps = 0

    if configs.wandb and wandb is None:
        raise ImportError("wandb is required only when configs.wandb is true")

    if not configs.debug and not configs.only_eval and configs.wandb and rank == 0:
        wandb_run = wandb.init(project=configs.project, name=configs.name)
        wandb_run.config.update(configs, allow_val_change=True)
        text_table = wandb.Table(columns=["step", "text"])

    else:
        wandb_run = None

    if configs.reset_optimizer:
        optimizer = None

    else:
        optimizer = optim.AdamW(
            parallel_model.parameters(),
            lr=configs.lr,
            weight_decay=configs.weight_decay,
        )

    best_acc = 0

    # collator = MyCollator(tokenizer, latent_id=latent_id, label_pad_token_id=-100)
    collator = MyCollator(tokenizer, latent_id=latent_id, label_pad_token_id=-100)

    for epoch in range(configs.resume, configs.num_epochs):

        scheduled_stage = (
            0 if (configs.cot or configs.no_cot) else epoch // configs.epochs_per_stage
        )
        dataset_gen_val = get_question_latent_dataset(
            scheduled_stage,
            base_dataset_valid,
            configs,
            start_id,
            latent_id,
            end_id,
            no_special_marker=configs.cot or configs.no_cot or configs.no_thoughts,
        )

        valid_gen_dataloader = torch.utils.data.DataLoader(
            dataset_gen_val,
            num_workers=1,
            pin_memory=True,
            batch_size=1,
            collate_fn=collator,
            sampler=DistributedSampler(dataset_gen_val, shuffle=False),
        )

        if not configs.only_eval:

            dataset_train = get_cot_latent_dataset(
                scheduled_stage,
                base_dataset_train,
                configs,
                start_id,
                latent_id,
                end_id,
                no_special_marker=configs.cot or configs.no_cot or configs.no_thoughts,
                shuffle=True,
            )

            train_dataloader = torch.utils.data.DataLoader(
                dataset_train,
                num_workers=1,
                shuffle=False,
                pin_memory=True,
                batch_size=configs.batch_size_training,
                collate_fn=collator,
                sampler=DistributedSampler(dataset_train, shuffle=True),
            )

            # the sampler is deterministic even if shuffle is set to True
            # so we have shuffled the dataset when it's constructed (at every epoch).

            dataset_loss_val = get_cot_latent_dataset(
                scheduled_stage,
                base_dataset_valid,
                configs,
                start_id,
                latent_id,
                end_id,
                no_special_marker=configs.cot or configs.no_cot or configs.no_thoughts,
                shuffle=False
            )

            valid_loss_dataloader = torch.utils.data.DataLoader(
                dataset_loss_val,
                num_workers=1,
                shuffle=False,
                pin_memory=True,
                batch_size=configs.batch_size_training,
                collate_fn=collator,
                sampler=DistributedSampler(dataset_loss_val, shuffle=False),
            )

            if configs.reset_optimizer:
                del optimizer

                optimizer = optim.AdamW(
                    parallel_model.parameters(),
                    lr=configs.lr,
                    weight_decay=configs.weight_decay,
                )

            parallel_model.module.train()

            total_length = len(train_dataloader) // configs.gradient_accumulation_steps
            pbar = tqdm(
                colour="blue",
                desc=f"Training Epoch: {epoch+1}",
                total=total_length,
                dynamic_ncols=True,
            )

            for step, batch in enumerate(train_dataloader):
                # import pdb; pdb.set_trace()
                # tokenizer.decode(batch['input_ids'][0])
                if step == 0 and wandb_run and rank == 0:
                    print("logging training data")
                    cur_bs = len(batch["input_ids"])
                    text_str = ""
                    for data_idx in range(cur_bs):
                        for token_idx in range(len(batch["input_ids"][data_idx])):
                            text_str += (
                                str(batch["input_ids"][data_idx][token_idx].item())
                                + " "
                                + str(batch["labels"][data_idx][token_idx].item())
                                + " "
                                + tokenizer.decode(
                                    batch["input_ids"][data_idx][token_idx]
                                )
                                + "\n"
                            )
                        text_str += "====" * 10 + "\n"
                    text_table.add_data(total_train_steps, text_str)
                    # copy the table due to a bug in wandb
                    # https://github.com/wandb/wandb/issues/2981

                    wandb_run.log({"data_table": copy(text_table)})

                total_train_steps += 1
                batch = {
                    key: batch[key].to(local_rank) for key in batch.keys() if key != "idx"
                }

                outputs = parallel_model(
                    **batch,
                    step_ratio=total_train_steps / max(1, configs.num_epochs * len(train_dataloader)),
                    position_step_ratios=get_position_step_ratios(
                        configs, epoch, step, len(train_dataloader)
                    ),
                )

                loss = outputs.loss / configs.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % configs.gradient_accumulation_steps == 0 or step == len(
                    train_dataloader
                ) - 1:
                    optimizer.step()
                    optimizer.zero_grad()
                    pbar.update(1)

                if rank == 0:
                    loss_scalar = loss.detach().item()
                    log_dict = {
                        "train/epoch": epoch + 1,
                        "train/step": epoch * len(train_dataloader) + step,
                        "train/loss": loss_scalar
                        * configs.gradient_accumulation_steps,
                    }
                    if outputs.vq_loss is not None:
                        log_dict.update(
                            {
                                "train/vq_loss": outputs.vq_loss.detach().float().item(),
                                "train/vq_perplexity": outputs.vq_perplexity.detach().float().item(),
                                "train/vq_usage": outputs.vq_usage.detach().float().item(),
                                "train/vq_error": outputs.vq_error.detach().float().item(),
                            }
                        )
                    if wandb_run:
                        wandb_run.log(log_dict)

                pbar.set_description(
                    f"Training Epoch: {epoch+1}/{configs.num_epochs}, batch {step}/{len(train_dataloader)} "
                    f"completed (loss: {round(float(loss.detach().float() * configs.gradient_accumulation_steps), 4)}"
                )
            pbar.close()
            dist.barrier()

            if (
                not configs.save_only_improve
                and not configs.debug
                and not configs.only_eval
            ):
                states = parallel_model.state_dict()
                if rank == 0:
                    torch.save(
                        states, os.path.join(save_dir, f"checkpoint_{epoch + 1}")
                    )
                    print("saving model.")

                dist.barrier()
                del states
                gc.collect()
                torch.cuda.empty_cache()

            # val loss
            total_loss = 0

            with torch.no_grad():
                parallel_model.module.eval()
                for step, batch in enumerate(valid_loss_dataloader):

                    batch = {
                        key: batch[key].to(local_rank) for key in batch.keys() if key != "idx"
                    }

                    outputs = parallel_model(**batch)
                    loss = outputs.loss
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    total_loss += loss.item() / world_size

                if rank == 0:

                    log_dict = {
                        "eval/loss": total_loss / len(valid_loss_dataloader),
                    }

                    if wandb_run:
                        wandb_run.log(log_dict)
                    print("eval loss", total_loss / len(valid_loss_dataloader))

        eval_paths = [
            ("gsm8k", configs.val_path),
            ("gsm-hard", os.path.join(os.path.dirname(configs.val_path), "gsm-hard.json")),
            ("multi-arith", os.path.join(os.path.dirname(configs.val_path), "MultiArith.json")),
            ("svamp", os.path.join(os.path.dirname(configs.val_path), "SVAMP.json")),
        ]
        for eval_name, eval_path in eval_paths:
            if not os.path.isfile(eval_path):
                if rank == 0:
                    print(f"Skipping optional evaluation set {eval_name}: {eval_path} not found")
                continue
            evaluate_coconut_generation(
                parallel_model=parallel_model,
                tokenizer=tokenizer,
                collator=collator,
                configs=configs,
                eval_path=eval_path,
                eval_name=eval_name,
                local_rank=local_rank,
                rank=rank,
                world_size=world_size,
                start_id=start_id,
                latent_id=latent_id,
                end_id=end_id,
                max_new_tokens=max_new_tokens,
                scheduled_stage=scheduled_stage,
                wandb_run=wandb_run,
                epoch=epoch,
            )
            dist.barrier()

        if configs.only_eval:
            break

        if not (hasattr(configs, "train_or_eval") and configs.train_or_eval == 'eval'):
            states = parallel_model.state_dict()

            if rank == 0:
                torch.save(states, os.path.join(save_dir, f"checkpoint_{epoch + 1}"))
                print("saving model.")

            dist.barrier()
            del states
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
