# Modified from https://github.com/tatsu-lab/stanford_alpaca/blob/main/train.py
import copy
import logging
import math
import os
import re
import random
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence
import torch
import json
import transformers
from torch.utils.data import Dataset
from transformers import Trainer
from safetensors.torch import load_file
from tqdm import tqdm
from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from datasets import load_dataset
from functools import partial
from tqdm import tqdm
from src.model import (
    CODI,
    ModelArguments,
    DataArguments,
    TrainingArguments,
    freeze_model
)
import json


def _to_scalar(x):
    """Convert Tensor/number/None to python float (mean-reduced if needed)."""
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        # detach，转到 float，若多元素则取 mean，再 item()
        return x.detach().float().mean().item()
    # 已经是数字的情况
    return float(x)
def read_json(file_path):
    """
    从指定路径读取JSON文件并返回对应的Python对象。
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            return data
    except Exception as e:
        print(f"读取JSON文件时出错: {e}")
        return None
def resolve_local_path(path, *fallback_parts):
    candidates = [path] if path else []
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if path and not os.path.isabs(path):
        candidates.append(os.path.join(repo_root, path))
    if fallback_parts:
        candidates.extend([
            os.path.join(*fallback_parts),
            os.path.join(repo_root, *fallback_parts),
            os.path.join(os.path.dirname(__file__), *fallback_parts),
        ])
    for candidate in candidates:
        candidate = os.path.abspath(os.path.expanduser(candidate))
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(os.path.expanduser(candidates[0]))

def load_codi_train_data(data_args):
    train_file = data_args.train_file
    if train_file is None:
        name = (data_args.data_name or "").lower()
        if "prontoqa" in name:
            default_train_file = "prontoqa_train.json"
        elif "prosqa" in name:
            default_train_file = "prosqa_train.json"
        elif "commonsense" in name:
            default_train_file = "commonsenseqa_train_cot.json"
        else:
            default_train_file = "train_gsm8k_aug_codi.json"
        train_file = os.path.join(data_args.data_dir, default_train_file)
    else:
        default_train_file = os.path.basename(train_file)
    train_file = resolve_local_path(train_file, data_args.data_dir, default_train_file)
    logging.warning(f"Loading CODI train data from {train_file}")
    return read_json(train_file)

def get_codi_eval_file(data_args, data_name):
    name_to_file = {
        "gsm8k": "gsm8k.json",
        "gsm-hard": "gsm-hard.json",
        "multi-arith": "MultiArith.json",
        "svamp": "SVAMP.json",
        "aime2024": "aime2024.json",
        "amc23": "amc23.json",
        "math500": "math500.json",
    }
    return resolve_local_path(
        os.path.join(data_args.data_dir, name_to_file[data_name]),
        data_args.data_dir,
        name_to_file[data_name],
    )

def compute_accuracy(gold, pred):
    if len(gold) != len(pred):
        return 0
    correct = 0
    for g, p in zip(gold, pred):
        if isinstance(g, bool):
            correct += g is p
            continue
        if isinstance(g, str) and g in "ABCDE":
            correct += g == p
            continue
        correct += abs(float(g) - float(p)) < 1e-6
    return correct / max(1, len(gold))

def codi_generation_eval(model, tokenizer, model_args, data_args, training_args, global_step):
    eval_model = model.module if hasattr(model, "module") else model
    eval_model.eval()
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    device = next(eval_model.parameters()).device
    eval_names = ["gsm8k", "gsm-hard", "multi-arith", "svamp"]
    results = {}

    for eval_name in eval_names:
        eval_file = get_codi_eval_file(data_args, eval_name)
        raw_data = read_json(eval_file)
        questions = [example["question"].strip().replace("  ", " ") for example in raw_data]
        answers = []
        for example in raw_data:
            ans = str(example["answer"]).replace(",", "").strip()
            try:
                answers.append(float(ans))
            except ValueError:
                answers.append(ans)

        pred = []
        eval_batch_size = training_args.codi_eval_batch_size
        eval_step = math.ceil(len(questions) / eval_batch_size)
        for batch_idx in range(eval_step):
            batch_questions = questions[
                batch_idx * eval_batch_size: (batch_idx + 1) * eval_batch_size
            ]
            batch = tokenizer(batch_questions, return_tensors="pt", padding="longest")
            if training_args.remove_eos:
                bot_tensor = torch.tensor([eval_model.bot_id], dtype=torch.long).expand(batch["input_ids"].size(0), 1)
            else:
                bot_tensor = torch.tensor([tokenizer.eos_token_id, eval_model.bot_id], dtype=torch.long).expand(batch["input_ids"].size(0), 2)
            batch["input_ids"] = torch.cat((batch["input_ids"], bot_tensor), dim=1).to(device)
            batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(bot_tensor)), dim=1).to(device)
            batch_size = batch["input_ids"].size(0)

            with torch.no_grad():
                past_key_values = None
                outputs = eval_model.codi(
                    input_ids=batch["input_ids"],
                    use_cache=True,
                    output_hidden_states=True,
                    past_key_values=past_key_values,
                    attention_mask=batch["attention_mask"],
                )
                past_key_values = outputs.past_key_values
                latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
                if training_args.use_prj:
                    latent_embd = eval_model.prj(latent_embd)
                latent_embd, _, _, _ = eval_model.quantize_latent(latent_embd, step_ratio=1.0)

                for _ in range(training_args.inf_latent_iterations):
                    outputs = eval_model.codi(
                        inputs_embeds=latent_embd,
                        use_cache=True,
                        output_hidden_states=True,
                        past_key_values=past_key_values,
                    )
                    past_key_values = outputs.past_key_values
                    latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
                    if training_args.use_prj:
                        latent_embd = eval_model.prj(latent_embd)
                    latent_embd, _, _, _ = eval_model.quantize_latent(latent_embd, step_ratio=1.0)

                if training_args.remove_eos:
                    eot_ids = torch.tensor([eval_model.eot_id], dtype=torch.long, device=device)
                else:
                    eot_ids = torch.tensor([eval_model.eot_id, tokenizer.eos_token_id], dtype=torch.long, device=device)
                output = eval_model.get_embd(eval_model.codi, eval_model.model_name)(eot_ids).unsqueeze(0)
                output = output.expand(batch_size, -1, -1)
                finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
                pred_tokens = [[] for _ in range(batch_size)]
                for _ in range(training_args.codi_eval_max_new_tokens):
                    out = eval_model.codi(
                        inputs_embeds=output,
                        output_hidden_states=False,
                        attention_mask=None,
                        use_cache=True,
                        output_attentions=False,
                        past_key_values=past_key_values,
                    )
                    past_key_values = out.past_key_values
                    logits = out.logits[:, -1, :eval_model.codi.config.vocab_size - 1]
                    next_token_ids = torch.argmax(logits, dim=-1).squeeze(-1)
                    for b in range(batch_size):
                        if not finished[b]:
                            pred_tokens[b].append(next_token_ids[b].item())
                            if next_token_ids[b] == tokenizer.eos_token_id:
                                finished[b] = True
                    if finished.all():
                        break
                    output = eval_model.get_embd(eval_model.codi, eval_model.model_name)(next_token_ids).unsqueeze(1).to(device)
            for pred_token in pred_tokens:
                pred.append(extract_answer_number(tokenizer.decode(pred_token, skip_special_tokens=True)))

        acc = compute_accuracy(answers, pred)
        results[eval_name] = acc
        print(f"[CODI eval step {global_step}] {eval_name}: {100 * acc:.2f}%")

    tokenizer.padding_side = old_padding_side
    eval_model.train()
    return results

IGNORE_INDEX = -100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, num_items_in_batch):
        # Extract the global step from the optimizer
        step = self.state.global_step

        # Get total training steps
        batch_size = self.args.per_device_train_batch_size
        gradient_accumulation_steps = self.args.gradient_accumulation_steps
        num_epochs = self.args.num_train_epochs
        dataset_size = len(self.train_dataset)

        effective_batch_size = batch_size * self.args.world_size * gradient_accumulation_steps
        total_steps = ceil(dataset_size / effective_batch_size) * num_epochs

        # Add the step information to the inputs dictionary
        inputs["step_ratio"] = step / total_steps
        inputs["step"] = step
        # Call the model's forward method
        outputs = model(**inputs)
        loss = outputs["loss"]
        loss_for_log = loss.detach() if isinstance(loss, torch.Tensor) else loss
        if step % self.args.logging_steps == 0:
            logs = {
                "loss": _to_scalar(loss_for_log),
                "ce_loss": _to_scalar(outputs.get("ce_loss")),
                "distill_loss": _to_scalar(outputs.get("distill_loss")),
                "ref_ce_loss": _to_scalar(outputs.get("ref_ce_loss")),
                "vq_loss": _to_scalar(outputs.get("vq_loss")),
                "vq_perplexity": _to_scalar(outputs.get("vq_perplexity")),
                "vq_usage": _to_scalar(outputs.get("vq_usage")),
                "vq_error": _to_scalar(outputs.get("vq_error")),
            }
            for name, value in outputs.items():
                if name.startswith("vq_") and name not in logs:
                    logs[name] = _to_scalar(value)
            if not hasattr(self, "is_global_zero") or self.is_global_zero:
                self.log(logs)
        eval_every = getattr(self.args, "codi_eval_steps", 0)
        if (
            eval_every
            and step > 0
            and step % eval_every == 0
            and getattr(self, "_last_codi_eval_step", None) != step
            and hasattr(self, "codi_eval_data_args")
            and self.is_world_process_zero()
        ):
            self._last_codi_eval_step = step
            results = codi_generation_eval(
                model=model,
                tokenizer=self.tokenizer,
                model_args=self.codi_eval_model_args,
                data_args=self.codi_eval_data_args,
                training_args=self.args,
                global_step=step,
            )
            for name, acc in results.items():
                self.log({f"eval/{name}_acc": acc})
        #"ce_loss": ce_loss_total, "mse_loss": mse_loss_total, "ref_ce_loss": ref_ce_loss
        # if step % self.args.logging_steps == 0:
        #     self.log({"loss": loss.item(), "ce_loss": outputs["ce_loss"], "distill_loss": outputs["distill_loss"], "ref_ce_loss": outputs["ref_ce_loss"],})

        return loss

    def log(self, logs, start_time=None):
        if self.state.global_step is not None:
            for k, v in logs.items():
                super().log({k: v})

def _tokenize_fn(strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=256,#training_args.model_max_length,
            truncation=True,
            return_attention_mask=False
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )

def extract_answer_number(sentence: str) -> float:
    sentence = sentence.replace(',', '')
    pred = [s for s in re.findall(r'-?\d+\.?\d*', sentence)]
    if not pred:
        return float('inf')
    segment = [sentence]
    if len(segment) > 1:
        pred_answer = segment[1]
        pred_answer = [s for s in re.findall(r'-?\d+\.?\d*', pred_answer)]
        if len(pred_answer) > 0:
            pred_answer = pred_answer[0]
        else:
            pred_answer = float(pred[-1])
    else:
        # use the last number as the answer
        pred_answer = float(pred[-1])

    if isinstance(pred_answer, str):
        try:
            pred_answer = float(pred_answer)
        except ValueError as e:
            pred_answer = float('inf')
    return pred_answer

def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    ##########################
    #       Peft Model       #
    ##########################
    if model_args.lora_init:
        task_type = TaskType.CAUSAL_LM
        if any(name in model_args.model_name_or_path.lower() for name in ["llama", "mistral", "falcon", "qwen"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["phi"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["gpt2", "gsm-cot"]):
            target_modules = ["c_attn", "c_proj", 'c_fc']
        else:
            raise ValueError(f"Only support LLAMA, Mistral, Falcon, Phi-2, but got {model_args.model_name_or_path}.")

        lora_config = LoraConfig(
            task_type=task_type,
            inference_mode=False,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=0.1,
            target_modules=target_modules,
            init_lora_weights=True,
        )

    # import pdb; pdb.set_trace()
    model = CODI(model_args, training_args, lora_config)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            token=model_args.token,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        tokenizer.pad_token_id = model.pad_token_id
        if tokenizer.pad_token_id is None: # error handling
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('[PAD]')

    def get_answer_token_position(tokens, answer_prompts, tokenizer):
        #answer_prompt = torch.tensor([464, 3280, 318, 25])
        # import pdb; pdb.set_trace()
        try:
            match_indices = (tokens.unfold(0, len(answer_prompts[0]), 1) == answer_prompts[0]).all(dim=1).nonzero(as_tuple=True)[0].item()
            answer_token_id = match_indices + len(answer_prompts[0])
            return answer_token_id
        except Exception:
            breakpoint()

    # def get_steps_

    def preprocess(
        sources: Sequence[str],
        targets: Sequence[str],
        answers: Sequence[str],
        tokenizer: transformers.PreTrainedTokenizer,
        bot_id: int,
        eot_id: int,
    ) -> Dict:
        print("Tokenizing inputs... This may take some time...")
        sources_id = _tokenize_fn(sources, tokenizer)["input_ids"]
        cot_id = _tokenize_fn(targets, tokenizer)["input_ids"]
        answers_id = _tokenize_fn(answers, tokenizer)["input_ids"]

        # add eos token to accomodate pretrained model's format
        if not training_args.remove_eos:
            sources_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in sources_id]
            cot_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in cot_id]
        answers_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in answers_id]

        if cot_id[0][0] == tokenizer.bos_token_id:
            cot_id = [x[1:] for x in cot_id]
            answers_id = [x[1:] for x in answers_id]

        ref_input_ids = [torch.cat([x, y, z]).to(torch.long) for x, y, z in zip(sources_id, cot_id, answers_id)]
        ref_labels = []
        for x, y in zip(ref_input_ids, sources_id):
            z = x.clone()
            z[:len(y)] = -100
            ref_labels.append(z)

        # add eot to source
        sources_id = [torch.tensor(x.numpy().tolist() + [bot_id], dtype=torch.long) for x in sources_id]
        # add eot and eos
        if training_args.remove_eos:
            answers_id = [torch.tensor([eot_id] + x.numpy().tolist(), dtype=torch.long) for x in answers_id]
        else:
            answers_id = [torch.tensor([eot_id, tokenizer.eos_token_id] + x.numpy().tolist(), dtype=torch.long) for x in answers_id]

        answer_prompts = [torch.tensor(tokenizer.encode("The answer is:")), torch.tensor(tokenizer.encode("The next step result is:"))]
        if answer_prompts[0][0] == tokenizer.bos_token_id: # remove the bos
            answer_prompts[0] = answer_prompts[0][1:]
            answer_prompts[1] = answer_prompts[1][1:]
        # import pdb; pdb.set_trace()
        ref_answer_position = [get_answer_token_position(x, answer_prompts, tokenizer) for i, x in enumerate(ref_input_ids)]
        model_answer_position = [get_answer_token_position(x, answer_prompts, tokenizer) for x in answers_id]

        ref_eos_position = [len(x)-1 for x in ref_input_ids]
        model_eos_position = [len(x)-1 for x in answers_id]
        return dict(encoder_input_ids=sources_id, decoder_input_ids=answers_id, ref_input_ids=ref_input_ids, labels=answers_id, \
                    ref_answer_position=ref_answer_position, model_answer_position=model_answer_position, \
                        ref_eos_position=ref_eos_position, model_eos_position=model_eos_position, ref_labels=ref_labels)


    class SupervisedDataset(Dataset):
        QUESTION_PROMPT = "\nAnswer the above question. First think step by step and then answer the final number.\n"
        QUESTION_DA_PROMPT = "\nAnswer the above question. Answer the final number directly in one number.\n"
        def __init__(self, data_name, raw_data, tokenizer, bot, eot):
            super(SupervisedDataset, self).__init__()
            logging.warning("Formatting inputs...")

            self.data_name = data_name
            questions, cots, answers = [], [], []
            num_ops_list = []
            operators = ["+", "-", "*", "/"]

            token_nums = []
            # import pdb; pdb.set_trace()
            if raw_data is None:
                raw_data = load_codi_train_data(data_args)
            for num_iter, example in tqdm(enumerate(raw_data)):
                if 'cot' not in example:
                    example['cot'] = example['steps']
                    example['cot'] = ' '.join(example['cot'])
                if training_args.exp_mode and num_iter > training_args.exp_data_num:
                    break
                question = f"{example['question']}"
                if "icot" in self.data_name and "full" in self.data_name: # icot-full (GSM8k-Aug-NL)
                    # bad data
                    if example["answer"] is None or example["response"] is None:
                        continue

                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(example["question"] + example["cot"] + example["answer"]))
                    if token_num > training_args.max_token_num:
                        continue

                    cot = f"{example['cot']}".split(". ")
                    if not (training_args.include_last_cot):
                        cot = cot[:-1]
                    answer = f"The answer is: {example['answer'].split(' ')[-1]}"
                    answer = answer.replace("####", "")
                    questions.append(question)
                    cots.append(". ".join(cot)+".\n")
                    answers.append(answer)
                elif "icot" in self.data_name: # icot (GSM8k-Aug)
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(example["question"] + example["cot"] + example["answer"]))
                    if token_num > training_args.max_token_num:
                        continue

                    cot_list = []
                    cot = f"{example['cot']}".split(" ")
                    if not training_args.include_last_cot:
                        cot = cot[:-1]

                    len_cot = len(cot)
                    for i in range(training_args.num_latent):
                        cot_list.append(" ".join(cot[:max(0, len_cot-i)]))
                    answer = example['answer'].split(' ')[-1]

                    # some answers startwith the negative sign (-), bringing distillation problems for LLaMA
                    if not answer[0].isdigit():
                        continue

                    answer = f"The answer is: {answer}"
                    answer = answer.replace("####", "")
                    questions.append(question)
                    cots.append(" ".join(cot))
                    answers.append(answer)
                elif "commonsense" in self.data_name or "strategy" in self.data_name or "prosqa" in self.data_name:
                    question = example['question'].strip() + '\n'
                    cot = example['cot'].strip() + "\n"
                    answer = f"The answer is: {str(example['answer']).strip()}"

                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num:
                        continue
                    questions.append(question)
                    cots.append(cot)
                    answers.append(answer)
                elif "prontoqa" in data_args.data_name:
                    question = example['question'].strip() + '\n'
                    cot = '\n'.join(example['steps'][:-1]) + "\n"
                    answer = f"The answer is: {str(example['answer']).strip()}"

                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num:
                        continue
                    questions.append(question)
                    cots.append(cot)
                    answers.append(answer)
                else:
                    raise NotImplementedError
            if training_args.exp_mode:
                questions = questions[:training_args.exp_data_num]
                cots = cots[:training_args.exp_data_num]
                answers = answers[:training_args.exp_data_num]

            print(f"{len(cots)} data in total...")
            logging.warning("Tokenizing inputs... This may take some time...")

            self.data_dict = preprocess(questions, cots, answers, tokenizer, bot, eot)
            self.keys = list(self.data_dict.keys())


        def __len__(self):
            return len(self.data_dict["encoder_input_ids"])

        def __getitem__(self, i) -> Dict[str, torch.Tensor]:
            return {key: self.data_dict[key][i] for key in self.keys}

    @dataclass
    class DataCollatorForSupervisedDataset(object):
        """Collate examples for supervised fine-tuning."""
        tokenizer: transformers.PreTrainedTokenizer

        def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
            encoder_input_ids, decoder_input_ids, ref_input_ids, labels, ref_answer_position, model_answer_position, ref_labels= \
                tuple([instance[key] for instance in instances] for key in ("encoder_input_ids", "decoder_input_ids", "ref_input_ids", "labels", "ref_answer_position", "model_answer_position", "ref_labels"))

            # pad left
            reversed_input_ids = [seq.flip(0) for seq in encoder_input_ids]
            encoder_input_ids = torch.nn.utils.rnn.pad_sequence(reversed_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id).flip(1)

            # pad
            ref_input_ids = torch.nn.utils.rnn.pad_sequence(ref_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            ref_labels = torch.nn.utils.rnn.pad_sequence(ref_labels, batch_first=True, padding_value=IGNORE_INDEX)

            decoder_input_ids = torch.nn.utils.rnn.pad_sequence(decoder_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

            return dict(
                encoder_input_ids=encoder_input_ids,
                decoder_input_ids=decoder_input_ids,
                ref_input_ids=ref_input_ids,
                labels=labels,
                encoder_attention_mask=encoder_input_ids.ne(self.tokenizer.pad_token_id),
                ref_answer_position=torch.tensor(ref_answer_position, dtype=torch.long),
                model_answer_position=torch.tensor(model_answer_position, dtype=torch.long),
                ref_attention_mask=ref_input_ids.ne(self.tokenizer.pad_token_id),
                ref_labels=ref_labels,
            )

    def make_supervised_data_module(tokenizer, data_args) -> Dict:
        """Make dataset and collator for supervised fine-tuning."""
        logging.warning("Downloading Data")
        if "icot" in data_args.data_name:
            # dataset = load_dataset("zen-E/GSM8k-Aug")["train"]
            dataset = load_codi_train_data(data_args)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "strategy" in data_args.data_name:
            dataset = load_dataset("zen-E/StrategyQA_CoT_GPT4o")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "commonsense" in data_args.data_name:
            dataset = load_dataset("zen-E/CommonsenseQA-GPT4omini")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "prosqa" in data_args.data_name:
            dataset = load_codi_train_data(data_args)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "prontoqa" in data_args.data_name:
            dataset = load_codi_train_data(data_args)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        else:
            raise NotImplementedError(f"Dataset {data_args.data_name} is not supported.")

    training_args.output_dir = os.path.join(
        training_args.output_dir,
        training_args.expt_name,
        model_args.model_name_or_path.split('/')[-1],
        f"ep_{int(training_args.num_train_epochs)}",
        f"lr_{training_args.learning_rate}",
        f"seed_{training_args.seed}",
    )

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    trainer = CustomTrainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)
    trainer.codi_eval_model_args = model_args
    trainer.codi_eval_data_args = data_args
    trainer.train()

    # to avoid the error of saving the model
    #if "llama" in model_args.model_name_or_path:
    #    trainer.model.codi.model.model.embed_tokens.weight = torch.nn.Parameter(model.codi.model.lm_head.weight.clone())
    #if "gpt2" in model_args.model_name_or_path:
    #    trainer.model.codi.transformer.wte.weight = torch.nn.Parameter(model.codi.lm_head.weight.clone())
    #if "qwen" in model_args.model_name_or_path.lower():
    #    trainer.model.codi.base_model.model.model.embed_tokens.weight = torch.nn.Parameter(model.codi.base_model.model.lm_head.weight.clone())

    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
