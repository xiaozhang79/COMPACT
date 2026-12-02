import copy

import torch
from torch.nn import functional as F

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
OBJECTIVE = "assistant_content_and_eos_v1"
CHAT_TEMPLATE = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"


def preprocess_qwen_answer_only(sources, tokenizer, has_image=False, max_len=2048,
                                system_message="You are a helpful assistant."):
    tokenizer = copy.deepcopy(tokenizer)
    if not tokenizer.is_fast:
        raise ValueError("Answer-span masking requires the OneVision fast tokenizer")
    if has_image:
        tokenizer.add_tokens(["<image>"], special_tokens=True)
    image_id = tokenizer.convert_tokens_to_ids("<image>")
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    tokenizer.chat_template = CHAT_TEMPLATE
    roles = {"human": "user", "gpt": "assistant"}
    all_ids, all_labels = [], []
    for source in sources:
        if not source:
            raise ValueError("Empty training conversation")
        first = source[0].get("role", source[0].get("from"))
        if roles.get(first, first) != "user":
            source = source[1:]
        ids = tokenizer.apply_chat_template([{"role": "system", "content": system_message}])
        labels = [IGNORE_INDEX] * len(ids)
        answer_tokens = 0
        for message in source:
            role = message.get("role", message.get("from"))
            role = roles.get(role, role)
            content = message.get("content", message.get("value"))
            text = tokenizer.apply_chat_template([{"role": role, "content": content}], tokenize=False)
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            message_ids = encoded["input_ids"]
            targets = [IGNORE_INDEX] * len(message_ids)
            if role == "assistant":
                begin = len(f"<|im_start|>{role}\n")
                end = begin + len(content)
                for index, ((left, right), token) in enumerate(zip(encoded["offset_mapping"], message_ids)):
                    # Include BPE tokens overlapping the answer boundary.
                    if max(left, begin) < min(right, end):
                        targets[index] = token
                        answer_tokens += 1
                    elif token == eos_id and left == end:
                        targets[index] = token
            ids.extend(message_ids)
            labels.extend(targets)
        if answer_tokens == 0:
            raise ValueError("Training conversation has no answer content")
        for index, token in enumerate(ids):
            if token == image_id:
                ids[index] = IMAGE_TOKEN_INDEX
                labels[index] = IGNORE_INDEX
        all_ids.append(ids)
        all_labels.append(labels)
    return {"input_ids": torch.tensor(all_ids, dtype=torch.long),
            "labels": torch.tensor(all_labels, dtype=torch.long)}


def answer_cross_entropy(logits, labels, eos_id):
    targets = labels[:, 1:]
    valid = targets != IGNORE_INDEX
    targets = targets[valid]
    if targets.numel() == 0:
        raise ValueError("No supervised tokens remain after sequence truncation")
    losses = F.cross_entropy(logits[:, :-1][valid].float(), targets, reduction="none")
    content = targets != eos_id
    if not content.any():
        raise ValueError("Only EOS supervision remains after sequence truncation")
    return losses.mean()
