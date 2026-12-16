"""Load base models and local PEFT adapters for activation interventions."""

import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def device_for() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path: str, device: torch.device):
    path_obj = Path(path)
    peft = (path_obj / "adapter_config.json").is_file()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model_path = (
        json.loads((path_obj / "adapter_config.json").read_text())["base_model_name_or_path"]
        if peft
        else path
    )
    tokenizer_path = (
        model_path if peft and not (path_obj / "tokenizer_config.json").is_file() else path
    )
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if AutoConfig.from_pretrained(model_path).model_type == "gpt_oss":
        from transformers import Mxfp4Config

        load_kwargs = {
            "torch_dtype": torch.bfloat16,
            "quantization_config": Mxfp4Config(dequantize=True),
            "attn_implementation": "eager",
        }
        if peft:
            from peft import AutoPeftModelForCausalLM

            model = AutoPeftModelForCausalLM.from_pretrained(path, **load_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, **load_kwargs)
        model.config.use_cache = False
    else:
        if peft:
            from peft import AutoPeftModelForCausalLM

            model = AutoPeftModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    return tok, model.to(device).eval()


def transformer_layers(model):
    """Qwen2Model.layers — handles plain CausalLM, HF base_model alias, and PEFT."""
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "layers"):
            return inner.layers
        if hasattr(inner, "model"):
            return inner.model.layers
    if hasattr(model, "base_model"):
        return transformer_layers(model.base_model)
    raise AttributeError(f"Cannot find .layers on {type(model).__name__}")
