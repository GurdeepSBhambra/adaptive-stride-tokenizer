import importlib.util
import json
import csv
import math
import os
import sys

from pathlib import Path

import torch


def apply_global_settings() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    
    deterministic = False
    
    torch.set_grad_enabled(True)
    torch.set_default_dtype(torch.float32)
    if hasattr(torch, "set_default_device"):
        torch.set_default_device(None)

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True

    torch.backends.mkldnn.enabled = True

    torch.use_deterministic_algorithms(deterministic)


def require_experiment_deps(*packages: str) -> None:
    missing = [pkg for pkg in packages if importlib.util.find_spec(pkg) is None]
    if missing:
        raise ImportError(
            f"stridetok.experiments requires extra dependencies (missing: {', '.join(missing)}). "
            "Install them with: pip install 'stridetok[experiments]'"
        )


def ensure_cuda_available() -> None:
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError(
            "stridetok.experiments requires an NVIDIA GPU and a CUDA-enabled build of PyTorch."
        )


def get_environment_info() -> dict[str, object]:
    return {
        "python": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_names": (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        ),
        "gpu_capabilities": (
            [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        ),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cuda_matmul_allow_tf32": (
            torch.backends.cuda.matmul.allow_tf32
            if hasattr(torch.backends.cuda, "matmul")
            else None
        ),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
    }


def sanitize_for_json(obj: object) -> object:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def save_json(data: object, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(data), f, indent=2, allow_nan=False)


def save_csv(rows: list[dict[str, object]], path: str | Path) -> None:
    if not rows:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean_row = {
                k: ("" if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v)
                for k, v in row.items()
            }
            writer.writerow(clean_row)


class Scheduler:
    def __init__(
        self,
        start: int | float,
        end: int | float = -1,
        steps: int = 1,
        progression_type: str = 'linear',
        exp_alpha = 1.0,
        is_fractional: bool = True,
        repeat_last_value: bool = True
    ):
        if not isinstance(start, (int, float)):
            raise TypeError("Expected start to be an int or float object")
        if not isinstance(end, (int, float)):
            raise TypeError("Expected end to be an int or float object")
        if not isinstance(steps, int):
            raise TypeError("Expected steps to be an int object")
        if not isinstance(progression_type, str):
            raise TypeError("Expected progression_type to be a str object")
        if not isinstance(is_fractional, bool):
            raise TypeError("Expected is_fractional to be a bool object")
        if not isinstance(repeat_last_value, bool):
            raise TypeError("Expected repeat_last_value to be a bool object")
        
        if steps < 0:
            raise ValueError("Expected steps to be >= 0")

        if progression_type not in [
            'linear', 'exponential', 'cosine', 'constant'
        ]:
            raise ValueError(
                "Expected progression_type to be 'linear', 'exponential', "
                "'cosine', or 'constant'"
            )

        if not isinstance(exp_alpha, (int, float)) or exp_alpha == 0.0:
            raise ValueError("Expected non-zero float/int for exp_alpha")

        self.start = start
        self.end = end
        self.steps = steps
        self.progression_type = progression_type
        self.exp_alpha = exp_alpha
        self.repeat_last_value = repeat_last_value
        self.is_fractional = is_fractional

        self.delta = self.end - self.start

    def _format_output(self, value: float) -> int | float:
        if self.is_fractional:
            return float(value)
        return int(round(value))

    def step(self, current_step: int) -> int | float:
        if current_step < 0:
            raise ValueError("Expected current_step to never be negative")

        if self.steps == 0 or self.progression_type == 'constant':
            return self._format_output(self.start)

        if current_step >= self.steps:
            if self.repeat_last_value:
                return self._format_output(self.end)
            else:
                raise ValueError(
                    "Expected current_step to not be greater than or equal "
                    f"to steps ({self.steps})"
                )

        progress = current_step / self.steps

        # Linear
        if self.progression_type == 'linear':
            result = self.start + (self.delta * progress)
            return self._format_output(result)

        # Cosine
        elif self.progression_type == 'cosine':
            cosine_multiplier = 0.5 * (1 + math.cos(math.pi * progress))
            result = self.end + ((self.start - self.end) * cosine_multiplier)
            return self._format_output(result)

        # Exponential
        elif self.progression_type == 'exponential':
            exp_progress =(
              (1.0 - math.exp(-self.exp_alpha * progress)) / (1.0 - math.exp(-self.exp_alpha))
            )

            result = self.start + (self.delta * exp_progress)

            return self._format_output(result)

    def __call__(self, current_step: int) -> int | float:
        return self.step(current_step=current_step)

    def __add__(self, other):
        if isinstance(other, Scheduler):
            return ChainedScheduler([self, other])
        elif isinstance(other, ChainedScheduler):
            return ChainedScheduler([self] + other.schedulers)
        return NotImplemented


class ChainedScheduler:
    def __init__(self, schedulers: list[Scheduler]):
        if not isinstance(schedulers, list):
            raise TypeError(
                "Expected schedulers to be a list of Scheduler objects"
            )

        if len(schedulers) == 0:
            raise ValueError(
                "Expected schedulers to not be a empty list"
            )

        self.schedulers = schedulers

    @property
    def start(self) -> int | float:
        return self.schedulers[0].start

    def step(self, current_step: int) -> int | float:
        if current_step < 0:
            raise ValueError("Expected current_step to never be negative")

        accumulated_steps = 0

        for i, sched in enumerate(self.schedulers):
            is_last = (i == len(self.schedulers) - 1)

            if is_last and current_step >= accumulated_steps + sched.steps:
                return sched.step(current_step - accumulated_steps)

            if current_step < accumulated_steps + sched.steps:
                return sched.step(current_step - accumulated_steps)

            accumulated_steps += sched.steps

    def __call__(self, current_step: int) -> int | float:
        return self.step(current_step=current_step)

    def __add__(self, other):
        if isinstance(other, Scheduler):
            return ChainedScheduler(self.schedulers + [other])
        elif isinstance(other, ChainedScheduler):
            return ChainedScheduler(self.schedulers + other.schedulers)
        return NotImplemented


class CharTokenizer:
    PAD_MRKR = "\x1d"
    OOV_MRKR = "\x1f"
    VOCAB_WITHOUT_MARKERS = sorted(
        set(
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789 \n\t_@!#$%^&*()"
            "[]{};'.,/\"|~`<>?:-_+=£“”—"
        )
    )

    def __init__(self, padding_idx: int = 0):
        if not isinstance(padding_idx, int):
            raise TypeError("Expected padding_idx to be an integer object")

        max_valid_idx = len(CharTokenizer.VOCAB_WITHOUT_MARKERS) + 1
        if padding_idx < 0 or padding_idx > max_valid_idx:
            raise ValueError(
                f"Expected padding_idx to be in range [0, {max_valid_idx}], "
                f"got {padding_idx}"
            )

        self.padding_idx = padding_idx
        self.str_to_int = self.make_tokenizer_dict(padding_idx)
        self.int_to_str = {v: k for k, v in self.str_to_int.items()}

        markers = CharTokenizer.PAD_MRKR + CharTokenizer.OOV_MRKR
        self.markers_translation = str.maketrans("", "", markers)
        self._oov_id = self.str_to_int[CharTokenizer.OOV_MRKR]
        self._pad_id = self.str_to_int[CharTokenizer.PAD_MRKR]

    @property
    def vocab_size(self) -> int:
        return len(self.str_to_int)

    @property
    def pad_id(self) -> int:
        return self._pad_id

    @property
    def oov_id(self) -> int:
        return self._oov_id

    def make_tokenizer_dict(self, padding_idx: int) -> dict[str, int]:
        token_dict, idx = {}, 0
        vocab = CharTokenizer.VOCAB_WITHOUT_MARKERS + [CharTokenizer.OOV_MRKR]

        for char in vocab:
            if idx == padding_idx:
                token_dict[CharTokenizer.PAD_MRKR] = idx
                idx += 1
            token_dict[char] = idx
            idx += 1

        if CharTokenizer.PAD_MRKR not in token_dict:
            token_dict[CharTokenizer.PAD_MRKR] = idx

        return token_dict

    def tokenize(
        self,
        text: str,
        seq_len: int | None = None,
        dtype: torch.dtype = torch.uint8,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        if not isinstance(text, str):
            raise TypeError("Expected text to be a str object")

        clean_text = text.translate(self.markers_translation)
        if seq_len is not None:
            clean_text = clean_text[:seq_len]

        tokens = [
            self.str_to_int.get(char, self._oov_id) for char in clean_text
        ]

        if seq_len is not None and len(tokens) < seq_len:
            tokens.extend([self._pad_id] * (seq_len - len(tokens)))

        return torch.tensor(
            tokens,
            dtype=dtype,
            device=device,
            requires_grad=False,
        )

    def detokenize(self, tokens: torch.Tensor, strip_padding: bool = True) -> str:
        if not isinstance(tokens, torch.Tensor):
            raise TypeError("Expected tokens to be a torch.Tensor object")

        if tokens.dim() != 1:
            raise ValueError("Expected tokens to be a 1D tensor")

        token_string = []
        for token_id in tokens.tolist():
            if token_id not in self.int_to_str:
                raise ValueError(
                    "Expected tokens tensor to have only valid tokenized values, "
                    f"got token_id: {token_id}"
                )
            if strip_padding and token_id == self._pad_id:
                continue
            token_string.append(self.int_to_str[token_id])

        return "".join(token_string)

    def tokenize_batch(
        self,
        texts: list[str],
        seq_len: int,
        dtype: torch.dtype = torch.long,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        if not isinstance(texts, list):
            raise TypeError("Expected texts to be a list object containing strings")

        if len(texts) == 0:
            raise ValueError("Expected texts list to contain at least one document")

        tokenized_docs = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Expected all elements in texts list to be strings")

            tokenized_doc = self.tokenize(
                text, seq_len=seq_len, dtype=dtype, device=device
            )
            tokenized_docs.append(tokenized_doc)

        return torch.stack(tokenized_docs, dim=0)

    def detokenize_batch(
        self, batch: torch.Tensor, strip_padding: bool = True
    ) -> list[str]:
        if not isinstance(batch, torch.Tensor):
            raise TypeError("Expected batch to be a torch.Tensor object")

        if batch.dim() != 2:
            raise ValueError(
                "Expected batch to be a 2D tensor of shape: [batch_size, seq_len]"
            )

        return [
            self.detokenize(tokens=tokens, strip_padding=strip_padding)
            for tokens in batch
        ]

