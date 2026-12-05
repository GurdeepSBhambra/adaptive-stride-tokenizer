import math
import os
import random

from .utils import require_experiment_deps, ensure_cuda_available, apply_global_settings, CharTokenizer

require_experiment_deps("lightning", "datasets", "matplotlib")

import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt

import torch

from stridetok.rng import StatelessSpatialRandomNumberGenerator

from .datasets import AGNewsDataset, GenomicBenchmarksDataset, StringInAHaystackDataset
from .models import SequenceClassifierWithLoss


class TokenizationTest:
    AG_NEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]

    def __init__(
        self,
        models_dirpath: str = "saved_models",
        run_name_or_path: str | None = None,
        device: str | torch.device | None = None
    ):
        ensure_cuda_available()
        apply_global_settings()

        device = "cuda:0" if device is None else device

        self.models_dirpath = models_dirpath
        self.device = torch.device(device)
        self.model: SequenceClassifierWithLoss | None = None
        self.model_meta: dict[str, object] = {}
        self.char_tokenizer: CharTokenizer | None = None
        self._raw_dataset_cache: dict[tuple[str, str], dict[str, object]] = {}

        if run_name_or_path is not None:
            self.load_model(run_name_or_path)

    def list_models(self) -> list[str]:
        if not os.path.isdir(self.models_dirpath):
            return []
        return sorted(
            f[:-3] for f in os.listdir(self.models_dirpath) if f.endswith(".pt")
        )

    def _resolve_checkpoint_path(self, run_name_or_path: str) -> str:
        candidates = [
            run_name_or_path,
            f"{run_name_or_path}.pt",
            os.path.join(self.models_dirpath, run_name_or_path),
            os.path.join(self.models_dirpath, f"{run_name_or_path}.pt"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(
            f"Checkpoint '{run_name_or_path}' not found in '{self.models_dirpath}'."
        )

    def load_model(self, run_name_or_path: str) -> SequenceClassifierWithLoss:
        ckpt_path = self._resolve_checkpoint_path(run_name_or_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        model_cfg = dict(ckpt["model_config"])
        rng_cfg = dict(ckpt.get("rng_config", {}))

        active_rng = None
        if rng_cfg.get("local_seed") is not None:
            active_rng = StatelessSpatialRandomNumberGenerator(
                local_seed=int(rng_cfg["local_seed"]),
                seed_high_precision=bool(rng_cfg.get("seed_high_precision", False)),
            )

        model = SequenceClassifierWithLoss(
            **model_cfg,
            activation=torch.nn.GELU,
            rng=active_rng,
            embedding_dtype=torch.bfloat16,
            autocast_dtype=torch.bfloat16,
        ).to(dtype=torch.float32)

        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(self.device)
        model.eval()

        self.model = model
        self.model_meta = {
            "checkpoint_path": ckpt_path,
            "run_name": ckpt["run_name"],
            "dataset_name": ckpt["dataset_name"],
            "config_tag": ckpt["config_tag"],
            "seq_len": int(ckpt["seq_len"]),
            "chunk_length": int(model_cfg["chunk_length"]),
            "pruner_steps": int(model_cfg["pruner_steps"]),
            "selector_type": str(model_cfg["selector_type"]),
            "padding_idx": int(model_cfg["padding_idx"]),
            "gumbel_temperature": float(ckpt.get("gumbel_temperature", 0.25)),
            "noise_ratio": float(ckpt.get("noise_ratio", 1.0)),
            "target_strings": ckpt.get("target_strings"),
            "dataset_seed": ckpt.get("dataset_seed"),
        }
        self.char_tokenizer = CharTokenizer(
            padding_idx=int(model_cfg["padding_idx"])
        )

        return model

    def _load_raw_split(
        self,
        dataset_name: str,
        split: str = "test",
        haystack_pool_size: int = 2048,
    ) -> dict[str, object]:
        if split not in ("train", "test"):
            raise ValueError("Expected split to be 'train' or 'test'")

        cache_key = (dataset_name, split)
        if cache_key in self._raw_dataset_cache:
            return self._raw_dataset_cache[cache_key]

        padding_idx = (
            self.char_tokenizer.padding_idx
            if self.char_tokenizer is not None
            else 0
        )

        if dataset_name == "ag_news":
            ds_dict = AGNewsDataset.load_dataset()
            split_data = ds_dict[split]
            texts = list(split_data["text"])
            labels = [int(y) for y in split_data["label"]]
            label_names = list(self.AG_NEWS_LABELS)

        elif (
            dataset_name in GenomicBenchmarksDataset.AVAILABLE_DATASETS
            or dataset_name.startswith("katarinagresova/")
        ):
            g_ds = GenomicBenchmarksDataset(
                dataset_name=dataset_name,
                padding_idx=padding_idx,
            )
            ds_dict = g_ds.load_dataset()
            split_data = ds_dict[split]
            texts = list(split_data["seq"])
            labels = [int(y) for y in split_data["label"]]
            feat = split_data.features.get("label", None)
            label_names = list(getattr(feat, "names", [])) or None

        elif dataset_name == "string_in_haystack":
            chunk_len = int(self.model_meta.get("chunk_length", 16))
            seq_len = int(self.model_meta.get("seq_len", 512))
            target_strings = self.model_meta.get("target_strings")
            if not target_strings:
                default_map = {
                    4: ["cat", "cais", "isto", "cred", "she"],
                    8: ["whois", "xasdae", "who", "whocan", "embelish"],
                    16: ["dyna", "catacao", "cat", "dynamicchunking", "dynamictoken"],
                }
                target_strings = default_map.get(chunk_len, ["cat", "she"])

            h_ds = StringInAHaystackDataset(
                target_strings=target_strings,
                chunk_length=chunk_len,
                padding_idx=padding_idx,
            )
            seed = 19 if split == "test" else 7
            X, y = h_ds.generate_dataset(
                batch_size=haystack_pool_size,
                seq_len=seq_len,
                seed=seed,
                device="cpu",
            )
            texts = h_ds.tokenizer.detokenize_batch(X, strip_padding=True)
            labels = [int(v) for v in y.tolist()]
            label_names = list(target_strings)

        else:
            raise ValueError(
                "Expected 'ag_news', 'string_in_haystack', "
                "or a GenomicBenchmarksDataset key. "
                f"Unknown dataset_name '{dataset_name}'."
            )

        entry = {
            "texts": texts,
            "labels": labels,
            "label_names": label_names,
        }
        self._raw_dataset_cache[cache_key] = entry
        return entry

    def get_sample(
        self,
        dataset_name: str | None = None,
        split: str = "test",
        sample_idx: int | None = None,
        seed: int | None = None,
    ) -> dict[str, object]:
        if dataset_name is None:
            if not self.model_meta:
                raise ValueError("Expected dataset_name or load a model first.")
            dataset_name = str(self.model_meta["dataset_name"])

        split_entry = self._load_raw_split(dataset_name=dataset_name, split=split)
        texts = split_entry["texts"]
        labels = split_entry["labels"]
        label_names = split_entry["label_names"]

        if sample_idx is None:
            rng = random.Random(seed)
            idx = rng.randrange(len(texts))
        else:
            if not (-len(texts) <= sample_idx < len(texts)):
                raise IndexError(
                    f"sample_idx {sample_idx} out of range for '{dataset_name}' "
                    f"({split} size={len(texts)})."
                )
            idx = sample_idx % len(texts)

        lbl = labels[idx]
        lbl_name = (
            label_names[lbl]
            if label_names is not None and 0 <= lbl < len(label_names)
            else str(lbl)
        )

        return {
            "dataset": dataset_name,
            "split": split,
            "sample_idx": idx,
            "text": texts[idx],
            "label": lbl,
            "label_name": lbl_name,
            "label_names": label_names,
        }

    @torch.no_grad()
    def tokenize(
        self,
        dataset_name: str | None = None,
        split: str = "test",
        sample_idx: int | None = None,
        text: str | None = None,
        seq_len: int | None = None,
        seed: int | None = None,
        random_selector_step: int = 0,
    ) -> dict[str, object]:
        if self.model is None or self.char_tokenizer is None:
            raise RuntimeError("Expected to call load_model(...) before calling tokenize(...).")

        if text is not None:
            raw_text = text
            ds_used = dataset_name or "custom"
            actual_idx = None
            target_label = None
            target_label_name = None
            label_names = None
        else:
            sample = self.get_sample(
                dataset_name=dataset_name,
                split=split,
                sample_idx=sample_idx,
                seed=seed,
            )
            raw_text = str(sample["text"])
            ds_used = str(sample["dataset"])
            actual_idx = int(sample["sample_idx"])
            target_label = int(sample["label"])
            target_label_name = str(sample["label_name"])
            label_names = sample["label_names"]

        if seq_len is None:
            if (
                ds_used in GenomicBenchmarksDataset.AVAILABLE_DATASETS
                and ds_used != self.model_meta["dataset_name"]
            ):
                seq_len = GenomicBenchmarksDataset.AVAILABLE_DATASETS[ds_used][1]
            else:
                seq_len = int(self.model_meta["seq_len"])

        token_ids_1d = self.char_tokenizer.tokenize(
            text=raw_text,
            seq_len=int(seq_len),
            dtype=torch.int32,
            device=self.device,
        )
        token_ids = token_ids_1d.unsqueeze(0)
        pad_id = self.char_tokenizer.pad_id
        valid_char_len = int((token_ids_1d != pad_id).sum().item())
        truncated_text = self.char_tokenizer.detokenize(
            token_ids_1d[:valid_char_len].cpu(),
            strip_padding=True,
        )

        selector_type = str(self.model_meta["selector_type"])
        chunk_length = int(self.model_meta["chunk_length"])
        pruner_steps = int(self.model_meta["pruner_steps"])

        global_seed = None
        if selector_type.startswith("random"):
            rng = self.model.get_rng()
            global_seed = torch.full(
                size=(1,),
                fill_value=int(random_selector_step),
                dtype=rng.seed_dtype if rng is not None else torch.int32,
                device=self.device,
            )

        tokenizer_mod = self.model.classifier.tokenizer
        chunk_selector = tokenizer_mod.chunk_selector

        with torch.autocast(
            device_type=self.device.type,
            dtype=self.model.autocast_dtype,
            enabled=self.model.autocast_dtype is not None,
        ):
            (
                indices,
                indices_mask,
                selected_chunk_ids,
                selected_chunk_seq_pad_mask,
                selected_precomputed_indices,
                _,
            ) = tokenizer_mod.tokenize(
                token_ids=token_ids,
                global_seed=global_seed,
                embedding_dtype=self.model.embedding_dtype,
            )

            pred_logits, _, _, _, _ = self.model.classifier(
                token_ids=token_ids,
                global_seed=global_seed,
                embedding_dtype=self.model.embedding_dtype,
            )

        active_mask = indices_mask[0, :, 0]
        num_active = int(active_mask.sum().item())
        start_positions = (indices[0, active_mask] % int(seq_len)).cpu().tolist()
        strides = (selected_precomputed_indices[:pruner_steps][active_mask, 0] + 1).cpu().tolist()

        router_probs = None
        if selector_type.startswith("neural") and num_active > 0:
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.model.autocast_dtype,
                enabled=self.model.autocast_dtype is not None,
            ):
                sel_emb = chunk_selector.embeddings_head(
                    token_ids=selected_chunk_ids[:pruner_steps][active_mask],
                    embedding_dtype=self.model.embedding_dtype,
                )
                sel_logits = chunk_selector.neural_selector(
                    embeddings=sel_emb,
                    embedding_dtype=self.model.embedding_dtype,
                ).to(dtype=torch.float32)

            inv_mask = selected_chunk_seq_pad_mask[:pruner_steps][active_mask].logical_not()
            softmax_mask = inv_mask & inv_mask.all(dim=-1, keepdim=True).logical_not()
            masked_logits = sel_logits.masked_fill(softmax_mask, float("-inf"))
            temp = max(float(self.model_meta["gumbel_temperature"]), 1e-3)
            router_probs = torch.nn.functional.softmax(masked_logits / temp, dim=-1).cpu()

        chunks: list[str] = []
        spans: list[tuple[int, int]] = []
        token_ids_cpu = token_ids_1d.cpu()

        for start, stride in zip(start_positions, strides):
            raw_end = min(int(start) + int(stride), int(seq_len))
            valid_end = min(raw_end, valid_char_len)
            spans.append((int(start), int(valid_end)))
            chunks.append(
                self.char_tokenizer.detokenize(
                    token_ids_cpu[int(start):int(valid_end)],
                    strip_padding=True,
                )
            )

        covered_chars = spans[-1][1] if spans else 0
        shortfall_chars = max(0, valid_char_len - covered_chars)

        if num_active > 0:
            s_tensor = torch.tensor(strides, dtype=torch.float32)
            stride_mean = float(s_tensor.mean().item())
            stride_std = float(s_tensor.std(correction=0).item())
        else:
            stride_mean, stride_std = 0.0, 0.0

        probs = torch.nn.functional.softmax(pred_logits[0].float(), dim=-1).cpu()
        pred_label = int(probs.argmax().item())
        pred_conf = float(probs[pred_label].item())
        pred_label_name = None
        if ds_used == self.model_meta["dataset_name"]:
            if label_names is not None and 0 <= pred_label < len(label_names):
                pred_label_name = label_names[pred_label]
            else:
                pred_label_name = str(pred_label)

        return {
            "run_name": str(self.model_meta["run_name"]),
            "dataset": ds_used,
            "model_dataset": str(self.model_meta["dataset_name"]),
            "split": split if text is None else "custom",
            "sample_idx": actual_idx,
            "selector_type": selector_type,
            "seq_len": int(seq_len),
            "valid_char_len": valid_char_len,
            "covered_chars": covered_chars,
            "shortfall_chars": shortfall_chars,
            "chunk_length": chunk_length,
            "pruner_steps": pruner_steps,
            "active_chunks": num_active,
            "effective_compression": round(valid_char_len / max(1, num_active), 2),
            "stride_mean": round(stride_mean, 2),
            "stride_std": round(stride_std, 2),
            "raw_text": raw_text,
            "truncated_text": truncated_text,
            "chunks": chunks,
            "spans": spans,
            "strides": strides,
            "router_probs": router_probs,
            "target_label": target_label,
            "target_label_name": target_label_name,
            "pred_label": pred_label if ds_used == self.model_meta["dataset_name"] else None,
            "pred_label_name": pred_label_name,
            "pred_confidence": round(pred_conf, 4) if ds_used == self.model_meta["dataset_name"] else None,
        }

    def tokenize_compare(
        self,
        run_names: list[str],
        dataset_name: str | None = None,
        split: str = "test",
        sample_idx: int | None = None,
        text: str | None = None,
        seq_len: int | None = None,
        seed: int | None = None,
        random_selector_step: int = 0,
    ) -> list[dict[str, object]]:
        if not run_names:
            raise ValueError("Expected run_names to be a non-empty list.")

        self.load_model(run_names[0])
        if text is None and sample_idx is None:
            sample = self.get_sample(
                dataset_name=dataset_name,
                split=split,
                sample_idx=None,
                seed=seed,
            )
            sample_idx = int(sample["sample_idx"])
            dataset_name = str(sample["dataset"])

        outputs = []
        for name in run_names:
            self.load_model(name)
            outputs.append(
                self.tokenize(
                    dataset_name=dataset_name,
                    split=split,
                    sample_idx=sample_idx,
                    text=text,
                    seq_len=seq_len,
                    random_selector_step=random_selector_step,
                )
            )
        return outputs

    @staticmethod
    def _display_char(ch: str, show_whitespace: bool = True) -> str:
        if not show_whitespace:
            return " " if ch in ("\n", "\t", "\r") else ch
        if ch == " ":
            return "␣"
        if ch == "\n":
            return "↵"
        if ch == "\t":
            return "→"
        if ch == "\r":
            return "↵"
        return ch

    @classmethod
    def _draw_ribbon_axis(
        cls,
        ax: plt.Axes,
        res: dict[str, object],
        chars_per_line: int,
        cmap,
        norm: mcolors.Normalize,
        show_whitespace: bool = True,
        show_stride_numbers: bool = True,
        cmap_range: tuple[float, float] = (0.06, 0.44),
    ):
        text = str(res["truncated_text"])
        valid_len = len(text)
        num_lines = max(1, math.ceil(max(1, valid_len) / chars_per_line))
        spans: list[tuple[int, int]] = list(res["spans"])
        strides: list[int] = list(res["strides"])

        row_pitch = 1.24 if show_stride_numbers else 0.94
        box_half_h = 0.34
        c_lo, c_hi = cmap_range

        for (start, end), stride in zip(spans, strides):
            if end <= start:
                continue
            t_val = c_lo + (c_hi - c_lo) * float(norm(stride))
            rgba = cmap(t_val)
            edge_rgb = tuple(max(0.0, c * 0.55) for c in rgba[:3])

            cur = start
            first_seg = True
            while cur < end:
                line_idx = cur // chars_per_line
                col_start = cur % chars_per_line
                line_end = min(end, (line_idx + 1) * chars_per_line)
                col_end = col_start + (line_end - cur)
                y_center = line_idx * row_pitch

                pad_l = 0.09 if first_seg else 0.02
                pad_r = 0.09 if line_end == end else 0.02
                width = max(0.16, (col_end - col_start) - pad_l - pad_r)

                rect = patches.FancyBboxPatch(
                    (col_start + pad_l, y_center - box_half_h),
                    width,
                    2 * box_half_h,
                    boxstyle="round,pad=0.02,rounding_size=0.14",
                    facecolor=rgba,
                    edgecolor=edge_rgb,
                    linewidth=1.0,
                )
                ax.add_patch(rect)

                for offset, ch in enumerate(text[cur:line_end]):
                    is_ws = show_whitespace and ch in (" ", "\n", "\t", "\r")
                    ax.text(
                        col_start + offset + 0.5,
                        y_center,
                        cls._display_char(ch, show_whitespace=show_whitespace),
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        fontfamily="monospace",
                        fontweight="normal" if is_ws else "bold",
                        color="#6B7280" if is_ws else "#111827",
                        parse_math=False,
                    )

                if show_stride_numbers and line_end == end:
                    ax.text(
                        (col_start + col_end) * 0.5,
                        y_center + box_half_h + 0.17,
                        str(stride),
                        ha="center",
                        va="center",
                        fontsize=7.3,
                        fontfamily="monospace",
                        fontweight="bold",
                        color="#374151",
                        parse_math=False,
                    )

                cur = line_end
                first_seg = False

        covered = int(res["covered_chars"])
        if covered < valid_len:
            cur = covered
            while cur < valid_len:
                line_idx = cur // chars_per_line
                col_start = cur % chars_per_line
                line_end = min(valid_len, (line_idx + 1) * chars_per_line)
                col_end = col_start + (line_end - cur)
                y_center = line_idx * row_pitch

                rect = patches.FancyBboxPatch(
                    (col_start + 0.06, y_center - box_half_h),
                    max(0.16, (col_end - col_start) - 0.12),
                    2 * box_half_h,
                    boxstyle="round,pad=0.02,rounding_size=0.10",
                    facecolor="#F3F4F6",
                    edgecolor="#9CA3AF",
                    linestyle="--",
                    linewidth=0.85,
                )
                ax.add_patch(rect)

                for offset, ch in enumerate(text[cur:line_end]):
                    ax.text(
                        col_start + offset + 0.5,
                        y_center,
                        cls._display_char(ch, show_whitespace=show_whitespace),
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        fontfamily="monospace",
                        color="#6B7280",
                        parse_math=False,
                    )
                cur = line_end

        for line_idx in range(num_lines):
            ax.text(
                -0.6,
                line_idx * row_pitch,
                f"{line_idx * chars_per_line:>3d}",
                ha="right",
                va="center",
                fontsize=7.8,
                fontfamily="monospace",
                color="#6B7280",
                parse_math=False,
            )

        def _fmt_lbl(val):
            return f"Class {val}" if str(val).isdigit() else str(val)

        ds_map = {
            "ag_news": "AG News",
            "human_nontata_promoters": "Human Non-TATA Promoters",
            "coding_vs_intergenomic": "Coding vs. Intergenomic",
            "string_in_haystack": "String-in-a-Haystack",
        }
        ds_raw = str(res["dataset"])
        ds_disp = ds_map.get(ds_raw, ds_raw)

        sel_raw = str(res["selector_type"])
        if sel_raw.startswith("fixed:"):
            sel_disp = f"Fixed ({sel_raw.split(':')[1]}) Selector"
        elif sel_raw.startswith("random"):
            sel_disp = "Random Selector"
        elif sel_raw == "neural:MLP":
            sel_disp = "MLP Selector"
        elif sel_raw == "neural:CONV":
            sel_disp = "Conv Selector"
        else:
            sel_disp = f"{sel_raw} Selector"

        lbl_parts = []
        if res.get("target_label_name") is not None:
            lbl_parts.append(f"Target: {_fmt_lbl(res['target_label_name'])}")
        if res.get("pred_label_name") is not None:
            lbl_parts.append(f"Pred: {_fmt_lbl(res['pred_label_name'])}")
        lbl_suffix = ("  |  " + "  |  ".join(lbl_parts)) if lbl_parts else ""

        header = (
            f"{sel_disp}  |  {ds_disp}\n"
            f"Active Chunks: {res['active_chunks']}/{res['pruner_steps']} "
            f"({res['effective_compression']:.2f}×, {res['covered_chars']}/{valid_len} chars)  |  "
            f"Stride: {res['stride_mean']:.2f}±{res['stride_std']:.2f}"
            f"{lbl_suffix}"
        )
        ax.set_title(header, loc="center", fontsize=9.8, fontweight="bold", pad=6)

        ax.set_xlim(-2.4, chars_per_line + 0.4)
        ax.set_ylim((num_lines - 1) * row_pitch + 0.74, -0.60)
        ax.axis("off")

    def plot(
        self,
        tokenization_output: dict[str, object] | list[dict[str, object]],
        save_path: str | None = None,
        chars_per_line: int = 64,
        show_whitespace: bool = True,
        show_stride_numbers: bool = True,
        show_details: bool = True,
        cmap_name: str = "YlGnBu",
        cmap_range: tuple[float, float] = (0.06, 0.44),
        dpi: int = 300,
        show: bool = True,
    ) -> plt.Figure:
        is_multi = isinstance(tokenization_output, list)
        results = tokenization_output if is_multi else [tokenization_output]
        if len(results) == 0:
            raise ValueError("Expected non-empty tokenization_output.")

        max_L = max(int(r["chunk_length"]) for r in results)
        base_cmap = plt.get_cmap(cmap_name)
        c_lo, c_hi = cmap_range
        pastel_cmap = mcolors.LinearSegmentedColormap.from_list(
            f"{cmap_name}_pastel",
            [base_cmap(c_lo + (c_hi - c_lo) * i / 255.0) for i in range(256)],
        )
        norm = mcolors.Normalize(vmin=1, vmax=max(2, max_L))
        fig_width = max(12.8, chars_per_line * 0.198)

        line_counts = [
            max(1, math.ceil(max(1, len(str(r["truncated_text"]))) / chars_per_line))
            for r in results
        ]
        ribbon_heights = [max(1.40, lc * 0.60 + 0.48) for lc in line_counts]

        if not is_multi and show_details and int(results[0]["active_chunks"]) > 0:
            res = results[0]
            fig = plt.figure(figsize=(fig_width, ribbon_heights[0] + 2.75), dpi=dpi)
            gs = fig.add_gridspec(
                2,
                2,
                height_ratios=[ribbon_heights[0], 2.25],
                width_ratios=[2.4, 1.0],
                hspace=0.34,
                wspace=0.22,
            )
            ax_seq = fig.add_subplot(gs[0, :])
            ax_traj = fig.add_subplot(gs[1, 0])
            ax_hist = fig.add_subplot(gs[1, 1])

            self._draw_ribbon_axis(
                ax=ax_seq,
                res=res,
                chars_per_line=chars_per_line,
                cmap=base_cmap,
                norm=norm,
                show_whitespace=show_whitespace,
                show_stride_numbers=show_stride_numbers,
                cmap_range=cmap_range,
            )

            strides = list(res["strides"])
            chunk_L = int(res["chunk_length"])
            steps_x = list(range(1, len(strides) + 1))
            router_probs = res.get("router_probs")

            if isinstance(router_probs, torch.Tensor):
                ax_traj.imshow(
                    router_probs.numpy().T,
                    aspect="auto",
                    origin="lower",
                    extent=[0.5, len(strides) + 0.5, 0.5, chunk_L + 0.5],
                    cmap="Blues",
                    vmin=0.0,
                    vmax=1.0,
                    alpha=0.45,
                )

            ax_traj.plot(
                steps_x,
                strides,
                color="#111827",
                linewidth=1.4,
                marker="o",
                markersize=3.8,
                label="Selected Stride",
            )
            ax_traj.axhline(
                res["stride_mean"],
                color="#DC2626",
                linestyle="--",
                linewidth=1.1,
                label=f"Mean ({res['stride_mean']:.2f})",
            )
            ax_traj.axhline(
                chunk_L / 2.0,
                color="#6B7280",
                linestyle=":",
                linewidth=1.0,
                label=f"L/2 ({chunk_L / 2.0:.1f})",
            )
            ax_traj.set_xlim(0.5, max(1.5, len(strides) + 0.5))
            ax_traj.set_ylim(0.5, chunk_L + 0.5)
            ax_traj.set_yticks(range(1, chunk_L + 1, 1 if chunk_L <= 8 else 2))
            ax_traj.set_xlabel("Emitted Chunk Step (k)", fontsize=8.5)
            ax_traj.set_ylabel("Stride Length", fontsize=8.5)
            title_suffix = " + Router Softmax P(stride)" if router_probs is not None else ""
            ax_traj.set_title(
                f"Step-by-Step Stride Trajectory{title_suffix}",
                fontsize=9.0,
                fontweight="bold",
            )
            ax_traj.legend(loc="upper right", fontsize=7.5, framealpha=0.85)
            ax_traj.grid(axis="y", linestyle=":", alpha=0.4)

            counts = [strides.count(s) for s in range(1, chunk_L + 1)]
            bar_colors = [pastel_cmap(norm(s)) for s in range(1, chunk_L + 1)]
            ax_hist.bar(
                range(1, chunk_L + 1),
                counts,
                color=bar_colors,
                edgecolor="#374151",
                linewidth=0.8,
            )
            ax_hist.set_xticks(range(1, chunk_L + 1, 1 if chunk_L <= 8 else 2))
            ax_hist.set_xlabel("Stride Length (1..L)", fontsize=8.5)
            ax_hist.set_ylabel("Chunk Count", fontsize=8.5)
            ax_hist.set_title("Empirical Stride Histogram", fontsize=9.0, fontweight="bold")
            ax_hist.grid(axis="y", linestyle=":", alpha=0.4)

        else:
            total_h = sum(ribbon_heights) + 1.15
            fig = plt.figure(figsize=(fig_width, total_h), dpi=dpi)
            gs = fig.add_gridspec(
                len(results) + 1,
                1,
                height_ratios=[*ribbon_heights, 0.22],
                hspace=0.48,
            )
            for i, res in enumerate(results):
                ax = fig.add_subplot(gs[i, 0])
                self._draw_ribbon_axis(
                    ax=ax,
                    res=res,
                    chars_per_line=chars_per_line,
                    cmap=base_cmap,
                    norm=norm,
                    show_whitespace=show_whitespace,
                    show_stride_numbers=show_stride_numbers,
                    cmap_range=cmap_range,
                )

            cax = fig.add_subplot(gs[-1, 0])
            sm = plt.cm.ScalarMappable(cmap=pastel_cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cbar.set_ticks(range(1, max_L + 1))
            cbar.set_label("Selected Chunk Stride Length (1 .. L)", fontsize=8.8)

        if save_path is not None:
            out_dir = os.path.dirname(save_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return fig
