import gc
import math
import os

from .utils import require_experiment_deps, ensure_cuda_available, apply_global_settings, CharTokenizer

require_experiment_deps("lightning", "matplotlib")

import lightning

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import torch
import torch.utils.flop_counter

from stridetok.rng import StatelessSpatialRandomNumberGenerator

from .models import SequenceClassifierWithLoss


class TrainingResourceBenchmark:
    def __init__(
        self,
        vocab_size: int | None = None,
        num_classes: int = 4,
        chunk_length: int = 16,
        compression_ratio: int = 8,
        fixed_pruner_steps: int | None = None,
        selector_d_model: int = 128,
        out_d_model: int = 256,
        embeddings_conv_kernel_size: int = 3,
        selector_conv_kernel_size: int = 3,
        dim_feedforward_multiplier: int = 4,
        bias: bool = False,
        padding_idx: int = 0,
        batch_size: int = 1,
        gumbel_temperature: float = 0.25,
        noise_ratio: float = 1.0,
        embedding_dtype: torch.dtype = torch.bfloat16,
        autocast_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device | None = None,
    ):
        ensure_cuda_available()
        apply_global_settings()

        device = "cuda:0" if device is None else device

        self.device = torch.device(device)
        if vocab_size is None:
            vocab_size = CharTokenizer(padding_idx=padding_idx).vocab_size

        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes)
        self.chunk_length = int(chunk_length)
        self.compression_ratio = int(compression_ratio)
        self.fixed_pruner_steps = (
            int(fixed_pruner_steps) if fixed_pruner_steps is not None else None
        )
        self.selector_d_model = int(selector_d_model)
        self.out_d_model = int(out_d_model)
        self.embeddings_conv_kernel_size = int(embeddings_conv_kernel_size)
        self.selector_conv_kernel_size = int(selector_conv_kernel_size)
        self.dim_feedforward_multiplier = int(dim_feedforward_multiplier)
        self.bias = bool(bias)
        self.padding_idx = int(padding_idx)
        self.batch_size = int(batch_size)
        self.gumbel_temperature = float(gumbel_temperature)
        self.noise_ratio = float(noise_ratio)
        self.embedding_dtype = embedding_dtype
        self.autocast_dtype = autocast_dtype

        self.seed_everything(57)

    def seed_everything(self, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        lightning.pytorch.seed_everything(seed=seed, workers=True, verbose=False)

    def _resolve_pruner_steps(self, seq_len: int) -> int:
        if self.fixed_pruner_steps is not None:
            return self.fixed_pruner_steps
        if seq_len % self.compression_ratio != 0:
            raise ValueError(
                f"Expected seq_len ({seq_len}) to be divisible by compression_ratio ({self.compression_ratio})"
            )
        return seq_len // self.compression_ratio

    def _build_model(
        self,
        selector_type: str,
        pruner_steps: int,
        seed: int = 99,
    ) -> SequenceClassifierWithLoss:
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None
        )

        try:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            rng = StatelessSpatialRandomNumberGenerator(
                local_seed=seed,
                seed_high_precision=False,
            )
            target_entropy = float(math.log(self.chunk_length) * 0.72)

            model = SequenceClassifierWithLoss(
                vocab_size=self.vocab_size,
                chunk_length=self.chunk_length,
                padding_idx=self.padding_idx,
                pruner_steps=pruner_steps,
                selector_d_model=self.selector_d_model,
                num_classes=self.num_classes,
                out_d_model=self.out_d_model,
                bias=self.bias,
                embeddings_conv_kernel_size=self.embeddings_conv_kernel_size,
                selector_conv_kernel_size=self.selector_conv_kernel_size,
                dim_feedforward_multiplier=self.dim_feedforward_multiplier,
                pooling_type="mean",
                activation=torch.nn.GELU,
                norm_eps=1e-05,
                rng=rng,
                selector_type=selector_type,
                coverage_target_tolerance=0.0,
                coverage_smoothl1_beta=1.0,
                coverage_alpha=0.5,
                target_entropy=target_entropy,
                entropy_alpha=0.1,
                entropy_smoothl1_beta=0.75,
                embedding_dtype=self.embedding_dtype,
                autocast_dtype=self.autocast_dtype,
            ).to(device=self.device, dtype=torch.float32)

            model.train()
            return model
        finally:
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, self.device)

    def _make_non_pad_tokens(self, seq_len: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(12345 + seq_len)
        valid_ids = [i for i in range(self.vocab_size) if i != self.padding_idx]
        valid_lut = torch.tensor(valid_ids, dtype=torch.int32)
        idx = torch.randint(0, len(valid_ids), (self.batch_size, seq_len), generator=gen)
        return valid_lut[idx].to(device=self.device, non_blocking=True)

    @staticmethod
    def _make_global_seed(
        model: SequenceClassifierWithLoss,
        device: torch.device,
    ) -> torch.Tensor:
        rng = model.get_rng()
        seed_dtype = rng.seed_dtype if rng is not None else torch.int32
        return torch.zeros((1,), dtype=seed_dtype, device=device)

    @classmethod
    def _extract_grad_scalar(cls, obj: object) -> torch.Tensor:
        tensors: list[torch.Tensor] = []

        def _collect(item: object):
            if isinstance(item, torch.Tensor):
                if item.requires_grad and item.is_floating_point():
                    tensors.append(item.float().sum())
            elif isinstance(item, (tuple, list)):
                for sub in item:
                    _collect(sub)
            elif isinstance(item, dict):
                for sub in item.values():
                    _collect(sub)

        _collect(obj)
        if not tensors:
            raise RuntimeError("Expected Tokenizer forward to produce differentiable floating-point tensor")
        return torch.stack(tensors).sum()

    @staticmethod
    def _find_out_embeddings_head(tokenizer: torch.nn.Module) -> torch.nn.Module:
        if hasattr(tokenizer, "out_embeddings_head"):
            return tokenizer.out_embeddings_head
        emb_cls = type(tokenizer.chunk_selector.embeddings_head)
        for name, child in tokenizer.named_children():
            if name != "chunk_selector" and isinstance(child, emb_cls):
                return child
        raise AttributeError("Could not locate output EmbeddingsHead on tokenizer")

    @staticmethod
    def _measure_autograd_saved_bytes(
        forward_fn,
        module: torch.nn.Module,
        extra_excluded_tensors: list[torch.Tensor],
    ) -> tuple[int, torch.Tensor]:
        excluded_ptrs = (
            {
                p.untyped_storage().data_ptr()
                for p in module.parameters()
                if p.untyped_storage().data_ptr() != 0
            }
            | {
                b.untyped_storage().data_ptr()
                for b in module.buffers()
                if b.untyped_storage().data_ptr() != 0
            }
            | {
                t.untyped_storage().data_ptr()
                for t in extra_excluded_tensors
                if t is not None and t.untyped_storage().data_ptr() != 0
            }
        )

        saved_storages: dict[int, int] = {}

        def pack_hook(t: torch.Tensor) -> torch.Tensor:
            ptr = t.untyped_storage().data_ptr()
            if ptr != 0 and ptr not in excluded_ptrs:
                nbytes = int(t.untyped_storage().nbytes())
                if nbytes > saved_storages.get(ptr, 0):
                    saved_storages[ptr] = nbytes
            return t

        def unpack_hook(t: torch.Tensor) -> torch.Tensor:
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            loss = forward_fn()

        total_bytes = int(sum(saved_storages.values()))
        return total_bytes, loss

    def count_parameters(
        self,
        selector_type: str = "neural:CONV",
    ) -> dict[str, object]:
        model = self._build_model(selector_type=selector_type, pruner_steps=32)
        tokenizer = model.classifier.tokenizer
        chunk_selector = tokenizer.chunk_selector
        out_head = self._find_out_embeddings_head(tokenizer)

        def _sum_params(mod: torch.nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        sel_emb_params = _sum_params(chunk_selector.embeddings_head)
        sel_head_params = _sum_params(chunk_selector.neural_selector)
        router_total = _sum_params(chunk_selector)
        out_emb_params = _sum_params(out_head)
        tokenizer_total = _sum_params(tokenizer)
        full_classifier_total = _sum_params(model)
        downstream_mlp_params = full_classifier_total - tokenizer_total

        layer_details = [
            {
                "name": name,
                "shape": tuple(p.shape),
                "numel": int(p.numel()),
                "master_dtype": str(p.dtype).replace("torch.", ""),
            }
            for name, p in model.named_parameters()
        ]

        del model
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "selector_type": selector_type,
            "vocab_size": self.vocab_size,
            "chunk_length": self.chunk_length,
            "selector_d_model": self.selector_d_model,
            "out_d_model": self.out_d_model,
            "bias": self.bias,
            "selector_embeddings_head": sel_emb_params,
            "selector_routing_head": sel_head_params,
            "router_total_pass1": router_total,
            "out_embeddings_head": out_emb_params,
            "tokenizer_total": tokenizer_total,
            "downstream_classifier_head": downstream_mlp_params,
            "end_to_end_total": full_classifier_total,
            "layers": layer_details,
        }

    def print_parameter_annexure(
        self,
        selector_types: list[str] | None = None,
    ) -> dict[str, dict[str, object]]:
        if selector_types is None:
            selector_types = ["neural:MLP", "neural:CONV"]

        reports = {}
        for sel in selector_types:
            info = self.count_parameters(sel)
            reports[sel] = info
            print(f"\n=== Parameter Breakdown: {sel} (L={self.chunk_length}, bias={self.bias}) ===")
            print(f"  Selector EmbeddingsHead (d={self.selector_d_model}) : {info['selector_embeddings_head']:>9,d}")
            print(f"  Selector Routing Head ({sel:<11s})        : {info['selector_routing_head']:>9,d}")
            print(f"  -------------------------------------------------------------")
            print(f"  Total Pass-1 Router (chunk_selector)         : {info['router_total_pass1']:>9,d}")
            print(f"  Output EmbeddingsHead (d={self.out_d_model})   : {info['out_embeddings_head']:>9,d}")
            print(f"  -------------------------------------------------------------")
            print(f"  Total StrideTok Tokenizer                          : {info['tokenizer_total']:>9,d}")
            print(f"  Downstream MLP Classifier Head               : {info['downstream_classifier_head']:>9,d}")
            print(f"  Total End-to-End Model                       : {info['end_to_end_total']:>9,d}")
            print("\n  Exact Named Parameter Tensors:")
            for layer in info["layers"]:
                print(f"    {layer['name']:<62s} {str(layer['shape']):<18s} -> {layer['numel']:>8,d}")

        return reports

    def measure_single(
        self,
        selector_type: str,
        seq_len: int,
        include_1pass_baseline: bool = True,
        verify_determinism: bool = True,
    ) -> dict[str, object]:
        pruner_steps = self._resolve_pruner_steps(seq_len)
        model = self._build_model(selector_type=selector_type, pruner_steps=pruner_steps)
        tokenizer = model.classifier.tokenizer
        out_head = self._find_out_embeddings_head(tokenizer)

        token_ids = self._make_non_pad_tokens(seq_len=seq_len)
        global_seed = self._make_global_seed(model=model, device=self.device)
        temp_tensor = torch.tensor(
            self.gumbel_temperature, dtype=torch.float32, device=self.device
        )
        noise_tensor = torch.tensor(
            self.noise_ratio, dtype=torch.float32, device=self.device
        )

        tok_kwargs = {
            "token_ids": token_ids,
            "global_seed": global_seed,
            "gumbel_temperature": temp_tensor,
            "gumbel_noise_ratio": noise_tensor,
            "embedding_dtype": self.embedding_dtype
        }

        pass1_kwargs = tok_kwargs

        excluded_inputs = [token_ids, global_seed, temp_tensor, noise_tensor]

        # warmup step so Triton JIT compilation finishes outside measurement hooks
        tokenizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_dtype is not None,
        ):
            warm_out = tokenizer(**tok_kwargs)
            warm_loss = self._extract_grad_scalar(warm_out)
        warm_loss.backward()
        tokenizer.zero_grad(set_to_none=True)
        del warm_out, warm_loss

        def _run_2pass_fwd() -> torch.Tensor:
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=self.autocast_dtype is not None,
            ):
                out = tokenizer(**tok_kwargs)
                return self._extract_grad_scalar(out)

        vram_2pass_bytes, loss_a = self._measure_autograd_saved_bytes(
            forward_fn=_run_2pass_fwd,
            module=tokenizer,
            extra_excluded_tensors=excluded_inputs,
        )
        loss_a.backward()
        assert any(
            p.grad is not None for p in tokenizer.chunk_selector.parameters()
        ), "Expected gradients on chunk_selector parameters in Pass 2."
        tokenizer.zero_grad(set_to_none=True)
        del loss_a

        if verify_determinism:
            vram_check, loss_chk = self._measure_autograd_saved_bytes(
                forward_fn=_run_2pass_fwd,
                module=tokenizer,
                extra_excluded_tensors=excluded_inputs,
            )
            loss_chk.backward()
            tokenizer.zero_grad(set_to_none=True)
            del loss_chk
            if vram_check != vram_2pass_bytes:
                raise RuntimeError(
                    f"Non-deterministic autograd bytes: {vram_2pass_bytes} vs {vram_check}"
                )

        with torch.no_grad():
            with torch.utils.flop_counter.FlopCounterMode(display=False) as fc_pass1:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype,
                    enabled=self.autocast_dtype is not None,
                ):
                    tokenizer.tokenize(**pass1_kwargs)
        pass1_fwd_flops = int(fc_pass1.get_total_flops())

        with torch.utils.flop_counter.FlopCounterMode(display=False) as fc_fwd:
            loss_b = _run_2pass_fwd()
        fwd_2pass_flops = int(fc_fwd.get_total_flops())

        with torch.utils.flop_counter.FlopCounterMode(display=False) as fc_bwd:
            loss_b.backward()
        bwd_2pass_flops = int(fc_bwd.get_total_flops())
        tokenizer.zero_grad(set_to_none=True)
        del loss_b

        pass2_fwd_flops = max(0, fwd_2pass_flops - pass1_fwd_flops)
        total_2pass_flops = fwd_2pass_flops + bwd_2pass_flops

        vram_1pass_bytes = float("nan")
        total_1pass_flops = float("nan")
        if include_1pass_baseline:
            try:
                padded = torch.nn.functional.pad(
                    token_ids, (0, self.chunk_length - 1), value=self.padding_idx
                )
                all_windows = (
                    padded.unfold(dimension=1, size=self.chunk_length, step=1)
                    .contiguous()
                    .view(self.batch_size * seq_len, self.chunk_length)
                )
                sel_windows = all_windows[: self.batch_size * pruner_steps].contiguous()
                temp_clamped = temp_tensor.clamp(min=1e-3)
                excluded_1pass = [
                    *excluded_inputs,
                    all_windows,
                    sel_windows,
                    temp_clamped,
                ]

                def _run_1pass_fwd() -> torch.Tensor:
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=self.autocast_dtype,
                        enabled=self.autocast_dtype is not None,
                    ):
                        s_emb = tokenizer.chunk_selector.embeddings_head(
                            token_ids=all_windows,
                            embedding_dtype=self.embedding_dtype,
                        )
                        s_logits = tokenizer.chunk_selector.neural_selector(
                            embeddings=s_emb,
                            embedding_dtype=self.embedding_dtype,
                        ).to(dtype=torch.float32)
                        s_probs = torch.nn.functional.softmax(
                            s_logits / temp_clamped, dim=-1
                        )
                        o_emb = out_head(
                            token_ids=sel_windows,
                            embedding_dtype=self.embedding_dtype,
                        )
                        routed_probs = s_probs[: self.batch_size * pruner_steps]
                        hard_idx = routed_probs.argmax(dim=-1, keepdim=True)
                        y_hard = torch.zeros_like(routed_probs).scatter_(
                            -1, hard_idx, 1.0
                        )
                        ste = (y_hard - routed_probs).detach() + routed_probs
                        if o_emb.ndim == 3:
                            out_tok = (
                                o_emb * ste.to(dtype=o_emb.dtype).unsqueeze(-1)
                            ).sum(dim=1)
                        else:
                            out_tok = o_emb * ste[:, :1].to(dtype=o_emb.dtype)
                        return out_tok.float().sum()

                v_1p, l_1p = self._measure_autograd_saved_bytes(
                    forward_fn=_run_1pass_fwd,
                    module=tokenizer,
                    extra_excluded_tensors=excluded_1pass,
                )
                l_1p.backward()
                tokenizer.zero_grad(set_to_none=True)
                del l_1p

                with torch.utils.flop_counter.FlopCounterMode(display=False) as fc_1p:
                    l_1p_f = _run_1pass_fwd()
                    l_1p_f.backward()
                tokenizer.zero_grad(set_to_none=True)
                del l_1p_f, all_windows, sel_windows, padded, temp_clamped

                vram_1pass_bytes = int(v_1p)
                total_1pass_flops = int(fc_1p.get_total_flops())
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()

        del model, tokenizer, token_ids, global_seed, temp_tensor, noise_tensor
        gc.collect()
        torch.cuda.empty_cache()

        mib = 1024.0 ** 2
        return {
            "selector_type": selector_type,
            "batch_size": self.batch_size,
            "seq_len": seq_len,
            "chunk_length": self.chunk_length,
            "pruner_steps": pruner_steps,
            "compression_ratio": round(seq_len / pruner_steps, 2),
            "autograd_2pass_bytes": vram_2pass_bytes,
            "autograd_2pass_mib": vram_2pass_bytes / mib,
            "autograd_1pass_bytes": vram_1pass_bytes,
            "autograd_1pass_mib": (
                vram_1pass_bytes / mib
                if not math.isnan(float(vram_1pass_bytes))
                else float("nan")
            ),
            "pass1_fwd_flops": pass1_fwd_flops,
            "pass2_fwd_flops": pass2_fwd_flops,
            "pass2_bwd_flops": bwd_2pass_flops,
            "total_2pass_flops": total_2pass_flops,
            "total_2pass_gflops": total_2pass_flops / 1e9,
            "total_1pass_flops": total_1pass_flops,
            "total_1pass_gflops": (
                total_1pass_flops / 1e9
                if not math.isnan(float(total_1pass_flops))
                else float("nan")
            ),
        }

    def run(
        self,
        seq_lengths: list[int] | None = None,
        selector_types: list[str] | None = None,
        include_1pass_baseline: bool = True,
        verify_determinism: bool = True,
    ) -> list[dict[str, object]]:

        self.seed_everything(57)

        if seq_lengths is None:
            seq_lengths = [512, 1024, 2048, 4096, 8192, 16384]
        if selector_types is None:
            selector_types = ["neural:MLP", "neural:CONV"]

        results: list[dict[str, object]] = []
        for sel in selector_types:
            for s_len in seq_lengths:
                row = self.measure_single(
                    selector_type=sel,
                    seq_len=int(s_len),
                    include_1pass_baseline=include_1pass_baseline,
                    verify_determinism=verify_determinism,
                )
                results.append(row)

        return results

    @staticmethod
    def print_scaling_summary(results: list[dict[str, object]]):
        header = (
            f"{'Selector':<12s} | {'S':>6s} | {'K':>5s} | "
            f"{'2-Pass VRAM (MiB)':>17s} | {'1-Pass VRAM (MiB)':>17s} | "
            f"{'2-Pass Total GFLOPs':>19s} | {'1-Pass Total GFLOPs':>19s}"
        )
        print(header)
        print("-" * len(header))
        for r in results:
            v1 = (
                f"{r['autograd_1pass_mib']:.4f}"
                if not math.isnan(r["autograd_1pass_mib"])
                else "OOM/Skip"
            )
            f1 = (
                f"{r['total_1pass_gflops']:.4f}"
                if not math.isnan(r["total_1pass_gflops"])
                else "OOM/Skip"
            )
            print(
                f"{r['selector_type']:<12s} | {r['seq_len']:>6d} | {r['pruner_steps']:>5d} | "
                f"{r['autograd_2pass_mib']:>17.4f} | {v1:>17s} | "
                f"{r['total_2pass_gflops']:>19.4f} | {f1:>19s}"
            )

        selectors = sorted({str(r["selector_type"]) for r in results})
        print("\n=== Exact Empirical Linear Scaling Constants (for Annexure) ===")
        for sel in selectors:
            rows = sorted(
                [r for r in results if r["selector_type"] == sel],
                key=lambda x: int(x["seq_len"]),
            )
            if len(rows) >= 2 and rows[-1]["pruner_steps"] != rows[0]["pruner_steps"]:
                r0, r1 = rows[0], rows[-1]
                b = int(r0["batch_size"])
                dk = b * (int(r1["pruner_steps"]) - int(r0["pruner_steps"]))
                ds = b * (int(r1["seq_len"]) - int(r0["seq_len"]))
                m_chunk = (
                    int(r1["autograd_2pass_bytes"]) - int(r0["autograd_2pass_bytes"])
                ) / dk
                m_cast = (
                    int(r0["autograd_2pass_bytes"])
                    - b * int(r0["pruner_steps"]) * m_chunk
                )
                phi_p1 = (int(r1["pass1_fwd_flops"]) - int(r0["pass1_fwd_flops"])) / ds
                phi_p2_tot = (
                    (int(r1["pass2_fwd_flops"]) + int(r1["pass2_bwd_flops"]))
                    - (int(r0["pass2_fwd_flops"]) + int(r0["pass2_bwd_flops"]))
                ) / dk
                print(
                    f"  {sel:<12s}: "
                    f"VRAM_2pass(B, K) = {m_cast:,.0f} B + {m_chunk:,.1f} B * (B*K)  |  "
                    f"FLOPs_2pass(B, S, K) = {phi_p1:,.1f} * (B*S) + {phi_p2_tot:,.1f} * (B*K)"
                )

    @staticmethod
    def _configure_log2_y_axis(
        ax: plt.Axes,
        y_values: list[float],
        y_mode: str,
    ) -> None:
        finite_vals = [v for v in y_values if math.isfinite(v) and v > 0.0]
        ax.set_yscale("log", base=2)
        if not finite_vals:
            return

        y_min, y_max = min(finite_vals), max(finite_vals)
        pad_lo = 2.0 ** (math.log2(y_min) - 0.35)
        pad_hi = 2.0 ** (math.log2(y_max) + 0.35)
        ax.set_ylim(pad_lo, pad_hi)

        min_exp = int(math.floor(math.log2(pad_lo)))
        max_exp = int(math.ceil(math.log2(pad_hi)))
        y_ticks = [
            2.0 ** e
            for e in range(min_exp, max_exp + 1)
            if pad_lo <= (2.0 ** e) <= pad_hi
        ]
        if len(y_ticks) > 10:
            y_ticks = y_ticks[::2]
        if not y_ticks:
            y_ticks = [2.0 ** int(round(math.log2(y_min)))]

        ax.yaxis.set_major_locator(ticker.FixedLocator(y_ticks))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        suffix = "×" if y_mode == "relative" else ""
        ax.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda val, _, s=suffix: f"{val:g}{s}")
        )

    @classmethod
    def plot(
        cls,
        results: list[dict[str, object]],
        seq_lengths: list[int] | None = None,
        y_mode: str = "relative",  # "relative" (× S=512 baseline) | "raw"
        subplot_aspect: tuple[float, float] = (3.0, 2.0),
        title: str | None = None,
        figsize: tuple[float, float] = (11.6, 4.1),
        dpi: int = 300,
        save_path: str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        if y_mode not in ("relative", "raw"):
            raise ValueError(
                f"Expected y_mode to be 'relative' or 'raw', got {y_mode!r}"
            )

        if seq_lengths is not None:
            allowed = {int(s) for s in seq_lengths}
            plot_rows = [r for r in results if int(r["seq_len"]) in allowed]
        else:
            plot_rows = list(results)

        if not plot_rows:
            raise ValueError("No matching benchmark rows found.")

        x_ticks = sorted({int(r["seq_len"]) for r in plot_rows})
        selectors = list(dict.fromkeys(str(r["selector_type"]) for r in plot_rows))

        style_map = {
            "neural:MLP": {
                "color": "#1D4ED8",
                "marker": "o",
                "ms": 7.2,
                "lw": 2.8,
                "zorder": 3,
                "label": "StrideTok (MLP)",
            },
            "neural:CONV": {
                "color": "#DC2626",
                "marker": "s",
                "ms": 4.3,
                "lw": 1.3,
                "zorder": 4,
                "label": "StrideTok (Conv)",
            },
        }

        with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
            fig, (ax_vram, ax_flops) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
            fig.patch.set_facecolor("#FFFFFF")

            all_vram_vals: list[float] = []
            all_flop_vals: list[float] = []

            for sel in selectors:
                rows = sorted(
                    [r for r in plot_rows if r["selector_type"] == sel],
                    key=lambda x: int(x["seq_len"]),
                )

                v_ref = (
                    float(rows[0]["autograd_2pass_bytes"])
                    if y_mode == "relative"
                    else float(1024**2)
                )
                f_ref = (
                    float(rows[0]["total_2pass_flops"])
                    if y_mode == "relative"
                    else 1e9
                )

                xs = [int(r["seq_len"]) for r in rows]
                st = style_map.get(sel, style_map["neural:MLP"])

                v_1p = [float(r["autograd_1pass_bytes"]) / v_ref for r in rows]
                v_2p = [float(r["autograd_2pass_bytes"]) / v_ref for r in rows]
                f_1p = [float(r["total_1pass_flops"]) / f_ref for r in rows]
                f_2p = [float(r["total_2pass_flops"]) / f_ref for r in rows]

                all_vram_vals.extend(v_1p + v_2p)
                all_flop_vals.extend(f_1p + f_2p)

                if any(math.isfinite(v) for v in v_1p):
                    ax_vram.plot(
                        xs,
                        v_1p,
                        color=st["color"],
                        linestyle="--",
                        linewidth=st["lw"],
                        marker=st["marker"],
                        markerfacecolor="#FFFFFF",
                        markeredgewidth=1.4,
                        markersize=st["ms"],
                        alpha=0.80,
                        zorder=st["zorder"],
                        label=f"{st['label']} (1-Pass)",
                    )
                ax_vram.plot(
                    xs,
                    v_2p,
                    color=st["color"],
                    linestyle="-",
                    linewidth=st["lw"],
                    marker=st["marker"],
                    markersize=st["ms"],
                    zorder=st["zorder"] + 2,
                    label=f"{st['label']} (2-Pass)",
                )

                if any(math.isfinite(f) for f in f_1p):
                    ax_flops.plot(
                        xs,
                        f_1p,
                        color=st["color"],
                        linestyle="--",
                        linewidth=st["lw"],
                        marker=st["marker"],
                        markerfacecolor="#FFFFFF",
                        markeredgewidth=1.4,
                        markersize=st["ms"],
                        alpha=0.80,
                        zorder=st["zorder"],
                        label=f"{st['label']} (1-Pass)",
                    )
                ax_flops.plot(
                    xs,
                    f_2p,
                    color=st["color"],
                    linestyle="-",
                    linewidth=st["lw"],
                    marker=st["marker"],
                    markersize=st["ms"],
                    zorder=st["zorder"] + 2,
                    label=f"{st['label']} (2-Pass)",
                )

            for ax, y_vals in ((ax_vram, all_vram_vals), (ax_flops, all_flop_vals)):
                ax.set_facecolor("#FFFFFF")
                ax.set_box_aspect(subplot_aspect[1] / subplot_aspect[0])
                ax.set_axisbelow(True)
                ax.grid(
                    True,
                    which="major",
                    linestyle="--",
                    linewidth=0.75,
                    color="#E5E7EB",
                )

                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(1.1)
                    spine.set_color("#1F2937")

                ax.set_xscale("log", base=2)
                ax.xaxis.set_major_locator(ticker.FixedLocator(x_ticks))
                ax.xaxis.set_major_formatter(
                    ticker.FixedFormatter([str(x) for x in x_ticks])
                )
                ax.xaxis.set_minor_locator(ticker.NullLocator())

                cls._configure_log2_y_axis(ax, y_vals, y_mode)

                ax.tick_params(
                    axis="both", which="major", labelsize=8.8, colors="#111827"
                )
                ax.set_xlabel(
                    "Sequence Length (S)",
                    fontsize=10.0,
                    fontweight="bold",
                    labelpad=6,
                )
                ax.legend(
                    loc="upper left",
                    fontsize=7.8,
                    facecolor="#FFFFFF",
                    edgecolor="#D1D5DB",
                    framealpha=0.96,
                )

            if y_mode == "relative":
                ref_s = x_ticks[0]
                ax_vram.set_ylabel(
                    f"Training Memory Relative to 2-Pass at S = {ref_s}",
                    fontsize=9.0,
                    fontweight="bold",
                )
                ax_flops.set_ylabel(
                    f"Training Compute Relative to 2-Pass at S = {ref_s}",
                    fontsize=9.0,
                    fontweight="bold",
                )
            else:
                b_sz = int(plot_rows[0]["batch_size"])
                ax_vram.set_ylabel(
                    f"Training Memory (MiB, B={b_sz})",
                    fontsize=9.6,
                    fontweight="bold",
                )
                ax_flops.set_ylabel(
                    f"Training Compute (GFLOPs, B={b_sz})",
                    fontsize=9.6,
                    fontweight="bold",
                )

            if title:
                fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.02)

            fig.tight_layout()
            if save_path is not None:
                out_dir = os.path.dirname(save_path)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                fig.savefig(
                    save_path, dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF"
                )

            if show:
                plt.show()
            else:
                plt.close(fig)

            return fig
