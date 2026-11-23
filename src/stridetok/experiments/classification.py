import gc
import math
import os

from .utils import require_experiment_deps, ensure_cuda_available, apply_global_settings, ChainedScheduler, Scheduler

require_experiment_deps("lightning", "datasets", "tqdm")

import lightning
import torch
import tqdm.auto

from stridetok.rng import StatelessSpatialRandomNumberGenerator

from .models import SequenceClassifierWithLoss, SequenceClassifierWrapper
from .datasets import AGNewsDataset, GenomicBenchmarksDataset, StringInAHaystackDataset


class DatasetTestSuite:
    def __init__(
        self,
        test_on_val: bool = True,
        split_ratio: float = 0.20,
        padding_idx: int = 0,
        rng_seed_high_precision: bool = False,
        save_models: bool = True,
        models_dirpath: str = "saved_models",
    ):
        ensure_cuda_available()
        apply_global_settings()

        if not (0.0 < split_ratio < 0.5):
            raise ValueError("Expected split_ratio to be in (0.0, 0.5), e.g., 0.20")

        self.test_on_val = test_on_val
        self.split_ratio = split_ratio
        self.padding_idx = padding_idx
        self.run_counter = 0
        self.rng_seed_high_precision = rng_seed_high_precision
        self.save_models = save_models
        self.models_dirpath = models_dirpath

        self.train_rng = None
        self.eval_rng = None
        self.gumbel_rng = None
        self.split_rng = None
        self.dataset_cache: dict[tuple[str, int, bool], dict[str, object]] = {}

        self.seed_everything(7)

    def seed_everything(self, seed: int):
        self.run_counter = 0
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        lightning.pytorch.seed_everything(seed=seed, workers=True, verbose=False)
        self.train_rng = torch.Generator(device="cpu").manual_seed(seed+1)
        self.eval_rng = torch.Generator(device="cpu").manual_seed(seed+3)
        self.gumbel_rng = StatelessSpatialRandomNumberGenerator(
            local_seed=seed + 2,
            seed_high_precision=self.rng_seed_high_precision,
        )
        split_offset = 13 if self.test_on_val else 29
        self.split_rng = torch.Generator(device="cpu").manual_seed(seed+split_offset)

    @staticmethod
    def to_scheduler(
        val: int | float | Scheduler | ChainedScheduler
    ) -> Scheduler | ChainedScheduler:
        if isinstance(val, (Scheduler, ChainedScheduler)):
            return val
        if isinstance(val, (int, float)):
            return Scheduler(
                start=float(val),
                progression_type="constant",
                is_fractional=True,
            )
        raise TypeError(
            f"Expected float, int, Scheduler, or ChainedScheduler, got {type(val)}"
        )

    def stratified_split(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        frac: float = 0.20
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        classes = torch.unique(y)
        train_indices = []
        eval_indices = []

        for c in classes:
            c_idx = torch.nonzero(y == c, as_tuple=False).squeeze(1)
            perm = torch.randperm(c_idx.numel(), generator=self.split_rng)
            c_idx = c_idx[perm]

            n_eval = max(1, int(round(c_idx.numel() * frac)))
            eval_indices.append(c_idx[:n_eval])
            train_indices.append(c_idx[n_eval:])

        train_idx = torch.cat(train_indices, dim=0)
        eval_idx = torch.cat(eval_indices, dim=0)

        train_idx = train_idx[torch.randperm(train_idx.numel(), generator=self.split_rng)]
        eval_idx = eval_idx[torch.randperm(eval_idx.numel(), generator=self.split_rng)]

        return X[train_idx], y[train_idx], X[eval_idx], y[eval_idx]

    def build_train_and_eval_tensors(
        self,
        X_train_raw: torch.Tensor,
        y_train_raw: torch.Tensor,
        X_test_raw: torch.Tensor | None = None,
        y_test_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.test_on_val:
            return self.stratified_split(
                X=X_train_raw,
                y=y_train_raw,
                frac=self.split_ratio,
            )

        if X_test_raw is not None and y_test_raw is not None:
            return X_train_raw, y_train_raw, X_test_raw, y_test_raw

        return self.stratified_split(
            X=X_train_raw,
            y=y_train_raw,
            frac=self.split_ratio
        )

    @torch.no_grad()
    def compute_string_lookup_accuracy(
        self,
        eval_X: torch.Tensor,
        eval_y: torch.Tensor,
        dataset_builder: StringInAHaystackDataset,
        chunk_length: int,
        pruner_steps: int,
        lookup_batch_size: int = 1024,
    ) -> float:
        num_samples, seq_len = eval_X.shape
        max_reach = min(seq_len, pruner_steps * chunk_length)
        if max_reach == 0 or num_samples == 0:
            return 0.0

        max_L = dataset_builder.max_L
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        padded_targets = dataset_builder._padded_targets.to(
            device=device, dtype=eval_X.dtype
        )
        target_lengths = dataset_builder._target_lengths.to(
            device=device, dtype=torch.long
        )
        col_idx = torch.arange(max_L, device=device).unsqueeze(0)

        reachable_count = 0
        for start_idx in range(0, num_samples, lookup_batch_size):
            end_idx = min(start_idx + lookup_batch_size, num_samples)
            x_batch = eval_X[start_idx:end_idx, :max_reach].to(
                device=device, non_blocking=True
            )
            y_batch = eval_y[start_idx:end_idx].to(
                device=device, non_blocking=True
            )

            x_padded = torch.nn.functional.pad(
                x_batch, (0, max_L - 1), value=self.padding_idx
            )
            windows = x_padded.unfold(dimension=1, size=max_L, step=1)

            batch_targets = padded_targets[y_batch].unsqueeze(1)
            batch_lens = target_lengths[y_batch].unsqueeze(1)
            valid_mask = (col_idx < batch_lens).unsqueeze(1)

            char_matches = (windows == batch_targets) | (~valid_mask)
            found_in_sample = char_matches.all(dim=-1).any(dim=-1)
            reachable_count += int(found_in_sample.sum().item())

        return float(reachable_count / num_samples)

    def get_model(
        self,
        vocab_size: int,
        num_classes: int,
        tokenizer_learning_rate: float | Scheduler | ChainedScheduler = 4e-4,
        classifier_learning_rate: float | Scheduler | ChainedScheduler = 2e-3,
        gumbel_temperature: float | Scheduler | ChainedScheduler = 0.25,
        noise_ratio: float | Scheduler | ChainedScheduler = 1.0,
        selector_type: str = "neural:MLP",
        chunk_length: int = 16,
        pruner_steps: int = 32,
        selector_d_model: int = 128,
        out_d_model: int = 256,
        dim_feedforward_multiplier: int = 4,
        bias: bool = False,
        pooling_type: str = "mean",
        coverage_target_tolerance: float = 0.0,
        coverage_alpha: float = 0.5,
        target_entropy: float | None = None,
        target_entropy_ratio: float = 0.72,
        entropy_alpha: float = 0.1,
        entropy_smoothl1_beta: float = 0.75,
        compile_model: bool = False,
        tokenizer_max_grad_norm: float | None = None,
        classifier_max_grad_norm: float | None = None,
        exclude_embeddings_from_grad_clip: bool = True,
    ) -> SequenceClassifierWrapper:
        if target_entropy is None:
            target_entropy = float(math.log(chunk_length) * target_entropy_ratio)

        active_rng = None
        if selector_type.startswith(("neural", "random")):
            active_rng = self.gumbel_rng.create_generator(
                change_local_seed=self.run_counter
            )
            self.run_counter += 97

        model_config = {
            "vocab_size": int(vocab_size),
            "chunk_length": int(chunk_length),
            "padding_idx": int(self.padding_idx),
            "pruner_steps": int(pruner_steps),
            "selector_d_model": int(selector_d_model),
            "num_classes": int(num_classes),
            "out_d_model": int(out_d_model),
            "bias": bool(bias),
            "embeddings_conv_kernel_size": 3,
            "selector_conv_kernel_size": 3,
            "dim_feedforward_multiplier": int(dim_feedforward_multiplier),
            "pooling_type": str(pooling_type),
            "norm_eps": 1e-05,
            "selector_type": str(selector_type),
            "coverage_target_tolerance": float(coverage_target_tolerance),
            "coverage_smoothl1_beta": 1.0,
            "coverage_alpha": float(coverage_alpha),
            "target_entropy": float(target_entropy),
            "entropy_alpha": float(entropy_alpha),
            "entropy_smoothl1_beta": float(entropy_smoothl1_beta),
        }

        model = SequenceClassifierWithLoss(
            **model_config,
            activation=torch.nn.GELU,
            rng=active_rng,
            embedding_dtype=torch.bfloat16,
            autocast_dtype=torch.bfloat16,
        )

        temp_sched = self.to_scheduler(gumbel_temperature)
        noise_sched = self.to_scheduler(noise_ratio)

        wrapper = SequenceClassifierWrapper(
            model=model,
            tokenizer_learning_rate=self.to_scheduler(tokenizer_learning_rate),
            classifier_learning_rate=self.to_scheduler(classifier_learning_rate),
            gumbel_temperature=temp_sched,
            noise_ratio=noise_sched,
            compile_model=compile_model,
            tokenizer_max_grad_norm=tokenizer_max_grad_norm,
            classifier_max_grad_norm=classifier_max_grad_norm,
            exclude_embeddings_from_grad_clip=exclude_embeddings_from_grad_clip,
        )

        wrapper._checkpoint_meta = {
            "model_config": model_config,
            "rng_config": {
                "local_seed": int(active_rng.local_seed) if active_rng is not None else None,
                "seed_high_precision": bool(self.rng_seed_high_precision),
            },
            "gumbel_temperature": float(temp_sched(0)),
            "noise_ratio": float(noise_sched(0)),
        }

        return wrapper

    def _save_model_checkpoint(
        self,
        wrapper: SequenceClassifierWrapper,
        run_name: str,
        dataset_name: str,
        config_tag: str,
        seq_len: int,
        target_strings: list[str] | None = None,
        dataset_seed: int | None = None,
    ) -> str | None:
        if not self.save_models:
            return None

        os.makedirs(self.models_dirpath, exist_ok=True)
        ckpt_path = os.path.join(self.models_dirpath, f"{run_name}.pt")

        meta = getattr(wrapper, "_checkpoint_meta", {})
        state_dict = {
            k: v.detach().cpu()
            for k, v in wrapper.model.state_dict().items()
        }

        payload = {
            "run_name": str(run_name),
            "dataset_name": str(dataset_name),
            "config_tag": str(config_tag),
            "seq_len": int(seq_len),
            "test_on_val": bool(self.test_on_val),
            "split_ratio": float(self.split_ratio),
            "target_strings": list(target_strings) if target_strings is not None else None,
            "dataset_seed": int(dataset_seed) if dataset_seed is not None else None,
            "model_config": meta.get("model_config", {}),
            "rng_config": meta.get("rng_config", {}),
            "gumbel_temperature": float(meta.get("gumbel_temperature", 0.25)),
            "noise_ratio": float(meta.get("noise_ratio", 1.0)),
            "state_dict": state_dict,
        }

        torch.save(payload, ckpt_path)
        return ckpt_path

    @staticmethod
    def _extract_callback_metrics(trainer: lightning.Trainer) -> dict[str, float]:
        if not trainer.callback_metrics:
            return {}
        keys = list(trainer.callback_metrics.keys())
        vals = torch.stack([
            v.detach().to(device="cpu", dtype=torch.float32)
            if isinstance(v, torch.Tensor)
            else torch.tensor(float(v), dtype=torch.float32, device="cpu")
            for v in trainer.callback_metrics.values()
        ]).tolist()
        return dict(zip(keys, vals))

    def train(
        self,
        wrapper: SequenceClassifierWrapper,
        train_X: torch.Tensor,
        train_y: torch.Tensor,
        eval_X: torch.Tensor,
        eval_y: torch.Tensor,
        batch_size: int = 256,
        epochs: int = 20,
        steps: int | None = None,
    ) -> dict[str, float]:
        train_dataset = torch.utils.data.TensorDataset(train_X, train_y)
        eval_dataset = torch.utils.data.TensorDataset(eval_X, eval_y)

        train_dataloader = torch.utils.data.DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            prefetch_factor=4,
            persistent_workers=(epochs > 1),
            generator=self.train_rng,
            pin_memory=True,
            drop_last=True,
        )

        eval_dataloader = torch.utils.data.DataLoader(
            dataset=eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            prefetch_factor=4,
            persistent_workers=(epochs > 1 and self.test_on_val),
            generator=self.eval_rng,
            pin_memory=True,
            drop_last=False,
        )

        max_steps = (steps * epochs) if steps is not None else -1

        trainer = lightning.Trainer(
            accelerator="gpu",
            strategy="auto",
            devices=1,
            precision="32-true",
            logger=False,
            max_epochs=epochs,
            max_steps=max_steps,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            barebones=False,
        )

        if self.test_on_val:
            trainer.fit(
                model=wrapper,
                train_dataloaders=train_dataloader,
                val_dataloaders=eval_dataloader,
            )
            metrics = self._extract_callback_metrics(trainer)
        else:
            trainer.fit(
                model=wrapper,
                train_dataloaders=train_dataloader,
            )
            train_metrics = self._extract_callback_metrics(trainer)

            trainer.test(
                model=wrapper,
                dataloaders=eval_dataloader,
                verbose=False,
            )
            test_metrics = self._extract_callback_metrics(trainer)
            metrics = {**train_metrics, **test_metrics}

        del trainer, train_dataloader, eval_dataloader, train_dataset, eval_dataset

        gc.collect()
        torch.cuda.empty_cache()

        return metrics

    @staticmethod
    def _get_metric(metrics: dict[str, float], split: str, name: str) -> float:
        for key in (
            f"{split}/{name}_epoch",
            f"{split}/{name}",
            f"{split}/{name}_step",
        ):
            if key in metrics:
                return metrics[key]
        return float("nan")

    def _build_row(
        self,
        run_name: str,
        dataset_name: str,
        config_tag: str,
        selector_type: str,
        seq_len: int,
        chunk_length: int,
        pruner_steps: int,
        batch_size: int,
        metrics: dict[str, float],
    ) -> dict[str, object]:
        prefix = "val" if self.test_on_val else "test"

        return {
            "run_name": run_name,
            "dataset": dataset_name,
            "config_tag": config_tag,
            "selector_type": selector_type,
            "seq_len": seq_len,
            "chunk_length": chunk_length,
            "pruner_steps": pruner_steps,
            "compression_ratio": round(seq_len / pruner_steps, 2),
            "batch_size": batch_size,
            "train/total_loss": self._get_metric(metrics, "train", "total_loss"),
            "train/ce_loss": self._get_metric(metrics, "train", "ce_loss"),
            "train/coverage_loss": self._get_metric(metrics, "train", "coverage_loss"),
            "train/entropy_loss": self._get_metric(metrics, "train", "entropy_loss"),
            "train/accuracy": self._get_metric(metrics, "train", "accuracy"),
            "train/stride_mean": self._get_metric(metrics, "train", "stride_mean_batch_mean"),
            "train/stride_std": self._get_metric(metrics, "train", "stride_std_batch_mean"),
            "train/shortfall": self._get_metric(metrics, "train", "coverage_target_shortfall"),
            "train/active_chunks": self._get_metric(metrics, "train", "active_chunks_mean"),
            "train/recompute_divergence": self._get_metric(metrics, "train", "recompute_divergence"),
            f"{prefix}/total_loss": self._get_metric(metrics, prefix, "total_loss"),
            f"{prefix}/ce_loss": self._get_metric(metrics, prefix, "ce_loss"),
            f"{prefix}/coverage_loss": self._get_metric(metrics, prefix, "coverage_loss"),
            f"{prefix}/entropy_loss": self._get_metric(metrics, prefix, "entropy_loss"),
            f"{prefix}/accuracy": self._get_metric(metrics, prefix, "accuracy"),
            f"{prefix}/stride_mean": self._get_metric(metrics, prefix, "stride_mean_batch_mean"),
            f"{prefix}/stride_std": self._get_metric(metrics, prefix, "stride_std_batch_mean"),
            f"{prefix}/shortfall": self._get_metric(metrics, prefix, "coverage_target_shortfall"),
            f"{prefix}/active_chunks": self._get_metric(metrics, prefix, "active_chunks_mean"),
            f"{prefix}/recompute_divergence": self._get_metric(metrics, prefix, "recompute_divergence"),
        }

    def _get_cached_dataset(
        self,
        dataset_name: str,
        dataset_obj: AGNewsDataset | GenomicBenchmarksDataset,
        seq_len: int,
    ) -> dict[str, object]:
        cache_key = (dataset_name, seq_len, self.test_on_val)
        if cache_key not in self.dataset_cache:
            X_train_raw, y_train_raw = dataset_obj.load_tokenized_data(
                split="train", seq_len=seq_len, device="cpu"
            )
            X_test_raw, y_test_raw = None, None
            if not self.test_on_val:
                X_test_raw, y_test_raw = dataset_obj.load_tokenized_data(
                    split="test", seq_len=seq_len, device="cpu"
                )

            train_X, train_y, eval_X, eval_y = self.build_train_and_eval_tensors(
                X_train_raw=X_train_raw,
                y_train_raw=y_train_raw,
                X_test_raw=X_test_raw,
                y_test_raw=y_test_raw,
            )

            self.dataset_cache[cache_key] = {
                "vocab_size": dataset_obj.tokenizer.vocab_size,
                "num_classes": dataset_obj.num_classes,
                "train_X": train_X,
                "train_y": train_y,
                "eval_X": eval_X,
                "eval_y": eval_y,
            }
        
        return self.dataset_cache[cache_key]

    def test_string_in_haystack(
        self,
        classifier_lr: float = 2e-3,
        tokenizer_lr: float = 4e-4,
        gumbel_temperature: float = 0.25,
        noise_ratio: float = 1.0,
        seq_len: int = 512,
        chunk_lengths: list[int] | None = None,
        compression_ratios: list[int] | None = None,
        target_strings_per_chunk: list[list[str]] | None = None,
        pooling_type: str = "logsumexp",
        steps: int = 1000,
        batch_size: int = 128,
        **model_kwargs,
    ) -> list[dict[str, object]]:
        self.seed_everything(seed=17)

        if chunk_lengths is None:
            chunk_lengths = [4, 8, 16]
        if compression_ratios is None:
            compression_ratios = [4, 8, 16]
        if target_strings_per_chunk is None:
            target_strings_per_chunk = [
                ["cat", "cais", "isto", "cred", "she"],
                ["whois", "xasdae", "who", "whocan", "embelish"],
                ["dyna", "catacao", "cat", "dynamicchunking", "dynamictoken"],
            ]

        if len(target_strings_per_chunk) != len(chunk_lengths):
            raise ValueError(
                "Expected target_strings_per_chunk to have one list per chunk_length"
            )

        prefix = "val" if self.test_on_val else "test"
        dataset_seed = 7 if self.test_on_val else 19
        pruner_steps_list = [seq_len // r for r in compression_ratios]
        required_train_samples = steps * batch_size
        total_pool_size = (
            int(round(required_train_samples / (1.0 - self.split_ratio))) + batch_size
        )

        extra_kwargs = {k: v for k, v in model_kwargs.items() if k != "pooling_type"}

        selector_lists = [
            list(
                dict.fromkeys([
                    f"fixed:{max(1, chunk_len // 2)}",
                    f"fixed:{chunk_len}",
                    "random",
                    "neural:MLP",
                    "neural:CONV",
                ])
            )
            for chunk_len in chunk_lengths
        ]

        summary = []
        total_trained_runs = sum(
            len(sel_list) * len(pruner_steps_list) for sel_list in selector_lists
        )

        with tqdm.auto.tqdm(total=total_trained_runs, desc="Testing StringInAHaystack") as pbar:
            for target_strings, chunk_len, selector_list in zip(
                target_strings_per_chunk, chunk_lengths, selector_lists
            ):
                ds = StringInAHaystackDataset(
                    target_strings=target_strings,
                    chunk_length=chunk_len,
                    padding_idx=self.padding_idx,
                )
                X_pool, y_pool = ds.generate_dataset(
                    batch_size=total_pool_size,
                    seq_len=seq_len,
                    seed=dataset_seed,
                    device="cpu",
                )
                train_X, train_y, eval_X, eval_y = self.build_train_and_eval_tensors(
                    X_train_raw=X_pool,
                    y_train_raw=y_pool,
                    X_test_raw=None,
                    y_test_raw=None,
                )
                train_X = train_X[:required_train_samples]
                train_y = train_y[:required_train_samples]

                for pruner_steps in pruner_steps_list:
                    comp_ratio = seq_len // pruner_steps
                    tag = f"S{seq_len}_L{chunk_len}_K{pruner_steps}_{comp_ratio}x"

                    string_lookup_acc = self.compute_string_lookup_accuracy(
                        eval_X=eval_X,
                        eval_y=eval_y,
                        dataset_builder=ds,
                        chunk_length=chunk_len,
                        pruner_steps=pruner_steps,
                    )
                    lookup_shortfall = float(
                        max(0, seq_len - min(seq_len, pruner_steps * chunk_len))
                    )
                    summary.append(
                        self._build_row(
                            run_name=f"haystack_{tag}_string_lookup",
                            dataset_name="string_in_haystack",
                            config_tag=tag,
                            selector_type="string_lookup",
                            seq_len=seq_len,
                            chunk_length=chunk_len,
                            pruner_steps=pruner_steps,
                            batch_size=batch_size,
                            metrics={
                                f"{prefix}/accuracy": string_lookup_acc,
                                f"{prefix}/coverage_target_shortfall": lookup_shortfall,
                            },
                        )
                    )

                    for selector_type in selector_list:
                        pbar.set_postfix({
                            "S": seq_len,
                            "L": chunk_len,
                            "Ratio": f"{comp_ratio}x",
                            "K": pruner_steps,
                            "sel": selector_type,
                        })

                        run_name = f"haystack_{tag}_{selector_type.replace(':', '_')}"

                        wrapper = self.get_model(
                            vocab_size=ds.tokenizer.vocab_size,
                            num_classes=ds.num_classes,
                            tokenizer_learning_rate=tokenizer_lr,
                            classifier_learning_rate=classifier_lr,
                            gumbel_temperature=gumbel_temperature,
                            noise_ratio=noise_ratio,
                            selector_type=selector_type,
                            chunk_length=chunk_len,
                            pruner_steps=pruner_steps,
                            pooling_type=pooling_type,
                            **extra_kwargs,
                        )

                        metrics = self.train(
                            wrapper=wrapper,
                            train_X=train_X,
                            train_y=train_y,
                            eval_X=eval_X,
                            eval_y=eval_y,
                            batch_size=batch_size,
                            epochs=1,
                            steps=steps,
                        )

                        self._save_model_checkpoint(
                            wrapper=wrapper,
                            run_name=run_name,
                            dataset_name="string_in_haystack",
                            config_tag=tag,
                            seq_len=seq_len,
                            target_strings=target_strings,
                            dataset_seed=dataset_seed,
                        )
                        del wrapper

                        summary.append(
                            self._build_row(
                                run_name=run_name,
                                dataset_name="string_in_haystack",
                                config_tag=tag,
                                selector_type=selector_type,
                                seq_len=seq_len,
                                chunk_length=chunk_len,
                                pruner_steps=pruner_steps,
                                batch_size=batch_size,
                                metrics=metrics,
                            )
                        )
                        pbar.update(1)

        return summary

    def test_ag_news(
        self,
        classifier_lr: float = 2e-3,
        tokenizer_lr: float = 4e-4,
        gumbel_temperature: float = 0.25,
        noise_ratio: float = 1.0,
        ag_configs: list[dict[str, object]] | None = None,
        seq_len: int = 384,
        epochs: int = 20,
        batch_size: int = 256,
        **model_kwargs,
    ) -> list[dict[str, object]]:
        self.seed_everything(seed=23)

        if ag_configs is None:
            k_l8 = seq_len // 4
            k_l16 = seq_len // 8
            r_l8 = seq_len // k_l8
            r_l16 = seq_len // k_l16

            ag_configs = [
                {
                    "tag": f"S{seq_len}_L8_K{k_l8}_{r_l8}x",
                    "chunk_length": 8,
                    "pruner_steps": k_l8,
                    "selectors": ["fixed:4", "random", "neural:MLP", "neural:CONV"],
                },
                {
                    "tag": f"S{seq_len}_L16_K{k_l16}_{r_l16}x",
                    "chunk_length": 16,
                    "pruner_steps": k_l16,
                    "selectors": ["fixed:8", "random", "neural:MLP", "neural:CONV"],
                },
            ]

        ds = AGNewsDataset(padding_idx=self.padding_idx)
        data = self._get_cached_dataset("ag_news", ds, seq_len)

        summary = []
        total_models = sum(len(cfg["selectors"]) for cfg in ag_configs)

        with tqdm.auto.tqdm(total=total_models, desc="Testing AG News") as pbar:
            for cfg in ag_configs:
                chunk_len = int(cfg["chunk_length"])
                pruner_steps = int(cfg["pruner_steps"])
                tag = str(cfg["tag"])

                for selector_type in cfg["selectors"]:
                    run_name = f"ag_news_{tag}_{selector_type.replace(':', '_')}"

                    wrapper = self.get_model(
                        vocab_size=data["vocab_size"],
                        num_classes=data["num_classes"],
                        tokenizer_learning_rate=tokenizer_lr,
                        classifier_learning_rate=classifier_lr,
                        gumbel_temperature=gumbel_temperature,
                        noise_ratio=noise_ratio,
                        selector_type=selector_type,
                        chunk_length=chunk_len,
                        pruner_steps=pruner_steps,
                        **model_kwargs,
                    )

                    metrics = self.train(
                        wrapper=wrapper,
                        train_X=data["train_X"],
                        train_y=data["train_y"],
                        eval_X=data["eval_X"],
                        eval_y=data["eval_y"],
                        batch_size=batch_size,
                        epochs=epochs,
                        steps=None,
                    )

                    self._save_model_checkpoint(
                        wrapper=wrapper,
                        run_name=run_name,
                        dataset_name="ag_news",
                        config_tag=tag,
                        seq_len=seq_len,
                    )
                    del wrapper

                    summary.append(
                        self._build_row(
                            run_name=run_name,
                            dataset_name="ag_news",
                            config_tag=tag,
                            selector_type=selector_type,
                            seq_len=seq_len,
                            chunk_length=chunk_len,
                            pruner_steps=pruner_steps,
                            batch_size=batch_size,
                            metrics=metrics,
                        )
                    )
                    pbar.update(1)

        return summary

    def test_genomics(
        self,
        classifier_lr: float = 2e-3,
        tokenizer_lr: float = 4e-4,
        gumbel_temperature: float = 0.25,
        noise_ratio: float = 1.0,
        genomic_datasets: list[tuple[str, int]] | None = None,
        genomic_configs: dict[tuple[str, int], list[dict[str, object]]] | None = None,
        epochs: int = 20,
        batch_size: int = 256,
        **model_kwargs,
    ) -> list[dict[str, object]]:
        self.seed_everything(seed=31)

        if genomic_datasets is None:
            genomic_datasets = [
                ("human_nontata_promoters", 256),
                ("coding_vs_intergenomic", 256),
            ]

        if genomic_configs is None:
            genomic_configs = {}
            for ds_key, seq_len in genomic_datasets:
                k_l8 = seq_len // 4
                k_l16 = seq_len // 8
                r_l8 = seq_len // k_l8
                r_l16 = seq_len // k_l16
                genomic_configs[(ds_key, seq_len)] = [
                    {
                        "tag": f"S{seq_len}_L8_K{k_l8}_{r_l8}x",
                        "chunk_length": 8,
                        "pruner_steps": k_l8,
                        "selectors": ["fixed:4", "random", "neural:MLP", "neural:CONV"],
                    },
                    {
                        "tag": f"S{seq_len}_L16_K{k_l16}_{r_l16}x",
                        "chunk_length": 16,
                        "pruner_steps": k_l16,
                        "selectors": ["fixed:8", "random", "neural:MLP", "neural:CONV"],
                    },
                ]

        summary = []
        total_models = sum(
            len(cfg["selectors"])
            for cfgs in genomic_configs.values()
            for cfg in cfgs
        )

        with tqdm.auto.tqdm(total=total_models, desc="Testing Genomics") as pbar:
            for (ds_key, seq_len), configs in genomic_configs.items():
                ds = GenomicBenchmarksDataset(
                    dataset_name=ds_key,
                    padding_idx=self.padding_idx,
                )
                data = self._get_cached_dataset(ds_key, ds, seq_len)

                for cfg in configs:
                    chunk_len = int(cfg["chunk_length"])
                    pruner_steps = int(cfg["pruner_steps"])
                    tag = str(cfg["tag"])

                    for selector_type in cfg["selectors"]:
                        run_name = f"{ds_key}_{tag}_{selector_type.replace(':', '_')}"

                        wrapper = self.get_model(
                            vocab_size=data["vocab_size"],
                            num_classes=data["num_classes"],
                            tokenizer_learning_rate=tokenizer_lr,
                            classifier_learning_rate=classifier_lr,
                            gumbel_temperature=gumbel_temperature,
                            noise_ratio=noise_ratio,
                            selector_type=selector_type,
                            chunk_length=chunk_len,
                            pruner_steps=pruner_steps,
                            **model_kwargs,
                        )

                        metrics = self.train(
                            wrapper=wrapper,
                            train_X=data["train_X"],
                            train_y=data["train_y"],
                            eval_X=data["eval_X"],
                            eval_y=data["eval_y"],
                            batch_size=batch_size,
                            epochs=epochs,
                            steps=None,
                        )

                        self._save_model_checkpoint(
                            wrapper=wrapper,
                            run_name=run_name,
                            dataset_name=ds_key,
                            config_tag=tag,
                            seq_len=seq_len,
                        )
                        del wrapper

                        summary.append(
                            self._build_row(
                                run_name=run_name,
                                dataset_name=ds_key,
                                config_tag=tag,
                                selector_type=selector_type,
                                seq_len=seq_len,
                                chunk_length=chunk_len,
                                pruner_steps=pruner_steps,
                                batch_size=batch_size,
                                metrics=metrics,
                            )
                        )
                        pbar.update(1)

        return summary

    def run_all(
        self,
        haystack_kwargs: dict[str, object] | None = None,
        ag_news_kwargs: dict[str, object] | None = None,
        genomics_kwargs: dict[str, object] | None = None,
        **shared_model_kwargs,
    ) -> list[dict[str, object]]:
        haystack_config = {
            "classifier_lr": 2e-3,
            "tokenizer_lr": 4e-4,
            "gumbel_temperature": 0.25,
            "noise_ratio": 1.0,
            "pooling_type": "logsumexp",
            "bias": False,
            "selector_d_model": 128,
            "out_d_model": 256,
            "coverage_alpha": 0.5,
            "entropy_alpha": 0.1,
            "target_entropy_ratio": 0.40,
            "entropy_smoothl1_beta": 0.5,
            "compile_model": False,
            "steps": 1000,
            "batch_size": 128,
            **shared_model_kwargs,
            **(haystack_kwargs or {}),
        }

        agnews_config = {
            "classifier_lr": 2e-3,
            "tokenizer_lr": 4e-4,
            "gumbel_temperature": 0.25,
            "noise_ratio": 1.0,
            "pooling_type": "mean",
            "bias": False,
            "selector_d_model": 128,
            "out_d_model": 256,
            "coverage_alpha": 0.5,
            "entropy_alpha": 0.1,
            "target_entropy_ratio": 0.72,
            "entropy_smoothl1_beta": 0.75,
            "compile_model": False,
            "epochs": 20,
            "batch_size": 256,
            **shared_model_kwargs,
            **(ag_news_kwargs or {}),
        }

        genomics_config = {
            "classifier_lr": 2e-3,
            "tokenizer_lr": 4e-4,
            "gumbel_temperature": 0.25,
            "noise_ratio": 1.0,
            "pooling_type": "mean",
            "bias": True,
            "selector_d_model": 128,
            "out_d_model": 256,
            "coverage_alpha": 0.25,
            "entropy_alpha": 0.1,
            "target_entropy_ratio": 0.72,
            "entropy_smoothl1_beta": 0.75,
            "compile_model": False,
            "epochs": 20,
            "batch_size": 256,
            **shared_model_kwargs,
            **(genomics_kwargs or {}),
        }

        master_summary = []
        master_summary.extend(self.test_string_in_haystack(**haystack_config))
        master_summary.extend(self.test_ag_news(**agnews_config))
        master_summary.extend(self.test_genomics(**genomics_config))

        return master_summary
