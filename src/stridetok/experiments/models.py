from .utils import require_experiment_deps, Scheduler, ChainedScheduler

require_experiment_deps("lightning")

import torch
import lightning

from stridetok.loss import AdaptiveStrideTokenizerLoss
from stridetok.rng import StatelessSpatialRandomNumberGenerator
from stridetok.tokenizer import AdaptiveStrideTokenizer
from stridetok.utils import resolve_activation, ActivationType


class SequenceClassifier(torch.nn.Module):
    def __init__(
        self,
        tokenizer: AdaptiveStrideTokenizer,
        num_classes: int,
        d_model: int,
        bias: bool = False,
        dim_feedforward_multiplier: int = 4,
        pooling_type: str = 'logsumexp',  # 'logsumexp' or 'mean'
        activation: ActivationType = torch.nn.GELU,
        norm_eps: float = 1e-05,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None
    ):
        factory_kwargs = {'dtype': dtype, 'device': device}

        super().__init__()

        if not isinstance(tokenizer, AdaptiveStrideTokenizer):
            raise TypeError(
                "Expected tokenizer to be an AdaptiveStrideTokenizer instance"
            )

        char_d_model = tokenizer.out_embeddings_head.char_embeddings.embedding_dim
        chunk_length  = tokenizer.out_embeddings_head.causal_composite_chunk_tokens.chunk_length

        out_d_model = int(char_d_model * chunk_length)

        if out_d_model != d_model:
            raise ValueError(
                f"Expected tokenizer.out_d_model ({out_d_model}) "
                f"to match d_model ({d_model}) of the classifier"
            )

        if num_classes < 1:
            raise ValueError("Expected num_classes >= 1")

        if dim_feedforward_multiplier < 1:
            raise ValueError("Expected dim_feedforward_multiplier >= 1")

        if pooling_type not in ('logsumexp', 'mean'):
            raise ValueError("Expected pooling_type to be 'logsumexp' or 'mean'")

        self.tokenizer = tokenizer
        self.pooling_type = pooling_type

        dim_feedforward = int(dim_feedforward_multiplier * d_model)

        self.norm = torch.nn.LayerNorm(
            normalized_shape=d_model,
            eps=norm_eps,
            elementwise_affine=True,
            bias=bias,
            **factory_kwargs
        )
        self.linear1 = torch.nn.Linear(
            in_features=d_model,
            out_features=dim_feedforward,
            bias=bias,
            **factory_kwargs
        )
        self.activation_fn = resolve_activation(fn=activation)
        self.linear2 = torch.nn.Linear(
            in_features=dim_feedforward,
            out_features=num_classes,
            bias=bias,
            **factory_kwargs
        )

        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.ones_(self.norm.weight)
        if self.norm.bias is not None:
            torch.nn.init.zeros_(self.norm.bias)

        torch.nn.init.normal_(
            self.linear1.weight,
            mean=0.0,
            std=self.linear1.in_features ** -0.5
        )
        if self.linear1.bias is not None:
            torch.nn.init.zeros_(self.linear1.bias)

        torch.nn.init.normal_(
            self.linear2.weight,
            mean=0.0,
            std=(self.linear2.in_features ** -0.5) * 0.5
        )
        if self.linear2.bias is not None:
            torch.nn.init.zeros_(self.linear2.bias)

        return self

    def forward(
        self,
        token_ids: torch.Tensor,
        global_seed: torch.Tensor | None = None,
        gumbel_temperature: torch.Tensor | None = None,
        gumbel_noise_ratio: torch.Tensor | None = None,
        embedding_dtype: torch.dtype | None = None
    ):
        if token_ids.dim() != 2:
            raise ValueError(
                "Expected token_ids to be a 2D tensor of shape [B, S]"
            )

        batch_size = token_ids.shape[0]
        num_classes = self.linear2.out_features

        (
            indices,
            out,
            seq_pad_mask,
            tokenizer_mask,
            recompute_divergence,
        ) = self.tokenizer(
            token_ids=token_ids,
            global_seed=global_seed,
            gumbel_temperature=gumbel_temperature,
            gumbel_noise_ratio=gumbel_noise_ratio,
            embedding_dtype=embedding_dtype
        )

        out = self.norm(out)
        out = self.linear1(out)
        out = self.activation_fn(out)
        out = self.linear2(out)

        out = out.to(dtype=torch.float32)

        if self.pooling_type == 'logsumexp':
            if seq_pad_mask is not None:
                valid_step_mask = seq_pad_mask.unsqueeze(-1)
                safe_mask = valid_step_mask | (~valid_step_mask.any(dim=1, keepdim=True))
                out = out.masked_fill(~safe_mask, float('-inf'))
            out = torch.logsumexp(out, dim=1).reshape(batch_size, num_classes)
        else:
            if seq_pad_mask is not None:
                mask = seq_pad_mask.unsqueeze(-1).to(dtype=out.dtype)
                out = (
                    (out * mask).sum(dim=1, dtype=out.dtype) /
                    mask.sum(dim=1, dtype=out.dtype).clamp_min(1.0)
                ).reshape(batch_size, num_classes)
            else:
                out = out.mean(dim=1, dtype=out.dtype).reshape(batch_size, num_classes)

        return (
            out,
            indices,
            seq_pad_mask,
            tokenizer_mask,
            recompute_divergence
        )

class SequenceClassificationLoss(torch.nn.Module):
    def __init__(
        self,
        coverage_target_tolerance: float = 0.0,
        coverage_smoothl1_beta: float = 1.0,
        coverage_alpha: float = 1.0,
        target_entropy: float = 2.0,
        entropy_alpha: float = 0.05,
        entropy_smoothl1_beta: float = 0.75
    ):
        super().__init__()
        self.tokenizer_loss = AdaptiveStrideTokenizerLoss(
            coverage_target_tolerance=coverage_target_tolerance,
            coverage_smoothl1_beta=coverage_smoothl1_beta,
            coverage_alpha=coverage_alpha,
            target_entropy=target_entropy,
            entropy_alpha=entropy_alpha,
            entropy_smoothl1_beta=entropy_smoothl1_beta
        )

    def forward(
        self,
        pred_classes: torch.Tensor,
        target_classes: torch.Tensor,
        tokenizer_mask: torch.Tensor,
        target_lengths: torch.Tensor
    ):
        if pred_classes.dim() != 2:
            raise ValueError(
                "Expected pred_classes to be a 2D tensor of shape: [B, C]"
            )
        if target_classes.dim() != 1:
            raise ValueError(
                "Expected target_classes to be a 1D tensor of shape: [B]"
            )
        if pred_classes.shape[0] != target_classes.shape[0]:
            raise ValueError(
                "Expected pred_classes and target_classes to have the "
                "same batch_size"
            )
        if tokenizer_mask.shape[0] != pred_classes.shape[0]:
            raise ValueError(
                "Expected tokenizer_mask and pred_classes to have the "
                "same batch_size"
            )

        ce_loss = torch.nn.functional.cross_entropy(
            input=pred_classes.to(dtype=torch.float32),
            target=target_classes.to(dtype=torch.int64),
            reduction='mean'
        )

        (
            (coverage_loss, entropy_loss),
            coverage_target_shortfall,
            seq_stride_mean,
            seq_stride_std,
            stride_histogram,
        ) = self.tokenizer_loss(
            tokenizer_mask=tokenizer_mask,
            target_lengths=target_lengths
        )

        return (
            (ce_loss, coverage_loss, entropy_loss),
            coverage_target_shortfall,
            seq_stride_mean,
            seq_stride_std,
            stride_histogram
        )

class SequenceClassifierWithLoss(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        chunk_length: int,
        padding_idx: int,
        pruner_steps: int,
        selector_d_model: int,
        num_classes: int,
        out_d_model: int | None = None,
        bias: bool = False,
        embeddings_conv_kernel_size: int = 3,
        selector_conv_kernel_size: int = 3,
        dim_feedforward_multiplier: int = 4,
        pooling_type: str = 'logsumexp',  # 'logsumexp' or 'mean'
        activation: ActivationType = torch.nn.GELU,
        norm_eps: float = 1e-05,
        rng: StatelessSpatialRandomNumberGenerator | None=None,
        selector_type: str = 'neural:MLP',  # neural:MLP|CONV, fixed:N, random:N
        pruner_triton_block_size: int = 32,
        pruner_triton_config: dict[str, object] | None = None,
        coverage_target_tolerance: float = 0.0,
        coverage_smoothl1_beta: float = 1.0,
        coverage_alpha: float = 1.0,
        target_entropy: float = 2.0,
        entropy_alpha: float = 0.05,
        entropy_smoothl1_beta: float = 0.75,
        embedding_dtype: torch.dtype | None = None,
        autocast_dtype: torch.dtype | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None
    ):
        factory_kwargs = {'dtype': dtype, 'device': device}

        super().__init__()

        if out_d_model is None:
          out_d_model = selector_d_model

        self.embedding_dtype = embedding_dtype
        self.autocast_dtype = autocast_dtype

        self.classifier = SequenceClassifier(
            tokenizer=AdaptiveStrideTokenizer(
                vocab_size=vocab_size,
                chunk_length=chunk_length,
                padding_idx=padding_idx,
                pruner_steps=pruner_steps,
                selector_d_model=selector_d_model,
                out_d_model=out_d_model,
                bias=bias,
                embeddings_conv_kernel_size=embeddings_conv_kernel_size,
                selector_conv_kernel_size=selector_conv_kernel_size,
                activation=activation,
                norm_eps=norm_eps,
                rng=rng,
                selector_type=selector_type,
                pruner_triton_block_size=pruner_triton_block_size,
                pruner_triton_config=pruner_triton_config,
                **factory_kwargs
            ),
            num_classes=num_classes,
            d_model=out_d_model,
            bias=bias,
            dim_feedforward_multiplier=dim_feedforward_multiplier,
            pooling_type=pooling_type,
            activation=activation,
            norm_eps=norm_eps,
            **factory_kwargs
        )

        self.loss = SequenceClassificationLoss(
            coverage_target_tolerance=coverage_target_tolerance,
            coverage_smoothl1_beta=coverage_smoothl1_beta,
            coverage_alpha=coverage_alpha,
            target_entropy=target_entropy,
            entropy_alpha=entropy_alpha,
            entropy_smoothl1_beta=entropy_smoothl1_beta
        )

    def update_rng(self, rng: StatelessSpatialRandomNumberGenerator | None=None):
        self.classifier.tokenizer.chunk_selector.update_rng(rng=rng)

    def get_rng(self):
        return self.classifier.tokenizer.chunk_selector.get_rng()

    def forward(
        self,
        token_ids: torch.Tensor,
        target_classes: torch.Tensor,
        global_seed: torch.Tensor | None = None,
        gumbel_temperature: torch.Tensor | None = None,
        gumbel_noise_ratio: torch.Tensor | None = None
    ):
        padding_idx = self.classifier.tokenizer.chunk_candidates.padding_idx
        device = token_ids.device

        token_ids = token_ids.to(dtype=torch.int32)

        with torch.autocast(
            device_type=device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_dtype is not None
        ):
            (
                pred_classes,
                indices,
                seq_pad_mask,
                tokenizer_mask,
                recompute_divergence,
            ) = self.classifier(
                token_ids=token_ids,
                global_seed=global_seed,
                gumbel_temperature=gumbel_temperature,
                gumbel_noise_ratio=gumbel_noise_ratio,
                embedding_dtype=self.embedding_dtype
            )

        target_lengths = (
            (token_ids != padding_idx).sum(dim=-1, dtype=torch.float32)
        )

        (
            (ce_loss, coverage_loss, entropy_loss),
            coverage_target_shortfall,
            stride_mean,
            stride_std,
            stride_histogram,
        ) = self.loss(
            pred_classes=pred_classes.to(dtype=torch.float32),
            target_classes=target_classes,
            tokenizer_mask=tokenizer_mask.to(dtype=torch.float32),
            target_lengths=target_lengths
        )

        with torch.no_grad():
            preds = pred_classes.detach().argmax(dim=-1)
            accuracy = (
                preds == target_classes.to(dtype=preds.dtype)
            ).to(dtype=torch.float32).mean()
            active_chunks = (
                seq_pad_mask.detach().to(dtype=torch.float32).sum(dim=-1, dtype=torch.float32).mean()
            )

        return (
            pred_classes,
            (
                ce_loss,
                coverage_loss,
                entropy_loss,
            ),
            (
                accuracy,
                recompute_divergence,
                coverage_target_shortfall,
                stride_mean,
                stride_std,
                active_chunks,
                stride_histogram,
            )
        )

class SequenceClassifierWrapper(lightning.LightningModule):
    def __init__(
        self,
        model: SequenceClassifierWithLoss,
        tokenizer_learning_rate: Scheduler | ChainedScheduler,
        classifier_learning_rate: Scheduler | ChainedScheduler,
        gumbel_temperature: Scheduler | ChainedScheduler,
        noise_ratio: Scheduler | ChainedScheduler,
        compile_model: bool = True,
        tokenizer_max_grad_norm: float | None = None,
        classifier_max_grad_norm: float | None = None,
        exclude_embeddings_from_grad_clip: bool = True
    ):
        super().__init__()

        if not isinstance(model, SequenceClassifierWithLoss):
            raise TypeError("Expected model to be a SequenceClassifierWithLoss object")

        for name, obj in [
            ('tokenizer_learning_rate', tokenizer_learning_rate),
            ('classifier_learning_rate', classifier_learning_rate),
            ('gumbel_temperature', gumbel_temperature),
            ('noise_ratio', noise_ratio)
        ]:
            if not isinstance(obj, (Scheduler, ChainedScheduler)):
                raise TypeError(
                    f"Expected {name} to be a Scheduler or ChainedScheduler"
                )

        # fp32 master parameters
        model = model.to(dtype=torch.float32)

        for name, param in model.named_parameters():
            if param.dtype != torch.float32:
                raise TypeError(
                    f"Expected master parameter '{name}' to be torch.float32, "
                    f"got {param.dtype}"
                )

        if model.embedding_dtype is None:
            model.embedding_dtype = torch.bfloat16
        if model.autocast_dtype is None:
            model.autocast_dtype = torch.bfloat16

        self.model = model
        self.compile_model = compile_model
        self.compiled_model = None

        self.tokenizer_learning_rate = tokenizer_learning_rate
        self.classifier_learning_rate = classifier_learning_rate

        self.gumbel_temperature = gumbel_temperature
        self.noise_ratio = noise_ratio

        self.tokenizer_max_grad_norm = tokenizer_max_grad_norm
        self.classifier_max_grad_norm = classifier_max_grad_norm
        self.exclude_embeddings_from_grad_clip = exclude_embeddings_from_grad_clip

        selector_type = model.classifier.tokenizer.chunk_selector.selector_type
        self.selector_is_neural = selector_type.startswith('neural')
        self.selector_is_random = selector_type.startswith('random')

    def setup(self, stage: str):
        if self.compiled_model is None:
            if self.compile_model:
                self.compiled_model = torch.compile(
                    self.model,
                    fullgraph=True,
                    mode='default',
                    dynamic=False
                )
            else:
                self.compiled_model = self.model

    def global_seed_progress(self) -> int:
        return self.global_step

    def gumbel_progress(self) -> int:
        return self.global_step

    def lr_progress(self) -> int:
        return self.global_step

    def forward(
        self,
        batch: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError(
                "Expected batch to be a (token_ids, target_classes) tuple/list"
            )

        token_ids, target_classes = batch[0], batch[1]
        device = token_ids.device

        global_seed = None
        if self.training or self.selector_is_random:
            rng = self.model.get_rng()
            global_seed = torch.full(
                size=(1,),
                fill_value=self.global_seed_progress(),
                dtype=rng.seed_dtype if rng is not None else torch.int32,
                device=device,
                requires_grad=False
            )

        gumbel_temperature = torch.full(
            size=(),
            fill_value=float(self.gumbel_temperature(self.gumbel_progress())),
            dtype=torch.float32,
            device=device,
            requires_grad=False
        )
        gumbel_noise_ratio = torch.full(
            size=(),
            fill_value=float(self.noise_ratio(self.gumbel_progress())),
            dtype=torch.float32,
            device=device,
            requires_grad=False
        )

        active_model = (
            self.compiled_model if self.compiled_model is not None else self.model
        )

        (
            pred_classes,
            (
                ce_loss,
                coverage_loss,
                entropy_loss,
            ),
            (
                accuracy,
                recompute_divergence,
                coverage_target_shortfall,
                stride_mean,
                stride_std,
                active_chunks,
                stride_histogram,
            )
        ) = active_model(
            token_ids=token_ids,
            target_classes=target_classes,
            global_seed=global_seed,
            gumbel_temperature=gumbel_temperature,
            gumbel_noise_ratio=gumbel_noise_ratio
        )

        return (
            pred_classes,
            (
                ce_loss,
                coverage_loss,
                entropy_loss,
            ),
            (
                accuracy,
                recompute_divergence,
                coverage_target_shortfall,
                stride_mean,
                stride_std,
                active_chunks,
                stride_histogram,
            )
        )

    def get_step_results(
        self,
        batch: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        batch_idx: int,
        run_type: str
    ):
        (
            pred_classes,
            (
                ce_loss,
                coverage_loss,
                entropy_loss,
            ),
            (
                accuracy,
                recompute_divergence,
                coverage_target_shortfall,
                stride_mean,
                stride_std,
                active_chunks,
                stride_histogram,
            )
        ) = self(batch)

        loss = ce_loss + coverage_loss + entropy_loss

        results = {
            f"{run_type}/total_loss": loss.detach(),
            f"{run_type}/ce_loss": ce_loss.detach(),
            f"{run_type}/coverage_loss": coverage_loss.detach(),
            f"{run_type}/entropy_loss": entropy_loss.detach(),
            f"{run_type}/accuracy": accuracy,
            f"{run_type}/recompute_divergence": recompute_divergence.to(dtype=torch.float32),
            f"{run_type}/coverage_target_shortfall": coverage_target_shortfall.mean(),
            f"{run_type}/stride_mean_batch_mean": stride_mean.mean(),
            f"{run_type}/stride_std_batch_mean": stride_std.mean(),
            f"{run_type}/active_chunks_mean": active_chunks,
        }

        for i in range(len(stride_histogram)):
            results[f"{run_type}/stride_batch_sum_{i}"] = stride_histogram[i]

        return loss, results

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        batch_idx: int
    ):
        loss, results = self.get_step_results(
            batch=batch,
            batch_idx=batch_idx,
            run_type='train'
        )

        self.log_dict(
            results,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False
        )

        return loss

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0
    ):
        loss, results = self.get_step_results(
            batch=batch,
            batch_idx=batch_idx,
            run_type='val'
        )

        self.log_dict(
            results,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False
        )

        return loss

    def test_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0
    ):
        loss, results = self.get_step_results(
            batch=batch,
            batch_idx=batch_idx,
            run_type='test'
        )

        self.log_dict(
            results,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False
        )

        return loss

    def predict_step(
        self,
        batch: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            return self(batch)

        token_ids = batch[0] if isinstance(batch, (tuple, list)) else batch
        token_ids = token_ids.to(dtype=torch.int32)
        device = token_ids.device

        global_seed = None
        if self.selector_is_random:
            rng = self.model.get_rng()
            global_seed = torch.full(
                size=(1,),
                fill_value=self.global_seed_progress(),
                dtype=rng.seed_dtype if rng is not None else torch.int32,
                device=device,
            )

        with torch.autocast(
            device_type=device.type,
            dtype=self.model.autocast_dtype,
            enabled=self.model.autocast_dtype is not None,
        ):
            return self.model.classifier(
                token_ids=token_ids,
                global_seed=global_seed,
                embedding_dtype=self.model.embedding_dtype,
            )

    def _embedding_parameter_ids(self) -> set[int]:
        return {
            id(p)
            for module in self.model.modules()
            if isinstance(module, torch.nn.Embedding)
            for p in module.parameters(recurse=False)
        }

    def tokenizer_parameters(self, exclude_embeddings: bool = False):
        """
            Parameters of chunk selector includes its own embedding head
            and its classifier model so whole chunk selector is used.
            The out embedding head which works with the downstream model
            shouldn't be included here.
        """
        emb_ids = self._embedding_parameter_ids() if exclude_embeddings else set()
        return (
            p for p in self.model.classifier.tokenizer.chunk_selector.parameters()
            if id(p) not in emb_ids
        )

    def classifier_parameters(self, exclude_embeddings: bool = False):
        """
            The params should include the out embeddings head after chunk
            selector inside tokenizer which gives tokens for the classifier model.
        """
        emb_ids = self._embedding_parameter_ids() if exclude_embeddings else set()
        return (
            p for name, p in self.model.named_parameters()
            if not name.startswith("classifier.tokenizer.chunk_selector.")
            and id(p) not in emb_ids
        )

    def configure_optimizers(self):
        param_groups = []

        if self.selector_is_neural:
            param_groups.append({
                "params": list(self.tokenizer_parameters(exclude_embeddings=False)),
                "lr": float(self.tokenizer_learning_rate.start),
                "weight_decay": 0.0,
                "subsystem": "tokenizer"
            })

        param_groups.append({
            "params": list(self.classifier_parameters(exclude_embeddings=False)),
            "lr": float(self.classifier_learning_rate.start),
            "weight_decay": 0.0,
            "subsystem": "classifier"
        })

        return torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=0.0,
            amsgrad=False
        )

    def configure_gradient_clipping(
        self,
        optimizer,
        gradient_clip_val=None,
        gradient_clip_algorithm=None
    ):
        if self.selector_is_neural and self.tokenizer_max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                parameters=list(
                    self.tokenizer_parameters(
                        exclude_embeddings=self.exclude_embeddings_from_grad_clip
                    )
                ),
                max_norm=float(self.tokenizer_max_grad_norm)
            )

        if self.classifier_max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                parameters=list(
                    self.classifier_parameters(
                        exclude_embeddings=self.exclude_embeddings_from_grad_clip
                    )
                ),
                max_norm=float(self.classifier_max_grad_norm)
            )

    def on_train_batch_start(self, batch, batch_idx):
        lr_step = self.lr_progress()
        gumbel_step = self.gumbel_progress()

        current_tokenizer_lr = float(self.tokenizer_learning_rate(lr_step))
        current_classifier_lr = float(self.classifier_learning_rate(lr_step))

        opt = self.optimizers()
        for param_group in opt.param_groups:
            subsystem = param_group.get('subsystem', param_group.get('name', ''))
            if subsystem == 'tokenizer':
                param_group['lr'] = current_tokenizer_lr
            elif subsystem == 'classifier':
                param_group['lr'] = current_classifier_lr

        self.log_dict({
            "train/gumbel_temp": float(self.gumbel_temperature(gumbel_step)),
            "train/noise_ratio": float(self.noise_ratio(gumbel_step)),
            "train/lr_tokenizer": current_tokenizer_lr,
            "train/lr_classifier": current_classifier_lr
        }, on_step=True, on_epoch=False, prog_bar=False)

    def on_before_optimizer_step(self, optimizer):
        device = self.device
        selector_sq_norm = torch.zeros((), dtype=torch.float32, device=device)
        selector_logits_sq_norm = torch.zeros((), dtype=torch.float32, device=device)
        classifier_sq_norm = torch.zeros((), dtype=torch.float32, device=device)

        if self.selector_is_neural:
            for name, p in self.model.classifier.tokenizer.chunk_selector.named_parameters():
                if p.grad is not None:
                    grad_f32 = p.grad.detach().float()
                    param_sq_norm = torch.sum(grad_f32 * grad_f32)
                    selector_sq_norm = selector_sq_norm + param_sq_norm

                    if name.startswith("neural_selector.routing_proj."):
                        selector_logits_sq_norm = (
                            selector_logits_sq_norm + param_sq_norm
                        )

        for p in self.classifier_parameters(exclude_embeddings=False):
            if p.grad is not None:
                grad_f32 = p.grad.detach().float()
                classifier_sq_norm = (
                    classifier_sq_norm + torch.sum(grad_f32 * grad_f32)
                )

        self.log_dict({
            "grad_norm/selector_total": torch.sqrt(selector_sq_norm),
            "grad_norm/selector_logits_layer": torch.sqrt(selector_logits_sq_norm),
            "grad_norm/classifier_total": torch.sqrt(classifier_sq_norm)
        }, on_step=True, on_epoch=False, prog_bar=False, sync_dist=False)

