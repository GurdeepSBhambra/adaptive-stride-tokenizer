import torch

from .candidates import ChunkCandidates
from .embeddings import EmbeddingsHead
from .selectors import ChunkSelector
from .pruner import ChunkBatchPruner
from .rng import StatelessSpatialRandomNumberGenerator
from .utils import ActivationType


class AdaptiveStrideTokenizer(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        chunk_length: int,
        padding_idx: int,
        pruner_steps: int,
        selector_d_model: int,
        out_d_model: int | None=None,
        bias: bool = False,
        embeddings_conv_kernel_size: int = 3,
        selector_conv_kernel_size: int = 3,
        activation: ActivationType = torch.nn.GELU,
        norm_eps: float = 1e-05,
        rng: StatelessSpatialRandomNumberGenerator | None=None,
        selector_type: str = 'neural:MLP',  # neural:MLP|CONV, fixed:N, random:N
        pruner_triton_block_size: int=32,
        pruner_triton_config: dict[str, object] | None=None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None
    ):
        factory_kwargs = {'dtype': dtype, 'device': device}

        super().__init__()

        if out_d_model is None:
            out_d_model = selector_d_model

        self.chunk_candidates = ChunkCandidates(
            chunk_length=chunk_length,
            padding_idx=padding_idx
        )

        self.chunk_selector = ChunkSelector(
            vocab_size=vocab_size,
            chunk_length=chunk_length,
            padding_idx=padding_idx,
            d_model=selector_d_model,
            bias=bias,
            embeddings_conv_kernel_size=embeddings_conv_kernel_size,
            selector_conv_kernel_size=selector_conv_kernel_size,
            activation=activation,
            norm_eps=norm_eps,
            rng=rng,
            selector_type=selector_type,
            **factory_kwargs
        )

        self.out_embeddings_head = EmbeddingsHead(
            vocab_size=vocab_size,
            chunk_length=chunk_length,
            padding_idx=padding_idx,
            d_model=out_d_model,
            bias=bias,
            conv_kernel_size=embeddings_conv_kernel_size,
            activation=activation,
            **factory_kwargs
        )

        self.chunk_batch_pruner = ChunkBatchPruner(
            steps=pruner_steps,
            inp_pad_value=0,
            out_pad_value=-1,
            triton_block_size=pruner_triton_block_size,
            triton_config=pruner_triton_config
        )

    def tokenize(
        self,
        token_ids: torch.Tensor,
        global_seed: torch.Tensor | None = None,
        gumbel_temperature: torch.Tensor | None = None,
        gumbel_noise_ratio: torch.Tensor | None = None,
        embedding_dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, ...]:
        if token_ids.dim() != 2:
            raise ValueError("Expected token_ids to be a 2D tensor")
        if token_ids.size(0) == 0 or token_ids.size(1) == 0:
            raise ValueError("Expected token_ids batch_size and seq_len to be >= 1")

        chunk_length = self.chunk_candidates.chunk_length
        padding_idx = self.chunk_candidates.padding_idx

        device, tokens_dtype = token_ids.device, torch.int32
        batch_size, seq_len = token_ids.shape

        token_ids = token_ids.to(dtype=tokens_dtype)

        chunk_candidate_ids = self.chunk_candidates(token_ids=token_ids)
        chunk_seq_pad_mask = (chunk_candidate_ids != padding_idx)

        indices_seed = None
        if global_seed is not None:
            indices_seed = torch.arange(
                start=0,
                end=chunk_candidate_ids.shape[0],
                step=1,
                dtype=global_seed.dtype,
                device=global_seed.device,
                requires_grad=False
            )

        _, computed_indices = self.chunk_selector(
            token_ids=chunk_candidate_ids,
            seq_pad_mask=chunk_seq_pad_mask,
            global_seed=global_seed,
            indices_seed=indices_seed,
            precomputed_indices=None,
            gumbel_temperature=gumbel_temperature,
            gumbel_noise_ratio=gumbel_noise_ratio,
            embedding_dtype=embedding_dtype
        )

        selections = computed_indices.view((batch_size, seq_len))

        pruner_selections = selections.add(1).masked_fill(
            token_ids == padding_idx, self.chunk_batch_pruner.inp_pad_value
        )

        indices, indices_mask = self.chunk_batch_pruner(
            selections=pruner_selections,
            start_indices=torch.zeros(
                size=(selections.shape[0],),
                dtype=selections.dtype,
                device=selections.device
            )
        )

        # prep input for recomputation
        indices_mask = indices_mask.unsqueeze(-1)

        selected_chunk_ids = (
            chunk_candidate_ids[indices].masked_fill(
                ~indices_mask, padding_idx
            ).view(-1, chunk_length)
        )

        selected_chunk_seq_pad_mask = (
            chunk_seq_pad_mask[indices] & indices_mask
        ).view(-1, chunk_length)

        selected_precomputed_indices = (
            selections.view((batch_size * seq_len, 1))[indices]
        ).view(-1, 1)

        selected_indices_seed = None
        if indices_seed is not None:
            selected_indices_seed = indices_seed[indices].view(-1)

        return (
            indices,
            indices_mask,
            selected_chunk_ids,
            selected_chunk_seq_pad_mask,
            selected_precomputed_indices,
            selected_indices_seed
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        global_seed: torch.Tensor | None = None,
        gumbel_temperature: torch.Tensor | None = None,
        gumbel_noise_ratio: torch.Tensor | None = None,
        embedding_dtype: torch.dtype | None = None
    ):
        if token_ids.dim() != 2:
            raise TypeError("Expected token_ids to be a 2D tensor")

        device = token_ids.device
        batch_size, seq_len = token_ids.shape
        pruned_context_size = self.chunk_batch_pruner.steps
        chunk_length = self.chunk_candidates.chunk_length

        if embedding_dtype is None:
            embedding_dtype = (
                torch.get_autocast_dtype(device.type)
                if torch.is_autocast_enabled()
                else self.out_embeddings_head.char_embeddings.weight.dtype
            )

        with torch.no_grad():
            (
                indices,
                indices_mask,
                chunk_token_ids,
                seq_pad_mask,
                precomputed_indices,
                indices_seed,
            ) = self.tokenize(
                token_ids=token_ids,
                global_seed=global_seed,
                gumbel_temperature=gumbel_temperature,
                gumbel_noise_ratio=gumbel_noise_ratio,
                embedding_dtype=embedding_dtype
            )

        indices_mask_reshaped = indices_mask.reshape(-1, 1)

        if self.training and self.chunk_selector.selector_type.startswith('neural'):
            tokenizer_mask, computed_indices = self.chunk_selector(
                token_ids=chunk_token_ids,
                seq_pad_mask=seq_pad_mask,
                global_seed=global_seed,
                indices_seed=indices_seed,
                precomputed_indices=precomputed_indices,
                gumbel_temperature=gumbel_temperature,
                gumbel_noise_ratio=gumbel_noise_ratio,
                embedding_dtype=embedding_dtype
            )
            tokenizer_mask = tokenizer_mask * indices_mask_reshaped.to(
                dtype=tokenizer_mask.dtype
            )
        else:
            tokenizer_mask = (
                torch.zeros(
                    precomputed_indices.shape[:-1] + (chunk_length,),
                    dtype=embedding_dtype,
                    device=device,
                    requires_grad=False
                ).scatter(
                    dim=-1, index=precomputed_indices, value=1.0
                ).masked_fill(~indices_mask_reshaped, 0.0)
            )

            computed_indices = precomputed_indices

        recompute_divergence = (
            (computed_indices != precomputed_indices) &
            indices_mask_reshaped
        ).sum(dtype=torch.int64)

        embeddings = self.out_embeddings_head(
            token_ids=chunk_token_ids,
            embedding_dtype=embedding_dtype
        )

        embeddings = torch.sum(
            embeddings * tokenizer_mask.to(dtype=embeddings.dtype).unsqueeze(-1),
            dim=-2,
            dtype=embeddings.dtype
        ).view(batch_size, pruned_context_size, -1)

        tokenizer_mask = tokenizer_mask.view(batch_size, pruned_context_size, chunk_length)
        seq_pad_mask_out = indices_mask.squeeze(-1)

        return (
            indices,
            embeddings,
            seq_pad_mask_out,
            tokenizer_mask,
            recompute_divergence
        )
