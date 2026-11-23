import torch

from .embeddings import EmbeddingsHead
from .rng import StatelessSpatialRandomNumberGenerator
from .gumbel import StatelessGumbelSoftmaxSTE
from .utils import ActivationType, resolve_activation


class ChunkSelectorConv1D(torch.nn.Module):
    def __init__(
        self,
        chunk_length: int,
        d_model: int,
        bias: bool = False,
        conv_kernel_size: int = 3,
        activation: ActivationType = torch.nn.GELU,
        norm_eps: float = 1e-05,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None
    ):
        factory_kwargs = {'dtype': dtype, 'device': device}

        super().__init__()

        if d_model % chunk_length != 0:
            raise ValueError("Expected d_model % chunk_length == 0")

        if conv_kernel_size < 1 or conv_kernel_size % 2 == 0:
            raise ValueError(
                "Expected conv_kernel_size to be a positive odd integer"
            )

        self.context_pos_embeddings = torch.nn.Parameter(
            data=torch.empty(
                size=(1, chunk_length, d_model),
                **factory_kwargs
            )
        )

        self.norm = torch.nn.LayerNorm(
            normalized_shape=d_model,
            eps=norm_eps,
            elementwise_affine=True,
            bias=bias,
            **factory_kwargs
        )
        self.conv = torch.nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=conv_kernel_size,
            padding=conv_kernel_size // 2,
            bias=bias,
            **factory_kwargs
        )

        self.activation_fn = resolve_activation(fn=activation)

        self.final_norm = torch.nn.LayerNorm(
            normalized_shape=d_model,
            eps=norm_eps,
            elementwise_affine=True,
            bias=bias,
            **factory_kwargs
        )

        self.routing_proj = torch.nn.Linear(
            in_features=(d_model * chunk_length),
            out_features=chunk_length,
            bias=True,
            **factory_kwargs
        )

        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        base_std = self.context_pos_embeddings.shape[-1] ** -0.5

        torch.nn.init.normal_(
            self.context_pos_embeddings, mean=0.0, std=base_std
        )

        torch.nn.init.ones_(self.norm.weight)
        if self.norm.bias is not None:
            torch.nn.init.zeros_(self.norm.bias)

        torch.nn.init.normal_(
            self.conv.weight,
            mean=0.0,
            std=base_std / (self.conv.kernel_size[0] ** 0.5)
        )
        if self.conv.bias is not None:
            torch.nn.init.zeros_(self.conv.bias)

        torch.nn.init.ones_(self.final_norm.weight)
        if self.final_norm.bias is not None:
            torch.nn.init.zeros_(self.final_norm.bias)

        torch.nn.init.normal_(self.routing_proj.weight, mean=0.0, std=1e-4)
        if self.routing_proj.bias is not None:
            torch.nn.init.zeros_(self.routing_proj.bias)

        return self

    def forward(
        self,
        embeddings: torch.Tensor,
        embedding_dtype: torch.dtype | None = None
    ):
        if embedding_dtype is None:
            embedding_dtype = (
                torch.get_autocast_dtype(embeddings.device.type)
                if torch.is_autocast_enabled()
                else self.context_pos_embeddings.dtype
            )

        out = embeddings + self.context_pos_embeddings.to(dtype=embedding_dtype)

        x = self.norm(out).transpose(1, 2)
        x = self.activation_fn(self.conv(x)).transpose(1, 2)
        out = out + x

        out = self.final_norm(out)

        out = out.flatten(start_dim=1, end_dim=2)
        out = self.routing_proj(out)

        return out


class ChunkSelectorMLP(torch.nn.Module):
    def __init__(
        self,
        chunk_length: int,
        d_model: int,
        bias: bool = False,
        activation: ActivationType = torch.nn.GELU,
        norm_eps: float = 1e-05,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None
    ):
        factory_kwargs = {'dtype': dtype, 'device': device}

        super().__init__()

        if d_model % chunk_length != 0:
            raise ValueError("Expected d_model % chunk_length == 0")

        self.context_pos_embeddings = torch.nn.Parameter(
            data=torch.empty(
                size=(1, chunk_length, d_model),
                **factory_kwargs
            )
        )

        self.mlp_norm = torch.nn.LayerNorm(
            normalized_shape=d_model,
            eps=norm_eps,
            elementwise_affine=True,
            bias=bias,
            **factory_kwargs
        )
        self.mlp_layer = torch.nn.Linear(
            in_features=d_model,
            out_features=d_model,
            bias=bias,
            **factory_kwargs
        )

        self.activation_fn = resolve_activation(fn=activation)

        self.final_norm = torch.nn.LayerNorm(
            normalized_shape=d_model,
            eps=norm_eps,
            elementwise_affine=True,
            bias=bias,
            **factory_kwargs
        )

        self.routing_proj = torch.nn.Linear(
            in_features=(d_model * chunk_length),
            out_features=chunk_length,
            bias=True,
            **factory_kwargs
        )

        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        base_std = self.context_pos_embeddings.shape[-1] ** -0.5

        torch.nn.init.normal_(self.context_pos_embeddings, mean=0.0, std=base_std)

        torch.nn.init.ones_(self.mlp_norm.weight)
        if self.mlp_norm.bias is not None:
            torch.nn.init.zeros_(self.mlp_norm.bias)

        torch.nn.init.normal_(self.mlp_layer.weight, mean=0.0, std=base_std)
        if self.mlp_layer.bias is not None:
            torch.nn.init.zeros_(self.mlp_layer.bias)

        torch.nn.init.ones_(self.final_norm.weight)
        if self.final_norm.bias is not None:
            torch.nn.init.zeros_(self.final_norm.bias)

        torch.nn.init.normal_(self.routing_proj.weight, mean=0.0, std=1e-4)
        if self.routing_proj.bias is not None:
            torch.nn.init.zeros_(self.routing_proj.bias)

        return self

    def forward(
        self,
        embeddings: torch.Tensor,
        embedding_dtype: torch.dtype | None = None
    ):
        if embedding_dtype is None:
            embedding_dtype = (
                torch.get_autocast_dtype(embeddings.device.type)
                if torch.is_autocast_enabled()
                else self.context_pos_embeddings.dtype
            )

        out = embeddings + self.context_pos_embeddings.to(dtype=embedding_dtype)

        out = out + self.activation_fn(self.mlp_layer(self.mlp_norm(out)))
        out = self.final_norm(out)

        out = out.flatten(start_dim=1, end_dim=2)
        out = self.routing_proj(out)

        return out


class ChunkSelector(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        chunk_length: int,
        padding_idx: int,
        d_model: int,
        bias: bool = False,
        embeddings_conv_kernel_size: int = 3,
        selector_conv_kernel_size: int = 3,
        activation: ActivationType = torch.nn.GELU,
        norm_eps: float = 1e-05,
        rng: StatelessSpatialRandomNumberGenerator | None = None,
        selector_type: str = 'neural:MLP',  # neural:MLP|CONV, fixed:N, random:N
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None
    ):
        factory_kwargs = {'dtype': dtype, 'device': device}

        super().__init__()

        if d_model % chunk_length != 0:
            raise ValueError("Expected d_model % chunk_length == 0")

        if selector_conv_kernel_size < 1 or selector_conv_kernel_size % 2 == 0:
            raise ValueError(
                "Expected selector_conv_kernel_size to be a positive odd integer"
            )

        self.chunk_length = chunk_length
        self.selector_type = selector_type
        self.rng = None

        if selector_type.startswith('neural'):
            if selector_type[7:] == 'MLP':
                self.neural_selector = ChunkSelectorMLP(
                    chunk_length=chunk_length,
                    d_model=d_model,
                    bias=bias,
                    activation=activation,
                    norm_eps=norm_eps,
                    **factory_kwargs
                )
            elif selector_type[7:] == 'CONV':
                self.neural_selector = ChunkSelectorConv1D(
                    chunk_length=chunk_length,
                    d_model=d_model,
                    conv_kernel_size=selector_conv_kernel_size,
                    bias=bias,
                    activation=activation,
                    norm_eps=norm_eps,
                    **factory_kwargs
                )
            else:
                raise ValueError(
                    "Expected neural selector_type to have option of MLP or "
                    "CONV. Option should be neural:MLP or neural:CONV"
                )

            self.embeddings_head = EmbeddingsHead(
                vocab_size=vocab_size,
                chunk_length=chunk_length,
                padding_idx=padding_idx,
                d_model=d_model,
                bias=bias,
                conv_kernel_size=embeddings_conv_kernel_size,
                activation=activation,
                **factory_kwargs
            )

            self.gumbel_softmax_ste = StatelessGumbelSoftmaxSTE(
                rng=rng,
                hard=True
            )

        elif selector_type.startswith('random'):
            if rng is None:
                raise ValueError(
                    "Expected rng to be StatelessSpatialRandomNumberGenerator "
                    "object since selector_type is random"
                )
            self.rng = rng
        elif not selector_type.startswith('fixed'):
            raise ValueError(
                "Expected selector_type to be of format: "
                "'neural:MLP|CONV', 'fixed:N' or 'random:N'"
            )

    def update_rng(self, rng: StatelessSpatialRandomNumberGenerator | None):
        if self.selector_type.startswith('neural'):
            self.gumbel_softmax_ste.rng = rng
        elif self.selector_type.startswith("random"):
            self.rng = rng

    def get_rng(self):
        if self.selector_type.startswith('neural'):
            return self.gumbel_softmax_ste.rng
        return self.rng

    def forward(
        self,
        token_ids: torch.Tensor,
        seq_pad_mask: torch.Tensor | None = None,
        global_seed: torch.Tensor | None = None,
        indices_seed: torch.Tensor | None = None,
        precomputed_indices: torch.Tensor | None = None,
        gumbel_temperature: torch.Tensor | None = None,
        gumbel_noise_ratio: torch.Tensor | None = None,
        embedding_dtype: torch.dtype | None = None
    ):
        device = token_ids.device
        mask, computed_indices = None, None

        if token_ids.dim() != 2:
            raise ValueError("Expected token_ids to be a 2D tensor")

        if token_ids.shape[-1] != self.chunk_length:
            raise ValueError("Expected token_ids.shape[-1] == chunk_length")

        if seq_pad_mask is not None:
            if seq_pad_mask.shape != token_ids.shape:
                raise ValueError(
                    "Expected seq_pad_mask shape to be same as token_ids tensor"
                )

        if self.selector_type.startswith('neural'):
            embeddings = self.embeddings_head(
                token_ids=token_ids,
                embedding_dtype=embedding_dtype
            )
            logits = None
            if self.selector_type[7:] in ('MLP', 'CONV'):
                logits = self.neural_selector(
                    embeddings=embeddings,
                    embedding_dtype=embedding_dtype
                )
            else:
                raise ValueError(
                    "Expected neural selector_type to have option of MLP or "
                    "CONV. Option should be neural:MLP or neural:CONV"
                )

            mask, computed_indices = self.gumbel_softmax_ste(
                logits=logits,
                seq_pad_mask=seq_pad_mask,
                global_seed=global_seed,
                indices_seed=indices_seed,
                precomputed_indices=precomputed_indices,
                temperature=gumbel_temperature,
                noise_ratio=gumbel_noise_ratio
            )

        elif self.selector_type.startswith("random"):
            if global_seed is None:
                raise TypeError(
                    "Expected global_seed to not be None since "
                    "selector_type is of random type"
                )

            n = self.chunk_length
            if len(self.selector_type) != 6:
                if not self.selector_type[7:].isdigit():
                    raise ValueError(
                        "Expected selector_type='random:N' to have string in "
                        "format: 'random' or 'random:N' where N is a number "
                        "less than or equal to chunk_length and greater than 0"
                    )
                n = int(self.selector_type[7:])
                if n > self.chunk_length or n <= 0:
                    raise ValueError(
                        "Expected selector_type='random:N' to have string "
                        "with N value greater than 0 and less than equal to chunk_length"
                    )

            noise = self.rng.rand(
                shape=(token_ids.shape[0], 1),
                global_seed=global_seed,
                indices_seed=indices_seed,
                dtype=torch.float32,
                device=device
            )

            computed_indices = (noise * n).to(dtype=torch.int64)
            computed_indices = computed_indices.clamp(min=0, max=n-1)

            mask = torch.zeros(
                size=(computed_indices.shape[0], self.chunk_length),
                dtype=(
                    torch.float32 if embedding_dtype is None else embedding_dtype
                ),
                device=device
            ).scatter_(-1, index=computed_indices, value=1.0)

        elif self.selector_type.startswith("fixed"):
            if not self.selector_type[6:].isdigit():
                raise ValueError(
                    "Expected selector_type=fixed to have string in format: "
                    "'fixed:N' where N is a index less than or equal to "
                    "chunk_length and greater than 0"
                )

            n = int(self.selector_type.split(":")[-1])

            if n > self.chunk_length or n <= 0:
                raise ValueError(
                    "Expected selector_type=fixed to have string with N value "
                    "greater than 0 and less than or equal to chunk_length"
                )

            computed_indices = torch.full(
                size=(token_ids.shape[0], 1),
                fill_value=n - 1,
                dtype=torch.int64,
                device=device
            )

            mask = torch.zeros(
                size=(computed_indices.shape[0], self.chunk_length),
                dtype=(
                    torch.float32 if embedding_dtype is None else embedding_dtype
                ),
                device=device
            ).scatter_(-1, index=computed_indices, value=1.0)

        else:
            raise ValueError(
                "Expected selector_type to be of format: "
                "'neural:MLP|CONV', 'fixed:N' or 'random:N'"
            )

        return mask, computed_indices
