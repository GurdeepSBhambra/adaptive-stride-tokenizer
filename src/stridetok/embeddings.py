import torch

from .candidates import CausalCompositeChunkTokens
from .utils import ActivationType, resolve_activation


class EmbeddingsHead(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        chunk_length: int,
        padding_idx: int,
        d_model: int,
        bias: bool = False,
        conv_kernel_size: int = 3,
        activation: ActivationType = torch.nn.GELU,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None
    ):
        factory_kwargs = {'dtype': dtype, 'device': device}

        super().__init__()

        if vocab_size < 1:
            raise ValueError(
                "Expected vocab_size to be greater than equal to 1"
            )

        if chunk_length < 1:
            raise ValueError(
                "Expected chunk_length >= 1"
            )

        if padding_idx is None or padding_idx < 0 or padding_idx >= vocab_size:
            raise ValueError(
                f"Expected padding_idx to be in range [0, {vocab_size}), "
                f"got {padding_idx}"
            )

        if d_model <= 0 or d_model % chunk_length != 0:
            raise ValueError(
                "Expected d_model > 0 and d_model % chunk_length == 0"
            )

        if conv_kernel_size < 1 or conv_kernel_size % 2 == 0:
            raise ValueError(
                "Expected conv_kernel_size to be a positive odd integer"
            )

        char_d_model = (d_model // chunk_length)
        self.causal_composite_chunk_tokens = CausalCompositeChunkTokens(
                chunk_length=chunk_length,
                padding_idx=padding_idx
            )

        self.char_embeddings = torch.nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=char_d_model,
            padding_idx=padding_idx,
            **factory_kwargs
        )

        self.char_conv1d = torch.nn.Conv1d(
            in_channels=char_d_model,
            out_channels=char_d_model,
            kernel_size=conv_kernel_size,
            stride=1,
            padding=conv_kernel_size//2,
            dilation=1,
            groups=1,
            bias=bias,
            padding_mode='zeros',
            **factory_kwargs
        )

        self.activation_fn = resolve_activation(fn=activation)

        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        char_d_model = self.char_embeddings.embedding_dim

        torch.nn.init.normal_(self.char_embeddings.weight, mean=0.0, std=char_d_model ** -0.5)
        if self.char_embeddings.padding_idx is not None:
            self.char_embeddings.weight[self.char_embeddings.padding_idx].fill_(0.0)

        fan_in_char = self.char_conv1d.in_channels * self.char_conv1d.kernel_size[0]
        torch.nn.init.normal_(self.char_conv1d.weight, mean=0.0, std=fan_in_char ** -0.5)
        if self.char_conv1d.bias is not None:
            torch.nn.init.zeros_(self.char_conv1d.bias)

        return self

    def forward(
        self,
        token_ids: torch.Tensor,
        embedding_dtype: torch.dtype | None = None
    ):
        if embedding_dtype is None:
            embedding_dtype = (
                torch.get_autocast_dtype(token_ids.device.type)
                if torch.is_autocast_enabled()
                else self.char_embeddings.weight.dtype
            )

        char_d_model = self.char_embeddings.embedding_dim
        N = token_ids.shape[0]
        L = self.causal_composite_chunk_tokens.chunk_length

        comp_tokens = self.causal_composite_chunk_tokens(token_ids=token_ids)

        out = torch.nn.functional.embedding(
            input=comp_tokens,
            weight=self.char_embeddings.weight.to(dtype=embedding_dtype),
            padding_idx=self.char_embeddings.padding_idx
        )

        conv_out = out.reshape(N * L, L, char_d_model).transpose(1, 2)
        conv_out = self.char_conv1d(conv_out)
        conv_out = self.activation_fn(conv_out).transpose(1, 2)
        conv_out = conv_out.reshape(N, L, L, char_d_model)

        out = out + conv_out
        out = out.flatten(start_dim=-2)

        return out
