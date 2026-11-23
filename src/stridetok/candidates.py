import torch


class ChunkCandidates(torch.nn.Module):
    def __init__(self, chunk_length: int, padding_idx: int):
        super().__init__()

        if chunk_length < 1:
            raise ValueError(
                "Expected chunk_length >= 1"
            )

        self.chunk_length = chunk_length
        self.padding_idx = padding_idx

    def forward(self, token_ids: torch.Tensor):
        if token_ids.dim() != 2:
            raise ValueError(
                "Expected token_ids to be a 2D tensor"
            )

        out = torch.nn.functional.pad(
            input=token_ids,
            pad=(0, self.chunk_length-1),
            mode='constant',
            value=self.padding_idx
        )
        out = out.unfold(dimension=1, size=self.chunk_length, step=1)
        out = out.flatten(start_dim=0, end_dim=1)

        return out


class CausalCompositeChunkTokens(torch.nn.Module):
    def __init__(self, chunk_length: int, padding_idx: int):
        super().__init__()

        if chunk_length < 1:
            raise ValueError(
                "Expected chunk_length >= 1"
            )

        self.chunk_length = chunk_length
        self.padding_idx = padding_idx

    def forward(self, token_ids: torch.Tensor):
        if token_ids.shape[-1] != self.chunk_length:
            raise ValueError(
                "Expected token_ids.shape[-1] == chunk_length"
            )

        chunk_mask = (
            torch.arange(
                start=0,
                end=self.chunk_length,
                step=1,
                dtype=token_ids.dtype,
                device=token_ids.device,
                requires_grad=False
            ).unsqueeze(0) > torch.arange(
                start=0,
                end=self.chunk_length,
                step=1,
                dtype=token_ids.dtype,
                device=token_ids.device,
                requires_grad=False
            ).unsqueeze(1)
        )

        expand_shape = tuple(-1 for _ in token_ids.shape[:-1])
        expand_shape = expand_shape + (self.chunk_length, -1)

        token_ids = token_ids.unsqueeze(-2).expand(expand_shape)
        token_ids = token_ids.masked_fill(chunk_mask, self.padding_idx)

        return token_ids
