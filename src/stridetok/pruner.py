import torch

import triton
import triton.language as tl


@triton.jit
def chunk_batch_pruner_kernel(
    selections_ptr,
    start_idx_ptr,
    out_ptr,
    batch_size,
    seq_len,
    steps,
    inp_pad_value: tl.constexpr,
    out_pad_value: tl.constexpr,
    stride_sel_b,
    stride_sel_s,
    stride_out_b,
    stride_out_s,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    batch_offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    batch_mask = batch_offsets < batch_size

    j = tl.load(
        start_idx_ptr + batch_offsets, mask=batch_mask, other=inp_pad_value
    )

    _minus_1 = tl.cast(-1, j.dtype)

    for step in range(steps):
        in_bounds = (j >= 0) & (j < seq_len)
        valid_mask = batch_mask & in_bounds

        safe_j = tl.maximum(j, 0)
        sel_ptrs = (
            selections_ptr +
            (batch_offsets * stride_sel_b) +
            (safe_j * stride_sel_s)
        )

        sel_val = tl.load(sel_ptrs, mask=valid_mask, other=inp_pad_value)

        is_active = in_bounds & (sel_val != inp_pad_value)

        global_idx = (batch_offsets * seq_len) + safe_j
        out_val = tl.where(
            is_active, global_idx, tl.cast(out_pad_value, global_idx.dtype)
        )

        out_ptrs = (
            out_ptr +
            (batch_offsets * stride_out_b) +
            (step * stride_out_s)
        )
        tl.store(out_ptrs, out_val, mask=batch_mask)

        j = tl.where(is_active, j + sel_val, _minus_1)


def chunk_batch_pruner(
    selections: torch.Tensor,
    start_indices: torch.Tensor,
    steps: int,
    inp_pad_value: int=0,
    out_pad_value: int=-1,
    triton_block_size: int=32,
    triton_config: dict[str, object] | None=None
):
    if not isinstance(steps, int):
        raise TypeError(
            "Expected steps to be an integer object"
        )
    if steps < 1:
        raise ValueError(
            "Expected steps to be >= 1"
        )

    if not isinstance(inp_pad_value, int):
        raise TypeError(
            "Expected inp_pad_value to be an integer object"
        )
    if inp_pad_value < 0:
        raise ValueError(
            "Expected inp_pad_value to be positive"
        )

    if not isinstance(out_pad_value, int):
        raise TypeError(
            "Expected out_pad_value to be an integer object"
        )
    if out_pad_value >= 0:
        raise ValueError(
            "Expected out_pad_value to be negative"
        )

    if selections.dim()!=2:
        raise ValueError(
            f"Expected selections to be a 2D tensor, got {selections.dim()}"
        )
    if start_indices.dim()!=1:
        raise ValueError(
            "Expected start_indices to be a 1D tensor, "
            f"got {start_indices.dim()}"
        )
    if selections.dtype not in (torch.int64, torch.int32):
        raise TypeError(
            "Expected selections dtype to be torch.int64 or torch.int32"
        )
    if selections.device != start_indices.device:
        raise ValueError(
            "Expected selections and start_indices device to be same"
        )
    if selections.dtype != start_indices.dtype:
        raise TypeError(
            "Expected selections and start_indices tensor to "
            "be of same dtype"
        )
    if start_indices.size(0) != selections.size(0):
        raise ValueError(
            "Expected start_indices batch size to match with "
            "selections batch_size"
        )

    if triton_config is None:
        triton_config = {}
    elif not isinstance(triton_config, dict):
        raise TypeError(
            "Expected triton_config to be None or a dict object"
        )

    start_indices = start_indices.contiguous()

    batch_size, seq_len = selections.shape
    dtype, device = selections.dtype, selections.device

    indices = torch.empty(size=(batch_size, steps), dtype=dtype, device=device)

    grid = (triton.cdiv(batch_size, triton_block_size),)
    chunk_batch_pruner_kernel[grid](
        selections_ptr=selections,
        start_idx_ptr=start_indices,
        out_ptr=indices,
        batch_size=batch_size,
        seq_len=seq_len,
        steps=steps,
        inp_pad_value=inp_pad_value,
        out_pad_value=out_pad_value,
        stride_sel_b=selections.stride(0),
        stride_sel_s=selections.stride(1),
        stride_out_b=indices.stride(0),
        stride_out_s=indices.stride(1),
        BLOCK_SIZE=triton_block_size,
        **triton_config
    )

    valid_mask = (indices != out_pad_value)

    indices[~valid_mask] = inp_pad_value

    return indices, valid_mask


class ChunkBatchPruner(torch.nn.Module):
    def __init__(
        self,
        steps: int,
        inp_pad_value: int=0,
        out_pad_value: int=-1,
        triton_block_size: int=32,
        triton_config: dict[str, object] | None=None
    ):
        super().__init__()

        if not isinstance(steps, int):
            raise TypeError(
                "Expected steps to be an integer object"
            )
        if steps < 1:
            raise ValueError(
                "Expected steps to be >= 1"
            )

        if not isinstance(inp_pad_value, int):
            raise TypeError(
                "Expected inp_pad_value to be an integer object"
            )
        if inp_pad_value < 0:
            raise ValueError(
                "Expected inp_pad_value to be positive"
            )

        if not isinstance(out_pad_value, int):
            raise TypeError(
                "Expected out_pad_value to be an integer object"
            )
        if out_pad_value >= 0:
            raise ValueError(
                "Expected out_pad_value to be negative"
            )

        if triton_config is not None and not isinstance(triton_config, dict):
            raise TypeError(
                "Expected triton_config to be None or dict object"
            )

        self.steps = steps
        self.inp_pad_value = inp_pad_value
        self.out_pad_value = out_pad_value
        self.triton_block_size = triton_block_size
        self.triton_config = triton_config

    def forward(
        self,
        selections: torch.Tensor,
        start_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:

        return chunk_batch_pruner(
            selections=selections,
            start_indices=start_indices,
            steps=self.steps,
            inp_pad_value=self.inp_pad_value,
            out_pad_value=self.out_pad_value,
            triton_block_size=self.triton_block_size,
            triton_config=self.triton_config
        )
