import torch


class AdaptiveStrideTokenizerLoss(torch.nn.Module):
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

        if not isinstance(coverage_target_tolerance, float):
            raise TypeError(
                "Expected coverage_target_tolerance to be a float object"
            )
        if not 0.0 <= coverage_target_tolerance <= 1.0:
            raise ValueError(
                "Expected coverage_target_tolerance to be in range [0, 1]"
            )

        if not isinstance(coverage_smoothl1_beta, float):
            raise TypeError(
                "Expected coverage_smoothl1_beta to be a float object"
            )
        if coverage_smoothl1_beta <= 0.0:
            raise ValueError("Expected coverage_smoothl1_beta > 0.0")

        if not isinstance(coverage_alpha, float):
            raise TypeError("Expected coverage_alpha to be a float object")
        if coverage_alpha < 0.0:
            raise ValueError("Expected coverage_alpha >= 0.0")

        if not isinstance(target_entropy, float):
            raise TypeError("Expected target_entropy to be a float object")
        if target_entropy < 0.0:
            raise ValueError("Expected target_entropy >= 0.0")

        if not isinstance(entropy_alpha, float):
            raise TypeError("Expected entropy_alpha to be a float object")
        if entropy_alpha < 0.0:
            raise ValueError("Expected entropy_alpha >= 0.0")

        if not isinstance(entropy_smoothl1_beta, float):
            raise TypeError(
                "Expected entropy_smoothl1_beta to be a float object"
            )
        if entropy_smoothl1_beta <= 0.0:
            raise ValueError("Expected entropy_smoothl1_beta > 0.0")

        self.coverage_target_tolerance = float(coverage_target_tolerance)
        self.coverage_smoothl1_beta = float(coverage_smoothl1_beta)
        self.coverage_alpha = float(coverage_alpha)

        self.target_entropy = float(target_entropy)
        self.entropy_alpha = float(entropy_alpha)
        self.entropy_smoothl1_beta = float(entropy_smoothl1_beta)

    def forward(
        self,
        tokenizer_mask: torch.Tensor,
        target_lengths: torch.Tensor
    ):
        if not isinstance(tokenizer_mask, torch.Tensor):
            raise TypeError("Expected tokenizer_mask to be a torch.Tensor")
        if tokenizer_mask.dim() != 3:
            raise ValueError(
                "Expected tokenizer_mask to be a 3D tensor of shape: [B, S, L]"
            )

        if not isinstance(target_lengths, torch.Tensor):
            raise TypeError(
                "Expected target_lengths to be a torch.Tensor or None"
            )
        if (
            target_lengths.dim() != 1 or
            target_lengths.shape[0] != tokenizer_mask.shape[0]
        ):
            raise ValueError(
                "Expected target_lengths to be a 1D tensor of shape: [B]"
            )
        if target_lengths.device != tokenizer_mask.device:
            raise ValueError(
                "Expected target_lengths and tokenizer_mask to be on the "
                "same device"
            )

        dtype, device = torch.float32, tokenizer_mask.device
        eps = torch.finfo(dtype).eps
        batch_size, seq_len, chunk_length = tokenizer_mask.shape

        tokenizer_mask = tokenizer_mask.to(dtype=dtype)

        # coverage loss
        coverage_seq_mask = (
            tokenizer_mask.detach().sum(dim=-1) > 0.0
        ).to(dtype=dtype)  # [B, S]
        valid_seq_counts = coverage_seq_mask.sum(dim=-1, dtype=dtype)  # [B]
        valid_batch_mask = (valid_seq_counts > 0.0).to(dtype=dtype)  # [B]

        strides = torch.sum(
            tokenizer_mask *
            torch.arange(
                start=1,
                end=chunk_length + 1,
                step=1,
                dtype=dtype,
                device=device,
                requires_grad=False
            ).view(1, 1, chunk_length),
            dim=-1,
            dtype=dtype
        )  # [B, S]

        T = target_lengths.to(dtype=dtype).clamp(min=1.0)  # [B]
        P = (strides * coverage_seq_mask).sum(dim=-1, dtype=dtype)  # [B]

        coverage_target_shortfall = T - P  # [B]

        coverage_distance = torch.nn.functional.relu(
            coverage_target_shortfall - (T * self.coverage_target_tolerance)
        )
        normalized_distance = coverage_distance / chunk_length  # [B]

        coverage_loss_per_seq = (
            torch.nn.functional.smooth_l1_loss(
                input=normalized_distance,
                target=torch.zeros_like(normalized_distance),
                beta=self.coverage_smoothl1_beta,
                reduction='none'
            ) /
            (valid_seq_counts + eps)
        )

        coverage_loss = (
            (coverage_loss_per_seq * valid_batch_mask).sum(dtype=dtype) /
            (valid_batch_mask.sum(dtype=dtype) + eps)
        ) * self.coverage_alpha

        # entropy loss per sequence
        valid_mask = tokenizer_mask * coverage_seq_mask.unsqueeze(-1)  # [B, S, L]

        stride_histogram = valid_mask.sum(dim=(0, 1), dtype=dtype)

        seq_stride_counts = valid_mask.sum(dim=1, dtype=dtype)  # [B, L]
        seq_valid_steps = valid_seq_counts.unsqueeze(-1) + eps  # [B, 1]

        seq_probs = seq_stride_counts / seq_valid_steps

        seq_marginal_entropy = -(
            seq_probs * torch.log(seq_probs + eps)
        ).sum(dim=-1, dtype=dtype)

        # shortfall penalty per sequence
        seq_entropy_shortfall = torch.nn.functional.relu(
            self.target_entropy - seq_marginal_entropy
        )

        seq_entropy_loss_flat = torch.nn.functional.smooth_l1_loss(
            input=seq_entropy_shortfall,
            target=torch.zeros_like(seq_entropy_shortfall),
            beta=self.entropy_smoothl1_beta,
            reduction='none'
        )

        entropy_loss = (
            (seq_entropy_loss_flat * valid_batch_mask).sum(dtype=dtype) /
            (valid_batch_mask.sum(dtype=dtype) + eps)
        ) * self.entropy_alpha

        # metrics
        seq_stride_mean = (
            P / (valid_seq_counts + eps)
        ).detach()  # [B]

        stride_diff_sq = (
            ((strides - seq_stride_mean.unsqueeze(-1)) ** 2) * coverage_seq_mask
        )
        seq_stride_variance = (
            stride_diff_sq.sum(dim=-1, dtype=dtype) / (valid_seq_counts + eps)
        )
        seq_stride_std = torch.sqrt(seq_stride_variance + eps).detach()  # [B]

        return (
            (coverage_loss, entropy_loss),
            coverage_target_shortfall.detach(),
            seq_stride_mean,
            seq_stride_std,
            stride_histogram.detach()
        )
