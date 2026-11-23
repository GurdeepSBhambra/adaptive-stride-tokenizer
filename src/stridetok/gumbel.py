import torch

from .rng import StatelessSpatialRandomNumberGenerator


class StatelessGumbelSoftmaxSTE(torch.nn.Module):
    def __init__(
        self,
        rng: StatelessSpatialRandomNumberGenerator | None=None,
        hard: bool=True
    ):
        super().__init__()

        if (
            rng is not None and
            not isinstance(rng, StatelessSpatialRandomNumberGenerator)
        ):
            raise TypeError(
                "Expected rng to be None or a "+
                "StatelessSpatialRandomNumberGenerator object"
            )

        if not isinstance(hard, bool):
            raise TypeError("Expected hard to be a bool object")

        self.rng = rng
        self.hard = hard

        self.MIN_TEMP = 0.001
        self.DEFAULT_TEMP = 0.1

    def forward(
        self,
        logits: torch.Tensor,
        global_seed: torch.Tensor | None=None,
        seq_pad_mask: torch.Tensor | None=None,
        precomputed_indices: torch.Tensor | None=None,
        indices_seed: torch.Tensor | None=None,
        temperature: torch.Tensor | None=None,
        noise_ratio: torch.Tensor | None=None
    ) -> tuple[torch.Tensor, torch.Tensor]:

        logits_device, logits_dtype = logits.device, logits.dtype
        mask, output, computed_indices = None, None, None

        # High precision typcasting for training only
        if self.training:
            if logits.dtype != torch.float32:
                logits = logits.to(dtype=torch.float32)
        else:
            if not self.hard and logits.dtype == torch.float16:
                logits = logits.to(dtype=torch.float32)

        # Handling sequence padding mask
        if seq_pad_mask is not None:
            if seq_pad_mask.dtype != torch.bool:
                raise TypeError("Expected seq_pad_mask to be a bool mask")

            if seq_pad_mask.shape != logits.shape[:seq_pad_mask.dim()]:
                raise ValueError(
                    f"Expected seq_pad_mask shape: {seq_pad_mask.shape} "
                     "to match with logits prefix shape: "
                    f"{logits.shape[:seq_pad_mask.dim()]}"
                )

            # follows the sdpa mask logic: True means valid token
            mask = seq_pad_mask.logical_not()

            if mask.dim() < logits.dim():
                mask = mask.unsqueeze(-1)

            softmax_mask = mask & mask.all(dim=-1, keepdim=True).logical_not()

            logits = logits.masked_fill(softmax_mask, float('-inf'))

        # Inference path
        if not self.training:
            if self.hard:
                index = logits.argmax(dim=-1, keepdim=True)
                output = torch.zeros_like(logits).scatter_(
                    dim=-1, index=index, value=1.0
                )
                computed_indices = index
            else:
                # Processing temperature
                if temperature is None:
                    temperature = torch.zeros(
                        size=(), dtype=logits_dtype, device=logits_device
                    ) + self.DEFAULT_TEMP

                temperature = (
                    temperature.clamp(min=self.MIN_TEMP).to(dtype=logits.dtype)
                )
                output = torch.nn.functional.softmax(logits/temperature, dim=-1)

            if mask is not None:
                output = output.masked_fill(mask, 0.0)

            return output.to(dtype=logits_dtype), computed_indices

        # Training path
        if self.rng is None:
            raise TypeError(
                "Expected rng to be a StatelessSpatialRandomNumberGenerator "
                "object as self.training = True"
            )

        # Processing temperature
        if temperature is None:
            temperature = torch.zeros(
                size=(), dtype=logits_dtype, device=logits_device
            ) + self.DEFAULT_TEMP

        # Generating uniform noise with random generator
        uniform_noise = self.rng.rand(
            shape=logits.shape,
            global_seed=global_seed,
            indices_seed=indices_seed,
            dtype=logits.dtype,
            device=logits.device
        )

        temperature = temperature.clamp(min=self.MIN_TEMP).to(dtype=logits.dtype)

        if noise_ratio is None:
            noise_ratio = 1.0
        else:
            noise_ratio = noise_ratio.to(dtype=logits.dtype).clamp(min=0.0, max=1.0)

        rng_eps = torch.finfo(self.rng.base_random_dtype).eps
        uniform_noise = torch.clamp(uniform_noise, min=rng_eps)
        gumbels = -torch.log(-torch.log1p(-uniform_noise)) * noise_ratio

        y_soft = torch.nn.functional.softmax(
            input=((logits + gumbels) / temperature),
            dim=-1
        )

        if mask is not None:
            y_soft = y_soft.masked_fill(mask, 0.0)

        if self.hard:
            index = None
            if precomputed_indices is not None:
                precomputed_indices_shape = precomputed_indices.shape

                if precomputed_indices.dtype!=torch.int64:
                    raise TypeError(
                        "Expected precomputed indices to be int64"
                    )
                if precomputed_indices.dim() != logits.dim():
                    raise ValueError(
                        "Expected precomputed_indices to be of same dimension "
                        "as logits"
                    )
                if precomputed_indices_shape[-1] != 1:
                    raise ValueError(
                        "Expected precomputed_indices to have 1 value in its "
                        "last dimension"
                    )
                if (
                    precomputed_indices_shape[:-1] !=
                    logits.shape[:precomputed_indices.dim()-1]
                ):
                    raise ValueError(
                        "Expected precomputed_indices shape: "
                        f"{precomputed_indices_shape}"
                        "to match with logits prefix shape: "
                        f"{logits.shape[:precomputed_indices.dim()-1]}"
                    )

                index = precomputed_indices
                computed_indices = y_soft.argmax(dim=-1, keepdim=True)
            else:
                index = y_soft.argmax(dim=-1, keepdim=True)
                computed_indices = index

            y_hard = torch.zeros_like(logits).scatter_(
                dim=-1, index=index, value=1.0
            )

            if mask is not None:
                y_hard = y_hard.masked_fill(mask, 0.0)

            output = y_soft + (y_hard - y_soft).detach()
        else:
            output = y_soft

        return output.to(dtype=logits_dtype), computed_indices
