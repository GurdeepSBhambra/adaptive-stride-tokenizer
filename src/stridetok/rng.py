import torch
import math


class StatelessSpatialRandomNumberGenerator:
    """
        PCG Generator that outputs fp32 tensors for int32/int64 seeds

        This generator is based on the PCG family of random number generators
        by O'Neill, Melissa E.

        Paper: PCG: A Family of Simple Fast Space-Efficient Statistically Good
               Algorithms for Random Number Generation

        Website: pcg-random.org
    """
    def __init__(
        self,
        local_seed: int,
        seed_high_precision: bool = False
    ):
        if not isinstance(local_seed, int):
            raise TypeError("Expected local_seed to be an integer object")

        if not isinstance(seed_high_precision, bool):
            raise TypeError("Expected seed_high_precision to be a bool object")

        # Variables
        self.seed_high_precision = seed_high_precision
        self.local_seed = self._int_safe_val(local_seed)

        self.seed_dtype = (
            torch.int64 if self.seed_high_precision else torch.int32
        )
        self.base_random_dtype = torch.float32

        # Constants
        self.INT_MAX = self._int_safe_val(
            (1 << 63) - 1 if self.seed_high_precision else (1 << 31) - 1
        )

        self.SCRAMBLE_PRIME_1 = self._int_safe_val(
            0xBF58476D1CE4E5B9 if self.seed_high_precision else 0x7FEB352D
        )

        self.SCRAMBLE_PRIME_2 = self._int_safe_val(
            0x94D049BB133111EB if self.seed_high_precision else 0x85EBCA6B
        )

        self.SHIFT_1 = self._int_safe_val(30 if self.seed_high_precision else 16)
        self.SHIFT_2 = self._int_safe_val(27 if self.seed_high_precision else 13)
        self.SHIFT_3 = self._int_safe_val(31 if self.seed_high_precision else 16)

        INT_BIT_WIDTH = 64 if self.seed_high_precision else 32
        self.MASK_1 = self._int_safe_val(
            (1 << (INT_BIT_WIDTH - self.SHIFT_1)) - 1
        )
        self.MASK_2 = self._int_safe_val(
            (1 << (INT_BIT_WIDTH - self.SHIFT_2)) - 1
        )
        self.MASK_3 = self._int_safe_val(
            (1 << (INT_BIT_WIDTH - self.SHIFT_3)) - 1
        )

        self.PCG_STATE_MULTIPLIER = self._int_safe_val(
            0x5851F42D4C957F2D if self.seed_high_precision else 747796405
        )

        self.LOCAL_SEED_OFFSET = self._int_safe_val(7)
        self.RAND_OFFSET = self._int_safe_val(0)
        self.RANDN_OFFSET_1 = self._int_safe_val(0x3F1A)
        self.RANDN_OFFSET_2 = self._int_safe_val(0x7B2C)

        int_min = torch.iinfo(self.seed_dtype).min
        int_max = torch.iinfo(self.seed_dtype).max

        if not int_min <= self.local_seed <= int_max:
            raise ValueError(
                "Expected local seed to be within min max range of seed dtype: "
                f"{self.seed_dtype}"
            )

    def _int_safe_val(self, val: int) -> int:
        if not isinstance(val, int):
            raise TypeError("Expected val to be an integer")

        safe_val = None

        if not self.seed_high_precision:
            val = val & 0xFFFFFFFF
            safe_val = val - (1 << 32) if val > 0x7FFFFFFF else val
        else:
            val = val & 0xFFFFFFFFFFFFFFFF
            safe_val = val - (1 << 64) if val > 0x7FFFFFFFFFFFFFFF else val

        return safe_val

    def create_generator(
        self,
        change_local_seed: int = 1
    ) -> "StatelessSpatialRandomNumberGenerator":

        if not isinstance(change_local_seed, int):
            raise TypeError("Expected change_local_seed to be an int")

        return StatelessSpatialRandomNumberGenerator(
            local_seed=self.local_seed + change_local_seed,
            seed_high_precision=self.seed_high_precision,
        )

    def _hash_1d_tensor(
        self,
        tensor: torch.Tensor,
        offset: int
    ) -> torch.Tensor:
        """
            Hashes a 1D tensor of any length into a single
            order-sensitive scalar (0D tensor)
        """

        if tensor.numel() == 0:
            return torch.full(
                size=(),
                fill_value=offset,
                dtype=self.seed_dtype,
                device=tensor.device
            )

        idx = torch.arange(
            start=1,
            end=tensor.numel() + 1,
            step=1,
            dtype=self.seed_dtype,
            device=tensor.device
        )

        mixed = (tensor ^ offset) * self.SCRAMBLE_PRIME_2
        mixed = mixed ^ ((mixed >> self.SHIFT_2) & self.MASK_2)

        mixed = mixed * idx
        reduced = mixed.sum(dtype=mixed.dtype)

        reduced = reduced ^ ((reduced >> self.SHIFT_1) & self.MASK_1)
        reduced = reduced * self.SCRAMBLE_PRIME_1

        reduced = reduced ^ ((reduced >> self.SHIFT_2) & self.MASK_2)
        reduced = reduced * self.SCRAMBLE_PRIME_2

        reduced = reduced ^ ((reduced >> self.SHIFT_3) & self.MASK_3)

        return reduced

    def _generate_uint_base(
        self,
        shape: tuple[int] | list[int],
        global_seed: torch.Tensor,
        indices_seed: torch.Tensor | None,
        offset: int,
        device: str | torch.device | None
    ):
        if not isinstance(shape, (tuple, list)):
            raise TypeError("Expected shape to be a tuple or list object")

        if not isinstance(global_seed, torch.Tensor):
            raise TypeError("Expected global_seed to be a torch.Tensor object")

        if not isinstance(indices_seed, (torch.Tensor, type(None))):
            raise TypeError(
                "Expected indices_seed to be a torch.Tensor object or None"
            )

        if not isinstance(offset, int):
            raise TypeError("Expected offset to be int object")

        if not isinstance(device, (str, torch.device, type(None))):
            raise TypeError(
                "Expected device to be a string or torch.device object or None"
            )
        
        device = torch.device(device if device is not None else 'cpu')

        if len(shape) == 0:
            raise ValueError("Expected shape to not be empty iterable object")

        if any(((val <= 0) or (not isinstance(val, int)) for val in shape)):
            raise ValueError("Expected shape values to be integers and > 0")

        if math.prod(shape) > self.INT_MAX:
            if not self.seed_high_precision:
                raise ValueError(
                    "Expected shape to not exceed int32 range, "
                    "set seed_high_precision=True"
                )
            else:
                raise ValueError("Expected shape to not exceed int64 range")

        if global_seed.dim() != 1:
            raise ValueError(f"Expected global_seed to be a 1D tensor")

        if global_seed.dtype != self.seed_dtype:
            raise ValueError(
                f"Expected global_seed to have generator seed dtype: "
                f"{self.seed_dtype}"
            )

        if global_seed.device != device:
            raise ValueError(
                f"Expected global_seed device: {global_seed.device} "
                f"to be same as generator device: {device}"
            )

        g_seed = self._hash_1d_tensor(tensor=global_seed, offset=offset)
        l_seed = self._hash_1d_tensor(
            tensor=torch.full(
                size=(1,),
                fill_value=self.local_seed,
                dtype=self.seed_dtype,
                device=device
            ),
            offset=self.LOCAL_SEED_OFFSET
        )

        if indices_seed is None:
            anchors = torch.zeros((1, 1), dtype=self.seed_dtype, device=device)
            d_rest = math.prod(shape)
        else:
            if indices_seed.dtype != self.seed_dtype:
                raise ValueError(
                    f"Expected indices_seed to have generator seed dtype: "
                    f"{self.seed_dtype}"
                )

            if indices_seed.device != device:
                raise ValueError(
                    f"Expected indices_seed device: {indices_seed.device} "
                    f"to be same as generator device: {device}"
                )

            idx_rank = indices_seed.dim()

            if tuple(indices_seed.shape) != shape[:idx_rank]:
                raise ValueError(
                    f"Expected indices_seed {indices_seed.shape} to match "+
                    f"prefix shape: {shape}"
                )

            d_rest = math.prod(shape[idx_rank:]) if len(shape) > idx_rank else 1
            anchors = indices_seed.reshape(-1, 1)

        dim_coords = torch.arange(
            start=0,
            end=d_rest,
            step=1,
            dtype=self.seed_dtype,
            device=device
        ).view(1, -1)

        coords = (anchors * d_rest) + dim_coords

        # ============
        # PCG ENGINE #
        # ============

        state = g_seed ^ l_seed ^ offset

        h_coords = (coords ^ state) * self.SCRAMBLE_PRIME_1
        h_coords = h_coords ^ ((h_coords >> self.SHIFT_1) & self.MASK_1)

        h_coords = h_coords * self.SCRAMBLE_PRIME_2
        h_coords = h_coords ^ ((h_coords >> self.SHIFT_2) & self.MASK_2)

        h_coords = h_coords * self.SCRAMBLE_PRIME_1
        h_coords = h_coords ^ ((h_coords >> self.SHIFT_3) & self.MASK_3)

        inc = (h_coords << 1) | 1

        # Advance LCG to mix temporal and spatial seeds
        state = state * self.PCG_STATE_MULTIPLIER + inc

        out_32 = None
        if self.seed_high_precision:
            # PCG-XSH-RR (64-bit state -> 32-bit random)
            rotation = (state >> 59) & 0x1F
            shifted_18 = (state >> 18) & 0x3FFFFFFFFFFF
            xorshifted = ((state ^ shifted_18) >> 27) & 0xFFFFFFFF

            right_part = xorshifted >> rotation
            left_shift = (32 - rotation) & 31
            left_part = (xorshifted << left_shift) & 0xFFFFFFFF

            out_32 = right_part | left_part
        else:
            # PCG-RXS-M-XS (32-bit state -> 32-bit random)
            shift_amount = ((state >> 28) & 0xF) + 4
            mask = (1 << (32 - shift_amount)) - 1
            masked_shifted_state = (state >> shift_amount) & mask

            word = (masked_shifted_state ^ state) * 277803737
            masked_shifted_word = (word >> 22) & 0x3FF
            out_32 = masked_shifted_word ^ word

        return out_32.reshape(shape)

    def _generate_base(
        self,
        shape: tuple[int] | list[int],
        global_seed: torch.Tensor,
        indices_seed: torch.Tensor | None,
        offset: int,
        device: str | torch.device | None
    ):
        uint32_noise = self._generate_uint_base(
            shape=shape,
            global_seed=global_seed,
            indices_seed=indices_seed,
            offset=offset,
            device=device
        )

        # Cast to float32
        FP32_PRECISION_MAX = (1 << 24)
        h = uint32_noise & (FP32_PRECISION_MAX - 1)
        noise = h.to(dtype=self.base_random_dtype) / float(FP32_PRECISION_MAX)

        return noise

    def _check_dtype(self, dtype: torch.dtype | None) -> None:
        if dtype == self.base_random_dtype:
            return

        if dtype is None:
            default_dtype = torch.get_default_dtype()
            if default_dtype != self.base_random_dtype:
                raise TypeError(
                    f"Expected default dtype: {default_dtype} "
                    f"to match generator dtype: {self.base_random_dtype}. "
                    "Default dtype is considered when dtype is None"
                )

            return

        raise ValueError(
            f"Expected dtype to be torch.dtype object or None. "
            f"Expected input tensor dtype: {repr(dtype)} "
            "to match with random generator's dtype: "
            f"{repr(self.base_random_dtype)}"
        )

    def rand(
        self,
        shape: tuple[int] | list[int],
        global_seed: torch.Tensor,
        indices_seed: torch.Tensor | None = None,
        dtype: torch.dtype | None=None,
        device: str | torch.device | None = None
    ) -> torch.Tensor:

        self._check_dtype(dtype=dtype)

        out = self._generate_base(
            shape=shape,
            global_seed=global_seed,
            indices_seed=indices_seed,
            offset=self.RAND_OFFSET,
            device=device
        )

        return out

    def randn(
        self,
        shape: tuple[int] | list[int],
        global_seed: torch.Tensor,
        indices_seed: torch.Tensor | None=None,
        dtype: torch.dtype | None=None,
        device: str | torch.device | None=None
    ) -> torch.Tensor:

        self._check_dtype(dtype=dtype)

        u1 = self._generate_base(
            shape=shape,
            global_seed=global_seed,
            indices_seed=indices_seed,
            offset=self.RANDN_OFFSET_1,
            device=device
        )
        u2 = self._generate_base(
            shape=shape,
            global_seed=global_seed,
            indices_seed=indices_seed,
            offset=self.RANDN_OFFSET_2,
            device=device
        )

        u1 = 1.0 - u1
        mag = torch.sqrt(-2.0 * torch.log(u1))
        out = mag * torch.cos(6.283185307179586 * u2) # 2 * pi * u2

        return out
