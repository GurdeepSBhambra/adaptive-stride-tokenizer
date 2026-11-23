import collections

from .utils import CharTokenizer, require_experiment_deps

require_experiment_deps("datasets")

import datasets
import torch


class StringInAHaystackDataset:
    def __init__(
        self,
        target_strings: list[str],
        chunk_length: int,
        padding_idx: int = 0
    ):
        if not isinstance(target_strings, list) or len(target_strings) == 0:
            raise ValueError("Expected target_strings to be a non-empty list of strings")

        self.target_strings = target_strings
        self.chunk_length = chunk_length
        self.tokenizer = CharTokenizer(padding_idx=padding_idx)

        self._check_target_strings()

        self._noise_vocab_idx = torch.tensor(
            [
                self.tokenizer.str_to_int[c]
                for c in self.tokenizer.VOCAB_WITHOUT_MARKERS
            ],
            dtype=torch.uint8
        )

        self.max_L = max(len(ts) for ts in self.target_strings)
        target_lengths = [len(ts) for ts in self.target_strings]

        self._padded_targets = self.tokenizer.tokenize_batch(
            texts=self.target_strings,
            seq_len=self.max_L,
            dtype=torch.uint8
        )
        self._target_lengths = torch.tensor(target_lengths, dtype=torch.uint8)

    def _check_target_strings(self):
        vocab = set(self.tokenizer.VOCAB_WITHOUT_MARKERS)
        for string in self.target_strings:
            if len(string) > self.chunk_length or len(string) == 0:
                raise ValueError(
                    f"Expected target strings lengths to be (0, {self.chunk_length}]"
                )

            for char in string:
                if char not in vocab:
                    raise ValueError(
                        f"Expected target strings to only have valid vocab "
                        f"without any markers. Found '{char}' char in string: "
                        f"'{string}'"
                    )

    @property
    def num_classes(self) -> int:
        return len(self.target_strings)

    def generate_dataset(
        self,
        batch_size: int,
        seq_len: int,
        seed: int = 7,
        device: str | torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len < self.max_L:
            raise ValueError(
                f"Expected seq_len >= max target length ({self.max_L})"
            )

        generator = torch.Generator(device='cpu' if device is None else device)
        generator.manual_seed(seed)

        noise_idx = self._noise_vocab_idx.to(device)

        rand_idx = torch.randint(
            0, len(noise_idx), (batch_size, seq_len),
            dtype=torch.int32, generator=generator, device=device
        )
        x = noise_idx[rand_idx]
        del rand_idx

        y = torch.randint(
            0, len(self.target_strings), (batch_size,),
            dtype=torch.long, generator=generator, device=device
        )
        lengths = self._target_lengths.to(device)[y]

        starts = torch.randint(
            0, seq_len - self.max_L + 1, (batch_size,),
            generator=generator, device=device
        )

        targets = self._padded_targets.to(device)[y]

        b_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, self.max_L)
        s_idx = starts.unsqueeze(1) + torch.arange(self.max_L, device=device)

        col_indices = torch.arange(self.max_L, device=device).unsqueeze(0)
        valid_mask = col_indices < lengths.unsqueeze(1)

        x[b_idx[valid_mask], s_idx[valid_mask]] = targets[valid_mask]

        return x, y


class AGNewsDataset:
    """
        @inproceedings{Zhang2015CharacterlevelCN,
            title={Character-level Convolutional Networks for Text Classification},
            author={Xiang Zhang and Junbo Jake Zhao and Yann LeCun},
            booktitle={NIPS},
            year={2015}
        }
    """
    def __init__(self, padding_idx: int = 0):
        self.tokenizer = CharTokenizer(padding_idx=padding_idx)

    @staticmethod
    def load_dataset():
        dataset = datasets.load_dataset(
            'fancyzhx/ag_news',
            streaming=False,
            keep_in_memory=True
        )
        return dataset

    @property
    def num_classes(self) -> int:
        dataset = self.load_dataset()
        return len(set(dataset['train']['label']))

    def text_lengths(self):
        dataset = self.load_dataset()
        return collections.Counter([len(t) for t in dataset['train']['text']])

    def load_tokenized_data(
        self,
        split: str = 'train',
        seq_len: int = 512,
        device: str | torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if split not in ('train', 'test'):
            raise ValueError("Expected split to be either 'train' or 'test'")

        dataset_dict = self.load_dataset()
        split_data = dataset_dict[split]

        texts = list(split_data['text'])
        labels = list(split_data['label'])

        X = self.tokenizer.tokenize_batch(
            texts=texts,
            seq_len=seq_len,
            dtype=torch.uint8,
            device=device
        )

        y = torch.tensor(
            labels,
            dtype=torch.int64,
            device=device
        )

        return X, y


class GenomicBenchmarksDataset:
    """
        @article{Gresova2023GenomicBenchmarks,
            title={Genomic Benchmarks: a collection of datasets for genomic sequence classification},
            author={Katarina Gre{\v{s}}ov{\'a} and Vlastimil Martinek and David {\v{C}}ech{\'a}k and Petr {\v{S}}ime{\v{c}}ek and Panagiotis Alexiou},
            journal={BMC Genomic Data},
            volume={24},
            number={1},
            pages={25},
            year={2023}
        }
    """
    AVAILABLE_DATASETS = {
        "coding_vs_intergenomic": (
            "katarinagresova/Genomic_Benchmarks_demo_coding_vs_intergenomic_seqs", 256
        ),
        "human_or_worm": (
            "katarinagresova/Genomic_Benchmarks_demo_human_or_worm", 256
        ),
        "human_nontata_promoters": (
            "katarinagresova/Genomic_Benchmarks_human_nontata_promoters", 256
        ),
        "human_enhancers_ensembl": (
            "katarinagresova/Genomic_Benchmarks_human_enhancers_ensembl", 384
        ),
        "human_ocr_ensembl": (
            "katarinagresova/Genomic_Benchmarks_human_ocr_ensembl", 384
        ),
        "human_ensembl_regulatory": (
            "katarinagresova/Genomic_Benchmarks_human_ensembl_regulatory", 512
        ),
        "human_enhancers_cohn": (
            "katarinagresova/Genomic_Benchmarks_human_enhancers_cohn", 512
        ),
        "drosophila_enhancers_stark": (
            "katarinagresova/Genomic_Benchmarks_drosophila_enhancers_stark", 2048
        ),
        "dummy_mouse_enhancers_ensembl": (
            "katarinagresova/Genomic_Benchmarks_dummy_mouse_enhancers_ensembl", 2048
        ),
    }

    def __init__(
        self,
        dataset_name: str = "katarinagresova/Genomic_Benchmarks_human_nontata_promoters",
        padding_idx: int = 0
    ):
        if dataset_name in self.AVAILABLE_DATASETS:
            dataset_name = self.AVAILABLE_DATASETS[dataset_name][0]
        self.dataset_name = dataset_name
        self.tokenizer = CharTokenizer(padding_idx=padding_idx)

    def load_dataset(self):
        dataset = datasets.load_dataset(
            self.dataset_name,
            streaming=False,
            keep_in_memory=True
        )
        return dataset

    @property
    def num_classes(self) -> int:
        dataset = self.load_dataset()
        return len(set(dataset['train']['label']))

    def text_lengths(self):
        dataset = self.load_dataset()
        return collections.Counter([len(s) for s in dataset['train']['seq']])

    def load_tokenized_data(
        self,
        split: str = 'train',
        seq_len: int = 256,
        device: str | torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if split not in ('train', 'test'):
            raise ValueError("Expected split to be either 'train' or 'test'")

        dataset_dict = self.load_dataset()
        split_data = dataset_dict[split]

        seqs = list(split_data['seq'])
        labels = list(split_data['label'])

        X = self.tokenizer.tokenize_batch(
            texts=seqs,
            seq_len=seq_len,
            dtype=torch.uint8,
            device=device
        )

        y = torch.tensor(
            labels,
            dtype=torch.int64,
            device=device
        )

        return X, y
