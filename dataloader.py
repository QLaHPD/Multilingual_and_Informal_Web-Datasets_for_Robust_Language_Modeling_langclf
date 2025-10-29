import os
import glob
import math  # Retained from original, useful for data loading schemes
from typing import Iterator, List, Tuple

import polars as pl
import torch
from torch.utils.data import IterableDataset, DataLoader  # DataLoader kept for context
from transformers import AutoTokenizer, PreTrainedTokenizerBase

__all__ = [
    "LanguageIterableDataset",
    "build_language_dataloader",  # Kept for context
]


class LanguageIterableDataset(IterableDataset):
    """Stream language-labeled text in perfectly balanced batches.

    Each batch contains an equal number of samples from every language.
    Each Parquet file contains a single column `text`.
    This version is optimized to use Polars for data manipulation internally.
    """

    def __init__(
            self,
            root_dir: str,
            tokenizer_name: str = "Qwen/Qwen3-4B",
            max_length: int = 512,
            batch_size: int = 70,
            shuffle: bool = True,
            seed: int = 42,
    ) -> None:
        super().__init__()
        self.root_dir = os.path.abspath(root_dir)

        # Discover language directories
        self.lang_dirs: List[str] = sorted(
            [d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))]
        )
        if not self.lang_dirs:
            raise ValueError(f"No language directories found under {self.root_dir}")
        self.num_langs = len(self.lang_dirs)

        # Batch size must be divisible by number of languages
        if batch_size % self.num_langs != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by number of languages ({self.num_langs})"
            )
        self.batch_size = batch_size
        self.samples_per_lang = batch_size // self.num_langs

        # Discover parts per language and ensure consistency
        self.parts_per_lang = self._discover_parts_per_language()
        if not self.parts_per_lang:
            raise ValueError("No parts discovered for any language.")
        self.num_parts = self.parts_per_lang[0]
        if not all(p == self.num_parts for p in self.parts_per_lang):
            raise ValueError("All languages must have the same number of parts")
        if self.num_parts == 0:
            raise ValueError("Zero parts found for languages. Dataset cannot be loaded.")

        # Determine rows per part by peeking at first file
        first_lang = self.lang_dirs[0]
        first_file = self._part_path(first_lang, 0)

        try:
            df_schema = pl.read_parquet_schema(first_file)
            if "text" not in df_schema:
                raise ValueError(f"Column 'text' not found in {first_file}. Schema: {df_schema}")
            self.rows_per_part = pl.read_parquet(first_file, columns=["text"]).height
        except Exception as e:
            raise ValueError(f"Could not read or get height from {first_file}: {e}")

        if self.rows_per_part == 0:
            raise ValueError(f"Parquet file {first_file} is empty. All part files must contain data.")

        # Compute how many balanced batches per part (drop remainder)
        self.batches_per_part = self.rows_per_part // self.samples_per_lang
        if self.batches_per_part == 0:
            raise ValueError(
                f"Not enough rows_per_part ({self.rows_per_part}) for samples_per_lang ({self.samples_per_lang})"
            )

        # Total batches per epoch
        self.batches_per_epoch = self.num_parts * self.batches_per_part

        # Mapping language to class ID
        self.lang2id = {lang: idx for idx, lang in enumerate(self.lang_dirs)}

        # Tokenizer setup
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            tokenizer_name,
            model_max_length=max_length,
            padding_side="right",
        )
        self.max_length = max_length

        self.shuffle = shuffle
        self._rng = torch.Generator().manual_seed(seed)  # Dataset master RNG

    def __len__(self) -> int:
        return self.batches_per_epoch

    def _part_path(self, lang: str, part_idx: int) -> str:
        path = os.path.join(self.root_dir, lang, f"{lang}_part{part_idx + 1}.parquet")
        return path

    def _discover_parts_per_language(self) -> List[int]:
        counts = []
        for lang in self.lang_dirs:
            glob_pattern = os.path.join(self.root_dir, lang, f"{lang}_part*.parquet")
            files = glob.glob(glob_pattern)
            counts.append(len(files))
        return counts

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()

        worker_epoch_seed = self._rng.initial_seed()
        if worker_info is not None:
            worker_epoch_seed += worker_info.id * (self.num_parts + 1) * (self.num_langs + 1)

        lang_shuffle_generators = {
            lang: torch.Generator().manual_seed(worker_epoch_seed + self.lang2id[lang] * 1000 + part_file_idx_offset)
            for part_file_idx_offset, lang in enumerate(self.lang_dirs)
        }

        part_order_shuffle_g = torch.Generator().manual_seed(worker_epoch_seed + 777)

        part_indices_to_iterate = list(range(self.num_parts))
        if self.shuffle:
            perm = torch.randperm(self.num_parts, generator=part_order_shuffle_g).tolist()
            part_indices_to_iterate = [part_indices_to_iterate[i] for i in perm]

        for part_file_idx in part_indices_to_iterate:
            dfs_for_part = []
            for lang_idx, lang in enumerate(self.lang_dirs):
                current_part_path = self._part_path(lang, part_file_idx)
                try:
                    df_lang = pl.read_parquet(current_part_path, columns=["text"])
                except Exception as e:
                    raise IOError(f"Error reading Parquet file {current_part_path}: {e}")

                if df_lang.height != self.rows_per_part:
                    raise ValueError(f"Inconsistent row count in {current_part_path}. "
                                     f"Expected {self.rows_per_part}, got {df_lang.height}. "
                                     "All part files must have the same number of rows.")

                df_lang = df_lang.with_columns(pl.lit(self.lang2id[lang]).alias("lang_id"))

                current_lang_shuffle_seed = worker_epoch_seed + self.lang2id[lang] * 1000 + part_file_idx
                lang_shuffle_generators[lang].manual_seed(current_lang_shuffle_seed)

                perm_indices = torch.randperm(
                    self.rows_per_part,
                    generator=lang_shuffle_generators[lang]
                ).tolist()

                df_lang_shuffled = df_lang[perm_indices]

                num_rows_to_use_from_part = self.batches_per_part * self.samples_per_lang
                df_lang_sliced = df_lang_shuffled.slice(0, num_rows_to_use_from_part)

                df_lang_with_batch_key = df_lang_sliced.with_columns(
                    (pl.int_range(0, pl.len()) // self.samples_per_lang).alias("batch_idx_in_part")
                )
                dfs_for_part.append(df_lang_with_batch_key)

            combined_df_for_part = pl.concat(dfs_for_part, how="vertical_relaxed")

            for batch_num_in_part in range(self.batches_per_part):
                current_batch_df = combined_df_for_part.filter(
                    pl.col("batch_idx_in_part") == batch_num_in_part
                )

                # Intra-batch shuffling has been removed as per request.
                # The order of samples within a batch will now be:
                # all samples_per_lang for lang0, then all for lang1, etc.
                # The specific samples are randomized if self.shuffle=True due to
                # the shuffle of df_lang rows earlier.

                # Sanity check (optional, but good for verification)
                if current_batch_df.height != self.batch_size:
                    raise AssertionError(
                        f"Internal error: Expected current_batch_df height to be {self.batch_size}, "
                        f"but got {current_batch_df.height} for part {part_file_idx}, batch_in_part {batch_num_in_part}."
                    )

                batch_texts = current_batch_df.get_column("text").to_list()
                batch_labels = current_batch_df.get_column("lang_id").to_list()

                tok = self.tokenizer(
                    batch_texts,
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                input_ids = tok["input_ids"]
                attention_mask = tok["attention_mask"]
                labels_tensor = torch.tensor(batch_labels, dtype=torch.long)

                yield input_ids, attention_mask, labels_tensor


def build_language_dataloader(
        root_dir: str,
        batch_size: int,
        max_length: int = 512,
        tokenizer_name: str = "Qwen/Qwen3-4B",
        shuffle: bool = True,
        seed: int = 42,
        num_workers: int = 0,
) -> DataLoader:
    dataset = LanguageIterableDataset(
        root_dir=root_dir,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=None, # Batching is handled by the dataset
        collate_fn=None, # Collation is handled by the dataset
        num_workers=num_workers,
        pin_memory=True,
    )


if __name__ == "__main__":
    import argparse
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description="Inspect and test language dataloader")
    parser.add_argument("data_root", type=str, help="Root path of dataset")
    parser.add_argument("--batch_size", type=int, default=70, help="Must be divisible by num_langs")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader workers")
    parser.add_argument("--no_shuffle", action="store_true", help="Disable shuffling")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"Building DataLoader with: data_root='{args.data_root}', batch_size={args.batch_size}, "
          f"max_len={args.max_len}, shuffle={not args.no_shuffle}, seed={args.seed}, num_workers={args.num_workers}")

    dl = build_language_dataloader(
        root_dir=args.data_root,
        batch_size=args.batch_size,
        max_length=args.max_len,
        shuffle=(not args.no_shuffle),
        seed=args.seed,
        num_workers=args.num_workers,
    )

    num_batches_to_load = len(dl.dataset) if hasattr(dl.dataset, "__len__") else -1 # IterableDataset might not have len
    if num_batches_to_load != -1:
        print(f"Iterating through {num_batches_to_load} batches...")
        iterator_wrapper = tqdm(enumerate(dl), total=num_batches_to_load, desc="Loading batches")
    else:
        print("Iterating through batches (length unknown for IterableDataset)...")
        iterator_wrapper = tqdm(enumerate(dl), desc="Loading batches")


    batch_count = 0
    try:
        for batch_idx, (input_ids, attention_mask, labels) in iterator_wrapper:
            if batch_idx == 0 and dl.dataset.batch_size > 0:
                print(
                    f"\nFirst batch shapes: input_ids={input_ids.shape}, attention_mask={attention_mask.shape}, labels={labels.shape}")
                if dl.dataset.num_langs > 0:
                    unique_labels, counts = torch.unique(labels, return_counts=True)
                    print(f"Label distribution in first batch: {dict(zip(unique_labels.tolist(), counts.tolist()))}")
                    expected_samples_per_lang = dl.dataset.samples_per_lang
                    if not all(c == expected_samples_per_lang for c in counts):
                        print(
                            f"WARNING: Label imbalance in first batch. Expected {expected_samples_per_lang} per lang. Got: {counts.tolist()}")
                    else:
                        print(f"Label distribution is balanced as expected ({expected_samples_per_lang} per lang).")
                    print(f"First ~{dl.dataset.samples_per_lang*2} labels: {labels[:dl.dataset.samples_per_lang*2].tolist()}")


            batch_count += 1
        print(f"\nSuccessfully iterated through all {batch_count} batches.")
        if num_batches_to_load != -1 and batch_count != num_batches_to_load:
            print(f"WARNING: Expected {num_batches_to_load} batches, but got {batch_count}.")

    except Exception as e:
        print(f"\nError during dataloading after {batch_count} batches: {e}")
        import traceback
        traceback.print_exc()