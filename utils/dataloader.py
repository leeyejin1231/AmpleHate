import pandas as pd
import torch
from utils import NERProcessor
from torch.utils.data import Dataset, DataLoader
import random
import numpy as np
from tqdm import tqdm
import json
import os
from functools import partial

class CustomNERDataset(Dataset):
    def __init__(self, csv_file, tokenizer, ner_tagger=None, use_ner=True):
        self.csv_file = csv_file
        if ".tsv" in csv_file:
            self.data = pd.read_csv(csv_file, delimiter="\t")
        else:
            self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.processor = NERProcessor(tokenizer, ner_tagger, use_ner)
        if use_ner and ner_tagger is not None:
            self.tag_all(csv_file)

    def text_column(self):
        if "dyna" in self.csv_file:
            return "text"
        return "post"

    def tag_all(self, csv_file):
        """Run the NER tagger over every text once, before training. The answers are kept in <csv_file>.ner.json,
        so later runs on the same file (other seeds, other lambdas) skip the tagger entirely."""
        cache_path = f"{csv_file}.ner.json"
        cache = self.processor.entity_cache
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                cache.update(json.load(f))
        texts = [t for t in self.data[self.text_column()].astype(str).unique() if t not in cache]
        if texts:
            print(f"---NER tagging {len(texts)} texts---")
            for text in tqdm(texts):
                cache[text] = self.processor.ner_tagger.extract_named_entities(text)
            with open(cache_path, "w") as f:
                json.dump(cache, f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        if "ihc" in self.csv_file:
            class2int = {'not_hate':0 ,'implicit_hate': 1}
            text, label = row["post"], class2int[row["class"]]
        elif "sbic" in self.csv_file:
            class2int = {'not_offensive':0 ,'offensive': 1}
            text, label = row["post"], class2int[row["offensiveLABEL"]]
        elif "dyna" in self.csv_file:
            class2int = {'nothate':0 ,'hate': 1}
            text, label = row["text"], class2int[row["label"]]
        else:
            text, label = row["post"], row["label"]

        token_ids, head_token_idx, attention_mask = self.processor.tokenize_and_encode(text)
        token_ids = torch.tensor(token_ids, dtype=torch.long)
        head_token_idx = torch.tensor(head_token_idx, dtype=torch.long)
        label = torch.tensor(label, dtype=torch.long)   
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

        return {
            "input_ids": token_ids,
            "head_token_idx": head_token_idx,
            "label": label,
            "attention_mask": attention_mask
        }

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pad_stack(seqs, value):
    max_len = max(len(s) for s in seqs)
    return torch.stack([torch.cat([s, torch.full((max_len - len(s),), value, dtype=torch.long)]) for s in seqs])


def collate_fn(batch, pad_token_id=0):
    # Pad every sequence to the longest in the batch. Padding is masked, so the outputs equal those with
    # padding to 512, and the encoder runs over the batch's longest sequence instead of 512 positions.
    input_ids = pad_stack([item["input_ids"] for item in batch], pad_token_id)
    attention_mask = pad_stack([item["attention_mask"] for item in batch], 0)
    head_token_idx = pad_stack([item["head_token_idx"] for item in batch], 0)
    labels = torch.stack([item["label"] for item in batch])

    return {
        "input_ids": input_ids,
        "head_token_idx": head_token_idx,
        "labels": labels,
        "attention_mask": attention_mask
    }

def get_dataloader(csv_file, tokenizer, ner_tagger, use_ner, batch_size=16, shuffle=True, seed=42):
    set_seed(seed)
    print("---Start dataload---")
    g = torch.Generator()   
    g.manual_seed(seed)
    dataset = CustomNERDataset(csv_file, tokenizer, ner_tagger, use_ner)
    collate = partial(collate_fn, pad_token_id=tokenizer.pad_token_id or 0)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)
    print("---End dataload---")
    return dataloader

def ner_coverage_statistics(dataset):
    total = len(dataset)
    ner_applied = 0
    for i in tqdm(range(total)):
        item = dataset[i]
        if not (len(item["head_token_idx"]) == 1 and item["head_token_idx"][0].item() == 0):
            ner_applied += 1
    print(f"NER tagging applied: {ner_applied}/{total} ({ner_applied/total*100:.2f}%)")
