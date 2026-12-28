from transformers import pipeline
import torch

class NERTagger:
    def __init__(self, model_name="dbmdz/bert-large-cased-finetuned-conll03-english"):
        device = torch.device('cuda')
        self.ner_pipeline = pipeline("ner", model=model_name, aggregation_strategy="simple", device=device)

    def extract_named_entities(self, text):
        entities = self.ner_pipeline(text)
        target_entities = []

        for entity in entities:
            if entity["entity_group"] in ["ORG", "NORP", "GPE", "LOC", "EVENT"]:
                target_entities.append(entity["word"])

        return target_entities


class NERProcessor:
    def __init__(self, tokenizer, ner_tagger=None, use_ner=True, entity_cache=None):
        self.tokenizer = tokenizer
        self.ner_tagger = ner_tagger
        self.use_ner = use_ner
        # text -> entities. The tagger is deterministic, so each text is tagged once instead of once per epoch.
        self.entity_cache = entity_cache if entity_cache is not None else {}

    def extract_head_tokens(self, text):
        if not self.use_ner:
            return []
        if text not in self.entity_cache:
            self.entity_cache[text] = self.ner_tagger.extract_named_entities(text)
        return self.entity_cache[text]

    def tokenize_and_encode(self, text):
        head_tokens = self.extract_head_tokens(text)
        tokens = self.tokenizer.tokenize(text)
        # no padding here: the collate function pads each batch to its longest sequence
        encoding = self.tokenizer(text, truncation=True, max_length=512)
        token_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        head_token_idx = []
        for ht in head_tokens:
            try:
                idx = tokens.index(ht) + 1  # [CLS] = 0
                head_token_idx.append(idx)
            except ValueError:
                continue  

        if not head_token_idx:
            head_token_idx = [0]

        return token_ids, head_token_idx, attention_mask
