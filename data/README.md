# CoNLL-2003 Dataset

This project uses the **CoNLL-2003 Named Entity Recognition (NER) dataset**, a widely used benchmark for training and evaluating entity extraction models.

## Dataset Overview
- **Source**: Shared Task of CoNLL-2003 Conference
- **Access**: Available via [HuggingFace Datasets](https://huggingface.co/datasets/conll2003)
- **Entities**:
  - `PER` → Person
  - `LOC` → Location
  - `ORG` → Organization
  - `MISC` → Miscellaneous entities

## Splits
- **Train**: ~14,000 sentences  
- **Validation**: ~3,200 sentences  
- **Test**: ~3,400 sentences

Each entry contains:
```json
{
  "tokens": ["EU", "rejects", "German", "call", "to", "boycott", "British", "lamb", "."],
  "ner_tags": [3, 0, 3, 0, 0, 0, 3, 3, 0]
}