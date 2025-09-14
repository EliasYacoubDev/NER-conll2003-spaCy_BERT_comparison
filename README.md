# Named Entity Recognition on CoNLL2003  
*A comparison of spaCy and BERT-based approaches*

---

## Project Overview  
This project applies **Named Entity Recognition (NER)** on the [CoNLL2003 dataset](https://www.clips.uantwerpen.be/conll2003/ner/).  
We compare two different approaches:  

- **spaCy baseline** → a lightweight NER pipeline trained from scratch.  
- **BERT fine-tuning** → a Transformer-based model (`bert-base-cased`) fine-tuned on the same dataset split for a fair comparison.  

The goal is to highlight the trade-offs between a **rule-efficient traditional NLP pipeline** and a **state-of-the-art Transformer model**.

---

## Repository Structure  

NER_CONLL2003/
│── data/ # raw / cached dataset
│── outputs/ # trained models (spaCy + BERT)
│ ├── BERT/
│ └── spacy/
│
│── src/
│ ├── bert_model/ # HuggingFace BERT pipeline
│ │ ├── train.py # fine-tuning script
│ │ ├── evaluate.py # validation evaluation
│ │ ├── inference.py # test on custom sentences
│ │ └── utils.py # dataset preprocessing
│ │
│ └── spacy_model/ # spaCy baseline
│ ├── train.py
│ ├── evaluate.py
│ ├── inference.py
│ ├── data_loader.py
│ └── init.py
│
│── requirements.txt # dependencies
│── README.md # project documentation

---

## Installation  

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/NER_CONLL2003.git
   cd NER_CONLL2003
Install dependencies:

pip install -r requirements.txt
## Usage
🔹 Train spaCy Model
python -m src.spacy_model.train

🔹 Evaluate spaCy Model
python -m src.spacy_model.evaluate

🔹 Inference with spaCy
python -m src.spacy_model.inference

🔹 Train BERT Model
python -m src.bert_model.train

🔹 Evaluate BERT Model
python -m src.bert_model.evaluate

🔹 Inference with BERT
python -m src.bert_model.inference

## Results
Model	Precision	Recall	F1 Score
spaCy	0.841	0.827	0.834
BERT	0.894	0.928	0.911

BERT clearly outperforms spaCy, showing the power of contextual embeddings and Transformer architecture.

### Example Predictions
Input:
Apple is opening a new office in Berlin in 2025.
spaCy Output:
Apple → B-PER
Berlin → B-LOC
BERT Output:
Apple → ORG (0.96)
Berlin → LOC (1.00)

## Tech Stack
spaCy

HuggingFace Transformers

PyTorch

Datasets (HuggingFace)

seqeval for NER metrics

## Key Takeaways
spaCy is fast and lightweight, useful for smaller projects.

BERT requires more compute but delivers significantly higher accuracy.

With the same amount of training data, BERT consistently outperforms traditional pipelines.