import random
import spacy
from spacy.training import Example
from .data_loader import load_conll2003

def convert_to_spacy_format(dataset_split, label_list):
    """
    Convert HuggingFace dataset split to spaCy format
    """
    examples = []
    for example in dataset_split:
        tokens = example["tokens"]
        tags = example["ner_tags"]
        entities =[]
        start = 0
        for token, tag in zip(tokens, tags):
            label = label_list[tag]
            if label != "O":
                entities.append((start, start + len(token), label))
            start += len(token) + 1
        text = " ".join(tokens)
        examples.append((text, {"entities": entities}))
    return examples

def train_spacy_model(output_dir="outputs/spacy", n_iter=10):
    # 1. Load Dataset
    dataset = load_conll2003()
    label_list = dataset["train"].features["ner_tags"].feature.names

    # 2. Convert dataset
    train_split = dataset["train"].select(range(2000))
    train_data = convert_to_spacy_format(train_split, label_list)

    # 3. Initialize model
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")

    # 4. Add labels
    for _, annotations in train_data:
        for ent in annotations.get("entities"):
            ner.add_label(ent[2])

    # 5. Training loop
    optimizer = nlp.begin_training()

    for itn in range(n_iter):
        random.shuffle(train_data)
        losses = {}
        for text, annotations in train_data:
            doc = nlp.make_doc(text)
            example = Example.from_dict(doc, annotations)
            nlp.update([example], drop=0.35, losses=losses)
        print(f"Iteration {itn} Losses {losses}")

        # 6. Save model
    nlp.to_disk(output_dir)
    print(f"spaCy model saved to {output_dir}")


if __name__ == "__main__":
    train_spacy_model()