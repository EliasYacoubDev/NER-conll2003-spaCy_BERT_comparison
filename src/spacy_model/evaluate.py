import spacy
from spacy.training import Example
from .data_loader import load_conll2003
from .train import convert_to_spacy_format

def evaluate_spacy(model_path="outputs/spacy"):
    # 1. Load trained model
    nlp = spacy.load(model_path)

    # 2. Load dataset
    dataset = load_conll2003()
    label_list = dataset["validation"].features["ner_tags"].feature.names
    dev_split = dataset["validation"].select(range(500))  # subset for speed

    # 3. Convert dev set to spaCy format
    dev_data = convert_to_spacy_format(dev_split, label_list)

    # 4. Run evaluation
    scorer = nlp.evaluate([Example.from_dict(nlp.make_doc(text), ann) for text, ann in dev_data])

    print("Evaluation Results:")
    print(f"Precision: {scorer['ents_p']:.3f}")
    print(f"Recall:    {scorer['ents_r']:.3f}")
    print(f"F1 Score:  {scorer['ents_f']:.3f}")

if __name__ == "__main__":
    evaluate_spacy()