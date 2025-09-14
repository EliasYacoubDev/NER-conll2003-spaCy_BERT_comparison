import spacy

def test_inference(model_path="outputs/spacy"):
    # 1. Load the saved spaCy model
    nlp = spacy.load(model_path)

    # 2. Provide a custom sentence
    text = "Apple is opening a new office in Berlin in 2025."
    doc = nlp(text)

    # 3. Print entities
    print("Text:", text)
    for ent in doc.ents:
        print(ent.text, ent.label_)

if __name__ == "__main__":
    test_inference()