from transformers import pipeline

def test_inference(model_path="outputs/bert", model_name="bert-base-cased"):
    nlp = pipeline("ner", model=model_path, tokenizer=model_name, aggregation_strategy="simple")
    text = "Apple is opening a new office in Berlin in 2025."
    preds = nlp(text)
    print("Text:", text)
    for ent in preds:
        print(ent["word"], ent["entity_group"], f"({ent['score']:.2f})")

if __name__ == "__main__":
    test_inference()
