from transformers import pipeline, AutoModelForTokenClassification, AutoTokenizer
from utils import get_bert_datasets

def evaluate_bert(model_path="outputs/bert", model_name="bert-base-cased"):
    # Load dataset (validation only)
    _, val_dataset, _, _ = get_bert_datasets(model_name)

    # Load fine-tuned model and tokenizer
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Grab label mapping
    id2label = model.config.id2label

    # Build NER pipeline
    nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

    # Example: first validation sentence
    text = " ".join(val_dataset[0]["tokens"])
    preds = nlp(text)

    # Map LABEL_x → human-readable names
    fixed_preds = []
    for pred in preds:
        entity = pred["entity_group"]
        if entity.startswith("LABEL_"):
            idx = int(entity.replace("LABEL_", ""))
            pred["entity_group"] = id2label.get(idx, entity)
        fixed_preds.append(pred)

    print("Example evaluation text:")
    print(text)
    print("Predictions:", fixed_preds)

if __name__ == "__main__":
    evaluate_bert()
