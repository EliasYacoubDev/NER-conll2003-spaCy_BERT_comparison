import numpy as np
from transformers import(
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from seqeval.metrics import classification_report
from .utils import get_bert_datasets

def train_bert(output_dir="outputs/bert", model_name="bert-base-cased"):
    train_dataset, val_dataset, label_list, tokenizer = get_bert_datasets(model_name)
    num_labels = len(label_list)

    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

    args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_strategy="epoch",
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)
        true_labels = [
            [label_list[l] for l in label if l != -100] for label in labels
        ]
        true_preds = [
            [label_list[p] for (p, l) in zip(pred, label) if l != -100]
            for pred, label in zip(predictions, labels)
        ]
        report = classification_report(true_labels, true_preds, output_dict=True)
        return {
            "precision": report["micro avg"]["precision"],
            "recall": report["micro avg"]["recall"],
            "f1": report["micro avg"]["f1-score"],
        }

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    print(f"BERT model saved to {output_dir}")

if __name__ == "__main__":
    train_bert()