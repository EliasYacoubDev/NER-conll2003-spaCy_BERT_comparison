from datasets import load_dataset
from transformers import AutoTokenizer

def get_bert_datasets(model_name="bert-base-cased", train_size=2000, val_size=500):
    dataset = load_dataset("conll2003", trust_remote_code=True)
    label_list = dataset["train"].features["ner_tags"].feature.names
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(
            examples["tokens"], truncation=True, is_split_into_words=True
        )
        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            labels.append(label_ids)
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
    train_split = dataset["train"].select(range(train_size))
    val_split = dataset["validation"].select(range(val_size))

    tokenized_train = train_split.map(tokenize_and_align_labels, batched=True)
    tokenized_val = val_split.map(tokenize_and_align_labels, batched=True)

    return tokenized_train, tokenized_val, label_list, tokenizer
