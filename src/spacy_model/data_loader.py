from datasets import load_dataset

def load_conll2003():
    """
    Load CoNLL-2003 dataset from HuggingFace
    Returns:Dataset dictionary with train, validation, and test splits
    """
    dataset = load_dataset("conll2003", trust_remote_code=True)
    return dataset
