import numpy as np

from src.embeddings import embed_dense

SAME_MEANING = [
    (
        "How does QLoRA make it possible to finetune a 65B model on a single GPU?",
        "How can a 65B model be finetuned on one GPU using QLoRA?",
    ),
    (
        "What are the two pre-training tasks used by BERT?",
        "Which two unsupervised tasks is BERT pre-trained on?",
    ),
    (
        "Why does the Transformer scale attention scores by 1/sqrt(d_k)?",
        "What is the reason for dividing dot products by sqrt(d_k) in Transformer attention?",
    ),
    (
        "What is the difference between RAG-Sequence and RAG-Token?",
        "How do RAG-Sequence and RAG-Token differ?",
    ),
    (
        "How does DPR build in-batch negatives?",
        "How are in-batch negatives constructed in DPR training?",
    ),
]

DIFFERENT_MEANING = [
    ("How many layers does BERT-base have?", "How many layers does BERT-large have?"),
    (
        "What rank values were compared in the LoRA experiments?",
        "What is the LoRA scaling factor alpha?",
    ),
    (
        "How does RAG-Sequence marginalize over documents?",
        "How does RAG-Token marginalize over documents?",
    ),
    (
        "What is the corruption rate in T5's span corruption?",
        "What is the mean span length in T5's span corruption?",
    ),
    ("How does QLoRA reduce memory?", "How does FlashAttention reduce memory?"),
]


def similarity(a: str, b: str) -> float:
    va, vb = np.array(embed_dense(a)), np.array(embed_dense(b))
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


if __name__ == "__main__":
    for name, pairs in (("SAME", SAME_MEANING), ("DIFFERENT", DIFFERENT_MEANING)):
        print(f"\n{name} meaning")
        for a, b in pairs:
            print(f"{similarity(a, b):.3f} | {a[:45]} / {b[:45]}")
