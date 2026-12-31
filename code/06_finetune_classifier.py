"""
06_finetune_classifier.py -- Fine-tune a pretrained Transformer encoder
(DistilBERT) to classify sentiment, with a plain PyTorch training loop.

The pretrained model already "understands" English from pre-training on
billions of words; fine-tuning just teaches a small new classification head
(and gently adjusts the rest) for our task. Here we use a toy dataset of 24
hand-written sentences so it runs in about a minute on CPU -- in real life
you'd use thousands of labelled examples (e.g. the IMDB or SST-2 datasets).

Requires:  pip install transformers
Run:
    python code/06_finetune_classifier.py
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

torch.manual_seed(0)

train = [
    ("I loved this movie, it was wonderful", 1),
    ("An absolute delight from start to finish", 1),
    ("Brilliant acting and a moving story", 1),
    ("One of the best films I have seen this year", 1),
    ("The food was delicious and the staff were friendly", 1),
    ("Great value, I would happily buy it again", 1),
    ("This book was a joy to read", 1),
    ("Fantastic experience, highly recommended", 1),
    ("The concert was amazing and the crowd was electric", 1),
    ("Super helpful support team, solved my issue fast", 1),
    ("Beautiful scenery and a relaxing holiday", 1),
    ("It works perfectly and setup was easy", 1),
    ("I hated this movie, it was boring", 0),
    ("A complete waste of time and money", 0),
    ("Terrible acting and a predictable plot", 0),
    ("One of the worst films I have ever seen", 0),
    ("The food was cold and the service was rude", 0),
    ("Poor quality, it broke after two days", 0),
    ("This book was dull and far too long", 0),
    ("Awful experience, I would not recommend it", 0),
    ("The concert was loud, late and disappointing", 0),
    ("Support never answered my emails", 0),
    ("The hotel was dirty and noisy", 0),
    ("It stopped working and setup was a nightmare", 0),
]
test = ["What a lovely, charming little film",
        "The battery died within an hour, very annoying",
        "Our waiter was kind and the dessert was excellent",
        "I regret buying this, total rubbish"]

name = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
# Loads the pretrained encoder + a NEW randomly initialised 2-class head.
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)


@torch.no_grad()
def predict(sentences):
    model.eval()
    enc = tok(sentences, padding=True, return_tensors="pt")
    return model(**enc).logits.softmax(-1)[:, 1]      # P(positive)


print("Before fine-tuning, P(positive):",
      [f"{p:.2f}" for p in predict(test).tolist()], "(the head is random)")

texts, labels = [t for t, _ in train], torch.tensor([y for _, y in train])
# Small learning rate: we only want to nudge the pretrained weights.
opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

for epoch in range(6):
    model.train()
    perm = torch.randperm(len(texts))
    total = 0.0
    for i in range(0, len(texts), 8):                    # mini-batches of 8
        idx = perm[i:i + 8]
        batch = tok([texts[j] for j in idx], padding=True, return_tensors="pt")
        out = model(**batch, labels=labels[idx])         # HF computes cross-entropy
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        total += out.loss.item()
    print(f"epoch {epoch}  loss {total / 3:.3f}")

print("\nAfter fine-tuning:")
for s, p in zip(test, predict(test).tolist()):
    print(f"  {p:.2f}  {'POSITIVE' if p > 0.5 else 'negative':8s}  {s}")
