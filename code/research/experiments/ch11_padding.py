"""Run the chapter's predict() unchanged on a tiny offline encoder fixture."""
import torch
from rt2_common import definitions, finish
SOURCES = ['06_finetune_classifier.py']


class TokenizerFixture:
    """Fixed word IDs, right padding; deliberately not a pretrained tokenizer."""
    def __init__(self, masked=True):
        self.masked = masked

    def __call__(self, sentences, padding=True, return_tensors='pt'):
        vocab = {'good': 2, 'film': 3, 'a': 4, 'much': 5, 'longer': 6, 'review': 7}
        tokens = [[1] + [vocab[w] for w in s.split()] for s in sentences]
        ids = torch.zeros(len(tokens), max(map(len, tokens)), dtype=torch.long)  # (B,T)
        for i, seq in enumerate(tokens):
            ids[i, :len(seq)] = torch.tensor(seq)
        mask = (ids != 0).long() if self.masked else torch.ones_like(ids)  # (B,T)
        return dict(input_ids=ids, attention_mask=mask)


def run(smoke=False):
    """Paired padding interventions on three seeded, untrained small DistilBERTs."""
    from transformers import DistilBertConfig, DistilBertForSequenceClassification
    rows = []
    for seed in ([0] if smoke else [0, 1, 2]):
        torch.manual_seed(seed)
        model = DistilBertForSequenceClassification(DistilBertConfig(vocab_size=8, max_position_embeddings=32,
                    n_layers=2, n_heads=2, dim=16, hidden_dim=32, dropout=0, attention_dropout=0,
                    seq_classif_dropout=0, num_labels=2)).double().eval()
        def predict(masked):
            return definitions(SOURCES[0], ['predict'], dict(torch=torch, model=model, tok=TokenizerFixture(masked))).predict
        solo = float(predict(True)(['good film'])[0])
        batch = ['good film', 'a much longer film review']
        masked = float(predict(True)(batch)[0])
        unmasked = float(predict(False)(batch)[0])
        rows.append(dict(seed=seed, solo_p=solo, masked_delta=abs(masked-solo), unmasked_delta=abs(unmasked-solo)))
        assert abs(masked-solo) < 1e-12
        assert abs(unmasked-solo) > 1e-10  # positive control: test is sensitive to padding
    return rows


def main(argv=None):
    return finish(11, run, SOURCES, argv)

if __name__ == '__main__':
    main()
