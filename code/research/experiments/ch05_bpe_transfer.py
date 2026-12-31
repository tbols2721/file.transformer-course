"""Run Chapter 5's toy corpus through the Chapter 14 implementation it cites."""
from rt1_common import load, main as cli
SOURCES = ['code/08_bpe_from_scratch.py']

def run(smoke=False):
    """Fixed corpus and tie order; vary only the number of learned merges."""
    m = load(SOURCES[0])
    rows = []
    for merges in (0, 3, 6):
        tok = m.BPETokenizer().train_from_counts(m.TOY_CORPUS, merges)
        for word in ('lowest', 'zoo'):
            ids = tok.encode(word)
            rows.append([merges, word, len(ids), ids.count(tok.unk_id), tok.decode(ids)])
        if merges == 6:
            assert tok.merges == m.TOY_EXPECTED_MERGES
            assert tok.encode_word('lowest') == ('low', 'est</w>')
    assert rows[-1][3] == 1
    return dict(columns=['merges', 'word', 'tokens_including_end_marker', 'unknown_tokens', 'decoded'], rows=rows)

def main(argv=None):
    return cli(run, '05', SOURCES, argv)
if __name__ == '__main__':
    main()
