# Primary-source conventions for the chosen sequence cells

<span id="primary-reading" data-nn14-reading-body="primary"></span>

The complete primary-reading record below preserves the checked historical conventions and access limitations. Read it beside the [chapter](../14_sequence_networks_and_temporal_gradients.md) and [gated guide](GATED_GUIDE.md). These are stated modern local graphs, not paper benchmark reproductions. The [literal JSON](PRIMARY_READING.json) remains byte-identical.

```json
{
  "attribution": "Historical summaries use short paraphrases. Local derivations/fixtures are educational mathematical work; no paper benchmark/task replication claimed.",
  "checked_date": "2026-10-05",
  "method": "Primary web source reading only; no numerical reproduction",
  "schema": "nn14-primary-variants-v1",
  "sources": [
    {
      "checked": "PDF printed pages182-184, Figure2: prior hidden activations copied into context",
      "chosen_difference": "Row-vector tanh cell and full unrolled reverse are explicitly our declared graph, not the paper experimental activation/learning protocol",
      "primary_index": "https://jeffelman.ucsd.edu/research/publications/",
      "title": "Elman, Finding Structure in Time (1990)",
      "url": "https://cogsci.ucsd.edu/~rik/courses/readings/elman90-fsit.pdf"
    },
    {
      "checked": "Primary PDF abstract and constant-error/input/output-gate discussion; original selected truncated learning algorithm distinguished",
      "chosen_difference": "Modern separate forget/input/output sigmoid gates, tanh candidate/readout, no peepholes/coupling/projection/dropout; our equations get full BPTT, not original algorithm reproduction",
      "title": "Hochreiter and Schmidhuber, Long Short-Term Memory (1997)",
      "url": "https://www.bioinf.jku.at/publications/older/2604.pdf"
    },
    {
      "access_limits": "IDSIA PDF fetched but automatic extracted text corrupt; direct DOI open and author linked PDF returned internal errors. Do not claim automated full-paper equation verification.",
      "author_index": "https://prof.bht-berlin.de/gers/publikationen",
      "checked": "Primary publisher search record/abstract and author bibliography establish adaptive forget-gate attribution",
      "manuscript": "https://sferics.idsia.ch/pub/juergen/FgGates-NC.pdf",
      "title": "Gers, Schmidhuber and Cummins, Learning to Forget (2000)",
      "url": "https://doi.org/10.1162/089976600300015015"
    },
    {
      "checked": "Section2.3, equations5-8, printed page1726: original update gate retains old state; reset acts before recurrent multiplication",
      "chosen_difference": "Row-vector transposition, explicit biases, tanh candidate; write gate z=1-z_Cho=sigmoid(-q_Cho), including all corresponding weight/bias sign changes. Reset-after is a different cell, not interchangeable.",
      "title": "Cho et al., Learning Phrase Representations using RNN Encoder-Decoder (2014)",
      "url": "https://aclanthology.org/D14-1179.pdf"
    }
  ]
}
```
