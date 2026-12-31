# PhD research 2: The craft of doctoral research

> **Level:** 301–401. PhD research course, Part 2 of 5. Assumes [the Day 0 primer](00_primer_phd_research.md), [Part 1](00_phd_research_1_what_a_phd_is.md) and [Chapter 47](47_how_research_works.md); [Chapter 48](48_research_taste.md), [Chapter 52](52_your_research_project.md) and [Chapter 64](64_ai_research_as_science.md) are linked by section, not repeated.
> **Goal:** Do the recurring work of a doctoral researcher: turn taste into a thesis-scale question, master a literature with a map you can rebuild, write a proposal that can be wrong, keep a notebook that survives four years, structure your weeks, take and give critique (including disagreeing with an advisor), credit collaborators by a documented standard, stay inside the documented definitions of research misconduct and human-subjects research, and plan the dissertation as a written artefact.
> **Code:** [lit_map.py](../code/research/phd/lit_map.py) (`build`, `experiment`, `check`), [test_phd_2.py](../code/research/phd/test_phd_2.py), templates [research_proposal.md](../code/research/phd/templates/research_proposal.md), [literature_review.md](../code/research/phd/templates/literature_review.md), [weekly_advisor_meeting.md](../code/research/phd/templates/weekly_advisor_meeting.md). Shared notes: [code/research/phd/README.md](../code/research/phd/README.md).
> **Time:** about 6 hours of reading and exercises, plus the ongoing practices in §P2.5–§P2.7, which are weekly habits rather than a one-off task (my estimate).

---

Part 1 described what a PhD is. This part is about what a doctoral researcher does between the milestones: several hundred ordinary weeks of choosing problems, reading, planning, running, recording, asking for criticism, collaborating and writing. The craft is the set of habits that make those weeks add up to a contribution.

Nothing here requires enrolment; Part 4 builds a self-directed programme on these practices. Where one depends on an institution (an ethics board, a committee), this part says what the institution does, so you can decide how to replace it.

Labels, as everywhere in this program: **[run here]** marks a command executed on the x86 laptop with `.venv/bin/python` and its real pasted output; **[from docs]** marks a claim taken from a page that was fetched, with its URL; **(unverified)** marks something that could not be checked; **(my view)** and **(my estimate)** mark the author's judgement. No GPU is used. Your own work goes to `work/phd/`; the author's reference artefacts are in `runs/research/reference/phd/part2/` (local/historical artifact omitted).

### 🧠 Think: the question behind this chapter

A literature review starts with a question that sounds clerical and is not: how is this body of work organized? This part tests it on a corpus you already own. The reference snapshot of 2026-10-06 has 157 explainers in `paper/explainers/`, filed into nine topic folders plus the Transformer paper on its own; the earlier 114-explainer snapshot had eight topic folders. Ten Karpathy essay explainers were added later, so a current rerun uses a different corpus hash. Each explainer also links to other explainers. That gives two different ways to group the papers without reading them: by the **words** they use, and by the **links** between them.

Before running anything in §P2.2, predict which grouping will agree better with the curated folders. Agreement will be measured with the **adjusted Rand index** (ARI): 1 means two groupings put every pair of papers together or apart identically, 0 means no more agreement than random labels of the same sizes would give, and negative values mean less than chance. ARI is defined precisely in the 🔬 Do block.

Prediction: ____ (write it in your log before continuing). Write: words or links, and a rough ARI for each (for example "links 0.3, words 0.5").

## P2.1 Finding a problem: from taste to a thesis-scale question

For choosing a problem and working through uncertainty, read [Alon](../paper/explainers/alon_choose_scientific_problem_2009.md), [Schwartz](../paper/explainers/schwartz_stupidity_2008.md), [Hamming](../paper/explainers/hamming_you_and_your_research_1986.md).

> **Mental model**
>
> ```text
> observation ─▶ candidate questions ─▶ research-question test ─▶ one project
>                                                                    │
>                                  thesis question ◀── 3–5 linked projects
> ```
>
> **Model:** A thesis question is a question large enough to need several projects and narrow enough that each project can fail informatively.
> **Misconception replaced:** A PhD starts with one big idea that you then execute for four years.
> **Do now:** Write the question your last finished experiment was really asking, one level more general than the experiment itself.

**What actually happens, step by step.** Chapter 48 teaches how to generate and rank questions ([§48.1](48_research_taste.md#481-taste-is-a-portfolio-of-bets), [§48.4](48_research_taste.md#484-the-question-funnel-generate-broadly-commit-narrowly)) and Chapter 52 what "original" means at your scale ([§52.1](52_your_research_project.md#521-what-original-means-at-your-scale)). A doctoral problem adds one requirement those chapters do not: the question must sustain years of work. In practice that means a question with a family of sub-questions, each of which can be answered by one project and published on its own. You rarely find it on day one. You find it by running two or three small projects and noticing what they have in common.

### What "important" means in practice

**[from docs]** Richard Hamming's talk "You and Your Research" (Bell Communications Research Colloquium Seminar, 7 March 1986; [transcript](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html)) describes asking colleagues "What are the important problems of your field?" and then pressing them on why they were not working on those problems. He also limits the word "important": "We didn't work on (1) time travel, (2) teleportation, and (3) antigravity. They are not important problems because we do not have an attack." An **attack** is a concrete first move: an experiment, a derivation or a measurement that you can start this month.

**[from docs]** Andrej Karpathy's "A Survival Guide to a PhD" (7 September 2016; [post](http://karpathy.github.io/2016/09/07/phd/)) applies the same rule to choosing PhD problems. He quotes Hamming's own next sentence from the talk: "It's not the consequence that makes a problem important, it is that you have a reasonable attack." Karpathy lists "a fertile ground" among a good problem's properties, because "during your PhD you will dive deeply into one area", and reports that "my entire thesis is based on work I did in the last 1.5 years of my PhD". That is one person's account, not a statistic about PhDs.

Put together, a thesis-scale problem has three properties: other people care about the answer, you have an attack, and the answer opens further questions you could also attack.

### The research-question test

Use these five tests on every candidate. A question that fails one is not dead; it needs rewriting.

| Test | The question passes when… | Fails like this | Repaired like this |
|---|---|---|---|
| Answerable | a stated observation could settle it | "Can small models reason?" | "Does a 1M-parameter GPT solve held-out 3-digit additions above 90% after 10K updates?" |
| Consequential | someone's decision changes with the answer | "What happens if I change the seed?" | "Do short screens choose the same learning rate as long runs? (decides how the capstone is tuned)" |
| Scoped | the regime is named | "Does LoRA rank matter?" | "…at a fixed adapter budget, in this model family, on this task" |
| Falsifiable | a result could make you abandon the hypothesis | "Representations get richer" | "Probe accuracy for X rises by ≥ 5 points between layers 2 and 4" ([§47.3](47_how_research_works.md#473-hypotheses-that-can-lose)) |
| Feasible for you | the attack fits your compute, data, skills and calendar | "Pre-train a 7B model to test a schedule" | "Test the schedule on 1M–30M models and state the scale boundary" |

### From one project to a thesis question

The difference between a project question and a thesis question is a level of generality, not a level of ambition. Here is the progression for a line of work this program already started.

| Level | Question | Evidence it would need |
|---|---|---|
| Experiment (Chapter 47) | Does peak learning rate 0.003 beat 0.001 for this GPT after 120 updates? | Six paired runs |
| Follow-up (Chapter 64) | How much do paired seeds disagree about that comparison? | Three fresh paired seeds |
| Project (this part's worked proposal, §P2.3) | Does a 120-update screen choose the same peak rate as a 480-update run? | Paired runs at two horizons |
| Thesis question | When do cheap proxy runs select the same training recipe as the expensive run, and how can you tell in advance? | 3–5 projects: horizon, model size, data size, which hyperparameters transfer, a predictor of transfer |

The thesis question was not visible at the experiment level. It became visible when the second and third questions turned out to share a structure: a cheap measurement standing in for an expensive one. That is the usual route (my view). If you notice that every project you finish suggests the same next question, write that question down; it may be your thesis question.

A thesis question still needs the literature check of §P2.2 before you invest; the explainer library is only a curated subset of the field. And it can be wrong usefully: "proxies transfer in no regime I can test" is a contribution only if each project was designed so a negative result is informative ([§64.7](64_ai_research_as_science.md#647-negative-results-failure-and-honesty)).

### Problem portfolios over four years

A common pattern (my view, consistent with Chapter 48's portfolio framing) is one main line plus one cheaper side project at a time: the side project protects you if the main line stalls. The opposite failure is five side projects and no line. Count active projects monthly in the log; above three, close one with a written stopping note ([§47.7](47_how_research_works.md#477-negative-results-stop-the-claim-before-it-consumes-the-project)).

## P2.2 Literature mastery: search, maps and the hundred-paper year

> **Mental model**
>
> ```text
> question ─▶ search log ─▶ screened set ─▶ map (clusters, hubs, orphans)
>                                              │
>       living review ◀── structured records ◀─┘   (re-run monthly)
> ```
>
> **Model:** Literature mastery is a maintained map plus structured records, not a pile of PDFs you remember reading.
> **Misconception replaced:** You master a literature by reading everything once, carefully.
> **Do now:** Run `lit_map.py build` and open the cluster table before reading another paper.

**What actually happens, step by step.** You search with logged queries, screen what you find, record each kept paper in a fixed format, and build a map that shows how the kept papers relate. Then you keep the map current: every month, new searches, new rows, a dated update log. Chapter 52 covers the search tools and the adversarial attitude ([§52.4](52_your_research_project.md#524-do-the-literature-review-as-an-adversarial-search)); Chapter 47 covers how to read one paper in three passes ([§47.2](47_how_research_works.md#472-a-paper-is-an-argument-with-a-navigation-system)). This section adds the scale: hundreds of papers, kept organized for years.

### Systematic search, borrowed from the systematic review

A **systematic review** is a literature review whose search and selection are specified in advance and reported, so another person could repeat them. Medicine standardized how such reviews report their selection. **[from docs]** The PRISMA 2020 flow diagram ([page](https://www.prisma-statement.org/prisma-2020-flow-diagram)) "depicts the flow of information through the different phases of a systematic review" — identification, screening and inclusion — and asks authors to report the records identified, the records removed before screening, the records screened and excluded, the reports assessed for eligibility, and the studies finally included.

An ML thesis rarely needs a formal systematic review, but it needs the habit: every search has a date, a tool, an exact query, a count screened and a count kept — the `## Search log` table in the [literature-review template](../code/research/phd/templates/literature_review.md). "I found no paper testing X" means something only if a reader can see where you looked.

Two standard moves extend a search beyond keywords. **Backward snowballing** follows a paper's reference list to older work. **Forward snowballing** follows "cited by" links to newer work that builds on or disputes it. Chapter 52's tool table says which services support each. Use both: backward snowballing finds the foundations, forward snowballing finds whoever already did your project.

### The corpus you already own

Before searching the world, map what you have. The explainer library is the program's curated literature: one structured explainer per paper, each with a header naming the paper, its year, its arXiv id (where it has one) and its folder, and a body that links to related explainers.

**[run here]**

```bash
ls paper/explainers/*.md | wc -l
ls paper/explainers/_index_*.md | wc -l
```

```text
166
9
```

The 2026-10-06 snapshot contains 157 explainers and 9 reading paths. The archived 114-explainer run is discussed in 📓 Act below; later additions change the corpus hash and may change your results. **[run here]** On the 2026-12-08 checkout the two commands print `176` and `9`: 167 explainers, the snapshot's 157 plus the ten Karpathy essays.

An important definition before the map: an **edge** A → B in this map means "A's explainer links to B's explainer (or to B's PDF in the library)". It does **not** mean "paper A cites paper B". The explainers were written for this tutorial, and their "Why it matters and what came after" sections link forward in time as well as backward. A real reference list can only point backward. The script labels each edge by the years of the two papers so you can see the difference.

### Build the map

[`lit_map.py`](../code/research/phd/lit_map.py) parses every explainer, extracts its header fields and links, builds keyword vectors, clusters them, and writes four files. The parser and the clustering are ordinary code you can read in one sitting: header regular expressions, a TF-IDF matrix, and k-means.

Two terms. **TF-IDF** (term frequency × inverse document frequency) weights a word in one document by how often it appears there and down-weights words that appear in many documents, so a word like "attention", present in most explainers, is dropped entirely (the script ignores words found in more than half the documents) while "quantization" stays distinctive. **k-means** splits the documents into k groups by repeatedly assigning each document to its nearest group centre and moving the centre to its members' mean; here "nearest" is cosine similarity, and the result depends on the random starting centres, which is why the seed is fixed and later varied.

**[run here]** Build your own map; the reference below is the 157-explainer snapshot of 2026-10-06 (hash `6d25dd781f4e9120`).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/lit_map.py build
```

The outputs in `work/phd/` are `lit_map.json` (nodes, edges, clusters and corpus hash), `lit_map.md` (readable tables), `lit_map.dot` (Graphviz source) and `lit_map.png`. Compare your hash with the 157-explainer reference (local/historical artifact omitted) before comparing measurements.

157-explainer reference link graph, grouped by library folder. (local/historical artifact omitted)

### Read the map like a reviewer

Six claims from the **157-explainer run, 2026-10-06**, each traceable to `lit_map.md`:

1. **Hubs.** The Transformer explainer has 17 incoming links; GPT-3 and FlashAttention have 10 each. These are starting points for backward snowballing, but also reflect the tutorial's focus.
2. **Orphans.** Seven explainers receive no links: the platonic representation hypothesis, sparse upcycling, deep double descent, Nielsen's effective research, the Open Science Collaboration's reproducibility study, Whisper and Shannon's printed English. An orphan suggests a missing connection to investigate, not an unimportant paper.
3. **Direction.** Of 497 edges, 207 point backward, 205 forward and 85 within the same year. These curated relatedness links are not citations; dates alone also cannot establish whether a later paper appears in a revised reference list.
4. **Folder boundaries.** Only 95 of the 497 links cross folders. Agreement with folders may therefore reflect how the explainers were authored, not an independently discovered organization of the field.
5. **Keyword clusters reveal more than one structure.** At k = 8, clusters 3 and 6 have research-craft majority shares of 0.92 and 0.96; cluster 1's activation/initialization vocabulary crosses folders (its largest folder share is 0.27). Eight clusters are fewer than the nine topic folders, so this run cannot assign one cluster to every topic folder.
6. **Reading budget.** The snapshot contains 149,305 words and 1,596 stated reading minutes. This is an overview budget reported by the explainers, not a measured time to master the papers.

The fifth observation raises the Think question directly: are the folders the "true" topics and the keyword clusters noise, or are the clusters seeing structure the folders hide? That is the experiment. Its link signal uses a method called spectral clustering, which needs a little graph vocabulary first.

### A graph primer: from links to groups

> **Mental model**
>
> ```text
> links ─▶ adjacency A ─▶ degrees D ─▶ Laplacian L = D − A ─▶ normalize ─▶ smallest eigenvectors ─▶ k-means
>                                                               "which papers can share a value without
>                                                                many links disagreeing?"
> ```
>
> **Model:** Spectral clustering finds groups of papers that link to each other much more than to the rest, by finding the smoothest ways to assign one number to every paper.
> **Misconception replaced:** Spectral clustering is a black box that "discovers topics".
> **Do now:** Type the six-paper snippet below and check one entry of the normalized Laplacian by hand.

"Which literatures does my question sit in?" becomes, for a link map, "which groups of papers are more connected to each other than to the rest?" This primer answers that question on six papers you can check by hand, then shows what `lit_map.py` does with the same steps on all 157.

**A graph and its adjacency matrix.** A **graph** is a set of **nodes** (here, explainers) and **edges** (here, links). The map's edges have a direction (A links to B), but the clustering ignores it: an **undirected** edge between A and B exists if either links to the other. The six explainers below come from the 157-explainer reference map, with every link between them kept. LLaMA, Llama 2 and Mistral 7B link to each other; so do FlashAttention 1, 2 and 3; and one link, Mistral 7B → FlashAttention, joins the two groups. That joining edge is a **bridge**. The 11 directed links among the six become 7 undirected edges, because LLaMA and Llama 2 link both ways, and so on.

The **adjacency matrix** $A$ writes the graph as a table: $A_{ij} = 1$ if nodes $i$ and $j$ share an edge, else 0. It is symmetric because the edges are undirected. **[run here]** (excerpt; the full output is below)

```bash
OMP_NUM_THREADS=4 .venv/bin/python runs/research/reference/phd/part2/graph_primer/graph_primer.py
```

```text
A (adjacency, undirected):
            LLaMA  Llama2 Mistral     FA1     FA2     FA3
    LLaMA       0       1       1       0       0       0
   Llama2       1       0       1       0       0       0
  Mistral       1       1       0       1       0       0
      FA1       0       0       1       0       1       1
      FA2       0       0       0       1       0       1
      FA3       0       0       0       1       1       0
degree d: [2, 2, 3, 3, 2, 2]  total volume: 14
```

![Left: the six explainers as a graph, two triangles joined by the dashed Mistral–FA1 bridge. Right: each paper's entry in the Fiedler vector; the three language-model papers are positive, the three FlashAttention papers negative.](figures/phd/part2_graph_primer.png)

**Degree.** The **degree** $d_i$ of node $i$ is its number of edges, the row sum of $A$: Mistral and FA1 have degree 3 (two inside their triangle plus the bridge); the other four have degree 2. $D$ is the diagonal matrix with the degrees on the diagonal. The sum of all degrees, 14, is twice the number of edges; the sum of degrees inside a group is called the group's **volume**.

**The Laplacian.** The **graph Laplacian** is $L = D - A$: degrees on the diagonal, −1 for each edge, 0 elsewhere. Every row sums to $d_i - d_i = 0$, so multiplying $L$ by the all-ones vector $\mathbf{1}$ gives zero: $L\mathbf{1} = 0$, which makes 0 an eigenvalue with eigenvector $\mathbf{1}$ (an **eigenvector** $v$ of a matrix $M$ satisfies $Mv = \lambda v$ for a number $\lambda$, its **eigenvalue**; [Chapter 17 §17.5](17_linear_algebra_deeper.md#175-eigenvalues-and-eigenvectors-briefly) covers them). No eigenvalue can be smaller, because for any vector $x$,

$$x^\top L x = \sum_{\text{edges } (i,j)} (x_i - x_j)^2 \;\ge\; 0 .$$

Read $x$ as a number assigned to each paper. The sum charges $(x_i - x_j)^2$ for every edge whose two papers got different numbers. A constant $x$ costs nothing: that is the zero eigenvalue. The interesting question is the cheapest assignment that is *not* constant. If $x$ must change somewhere, the cheapest place to change it is across as few edges as possible, here the single bridge.

**The normalized Laplacian, which `lit_map.py` uses.** High-degree hubs would dominate the plain sum, so the code scales each edge by $1/\sqrt{d_i d_j}$, the degrees at its two ends. It uses the symmetric **normalized Laplacian**

$$L_\text{sym} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} A D^{-1/2}, \qquad (L_\text{sym})_{ij} = -\frac{1}{\sqrt{d_i d_j}} \text{ for an edge}, \quad (L_\text{sym})_{ii} = 1 .$$

Check one entry by hand: the LLaMA–Mistral edge joins degrees 2 and 3, so the entry is $-1/\sqrt{6} = -0.408$ (the full output prints the whole matrix). The quadratic form of $L_\text{sym}$ is $x^\top L_\text{sym} x = \sum_{\text{edges}} (x_i/\sqrt{d_i} - x_j/\sqrt{d_j})^2$. One difference from $L$: the zero eigenvector of $L_\text{sym}$ is not $\mathbf{1}$ but $D^{1/2}\mathbf{1}$, the vector of $\sqrt{d_i}$, because $L_\text{sym} D^{1/2}\mathbf{1} = D^{-1/2} L \mathbf{1} = 0$. The script prints both facts: `L @ ones` is all zeros, and the first eigenvector of $L_\text{sym}$ divided by $\sqrt{d}$ is constant.

```text
L @ ones: [0, 0, 0, 0, 0, 0]
...
eigenvalues of L_sym: [-0.000  0.205  1.167  1.500  1.500  1.629]
u1:           [0.378 0.378 0.463 0.463 0.378 0.378]
u1 / sqrt(d): [0.267 0.267 0.267 0.267 0.267 0.267]  (constant: u1 is proportional to sqrt(d))
```

(`-0.000` is a floating-point zero, about 1e-16 below zero here; on another machine it can print as `0.000`.)

**The Fiedler vector.** The eigenvector with the second-smallest eigenvalue is the **Fiedler vector**, $u_2$. Among unit-length vectors that are not just a rescaled degree vector (formally, orthogonal to $u_1$), it has the smallest quadratic form, so it is the smoothest non-trivial assignment of numbers to papers. Split the graph by its signs. Type this and run it **[run here]**; it is saved as `snippet.py` (local/historical artifact omitted):

```python
import numpy as np

names = ["LLaMA", "Llama2", "Mistral", "FA1", "FA2", "FA3"]
A = np.array([[0, 1, 1, 0, 0, 0],
              [1, 0, 1, 0, 0, 0],
              [1, 1, 0, 1, 0, 0],
              [0, 0, 1, 0, 1, 1],
              [0, 0, 0, 1, 0, 1],
              [0, 0, 0, 1, 1, 0]])                 # (6, 6) adjacency, symmetric
d = A.sum(axis=1)                                   # (6,) degrees
L = np.diag(d) - A                                  # (6, 6) Laplacian L = D - A
print("d =", d, "  L @ ones =", L @ np.ones(6))
Lsym = np.eye(6) - A / np.sqrt(np.outer(d, d))      # (6, 6) D^-1/2 L D^-1/2
vals, vecs = np.linalg.eigh(Lsym)                   # eigenvalues ascending; columns = eigenvectors
u2 = vecs[:, 1] * np.sign(vecs[0, 1])               # (6,) Fiedler vector, sign fixed so LLaMA is +
print("eigenvalues:", vals.round(3))
print("u2:", u2.round(3))
for i, j in zip(*np.triu(A).nonzero()):             # each edge's share of the eigenvalue 0.205
    print(f"  {names[i]}-{names[j]}: {(u2[i] / np.sqrt(d[i]) - u2[j] / np.sqrt(d[j])) ** 2:.3f}")
print("u2 > 0:", [n for n, v in zip(names, u2) if v > 0], " u2 < 0:", [n for n, v in zip(names, u2) if v < 0])
```

```text
d = [2 2 3 3 2 2]   L @ ones = [0. 0. 0. 0. 0. 0.]
eigenvalues: [-0.     0.205  1.167  1.5    1.5    1.629]
u2: [ 0.445  0.445  0.322 -0.322 -0.445 -0.445]
  LLaMA-Llama2: 0.000
  LLaMA-Mistral: 0.017
  Llama2-Mistral: 0.017
  Mistral-FA1: 0.138
  FA1-FA2: 0.017
  FA1-FA3: 0.017
  FA2-FA3: 0.000
u2 > 0: ['LLaMA', 'Llama2', 'Mistral']  u2 < 0: ['FA1', 'FA2', 'FA3']
```

The signs recover the two groups. The per-edge lines show why: the seven shares add up to the eigenvalue 0.205 (up to rounding), and the bridge alone pays 0.138 of it. The vector changes sign exactly once, across the one edge it cannot avoid. Mistral and FA1, the bridge's ends, sit closer to zero (±0.322) than their triangle partners (±0.445): they are the least certain members of their groups. Which group gets the plus sign is arbitrary; an eigenvector times −1 is still an eigenvector, which is why the snippet fixes the sign.

**Why this is the right question: cuts.** Splitting a graph into a set $S$ and the rest $\bar S$ removes the edges between them; their number is the **cut**. A good literature boundary has a small cut. Minimizing the cut alone fails, because it is usually cheapest to slice off one weakly linked paper: in the real map one explainer has a single link, so a cut of 1 isolates it (the real map also has pieces with no links between them at all, a cut of 0, discussed below). Two standard objectives divide by the size of each side, so lopsided splits are expensive: **RatioCut** $= \text{cut}/|S| + \text{cut}/|\bar S|$ uses node counts, and **normalized cut (Ncut)** $= \text{cut}/\text{vol}(S) + \text{cut}/\text{vol}(\bar S)$ uses volumes (sums of degrees). Finding the exact minimum Ncut means searching over every split, which is infeasible for large graphs. Spectral clustering is the **relaxation**: let each paper's label be any real number instead of "in" or "out", and the best relaxed labels are the smallest eigenvectors — of $L$ for RatioCut, of the normalized Laplacian for Ncut — after which you round them back to groups (by sign for two groups, by k-means for $k$). The relaxed answer is not guaranteed to be the best split (Shi and Malik introduced normalized cuts for image segmentation in 2000, and von Luxburg's 2007 tutorial derives both relaxations; neither was fetched for this part, so those attributions are (unverified)). On six papers, the script can check every split:

```text
Cuts (cut, sizes, volumes, RatioCut, Ncut):
  by sign of u2         cut 1  sizes (3, 3)  vol (7, 7)  RatioCut 0.6667  Ncut 0.2857
  FA3 alone             cut 2  sizes (1, 5)  vol (2, 12)  RatioCut 2.4000  Ncut 1.1667
  Mistral alone         cut 3  sizes (1, 5)  vol (3, 11)  RatioCut 3.6000  Ncut 1.2727
  LLaMA+Llama2 | rest   cut 2  sizes (2, 4)  vol (4, 10)  RatioCut 1.5000  Ncut 0.7000
brute force over all 31 two-way splits: min Ncut 0.2857 at {LLaMA, Llama2, Mistral}
```

Here the eigenvector's split and the best of all 31 splits coincide. Scored against the library folders with the Do block's metrics, the split gets the top score on both:

```text
split by sign vs folders: ARI 1.0000, purity 1.0000
```

**What `lit_map.py` does with the 157 explainers.** Read `spectral_labels` in [`lit_map.py`](../code/research/phd/lit_map.py); it is fourteen lines. It (1) builds the symmetric 0/1 matrix $A$ from the directed links, dropping direction and counting a two-way link once (no edge weights); (2) computes degrees, replacing a degree of 0 by 1 so the division is defined; (3) forms $L_\text{sym} = I - D^{-1/2} A D^{-1/2}$, the matrix taught above; (4) takes the $k$ eigenvectors with the smallest eigenvalues, where $k$ is the same `--k` as the number of clusters (8 by default), the trivial ones included; (5) rescales each paper's row of those $k$ numbers to unit length; and (6) runs the same seeded spherical k-means used for the keywords on those rows. Step (6) is why the link ARI varies with the seed in the Do table. On the toy graph, with $k = 2$, it recovers the two triangles at every seed, and on the full map it reproduces the Do block's first three link ARIs. **[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python runs/research/reference/phd/part2/graph_primer/graph_primer.py --real
```

```text
lit_map.spectral_labels(k=2) on the toy, seeds 0-9:
  seed 0 labels: [1, 1, 1, 0, 0, 0]  ARI vs folders, all seeds: [1.0]
...
Real map (hash 6d25dd781f4e9120): 157 explainers, 497 directed links, 340 undirected edges
degree: min 1, median 4, max 17; degree-0 nodes 0, degree-1 nodes 1
connected components (sizes): [4, 39, 114]
  smallest: alon_choose_scientific_problem_2009, hamming_you_and_your_research_1986, nielsen_effective_research_2004, schwartz_stupidity_2008
10 smallest eigenvalues of L_sym: [-0.000  0.000  0.000  0.012  0.049  0.081  0.098  0.103  0.117  0.128]
lit_map.spectral_labels(k=8), seeds 0-2, ARI vs folders: [0.5945, 0.4458, 0.5697]
09_research_craft explainers outside the largest component: 42/42
seeds 0-9 where the 39-explainer component's clusters hold nothing else: 9/10
```

The real graph is not one connected piece. A **connected component** is a set of nodes reachable from each other by edges and from nothing else. The map has three: 114 explainers, 39 research-craft explainers, and four essays on choosing and doing research (Alon, Hamming, Nielsen, Schwartz) that link only to each other. A graph has one zero eigenvalue per component, hence the three zeros, so three of the eight eigenvectors only say which component a paper is in. All 42 research-craft explainers sit outside the 114-explainer component, so that shelf is separated before any eigenvector does real work. In 9 of the 10 seeds, the clusters holding the 39-explainer component contain no other explainer: the link signal gets that folder almost for free. Keep it in mind for the Do block's analysis question (1).

**What it does not do.**

- *It ignores what a link means.* Mistral's explainer links FlashAttention as a contrast ("reduces attention memory traffic through a different mechanism"), not as a building block, yet that edge counts the same as LLaMA → Llama 2. Direction and time (backward, forward) are dropped too.
- *It depends on $k$.* $k$ sets both the number of eigenvectors and the number of clusters, and nothing in the code chooses it. A common heuristic looks for a jump in the sorted eigenvalues (the "eigengap"); after the three zeros above, the values rise in small steps with no single clear jump (my reading). The Do block's k = 6, 9 and 12 runs show the link ARI moving with $k$.
- *Isolated and weakly linked papers are handled arbitrarily.* A paper with no links lands in whichever cluster k-means numbered 0 (the demonstration follows this list); a small connected component takes one of the $k$ eigenvectors to itself, as the real map's four-essay component does.
- *It does not say whether the groups mean anything.* Every graph gets $k$ clusters. Comparing them with something independent, as the Do block does with ARI against the folders and a permutation null, is the check.

The isolated-paper case, from the same `--real` run: add a seventh paper with no links to the toy. Because the code sets its degree to 1, it gets eigenvalue 1 rather than 0 and an all-zero row in the eigenvectors. Every cluster centre is then equally similar to it, `argmax` returns the first, and k-means puts it in cluster 0, here with the FlashAttention papers:

```text
add a 7th paper with no links: eigenvalues [-0.000  0.205  1.000  1.167  1.500  1.500  1.629] | its row in the first 2 eigenvectors [0.000 0.000] | labels [1, 1, 1, 0, 0, 0, 0]
```

The reference map has no isolated explainers, so its numbers are unaffected; a corpus of your own may have some.

The full script output is `graph_primer.txt` (local/historical artifact omitted). The script reads the frozen reference map, so your output should match it even after the explainer library changes. Two differences are harmless on another machine: the sign of a printed zero, and a small shift in the two real-map lines that run k-means (the Troubleshooting table says why). The figure was drawn with `graph_primer.py --figure tutorial/figures/phd/part2_graph_primer.png`.

### 🔬 Do: an experiment, end to end

**Question.** Which signal recovers the library's curated topic structure better: the words in the explainers, or the links between them?

**Hypothesis and prediction.** Use the direction and numbers you wrote in Think. A natural hypothesis is that words should win, because topic folders are defined by subject matter and subject matter is vocabulary. The author wrote and ran this experiment on the same day without logging a prediction first, so there is no author prediction to score — the omission the first row of §P2.4's table exists to prevent. Yours is the only scored prediction here.

**Metric.** The **adjusted Rand index** between a clustering and the folder labels. Count all pairs of explainers. For each pair, ask whether the two groupings agree (both put the pair together, or both put it apart). The Rand index is the fraction of agreeing pairs; the adjusted version subtracts the agreement expected if cluster labels were shuffled while keeping cluster sizes, and rescales so that identical groupings score 1. A four-paper example you can check by hand: groupings `[0,0,1,1]` and `[0,1,0,1]` share no together-pair, so ARI = (0 − 2/3)/(2 − 2/3) = −0.5; the test file checks this value. A second metric, **purity**, is the fraction of papers whose cluster's majority folder is their own folder; it is easier to read and biased upward when there are many small clusters.

**Design.** Variable: the signal (keyword TF-IDF vectors clustered with spherical k-means, versus the undirected link graph clustered by spectral clustering — eigenvectors of the normalized graph Laplacian, then k-means, built step by step in the [graph primer](#a-graph-primer-from-links-to-groups) above). Fixed: the 157 explainers of the 2026-10-06 reference snapshot, k = 8 (fewer than its nine topic folders), and the folder labels. **Variance source:** k-means initialization, varied over seeds 0–9; the explainers themselves are fixed, so this is not uncertainty over "all possible papers". **Baseline:** a null distribution of ARI from 200 random permutations of a keyword clustering's labels — what agreement looks like when the labels carry no information. **What would change your mind:** if the link ARI's seed range overlapped the keyword ARI's, the data would not separate the two signals; if either fell inside the null distribution, that signal would carry no recoverable folder information at this k.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/lit_map.py experiment --seeds 10
```

```text
Cluster-vs-folder agreement: n=157 explainers, 497 links, k=8, seeds 0..9

seed  ari_keywords  ari_links  purity_keywords  purity_links
   0        0.3499     0.5945           0.5860        0.7707
   1        0.4052     0.4458           0.4713        0.7070
   2        0.1576     0.5697           0.4076        0.7452
   3        0.1905     0.7367           0.5096        0.7707
   4        0.1588     0.5590           0.4713        0.7006
   5        0.3056     0.4150           0.5287        0.6879
   6        0.4321     0.7244           0.5541        0.7771
   7        0.3435     0.7401           0.5669        0.7834
   8        0.3204     0.5567           0.5350        0.7197
   9        0.5437     0.7316           0.6178        0.7962
ari_keywords     mean 0.3207  sd 0.1250  range [0.1576, 0.5437]
ari_links        mean 0.6073  sd 0.1216  range [0.4150, 0.7401]
purity_keywords  mean 0.5248  sd 0.0622  range [0.4076, 0.6178]
purity_links     mean 0.7459  sd 0.0391  range [0.6879, 0.7962]
null ARI (label permutations, n=200): 95th percentile 0.0166, max 0.0312
```

Results table template (copy into your log): `corpus hash | k | signal | ARI mean | ARI sd (seeds) | ARI range | purity mean | null p95`.

**Reading the result (157-explainer run).** At k = 8 the link mean ARI is 0.6073 versus 0.3207 for keywords, but their seed ranges overlap: [0.4150, 0.7401] versus [0.1576, 0.5437]. Both signals exceed the permutation null's 95th percentile, 0.0166. The link seed SD is 0.1216 and the keyword SD is 0.1250. By the stated range-overlap criterion, this experiment does not separate the signals, despite their different means; overlap is not proof that their performance is equal, either. Score your mean-direction prediction separately from this robustness criterion.

**Rerun robustness checks (157 explainers, 2026-10-06).** The exploratory k = 6 and 12 checks are retained, and k = 9 matches the number of topic folders. These settings were examined after the original experiment, not preregistered.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/lit_map.py experiment --k 6 --out work/phd/k6
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/lit_map.py experiment --k 9 --out work/phd/k9
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/lit_map.py experiment --k 12 --out work/phd/k12
```

```text
Cluster-vs-folder agreement: n=157 explainers, 497 links, k=6, seeds 0..9
ari_keywords     mean 0.3340  sd 0.1529  range [0.1168, 0.5061]
ari_links        mean 0.6319  sd 0.0597  range [0.4903, 0.7316]
null ARI (label permutations, n=200): 95th percentile 0.0182, max 0.0345
Cluster-vs-folder agreement: n=157 explainers, 497 links, k=9, seeds 0..9
ari_keywords     mean 0.3557  sd 0.1206  range [0.1583, 0.5603]
ari_links        mean 0.5897  sd 0.1256  range [0.4001, 0.7872]
null ARI (label permutations, n=200): 95th percentile 0.0175, max 0.0340
Cluster-vs-folder agreement: n=157 explainers, 497 links, k=12, seeds 0..9
ari_keywords     mean 0.3110  sd 0.0953  range [0.2153, 0.5103]
ari_links        mean 0.5116  sd 0.0950  range [0.4314, 0.7442]
null ARI (label permutations, n=200): 95th percentile 0.0177, max 0.0291
```

In the 157-explainer run, links have the higher mean at every tested k, but the seed ranges overlap at every k. The research-craft keyword clusters change the comparison; a conclusion tied to one corpus must be rechecked when that corpus changes. Initialization spread measures sensitivity on these fixed documents, not uncertainty over all literature. Full tables remain in the reference directory (local/historical artifact omitted).

**Rerun on the current library (167 explainers, 2026-12-08).** **[run here]** The same four commands on the checkout of 2026-12-08 (hash `e1365f1b125ce076`, 514 links) give a different answer again. Your own run should look like this table, not like the 157-explainer transcript above, until the library changes again.

| k | keyword ARI mean (range) | link ARI mean (range) | null p95 | ranges overlap? |
|---:|---|---|---:|---|
| 6 | 0.2855 [0.1231, 0.4505] | 0.4938 [0.4742, 0.5536] | 0.0162 | no (gap 0.0237) |
| 8 | 0.2784 [0.1496, 0.4682] | 0.6899 [0.6827, 0.7159] | 0.0168 | no |
| 9 | 0.2680 [0.1936, 0.3999] | 0.5122 [0.4382, 0.5802] | 0.0173 | no |
| 12 | 0.2602 [0.1693, 0.3789] | 0.5089 [0.4304, 0.6293] | 0.0154 | no |

Between the two corpora the link seed SD at k = 8 fell from 0.1216 to 0.0125, and the seed ranges now separate at every tested k. By the stated criterion the 167-explainer run separates the signals; the 157-explainer run did not. Neither run overrules the other: each conclusion belongs to its corpus hash. The saved output is `lit_map_rerun.txt` (local/historical artifact omitted).

**Analysis questions.** (1) What is the strongest alternative explanation? The same people who chose the folders wrote the links, folder by folder (the `_index_*` reading paths are per folder), and in the 157-explainer run only 95 of 497 links cross folders. Link agreement may measure how the library was authored, not how the field is organized. (2) What would discriminate? Repeat the experiment with links taken from the papers' real reference lists (backward snowballing data from Semantic Scholar or the PDFs), which the folder authors did not write. If real citations also beat words, the result says something about the literature; if not, it says something about the explainers. (3) What do the keyword clusters see that the folders miss? For the 157-explainer run, look at cluster 6 and cluster 1 in `lit_map.md` and write one sentence on each.

**What this changes for your literature review.** When you organize a literature, the folders you inherit (a survey's sections, a course's syllabus, a lab's reading list) are one view. Words and citations give two more, and they disagree. Read at least one cluster that cuts across your inherited folders.

The discriminating experiment of analysis question (2) is run in [PhD research 5 §P5.4](00_phd_research_5_citations_and_sources.md#p54-reading-with-the-citation-graph): it checks every explainer link against the linking paper's real reference list and builds a reading list from the citation graph instead.

## P2.3 The proposal: a document that can be wrong

> **Mental model**
>
> ```text
> question → why it matters → closest work → hypotheses → predictions (numbers)
>      → design → risks → timeline → ethics          [frozen, dated, then run]
> ```
>
> **Model:** A proposal is a dated commitment to what you will do and what result would prove you wrong.
> **Misconception replaced:** A proposal is a persuasive essay you write to get permission.
> **Do now:** Write the one result that would make you abandon your favourite hypothesis, with a number in it.

**What actually happens, step by step.** You write the question and why it matters. You state the closest work and the gap. You state hypotheses — competing explanations — and the observable predictions that separate them. You design the comparison, list risks with fallbacks, give a timeline with checkpoints, and state ethics and data constraints. Then you freeze it with a date before the main runs. In a PhD programme the **thesis proposal** (Part 1 covers when it happens) is this document at thesis scale, read and approved by your committee; a project proposal is the same document for one project.

### The questions a proposal must answer

**[from docs]** DARPA's Heilmeier Catechism ([page](https://www.darpa.mil/about/heilmeier-catechism)) lists eight questions for evaluating proposed research programs: "What are you trying to do? Articulate your objectives using absolutely no jargon." "How is it done today, and what are the limits of current practice?" "What is new in your approach and why do you think it will be successful?" "Who cares? If you are successful, what difference will it make?" "What are the risks?" "How much will it cost?" "How long will it take?" "What are the mid-term and final 'exams' to check for success?"

They were written for funding decisions; the [proposal template](../code/research/phd/templates/research_proposal.md) ends with them as a jargon-free summary. What they omit is the scientific core in the template's middle: hypotheses and falsifiable predictions.

### Hypotheses versus predictions

A **hypothesis** is a proposed explanation. A **prediction** is an observable consequence of the hypothesis under stated conditions, with a threshold that makes it checkable. Chapter 47 develops this for one experiment ([§47.3](47_how_research_works.md#473-hypotheses-that-can-lose)). At proposal scale, the important habit is to write at least two hypotheses that predict *different* observations. If your favoured explanation and its rival predict the same table, your design cannot tell them apart, and the experiment is not worth running yet.

From the worked proposal (full text (local/historical artifact omitted)), which takes the Chapter 47/64 learning-rate result one step further:

> H1 (persistence): the rate that lowers final validation loss at 120 updates also lowers it at 480 updates… H2 (horizon reversal): the larger rate helps only while the schedule is short… H1 predicts the same sign of the paired difference at both horizons; H2 predicts a sign change or a shrink to below the noise level.
>
> P1: at 480 updates, the paired improvement (loss at 0.001 minus loss at 0.003, nats per character) is positive in at least 2 of 3 seeds (seeds 4, 5, 6). P2: the mean paired improvement at 480 updates is at least 0.02 nats per character. If the improvement is negative in 2 or more of the 3 seeds, H1 is rejected for this regime…

Notice what the proposal admits about its own power: the 120-update reference already showed one negative seed out of three (Chapter 64 §64.9's table), so three seeds cannot deliver a strong negative conclusion. Saying so in the proposal is better than discovering it in review.

### Pre-registration: freezing the proposal

**Pre-registration** means recording the plan, including the analysis, before seeing the outcome. Chapter 64 explains why ([§64.3](64_ai_research_as_science.md#643-inference-from-measurement-to-claim)) and Chapter 63 shows how to do it for yourself and how to amend without rewriting history ([§63.5](63_evaluating_research_claims.md#635-pre-registration-for-yourself)). **[from docs]** The Center for Open Science's [preregistration page](https://www.cos.io/initiatives/prereg) gives the reason in one line: "the same data cannot be used to generate and test a hypothesis".

For a proposal, the practical rule is: the sections Hypotheses, Falsifiable predictions and Design get a date and are never edited in place after the main runs begin. Changes go in a dated amendment that says what you had already seen.

### What a committee does with a thesis proposal

A thesis proposal answers the same questions with two or three projects already done and the rest planned. The committee agrees that the planned work, if completed, would be a dissertation (my summary; Part 1 covers the formal requirements). Treat it as a contract about scope, and get the agreement in writing.

### 🛠 Build: the artefact

Build your own lit map, a living literature review and a project proposal, all under `work/phd/` (your work; `lit_map.py` refuses `--out` anywhere under `runs/`).

1. `lit_map.py build` (writes `work/phd/lit_map.{json,md,dot,png}`; the JSON records a hash of the explainers it read).
2. Copy [`templates/literature_review.md`](../code/research/phd/templates/literature_review.md) to `work/phd/literature_review.md`. Fill it for a question of your own: at least 12 paper rows from at least 3 map clusters, each with a claim, a locator (§, Table, Figure, Eq., Algorithm or Appendix), a relation (`mechanism`, `baseline`, `evaluation`, `competing`, `alternative-explanation`, `background`), the reading pass you completed (1–3) and what you will use it for; a dated search log; a Gap paragraph.
3. Copy [`templates/research_proposal.md`](../code/research/phd/templates/research_proposal.md) to `work/phd/research_proposal.md` and fill every section, including at least one numeric threshold in Falsifiable predictions.

**Done when** this command prints `DONE` and exits 0:

```bash
.venv/bin/python code/research/phd/lit_map.py check
```

It fails on a fresh clone (no `work/phd/`), on copied but unfilled templates (it names each `{{FILL…}}` placeholder and incomplete row), on a map built from a different version of the explainers, and on byte copies of the author's worked example; it passes only after your work. **[run here]** on a fresh clone of the repository, before and after a simulated reader run:

```text
$ lit_map.py check
NOT DONE: 3 problem(s) in work/phd
  - missing work/phd/lit_map.json (run: lit_map.py build)
  - missing work/phd/literature_review.md (copy code/research/phd/templates/literature_review.md)
  - missing work/phd/research_proposal.md (copy code/research/phd/templates/research_proposal.md)
exit=1
--- after build + copying templates, before filling: check
NOT DONE: 6 problem(s) in work/phd
  - literature_review.md still has a placeholder: '{{FILL: short project title}}'
  - row {{FILL: slug}}: unknown explainer slug '{{FILL: slug}}'; claim shorter than 6 words; ...
  - literature_review.md: 0 complete paper rows, need >= 12
  - literature_review.md: rows span 0 map clusters, need >= 3
  - literature_review.md: '## Gap' needs a paragraph (>= 25 words)
  - research_proposal.md still has a placeholder: '{{FILL: title that states the question, not the method}}'
exit=1
--- byte copies of the author's worked example: check
NOT DONE: 2 problem(s) in work/phd
  - literature_review.md is identical to the author's reference example (runs/research/reference/phd/part2/literature_review.md); write your own
  - research_proposal.md is identical to the author's reference example (runs/research/reference/phd/part2/research_proposal.md); write your own
exit=1
--- after filling both files: check
DONE: work/phd has a current lit map, a complete literature review and a complete proposal
exit=0
```

(The `---` and `exit=` lines are shell echoes; the long row message is shortened with "...".) The checker tests form, not quality: a review can pass and still be shallow. Quality is what the 📓 Act critique round is for. The author's filled example is `literature_review.md` (local/historical artifact omitted); run on it, `check --out runs/research/reference/phd/part2` reports one problem only, the corpus hash, because the library has grown since that map was built (the check reads; it writes nothing). Add one line per file to `work/chapters/README.md`, the portfolio index.

## P2.4 Rigor and reproducibility as daily practice

> **Mental model**
>
> ```text
> every day:  predict → change one thing → record → check against a control
> every week: re-run something old from a clean state
> every claim: number + error source + raw file + command
> ```
>
> **Model:** Rigor is a set of small daily habits whose cost is minutes and whose absence costs months.
> **Misconception replaced:** Rigor is a final check you do before submission.
> **Do now:** Re-run one result from last week from a clean directory and compare the output byte for byte or within a stated tolerance.

**What actually happens, step by step.** The program already teaches the components: the research loop and hygiene checklist ([§47.10](47_how_research_works.md#4710-research-hygiene-make-the-next-decision-auditable)), reproducing others' papers ([Chapter 49](49_reproducing_papers.md)), evaluation as measurement ([Chapters 58–59](58_building_evals_from_scratch.md)), testing research code ([Chapter 60](60_testing_ml_code.md)), auditing claims ([§63.6](63_evaluating_research_claims.md#636-reproducibility-audits-execute-the-evidence-chain)) and the replication problem ([§64.5](64_ai_research_as_science.md#645-reproducibility-and-the-replication-problem-in-ml)). The doctoral addition is frequency. A PhD student who checks reproducibility only at submission time discovers, in the last month, that a result from year one cannot be regenerated.

### The daily and weekly minimum

| Habit | Cost (my estimate) | What it prevents | Taught in depth |
|---|---|---|---|
| Write the prediction before the run | 2 min | Rewriting history after seeing results | §47.3, §64.3 |
| Change one variable; list what was held fixed | 5 min | Confounded comparisons | §47.4 |
| Keep a positive and a negative control in every pipeline | 15 min once | An instrument that cannot detect anything | §48.4, Ch58 |
| Save raw outputs, never only summaries | 0 min | Unrecomputable numbers | §47.5 |
| Pin code, data and environment identity in every run directory | 5 min once | "It worked on my machine last spring" | Ch36 §36.1 |
| Re-run one old result from a clean state each week | 15 min | Silent drift in code or data | §63.6 |
| Report every seed, including failures | 0 min | Selection presented as evidence | §64.9 |
| Test the research code, not only the model | ongoing | Bugs that look like findings | Ch60 |

### A reproducibility check you can run now

The lit map is deterministic by design: fixed seed, sorted file order, no wall-clock values in the output. That is a claim, so test it. **[run here]**, building twice into two directories and hashing the outputs:

```bash
.venv/bin/python code/research/phd/lit_map.py build --out work/phd/rep_a --no-png
.venv/bin/python code/research/phd/lit_map.py build --out work/phd/rep_b --no-png
sha256sum work/phd/rep_{a,b}/lit_map.json work/phd/rep_{a,b}/lit_map.md
```

```text
b4c9b221e0bde00087fdc1c6a919e89d81e5610b5e6f819a5e8b3c287a5bbd2b  work/phd/rep_a/lit_map.json
b4c9b221e0bde00087fdc1c6a919e89d81e5610b5e6f819a5e8b3c287a5bbd2b  work/phd/rep_b/lit_map.json
ad0959ccfc1cf2d130d188294f5dedb302e0b57aee8289fe8beef36041dd966b  work/phd/rep_a/lit_map.md
ad0959ccfc1cf2d130d188294f5dedb302e0b57aee8289fe8beef36041dd966b  work/phd/rep_b/lit_map.md
```

Your hashes will differ if the explainers or the script have changed since this was run; what must hold is that `rep_a` and `rep_b` agree with each other. Byte-identical output is the strongest reproducibility you can get, and it is available for analysis scripts far more often than for training runs. For training runs, the realistic target is "within a stated tolerance", as in the program's lab-GPT CPU replay (laptop versus Spark differs by at most 1.67e-6, Chapter 62 §62.4). Know which kind of reproducibility each of your results claims, and write it next to the result.

### Rigor at thesis scale: the dependency problem

Later chapters of a dissertation inherit the bugs of earlier ones. Two habits limit the damage (my view): give every result that other work depends on its own test, run when anything upstream changes (Chapter 62 builds such a suite for this repo); and keep a dependency list in the project index, so a bug tells you what to re-run and what to correct publicly ([§64.7](64_ai_research_as_science.md#647-negative-results-failure-and-honesty)).

## P2.5 The lab notebook at thesis scale

> **Mental model**
>
> ```text
> daily entry (prediction, run, result) ─▶ weekly decision memo ─▶ monthly index
>         raw/ (append-only)                 (what changed my mind)   (what exists, where)
> ```
>
> **Model:** The notebook is the primary record of your research; papers are summaries of it.
> **Misconception replaced:** The repository history and the plots are the record.
> **Do now:** Create `work/phd/log.md` and write today's dated entry using the shared template.

**What actually happens, step by step.** Chapter 47 explains why a log must preserve decisions, not just terminal output ([§47.5](47_how_research_works.md#475-the-research-log-preserve-the-decision-not-just-the-terminal)), and [`research_log_template.md`](../code/research/research_log_template.md) is the entry format. At thesis scale you add structure above the entry: a weekly memo, a monthly index, and rules about what is never edited.

### What institutions require of a research record

Academic and government labs treat the notebook as an obligation, not a preference. **[from docs]** The NIH Intramural Research Program's *Guidelines and Policies for the Conduct of Research* (Ninth Edition, 2025; [PDF](https://oir.nih.gov/system/files/media/file/2026-09/guidelines-conduct_research.pdf)) opens its record-keeping section with "There's a saying in the law that 'if it wasn't written down, it didn't happen.'" It says research records "document the entire research process, from formulating a question or hypothesis and applying for funding, to designing experiments and studies, developing research protocols, and generating, analyzing, and interpretating data". It lists record types including research data and metadata, "Rules or procedures for collecting, labeling, annotating, storing, editing, cleaning, auditing, processing, excluding, and analyzing data", and research protocols. It gives five reasons for good records: analysis, publication and collaboration; reproducing results; defending against false allegations of misconduct ("Misconduct allegations commonly arise when other scientists are unable to repeat published research"); legal and policy mandates for some research types; and intellectual-property claims. It also states that, at NIH, "Research records are the property of the NIH".

For ML, two points carry over. Exclusion and cleaning procedures are records — your filtering scripts, deduplication rules and eval-set exclusions. And in a university or company your records usually belong to the institution (unverified for any specific institution; read your own policy), which matters before you start a line of work you hope to take with you.

### The thesis-scale structure

| Layer | File (yours, under `work/phd/`) | Written | Rule |
|---|---|---|---|
| Entry | `log.md` (one dated block per working session) | Daily | Prediction before the run; never edit a past entry, add a dated correction below it |
| Raw | the run directories the entry links | Automatically | Append-only; a failed run stays |
| Decision memo | `log.md`, a weekly `## Week of YYYY-MM-DD` block | Weekly | Evidence gained, what changed your mind, next deciding experiment |
| Meeting notes | `meetings/YYYY-MM-DD.md` from the [meeting template](../code/research/phd/templates/weekly_advisor_meeting.md) | Weekly | Sent before; decisions and your response recorded after |
| Project index | `README.md`, one line per project and artefact | Monthly | What exists, where, what it proves, what it depends on |
| Literature | `literature_review.md`, `lit_map.*` | Monthly re-run | Dated update log; rebuild the map when the library changes |

The weekly memo is the layer most often skipped (my view). Daily entries are too fine-grained to reread after a year; a one-paragraph memo — what I believed on Monday, what I believe on Friday, why — is what you will mine for the dissertation's introduction (§P2.10).

### Digital notebooks and immutability

A text file in a version-controlled repository gives you dates and history for free. Add the rule Git does not enforce: entries are append-only, and a correction is a new dated paragraph that says what was wrong and links the fix ([§64.5](64_ai_research_as_science.md#645-reproducibility-and-the-replication-problem-in-ml) cites the repository's own review history).

## P2.6 Time structure: weeks, years and the dip

> **Mental model**
>
> ```text
> week:  deep blocks ─ one meeting ─ one memo ─ one thinking hour
> year:  explore (wide) ─▶ commit (narrow) ─▶ deliver (write)
>                   ╲___ the dip: effort high, visible progress low ___╱
> ```
>
> **Model:** A PhD is several hundred weeks; the structure of one week determines whether they compound.
> **Misconception replaced:** Productive researchers have long uninterrupted stretches of inspiration.
> **Do now:** Put next week's meeting, memo and thinking hour into your calendar as fixed appointments.

**What actually happens, step by step.** Weeks have a rhythm: deep-work blocks, one meeting, one decision memo, one block for thinking about the field. Years have a shape: wide exploration, commitment to a line, delivery — with, for many people, a middle stretch where effort stays high and visible progress drops.

### The weekly research hour

**[from docs]** Hamming's talk (same [transcript](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html)) describes setting aside Friday afternoons after lunch for what he called "Great Thoughts Time", when he discussed only big questions about where his field was going. The point for you is not the day. It is that thinking about which problems matter does not happen in the gaps between experiments; it needs a booked slot. Use yours to re-read the lit map's newest additions, rerun the Chapter 48 question funnel on one new observation, and write one paragraph in the log under `## Big questions`.

### The advisor meeting

The regular one-to-one with an advisor is usually the main feedback channel (my summary; programmes vary). Its failure mode is a status report that leaves the advisor to work out what you need. The [meeting template](../code/research/phd/templates/weekly_advisor_meeting.md) fixes the structure: evidence since last time, scored against last week's prediction; **the one decision you need**; any disagreement, stated as a hinge (§P2.7); next week's prediction, task and stop rule. You send sections 1–4 a day before. The meeting is then spent on the decision, not on reconstructing context.

Without an advisor, keep the meeting anyway. Send the same page to a mentor, a peer, a reading group, or the critique loop in [MENTOR.md](../MENTOR.md), and write who read it in the Attendees line. Part 4 builds the full advisor substitute.

### A typical week, as a budget

| Block | Hours per week (my estimate, full-time) | Output |
|---|---:|---|
| Deep work: experiments and analysis | 18–22 | Log entries, raw runs |
| Deep work: writing | 6–8 | Draft paragraphs, figures |
| Reading (passes 1–3) | 3–5 | Literature-review rows |
| Meeting + preparation | 2 | Meeting page, decisions |
| Weekly memo | 1 | Decision memo |
| Thinking hour | 1 | One paragraph on big questions |
| Teaching, reviewing, service, admin | 3–6 | — |

These are allocations for planning, not measurements of real PhD students. For a part-time self-directed researcher, divide the deep-work rows and keep the meeting, memo and thinking hour fixed: they are cheap and they are what turn hours into direction.

### The hundred-paper year, as arithmetic

"Read 100 papers in your first year" is common advice (unverified as any programme's rule). Here is what it costs with Chapter 47's teaching budgets of 15, 60 and 180 minutes for the three passes (an estimate, not a measured reading speed), if every paper gets pass 1, 30 get pass 2 and 10 get pass 3. **[run here]**

```bash
.venv/bin/python -c "
p1,p2,p3=100*15,30*60,10*180
print('pass1 h',p1/60,'pass2 h',p2/60,'pass3 h',p3/60,'total h',(p1+p2+p3)/60,'per week (50 wk) h',round((p1+p2+p3)/60/50,2))"
```

```text
pass1 h 25.0 pass2 h 30.0 pass3 h 30.0 total h 85.0 per week (50 wk) h 1.7
```

About 1.7 hours a week. The reading is affordable; what usually fails is recording. A paper read without a literature-review row is, a year later, a paper you vaguely remember reading. Use the map's cluster reading orders (oldest first, ties broken by in-degree) to choose which papers get passes 2 and 3.

### The two-year dip

Many PhD students describe a stretch, often in the middle years, when the first project's excitement is gone, the thesis question is not yet clear, and nothing seems to work. **[from docs]** A 2019 article in *The Psychologist* (British Psychological Society, by Catrin Pedder Jones; [article](https://www.bps.org.uk/psychologist/climbing-out-valley)) attributes the name "the Valley of Shit" to Professor Inger Mewburn's blog *The Thesis Whisperer* in 2012 (the article prints her first name as "Ingrid"), describing a period in which "postgraduate students experience a period of struggle where they feel a loss of confidence and motivation in their research". The original blog post was not retrieved for this part (unverified). The fetched sources give no statistics on when the dip occurs or how many people experience it; "two-year" is a folk label, not a measurement.

What helps is structural (my view): shorten the feedback loop (a one-week project with a written result beats a three-month project with none), close small things publicly (a reproduction report from Chapter 49, a negative-result note), score your prediction log, which shows learning even when results are flat, and keep the meeting rhythm when it feels pointless. If the low mood persists beyond research frustration, treat it as a health matter, not a productivity problem, and take it to a clinician or your institution's counselling service.

## P2.7 Feedback, critique and disagreeing with your advisor

> **Mental model**
>
> ```text
> artefact ─▶ critique (rubric) ─▶ 24 h ─▶ agree / disagree-with-evidence / next step
> disagreement ─▶ the hinge ─▶ cheapest deciding test ─▶ who decides ─▶ commit
> ```
>
> **Model:** Critique is data about your work; disagreement is a hypothesis about which of two people is wrong, and it gets tested like one.
> **Misconception replaced:** A good student agrees with their advisor; a strong one argues until they win.
> **Do now:** Find one point of disagreement with any reviewer or mentor and write its hinge in one sentence.

**What actually happens, step by step.** You put work in front of someone, against a rubric where possible. You wait before responding. You sort the critique into points you accept, points you dispute with evidence, and next steps. For disagreements that matter, you identify the hinge, propose the cheapest test that would decide it, agree who decides if the test is not possible, and then commit to the decision while recording your dissent.

### Receiving critique

The program's loop is fixed in [MENTOR.md](../MENTOR.md): critique against [`rubric.md`](../code/research/rubric.md) using [`critique_prompt.md`](../code/research/critique_prompt.md), a wait (the 24-hour rule in [§54.8](54_communicating_like_a_researcher.md#548-reading-groups-feedback-and-finding-your-people)), then a three-line response. Chapter 47 shows how to answer an objection with evidence and change the artefact rather than the reply ([§47.9](47_how_research_works.md#479-collaboration-and-review-make-disagreement-productive)). At doctoral scale, add a **critique ledger**: one table per project with every substantive critique, its source, your response and what changed. It shows your committee — and you — that criticism was absorbed rather than deflected.

### Understanding your advisor's position

**[from docs]** Karpathy's survival guide ([post](http://karpathy.github.io/2016/09/07/phd/)) calls it "very helpful to understand your adviser's incentive structures: how the tenure process works, how they are evaluated, how they get funding". That is not cynicism. An advisor who pushes for a conference deadline may be weighing a grant report or a student's job market timing that you cannot see. Knowing the incentives lets you separate a scientific objection ("your baseline is weak") from a scheduling one ("we need a submission by May") and answer each on its own terms.

### Disagreeing with an advisor: a protocol

1. **State the hinge.** One sentence: what you believe, what they believe, and the single fact that would settle it. "You think the gain comes from the schedule change; I think it comes from the longer warmup that came with it. The ablation that changes only warmup would decide."
2. **Bring evidence, not volume.** Put the hinge in the meeting page's section 3 with the numbers you have. If you have none, say so: then it is a hypothesis, and the next step is a test.
3. **Propose the cheapest deciding test** with its cost. Most research disagreements are empirical and cheap to settle at small scale. Agreeing on a test is itself progress: you have converted a disagreement into a shared question.
4. **Agree who decides when no test is possible.** Some disagreements are about priorities, not facts — which project to pursue, whether to submit now. On the advisor's grant or paper, the advisor usually decides; on your thesis direction, the committee is the backstop. Say this out loud rather than reopening the question weekly.
5. **Commit and record dissent.** Once decided, do the work properly. Write your dissent and the evidence that would reopen it in the log. If the evidence appears, bring it.

Two boundaries. A disagreement about interpretation is not an accusation of misconduct. **[from docs]** The NIH guidelines quoted in §P2.5 put it plainly: "Expressing disagreement or a differing interpretation of data is not equivalent to making an allegation of research misconduct." Conversely, if the disagreement is about whether data were fabricated, altered or omitted (§P2.9), the protocol above does not apply: that goes to your institution's research-integrity office or ombudsperson, not to a meeting agenda. Most institutions have such offices (unverified for any particular one); for authorship disputes, the NIH guidelines point NIH researchers to the "NIH Office of the Ombudsman/Center for Cooperative Resolution (CCR)". Find yours before you need it.

### Giving critique

When you review labmates' drafts (Part 3 covers venue reviewing), use the rubric you are judged by, quote what you criticize, separate fatal validity problems from extensions ([§47.9](47_how_research_works.md#479-collaboration-and-review-make-disagreement-productive)), and give one highest-leverage fix.

### 🗣 Speak: explain it out loud

**2-minute explanation** (record it; fill each slot from your own run):

- **Claim:** in the 157-explainer reference run, links have higher mean folder agreement than keywords (ARI ____ versus ____ at k = 8), but the seed ranges overlap.
- **Why it matters:** a literature review inherits someone's folders; I tested whether words and links recover that structure robustly.
- **Evidence:** ten initialization seeds, both signals above null p95 ____, and overlapping ranges at k = 6, 8, 9 and 12 in this snapshot.
- **Caveat:** folders and links share authorship; the 157-explainer run has only 95 cross-folder links out of 497, and seed spread is not corpus uncertainty.

**Whiteboard task.** From memory, compute the ARI of `[0,0,1,1]` against `[0,1,0,1]` (pairs, agreement counts, expected agreement, the adjusted value), then draw how three folders with dense internal links and sparse cross links produce a block-structured adjacency matrix that spectral clustering recovers.

**150-word abstract** (author's reference, about the measured result):

> (Model abstract for the 157-explainer run of 2026-10-06; write yours from your own measurements.) We asked whether words or curated links recover the topic folders of a fixed explainer library. We compared spherical k-means on TF-IDF vectors with spectral clustering of the undirected link graph over ten initialization seeds. At eight clusters, fewer than the nine topic folders, mean adjusted Rand index was 0.6073 for links and 0.3207 for keywords, with seed standard deviations 0.1216 and 0.1250. Both signals exceeded the permutation null's 95th percentile of 0.0166. However, their seed ranges overlapped at every tested cluster count: six, eight, nine and twelve. Thus the higher link mean did not satisfy our range-separation criterion. Curated links and folder labels share authorship; the comparison may reflect library construction rather than field structure. Citation-based links and additional corpora would test that explanation. The changed conclusion after adding research-craft explainers shows why a literature map needs a corpus hash.


**Follow-up questions from a senior researcher.**

- "Why should I care that your clusters match someone's folders?" *I do not treat the folders as ground truth; agreement tells me which signal carries the curators' structure. The interesting output is where the signals disagree — the cross-folder keyword clusters are candidate connections a literature review would otherwise miss.*
- "Your link result could be circular. How would you break the circle?" *Replace curated links with citations from the papers' own reference lists, which the curators did not write, and rerun the same comparison with the same seeds and k.*
- "Does k = 8 match the folders?" *It matched the eight topic folders of the archived 114-explainer run. The 157-explainer run has nine topic folders; its exploratory k = 9 check still has overlapping seed ranges. Choose any future selection rule before seeing the results.*

## P2.8 Collaboration and authorship

> **Mental model**
>
> ```text
> before work: roles + authorship criteria + order rule (written)
> during:      contributions logged (CRediT roles)
> before submission: every author approves and accepts accountability
> ```
>
> **Model:** Authorship is a claim of contribution plus a promise of accountability, agreed before the work and documented after it.
> **Misconception replaced:** Author order is sorted out at the end by whoever did the most typing.
> **Do now:** For your next joint piece of work, write down who does what and the order rule before the first experiment.

**What actually happens, step by step.** Agree roles, authorship criteria and the order rule at the start; keep a contribution log during the work; at submission, list qualifying authors in the agreed order, describe contributions in a standard vocabulary, acknowledge the rest, and have every author approve the final version.

### Who is an author: three documented standards

Authorship criteria are set by fields, publishers and institutions, not by a universal law. Three fetched examples:

**[from docs]** The International Committee of Medical Journal Editors ([ICMJE](https://www.icmje.org/recommendations/browse/roles-and-responsibilities/defining-the-role-of-authors-and-contributors.html)) requires all four of: "Substantial contributions to the conception or design of the work; or the acquisition, analysis, or interpretation of data for the work"; "Drafting the work or reviewing it critically for important intellectual content"; "Final approval of the version to be published"; and "Agreement to be accountable for all aspects of the work". Those meeting fewer than all four "should be acknowledged", and "acquisition of funding; general supervision of a research group or general administrative support; and writing assistance, technical editing, language editing, and proofreading" do not alone qualify.

**[from docs]** For computing, the ACM Policy on Authorship, as quoted on the [SIGCSE 2025 authorship-policies page](https://sigcse2025.sigcse.org/info/authorship-policies) (ACM's own policy page returned HTTP 403 to the fetch, so this is a secondary copy), requires that authors "have made substantial intellectual contributions to some components of the original work described in the manuscript", "have participated in drafting and/or revision of the manuscript", "are aware the manuscript has been submitted for publication", and "agree to be held accountable for any issues relating to the correctness or integrity of the work".

**[from docs]** The NIH IRP guidelines (§P2.5's [PDF](https://oir.nih.gov/system/files/media/file/2026-09/guidelines-conduct_research.pdf)) use three criteria: "Making a significant contribution to the conceptualization, design, execution, or interpretation of the research", "Drafting, revising, or carefully reading and confirming the research manuscript or presentation", and "Taking responsibility for the research, particularly your contribution to it".

The common core: a substantive intellectual contribution, involvement with the manuscript, and accountability. Running experiments someone else designed may or may not meet the first criterion depending on the standard; the safe move is to settle it in writing before the work.

### Describing contributions: CRediT

**[from docs]** CRediT (Contributor Roles Taxonomy; [credit.niso.org](https://credit.niso.org/)) is "a community-owned taxonomy of 14 contributor roles", "Approved in 2022 as an ANSI/NISO standard", designed "to complement traditional authorship". The 14 roles are: Conceptualization, Data curation, Formal analysis, Funding acquisition, Investigation, Methodology, Project administration, Resources, Software, Supervision, Validation, Visualization, Writing – original draft, Writing – review & editing.

CRediT describes contributions; it does not decide who is an author. Use it as your contribution log's vocabulary from day one. A worked statement for a hypothetical three-person version of the §P2.3 proposal:

| Person | CRediT roles | Author? (ACM criteria above) |
|---|---|---|
| A (proposer) | Conceptualization, Methodology, Software, Investigation, Formal analysis, Writing – original draft | Yes |
| B (mentor) | Conceptualization, Supervision, Writing – review & editing | Yes, if B's design input was substantial and B accepts accountability |
| C (ran a replication on another machine) | Validation | Depends on whether the replication was an intellectual contribution and C drafted or revised; otherwise acknowledgement |

### Who goes first: order conventions differ by field

**[from docs]** The American Mathematical Society's 2004 statement *The Culture of Research and Scholarship in Mathematics: Joint Research and Its Publication* ([PDF](https://www.ams.org/profession/leaders/CultureStatement04.pdf)) says "mathematicians traditionally list authors on joint papers in alphabetical order", reports that of jointly authored journal articles with at least one U.S.-based author "more than 75% listed the authors in alphabetical order", and that "In pure mathematics, nearly all joint papers (over 90%) list authors alphabetically". On 2026-12-08 ams.org answered the fetch with a connection check, so these three quotations were not re-read against the PDF that day (unverified on that date).

**[from docs]** The NIH guidelines describe the biomedical convention as practice, "not exact formulae": "The first author usually contributes most significantly to the research… and often writes the first manuscript draft. The last (or senior) author contributes significantly to the study's conceptualization, design, and interpretation and usually supervises or leads the research group." They add that "contributed equally" "should accurately reflect the actual contributions of the authors and should not be used primarily to settle authorship disputes".

**[from docs]** Tscharntke et al., "Author Sequence and Credit for Contributions in Multiauthored Publications" (*PLoS Biology*, 2007; [article](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.0050018)), name four approaches — sequence-determines-credit, equal contribution, first-last-author-emphasis, and percent-contribution-indicated — and recommend that "The approach taken should be stated in the acknowledgements section".

ML papers mostly follow a first-author-did-most, last-author-supervised pattern similar to the biomedical one (my observation, not a documented rule; check each venue and lab). The paper this program is built around shows the alternative. **[run here]**

```bash
grep -n "Listing order is random" paper/attention_is_all_you_need.txt
```

```text
45:                                              Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
```

The footnote continues with a sentence or two per author describing what each person did — a contribution statement written in prose before CRediT was standardized. If you collaborate across fields (with a mathematician, a biologist), state the order rule in the paper, as Tscharntke et al. recommend, because readers will otherwise apply their own field's convention.

### The collaboration agreement

**[from docs]** The NIH guidelines include a checklist of questions for collaborators, among them "What are the expected contributions of each participant?", "What will be the criteria and the process for assigning authorship and credit?", "How will you decide about redirecting the research agenda as discoveries are made?" and what happens to "data, specimens, lab books, and authorship and credit" if someone leaves. Answer the ML versions in a half-page note at the start: who owns which code and data, who runs which experiments, the authorship criteria and order rule, how the agenda changes, what happens if someone leaves, and where the shared log lives. Chapter 50 covers authorship for public write-ups, including independent affiliation ([§50.4](50_producing_public_work.md#504-the-arxiv-note-or-workshop-paper-make-an-argument-not-a-costume)); Chapter 64's standards cover crediting code, data and criticism ([§64.9](64_ai_research_as_science.md#649-the-researchers-standards)).

## P2.9 Research ethics: definitions, people and data

> **Mental model**
>
> ```text
> misconduct = fabrication | falsification | plagiarism      (not honest error)
> questionable practices: selective reporting, HARKing, p-hacking   (not misconduct, still wrong)
> human subjects → review before data collection;  data → licence, consent, PII (Ch55)
> ```
>
> **Model:** Ethics in research has a defined core you must never cross, a grey zone you manage with procedures, and obligations to the people in your data.
> **Misconception replaced:** Research ethics is about rare dramatic fraud that has nothing to do with ordinary work.
> **Do now:** For your current project, answer: does any data come from or about living people, and under what licence and consent?

**What actually happens, step by step.** Know the definitions; keep records (§P2.5) that distinguish honest error from misconduct; before collecting data from or about people, determine what review applies; before using a dataset, check licence, consent and personal data (Chapter 55); report what you excluded.

### Research misconduct: the defined core

**[from docs]** The U.S. Office of Research Integrity ([definitions page](https://ori.hhs.gov/definition-research-misconduct)) defines: "Research misconduct means fabrication, falsification, or plagiarism in proposing, performing, or reviewing research, or in reporting research results." "Fabrication is making up data or results and recording or reporting them." "Falsification is manipulating research materials, equipment, or processes, or changing or omitting data or results such that the research is not accurately represented in the research record." "Plagiarism is the appropriation of another person's ideas, processes, results, or words without giving appropriate credit." And: "Research misconduct does not include honest error or differences of opinion."

These are U.S. federal definitions for federally funded research; other countries and institutions use their own, broadly similar codes (unverified for any specific country). Translate them into ML practice:

| Definition | ML example | Where the program guards against it |
|---|---|---|
| Fabrication | Typing a benchmark number you expected instead of the one you measured; inventing a log line | AUTHORING rule 1; [§64.5](64_ai_research_as_science.md#645-reproducibility-and-the-replication-problem-in-ml) shows this repository's own historical cases |
| Falsification | Dropping the seeds that disagree and reporting the rest; quietly changing the eval set after seeing results | Report every seed (§64.9); pre-registration (§63.5) |
| Plagiarism | Copying another paper's method description or code without credit; presenting someone's idea from a reading group as yours | Cite and pin implementations (§52.4); CRediT log (§P2.8) |

The definition of falsification includes "omitting data or results". That is the line that matters most in ML, where selective reporting is easy and often unintentional. Your notebook is your defence: the raw directory shows every run, and the log shows when exclusions were decided.

### The grey zone: questionable research practices

Some practices are not misconduct under these definitions but still mislead. **HARKing** (hypothesizing after the results are known) presents a hypothesis invented after seeing the data as if it had been predicted. **p-hacking** (or in ML, "seed hacking" and "benchmark shopping") tries analyses, seeds or benchmarks until one looks good and reports only that one. Undisclosed hyperparameter tuning on the test set belongs here too. Chapters 63 and 64 give the statistical reasons these produce false findings ([§63.4](63_evaluating_research_claims.md#634-statistical-tests-for-research-comparisons), [§64.6](64_ai_research_as_science.md#646-when-it-stops-being-science)). The procedural defences are the ones already in this part: predictions before runs, pre-registered analyses, every seed reported, exploratory results labelled as exploratory.

### Human subjects: when an ethics board applies

Much ML research involves people without looking like it: annotators who label data, crowdworkers who rate model outputs, users in a study of an assistant, participants in red-teaming, people whose text or images are in a dataset.

**[from docs]** U.S. federal regulations (45 CFR 46.102, the "Common Rule"; [text via Cornell LII](https://www.law.cornell.edu/cfr/text/45/46.102)) define **research** as "a systematic investigation, including research development, testing, and evaluation, designed to develop or contribute to generalizable knowledge", and a **human subject** as "a living individual about whom an investigator (whether professional or student) conducting research: (i) Obtains information or biospecimens through intervention or interaction with the individual, and uses, studies, or analyzes the information or biospecimens; or (ii) Obtains, uses, studies, analyzes, or generates identifiable private information or identifiable biospecimens." The same section defines an **Institutional Review Board (IRB)** only as "an institutional review board established in accord with and for the purposes expressed in this policy"; in practice it is the committee that reviews such research before it begins (my summary).

Read the definition carefully: a human-preference evaluation where you recruit raters and analyze their judgements involves interaction with living individuals for generalizable knowledge. Whether a particular study is exempt or needs full review is decided by the institution's IRB, not by the researcher (my summary; the exemption categories are in 45 CFR 46.104, not fetched here). Outside the U.S. the bodies have other names (research ethics committees) and other rules (unverified per country).

**[from docs]** AI venues add their own expectations. The NeurIPS Code of Ethics ([page](https://neurips.cc/public/EthicsGuidelines)) says "all human research subjects or participants must receive appropriate compensation", that "authors are required to follow existing protocols in their institutions (e.g. human subject research accreditation, IRB)", that "Datasets should minimize the exposure of any personally identifiable information, unless informed consent from those individuals is provided", that "Datasets taken down by the original author … should no longer be used, unless it is for the purposes of audit or critical assessment", and that "authors must respect the terms of datasets that have defined licenses".

**For a self-directed researcher without an institution** (my view): you have no IRB to ask. The conservative options are to design studies that do not involve human subjects as defined above (use public, licensed, non-identifiable data; evaluate with automated metrics or your own judgement, disclosed as such), or to collaborate with someone whose institution can review the study. Do not run a user study or recruit paid raters for a paper without review and informed consent. Independent review services exist in some countries (unverified which accept unaffiliated researchers); check before relying on one.

### Data ethics and dual use

Licences, consent, personal information and memorization are covered in [Chapter 55 §55.5](55_safety_alignment_and_responsible_research.md#555-responsible-data-licences-consent-pii-and-memorization), documentation (model cards, datasheets) in §55.6, and publication norms for dual-use work in §55.8. The proposal template's `## Ethics and data` section exists so that these questions are answered before the work, not discovered at submission.

## P2.10 The dissertation as an artefact

Use [Writing 1 §W1.3](00_writing_1_grammar_and_style.md#w13-tense-voice-mood-and-person) for person and tense, and [Writing 2](00_writing_2_the_research_paper.md) to shape each dissertation chapter’s argument.

> **Mental model**
>
> ```text
> chapter 1: thesis statement + contributions (written LAST)
> chapter 2: background (your living review, condensed)
> chapters 3–N: one per project (often one per paper)
> final chapter: what is now known, what is not, what next
> ```
>
> **Model:** A dissertation is one argument, assembled from your projects, for one thesis statement.
> **Misconception replaced:** A dissertation is your papers stapled together, or a book you start writing in the final year.
> **Do now:** Write a draft thesis statement today and date it; you will rewrite it many times.

**What actually happens, step by step.** You maintain a one-sentence thesis statement from early on, revising it as projects finish. Each finished project becomes a draft chapter. The background chapter grows out of your living literature review. Near the end you write the introduction, which states the thesis and the contributions, and the conclusion, which says what is now known. Your committee reads drafts on an agreed schedule, and the defense examines the argument.

### A real AI dissertation's structure

**[from docs]** Danqi Chen's dissertation *Neural Reading Comprehension and Beyond* (Stanford University, Department of Computer Science, December 2018; [PDF](https://www.cs.princeton.edu/~danqic/papers/thesis.pdf), also at [purl.stanford.edu/gd576xb1833](http://purl.stanford.edu/gd576xb1833)) is a 156-page PDF. Its contents: Chapter 1 Introduction; Part I "Neural Reading Comprehension: Foundations" (Chapter 2 "An Overview of Reading Comprehension", Chapter 3 "Neural Reading Comprehension Models", Chapter 4 "The Future of Reading Comprehension"); Part II "Neural Reading Comprehension: Applications" (Chapter 5 "Open Domain Question Answering", Chapter 6 "Conversational Question Answering"); and Chapter 7 "Conclusions". The introduction has a "Thesis Outline" section, notes for chapters that they are based on published work (for example "This chapter is based on our work (Chen et al., 2017)" and "(Reddy et al., 2019)"), and a list beginning "The contributions of this thesis are summarized as follows". The signature page lists four readers: Christopher Manning as primary adviser, Dan Jurafsky, Percy Liang and Luke Zettlemoyer.

Read it as a template, not a rule (Part 1 covers monograph versus papers-based formats). Copy three things: parts that group projects by their role in the argument, not by date; paper-based chapters that say which paper they come from, adding the connecting argument and detail the page limit cut; and an explicit contributions list a committee member can check against chapters.

### Why the introduction is written last

The introduction states the thesis and contributions, which you cannot state precisely until the projects change what the thesis is (§P2.1's progression took three experiments). Written first, it commits you to a thesis the evidence may not support and tempts you to bend chapters to fit (my view). Keep a dated draft thesis statement from the start, update it after each project, and write the introduction last from the memos and the statement's history.

### Chapter structure and the papers you already have

| Dissertation chapter | Source in your records |
|---|---|
| Introduction: problem, thesis statement, contributions list, outline | Thesis-statement history, weekly memos |
| Background | `literature_review.md` and the lit map, condensed to what the argument needs |
| Project chapters | Each project's paper or report, plus details cut for page limits, plus the critique ledger's answered objections |
| Synthesis or discussion | What the projects show together that none shows alone |
| Conclusion and future work | Open questions from the 📓 Act blocks; the stopping notes of closed lines |
| Appendices | Reproduction instructions, full tables, negative results |

### Managing a committee

A committee (Part 1 defines it) is easiest to manage when nothing surprises it (my view). Send each member a one-page update after each project; ask each early which chapter they care most about; agree in writing when each gets which drafts; resolve disagreements between members before the defense. For a self-directed researcher the equivalents are your mentors and the reviewers of your public work (Part 4).

## Troubleshooting and FAQ

| Symptom or question | Likely cause | What to do |
|---|---|---|
| `check` says the map "was not built from this checkout's explainers" | The explainer files changed since your build (or you copied someone's `lit_map.json`) | Rerun `lit_map.py build`; the hash in `lit_map.json` must match the current files |
| `check` says "unknown explainer slug" | You wrote the paper title or added `.md` | Use the file name without `.md`, e.g. `hu_lora_2106.09685` |
| My ARI numbers differ from the reference | Different `--k`, a different explainer library, or edited code | Compare the `explainers_sha256` in both `cluster_agreement.json` files first |
| Same hash, same `--k`, but a link ARI differs in the second or third decimal on another machine | The link graph has several components, so the zero eigenvalue repeats and the eigensolver may return any basis for it; rounding can then move one boundary paper in k-means (in my check, rotating that basis moved seed 2 of the 157-explainer run from 0.5697 to 0.5728) | Report the machine with the number; compare means and ranges, not single seeds |
| "I have no advisor. Who reads my meeting page?" | — | A mentor, a reading group or the critique loop; record who. Part 4 builds the full substitute |
| "My collaborator wants to be first author but did less" | No order rule was agreed in advance | Use the written contribution log and the venue's criteria; agree the rule before the next project |

### 📓 Act: the researcher's log

Write the entry in `work/phd/log.md` (your work; never under `runs/research/reference/`) using [`research_log_template.md`](../code/research/research_log_template.md):

```text
Date (include timezone):
Question: do links or words recover the explainer library's topic folders better?
Prediction (from Think, unedited):
Setup: lit_map.py experiment, k=8, seeds 0-9, 200 permutations; explainers sha256 (first 16): ____
Result: keyword ARI mean/sd ____ ; link ARI mean/sd ____ ; null p95 ____
Interpretation (observation vs explanation):
Surprise:
Prediction score: hit / near / miss (criterion: direction, then each ARI within 0.1)
Decision: which cluster I will read across my inherited folders, and why
Next: one discriminating action (e.g. citation-based links), cost ceiling, stopping rule
```

Score your prediction against what you wrote before running. The author has no score to compare: no prediction was logged before the reference run, which is exactly the record a reviewer would ask for and not find. Also add a dated draft thesis statement under `## Thesis statement history`, even if it is only a guess.

**What changed my mind — dated 2026-10-06.** In the earlier 114-explainer run (local/historical artifact omitted), k = 8 matched eight topic folders: link ARI mean 0.5431, SD 0.0035, range [0.5353, 0.5450]; keyword mean 0.1666, SD 0.0367, range [0.1131, 0.2029]. That run supported range separation, with 384 links and null p95 0.0190. The later 157-explainer run added the research-craft shelf: link mean 0.6073 and keyword mean 0.3207 at k = 8, but overlapping ranges at every tested k. I therefore withdraw the earlier claim of seed-range separation for the enlarged corpus. The old measurements remain valid for their archived corpus; they do not license the same conclusion for the new one. This is a change of conclusion, not a retroactively scored prediction.

**What changed my mind again — dated 2026-12-08.** Ten Karpathy essay explainers joined the library after the snapshot. On the 167-explainer checkout (hash `e1365f1b125ce076`) the k = 8 link range is [0.6827, 0.7159] and the keyword range is [0.1496, 0.4682]; the ranges also separate at k = 6, 9 and 12 (table in the Do block). So the range-separation claim holds for the 114- and 167-explainer corpora and fails for the 157-explainer corpus. I do not restore it as a general claim: three corpora gave two answers, which shows the criterion is sensitive to which explainers are in the library. The next discriminating step is unchanged: citation links that the folder authors did not write.

Open questions this part leaves:

- Do real citation links reproduce the link-versus-words gap? Start from the reference lists of the hub papers: the [Transformer explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md) and the [GPT-3 explainer](../paper/explainers/brown_gpt3_2005.14165.md).
- Why are the interpretability explainers a closed island? Read the [IOI circuit explainer](../paper/explainers/wang_interpretability_in_the_wild_ioi_2211.00593.md) and ask what it should link to outside its folder.
- Does a short learning-rate screen pick the long-run winner? The worked proposal starts it; the [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) supplies the schedule-length caveat, and [Chapter 52](52_your_research_project.md) the project plan.
- How do reviewers at AI venues judge the proposals and papers this craft produces? That is [Part 3](00_phd_research_3_phd_research_in_ai.md).

**Submit for critique.** Render the critique prompt with your files, paste it into Claude or Codex with [`rubric.md`](../code/research/rubric.md), and record the critique and your three-line response (agree / disagree with evidence / next step) in the log:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/phd/log.md ABSTRACT=work/phd/abstract.md \
  RESULTS=work/phd/cluster_agreement.txt RAW=work/phd/lit_map.md \
  > work/phd/critique_prompt.txt
```

Run a second round on `literature_review.md` and `research_proposal.md` with the TASK line changed to "critique this proposal: are the predictions falsifiable, is the gap supported by the search log, and what is the strongest competing work it missed?". The checker confirmed the form; this round is for the substance.

## ✅ Check yourself

1. What three properties make a question thesis-scale rather than project-scale? *(Others care about the answer; you have an attack — a concrete first move; and answering it opens further questions you could also attack, so it can sustain several projects.)*
2. Why is the explainer link graph not a citation graph, and what number shows it? *(Edges are curated links written for the tutorial and can point forward in time; 205 of 497 edges point forward in the 157-explainer run; inspect source versions and actual reference lists before treating any edge as a citation.)*
3. What does an ARI of 0 mean, and why is it preferred over purity here? *(Agreement no better than random labels with the same cluster sizes; purity rises mechanically as clusters get smaller and more numerous, ARI corrects for chance.)*
4. What is the difference between a hypothesis and a prediction in a proposal? *(A hypothesis is a proposed explanation; a prediction is an observable consequence with a threshold under stated conditions. Two rival hypotheses must predict different observations, or the design cannot separate them.)*
5. Under the ORI definitions, is dropping two disagreeing seeds from a table misconduct? *(It can be falsification — "changing or omitting data or results such that the research is not accurately represented" — unless the exclusion rule was set in advance and reported; honest error is not misconduct, which is why records of when exclusions were decided matter.)*
6. Name two authorship criteria shared by the ICMJE, ACM and NIH standards. *(A substantial intellectual contribution, and accountability for the work; all three also involve drafting, revising or approving the manuscript.)*
7. Your study pays crowdworkers to rate model outputs. Which definition makes it human-subjects research, and who decides whether it is exempt? *(45 CFR 46.102: information obtained through interaction with living individuals for generalizable knowledge; the institution's IRB decides exemption, not the researcher. NeurIPS also expects appropriate compensation.)*
8. Why write the dissertation introduction last, and what do you keep from the start instead? *(The thesis and contributions are only precise after the projects finish; writing them first invites bending the evidence. Keep a dated thesis-statement history and weekly memos, and write the introduction from them.)*

## Sources

Every page below was opened on 2026-12-08 unless the entry says otherwise. Quotations in this part were compared with the page text character for character, apart from typographic apostrophes and the ellipses shown.

**Primary sources**

1. Richard W. Hamming, "You and Your Research", transcription of the Bell Communications Research Colloquium Seminar, 7 March 1986. <https://www.cs.virginia.edu/~robins/YouAndYourResearch.html>. Used in §P2.1 (important problems, "attack") and §P2.6 ("Great Thoughts Time": "When I went to lunch Friday noon, I would only discuss great thoughts after that").
2. Andrej Karpathy, "A Survival Guide to a PhD", 7 September 2016. <http://karpathy.github.io/2016/09/07/phd/>. Used in §P2.1 and §P2.7. The "reasonable attack" sentence is Hamming's; Karpathy quotes it.
3. PRISMA, "PRISMA 2020 flow diagram". <https://www.prisma-statement.org/prisma-2020-flow-diagram>. Used in §P2.2.
4. DARPA, "The Heilmeier Catechism" (eight questions). <https://www.darpa.mil/about/heilmeier-catechism>. Used in §P2.3.
5. Center for Open Science, "Preregistration". <https://www.cos.io/initiatives/prereg>. Used in §P2.3.
6. National Institutes of Health, Office of the Director, *Guidelines and Policies for the Conduct of Research in the Intramural Research Program at NIH*, Ninth Edition, 2025 (72-page PDF). <https://oir.nih.gov/system/files/media/file/2026-09/guidelines-conduct_research.pdf>. Used in §P2.5 (records), §P2.7 (disagreement, ombudsman) and §P2.8 (authorship criteria, order, collaboration checklist); all eighteen quoted phrases were found in the PDF text.
7. Catrin Pedder Jones, "Climbing out of the valley", *The Psychologist* (British Psychological Society), 14 January 2019. <https://www.bps.org.uk/psychologist/climbing-out-valley>. Used in §P2.6.
8. International Committee of Medical Journal Editors, "Defining the Role of Authors and Contributors". <https://www.icmje.org/recommendations/browse/roles-and-responsibilities/defining-the-role-of-authors-and-contributors.html>. Used in §P2.8.
9. SIGCSE Technical Symposium 2025, "Authorship Policies" (reproduces the ACM authorship criteria; ACM's own policy page refused the fetch again on 2026-12-08). <https://sigcse2025.sigcse.org/info/authorship-policies>. Used in §P2.8.
10. NISO, "CRediT: Contributor Roles Taxonomy". <https://credit.niso.org/>. Used in §P2.8.
11. Teja Tscharntke, Michael E. Hochberg, Tatyana A. Rand, Vincent H. Resh and Jochen Krauss, "Author Sequence and Credit for Contributions in Multiauthored Publications", *PLoS Biology* 5(1): e18, 2007. <https://doi.org/10.1371/journal.pbio.0050018>. Used in §P2.8.
12. U.S. Office of Research Integrity, "Definition of Research Misconduct". <https://ori.hhs.gov/definition-research-misconduct>. Used in §P2.9.
13. 45 CFR 46.102, "Definitions for purposes of this policy" (the Common Rule), as published by the Legal Information Institute, Cornell Law School. <https://www.law.cornell.edu/cfr/text/45/46.102>. Used in §P2.9.
14. NeurIPS, "NeurIPS Code of Ethics" (page titled "Ethics Guidelines"). <https://neurips.cc/public/EthicsGuidelines>. Used in §P2.9.
15. Danqi Chen, *Neural Reading Comprehension and Beyond*, PhD dissertation, Stanford University, December 2018 (156-page PDF). <https://www.cs.princeton.edu/~danqic/papers/thesis.pdf>. Used in §P2.10; chapter titles, the "based on our work" notes, the contributions sentence and the four readers were found in the PDF text.
16. Ashish Vaswani et al., "Attention Is All You Need", 2017, footnote on the first page (repository copy `paper/attention_is_all_you_need.txt`). Used in §P2.8.

**Secondary sources to expand with**

- Wayne C. Booth, Gregory G. Colomb, Learner M. Williams and others, *The Craft of Research* (University of Chicago Press): from topic to question to problem, and how to build a research argument.
- Ulrike von Luxburg, "A Tutorial on Spectral Clustering", *Statistics and Computing* 17, 2007 ([arXiv:0711.0189](https://arxiv.org/abs/0711.0189)): the graph Laplacians, RatioCut and Ncut behind the §P2.2 primer.
- Lawrence Hubert and Phipps Arabie, "Comparing Partitions", *Journal of Classification* 2, 1985: the adjusted Rand index used in §P2.2.
- Matthew J. Page et al., "The PRISMA 2020 statement: an updated guideline for reporting systematic reviews", *BMJ* 372:n71, 2021: the full reporting guideline behind the flow diagram.
- National Academies of Sciences, Engineering, and Medicine, *Fostering Integrity in Research* (2017): misconduct, questionable practices and authorship across fields.
- 42 CFR Part 93 (Public Health Service Policies on Research Misconduct): the regulation the ORI definitions come from.
- 45 CFR 46.104: the exemption categories that §P2.9 mentions but does not quote.

**Unverified claims**

- The American Mathematical Society's 2004 statement on joint research (§P2.8): <https://www.ams.org/profession/leaders/CultureStatement04.pdf> served a connection check instead of the PDF on 2026-12-08, so the three quoted figures were not re-read that day. A web search that day also turned up a copy described as revised in 2015 with different figures; that copy could not be opened either. Check the current AMS text before quoting the percentages.
- The secondary sources above are listed from their published citations; they were not opened on 2026-12-08 (unverified).
- Inger Mewburn's original 2012 blog post (§P2.6) was not retrieved.

Next: [PhD research 3: PhD research in AI →](00_phd_research_3_phd_research_in_ai.md)
