# Writing 1: Grammar and style for technical, thesis and AI writing

> **Level:** 101 to 401; assumes that you can open a text file and run a command.
> **Goal:** Write sentences whose grammar, emphasis, quantities, and uncertainty preserve the claim you intend.
> **Code:** [prose_lint.py](../code/writing/prose_lint.py), [drills](../code/writing/drills/), and [tests](../code/writing/test_writing_1.py).
> **Time:** Approximately 12 to 16 hours, spread over several writing sessions.

Technical writing lets another person reconstruct a thought without asking its author to translate it. Grammar supplies the relationships; style controls how much effort reconstruction takes. You need both when a sentence contains a model, an optimizer, a dataset, and a result. A misplaced modifier can assign an action to the wrong actor. A missing article can turn one experimental configuration into a claim about every configuration. A vague pronoun can leave a reader unsure whether the improvement belongs to the model or its evaluation.

You do not need a prestigious education or a particular accent to learn these skills. You need explicit distinctions, repeated practice, and feedback on meaning. We start with subjects and verbs, then move toward editing paragraphs without changing their scientific content. Artificial intelligence (AI) and machine learning (ML) supply the examples. Their specialized nouns make the work concrete; the same grammar applies to a thesis in another field.

Keep three categories separate. A **grammar rule** concerns sentence structure, such as subject–verb agreement. A **usage choice** admits more than one established form, such as singular or plural agreement with `data`. A **house style** chooses one acceptable form for consistency, such as a space before a percent sign. A linter warning can concern any of these. A warning does not establish a false claim, and a clean report does not establish a true claim.

The course uses American spelling, plural `data`, `pretrained`, and `fine-tuning`. The course avoids em dashes in running prose and follows the International System of Units (SI) spacing convention for percentages. These choices make practice consistent. A journal or institution may require different choices. Preserve a source's spelling in quotations and preserve executable identifiers exactly.

**Example contract.** Examples marked **constructed** are teaching sentences, not measured findings. Their numbers illustrate grammar or arithmetic only. Real excerpts carry repository paths. An edit of a real excerpt preserves its evidential scope; it does not diagnose a named author's competence. Fenced examples also keep deliberate mistakes out of the course's prose-lint score. The linter still checks ordinary quotations and tables.

Your files belong in `work/writing/`. Author reference artifacts belong in `runs/research/reference/writing/part1/`. Start a `style_sheet.md` and an `error_log.md` in your reader directory. Record a recurring habit, the relevant rule, your original sentence, your correction, and the reason. A style sheet records choices; an error log records things you personally need to practice.

The four levels form a ladder, not four kinds of writer. Level 1 identifies sentence relationships. Level 2 repairs sentences while preserving meaning. Level 3 edits connected paragraphs. Level 4 edits an abstract and defends every substantive change. Section W1.11 gives drills, answer keys, and gates that require your own work.

## W1.1 What technical English is for

> **Mental model:** A sentence guides the reader through a sequence of commitments about actors, actions, and evidence.
> **Replace:** Difficult subject matter requires difficult syntax.
> **Do now:** Underline the actor and action in one sentence from your latest notebook.

Working memory is the information a reader keeps available while connecting the current phrase to earlier phrases. You cannot assume a fixed capacity shared by all readers. You can reduce unnecessary demands on it. A reader who holds an unfinished subject must wait for the verb. A reader who encounters an unexplained symbol must guess or search backward. A reader who encounters a vague comparison must reconstruct the missing baseline.

The **topic position** establishes what the sentence concerns. The **stress position**, usually near the end of a clause or sentence, gives information prominence. Gopen and Swan connect these positions to reader expectations. They also advocate keeping subjects near verbs and arranging familiar context before new information. Treat these as interpretive tendencies, not mechanical laws. [from docs: Gopen and Swan, *The Science of Scientific Writing*, American Scientist 78 (November–December 1990), pages 550–558, [reprint hosted at Tufts](https://www.cs.tufts.edu/comp/150FP/archive/george-gopen/sci.html), accessed 2026-12-08].

### W1.1.1 Put the reader's current topic first

**Rule.** Begin with the entity the reader already expects to hear about, unless a deliberate contrast needs another opening. **Why.** The opening tells the reader where to attach the next fact. A grammatically correct sentence can still send the reader to the wrong mental shelf.

**Before → after; constructed.** The preceding sentence discusses the causal mask.

```text
Before: Future-token access is prevented by the causal mask.
After: The causal mask prevents access to future tokens.
```

The correction makes the mask both the topic and the actor. The passive version could be suitable after a sentence about future-token access. Context, rather than an isolated preference for active voice, decides which ordering helps. **Trap.** Replacing every opening with `we` produces an account of the researchers when the paragraph concerns a mechanism. **Drill pointer:** 1 and 31.

Try the same decision with a methods paragraph. If its topic is the dataset, start with the dataset or its examples. If its topic is your filtering decision, start with your team and the decision. The words can describe the same event while placing different questions in the foreground.

### W1.1.2 Give the sentence ending a job

**Rule.** Put the information that deserves emphasis near the end, and remove trailing administrative details that steal that emphasis. **Why.** Readers often use the end to decide what changed or what they should retain.

**Before → after; constructed.**

```text
Before: The decoder cannot access future tokens in our implementation.
After: In our implementation, the decoder cannot access future tokens.
```

The edit makes the access restriction the destination. Keep the original if the disputed point is whether the restriction holds in *our implementation*. Evaluate emphasis against the question under discussion. **Trap.** Moving a limitation out of the ending must not hide it. Put consequential limitations in their own sentence when necessary. **Drill pointer:** 2 and 32.

A good ending need not be dramatic. The ending can be an exact parameter, a named failure mode, or a bounded negative result. Avoid endings that merely announce importance. The reader needs the fact that makes the observation matter, not your assurance that it matters.

### W1.1.3 Keep the subject close to its verb

**Rule.** Move long intervening qualifications after the main action or into another sentence. **Why.** A subject creates an expectation for a predicate, the part that says something about that subject. Interruptions postpone completion of that relationship.

**Before → after; constructed.**

```text
Before: The encoder, after tokenization, padding, embedding lookup, and the addition of position vectors, receives the batch.
After: The encoder receives the batch after tokenization, padding, embedding lookup, and the addition of position vectors.
```

Both versions are grammatical. The second lets the reader establish the main action before processing the preparation steps. If those steps are central to the paragraph, give them a separate sentence instead. **Trap.** Proximity is not permission to erase a qualification that changes the claim. **Drill pointer:** 3 and 33.

When editing, temporarily bracket everything between the subject and its finite verb. A finite verb carries tense or combines with an auxiliary that carries tense. Read the remaining sentence. If it now reveals a weak or missing action, repair that problem before restoring the qualifications.

### W1.1.4 Give each sentence one governing purpose

**Rule.** Let a sentence make one main move, with supporting clauses attached to that move. **Why.** Multiple independent claims compete for attention and make the reader infer their relationship.

**Before → after; constructed.**

```text
Before: We trained the decoder, the tokenizer changes the vocabulary, and evaluation excludes padding.
After: We trained the decoder with the revised tokenizer. During evaluation, we excluded padding positions.
```

The edit separates setup from evaluation. The revision also leaves a question: what vocabulary change matters? Add that detail where the tokenizer enters the method, rather than inserting an unrelated claim here. **Trap.** One idea does not mean one fact, one clause, or one short sentence. A conditional can require several clauses to express a single relationship. **Drill pointer:** 4 and 34.

The linter flags sentences longer than thirty words. The threshold prompts inspection; it is not a grammar boundary. A short sentence with an undefined acronym can be harder than a longer sentence with a clear actor and familiar terms. Avoid chopping a conditional into fragments merely to lower the count.

### A published pattern and a measured baseline

In `paper/attention_is_all_you_need.txt`, §3.2.1 first names the attention function's inputs, then describes its output. That pattern gives a reader a typed interface before the operational detail. Study the sequence of definitions rather than copying the sentence. Section 3.1 similarly introduces the encoder before describing its repeated layers. These are useful ordering patterns for your own architecture prose.

The paper's extracted text includes references, tables, headings, and extraction artifacts. Our baseline is therefore a measurement of this text file under this extractor, not a judgment of the published paper. The author reference report records its line-level warnings. Avoid ranking writers by their passive percentages or trying to match this distribution.

**[run here]** The exact baseline appears below after the reproducible command.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/prose_lint.py paper/attention_is_all_you_need.txt --stats --out /tmp/writing-paper-lint.md
```

```text
{"flags": 291, "mean_length": 13.85, "passive_percent": 6.64, "sentences": 452, "words": 6262}
291 flags; budget 10; report: /tmp/writing-paper-lint.md
```

Before proceeding, read one paragraph of the paper aloud. Identify its opening topic, final emphasis, and longest subject–verb separation. Explain how those choices serve its reader. Do not manufacture an error simply because a sentence violates a heuristic.

## W1.2 The sentence, completely

> **Mental model:** Grammar specifies who does what, how clauses connect, and which words modify which entities.
> **Replace:** A sentence is any stretch of text that sounds complete when spoken.
> **Do now:** Write a subject, a finite verb, and any required object for your current experiment.

A **subject** names what the clause says something about. A **verb** expresses an action, event, or state. An **object** completes certain verbs by naming what the action affects. A **complement** supplies information required by the verb or another expression. In `The loss remained stable`, `stable` is a complement, not an object. In `We measured loss`, `loss` is the object. In `Loss decreased`, the verb needs no object.

A **clause** normally contains a subject and a verb. An **independent clause** can stand as a sentence. A **dependent clause** cannot stand alone in ordinary expository prose. A **phrase** functions as a unit without forming a complete finite clause. A noun phrase can contain a determiner, modifiers, and a head noun. The head, rather than the nearest noun, usually controls agreement.

### W1.2.1 Build complete clauses and connect them deliberately

**Rule.** Give each prose sentence an independent clause; connect additional clauses with suitable punctuation or conjunctions. **Why.** Readers need both the main assertion and the logical status of supporting information.

**Before → after; constructed.**

```text
Before: Because the validation loss increased.
After: We stopped the run because the validation loss increased.
Before: The loss fell, the accuracy remained unchanged.
After: The loss fell, but the accuracy remained unchanged.
```

The first original is a fragment because `because` makes its clause dependent. The second is a comma splice: a comma alone joins two independent clauses. A period or semicolon would also repair it, with a different emphasis. **Trap.** A heading, table label, or commit subject can intentionally be a fragment. Genre determines whether completion is necessary. **Drill pointer:** 5 and 16.

Relative clauses modify nouns. In `the checkpoint that minimized validation loss`, the relative clause identifies a checkpoint. In `the checkpoint, which we archived,`, the clause adds information about an already identified checkpoint. Infinitive phrases such as `to reduce memory use` describe purposes or complete verbs. Participial phrases such as `using cached keys` describe an action without independently establishing its subject. That missing subject becomes important in W1.2.5.

### W1.2.2 Put the action in the verb

**Rule.** Replace a weak verb plus an action noun with a direct verb when the action is the point. **Why.** A nominalization turns an action into a noun. The conversion can hide the actor, add words, and make the sentence's main verb uninformative.

**Before → after; constructed.**

```text
Before: We performed an evaluation of the decoder.
After: We evaluated the decoder.
Before: We made a comparison of the losses.
After: We compared the losses.
```

Useful conversions include `conduct an analysis` to `analyze`, `perform optimization` to `optimize`, and `provide an explanation` to `explain`. Choose the verb that matches the actual action. `Estimate`, `measure`, and `calculate` are not interchangeable. **Trap.** Do not eliminate established objects of study. In `The evaluation excludes padded tokens`, `evaluation` names a procedure that the paragraph discusses. **Drill pointer:** 6 and 17.

Suffixes such as `-tion`, `-ment`, and `-ance` offer clues, not diagnoses. `Attention` names a mechanism; `experiment` can name an artifact or event. The linter combines suffixes with nearby weak verbs to narrow the prompt. The heuristic still misses many nominalizations and flags some legitimate nouns. Explain the sentence's action before accepting its suggestion.

### W1.2.3 Make the verb agree with the head subject

**Rule.** Match singular subjects with singular verbs and plural subjects with plural verbs. **Why.** Agreement signals which noun controls the clause even when other nouns intervene.

**Before → after; constructed.**

```text
Before: The set of models are small.
After: The set of models is small.
Before: Each of the runs are complete.
After: Each of the runs is complete.
Before: The data is available.
After: The data are available.
```

`Set` is singular; `of models` describes the set. `Each` selects individual members and takes singular agreement. The final edit follows our house choice. Merriam-Webster documents both plural count usage and singular mass usage for `data`; do not mark every singular instance as ungrammatical. [from docs: [data](https://www.merriam-webster.com/dictionary/data); (unverified) on 2026-12-08, see Sources]. **Trap.** A nearby plural noun can attract the verb away from its subject. **Drill pointer:** 7, 18, and 19.

With `neither ... nor`, agreement commonly follows the nearer subject when the coordinated subjects differ in number. The result can sound awkward. Prefer a recast that avoids the conflict: `The encoder failed, and the decoders failed too` when that is the intended claim. When both alternatives are singular, use a singular verb: `Neither the encoder nor the decoder converges`. A quantity treated as one amount also takes singular agreement: `Ten seconds is too short`. A plural label does not automatically imply multiple grammatical subjects.

### W1.2.4 Give every pronoun a recoverable referent

**Rule.** Use a pronoun only when the reader can identify the intended noun or proposition without guessing. **Why.** A pronoun is a pointer; competing antecedents make the pointer ambiguous.

**Before → after; constructed.**

```text
Before: We compared the adapter with the baseline after it converged.
After: After the adapter converged, we compared it with the baseline.
Before: The loss increased after we changed the tokenizer. This was unexpected.
After: The increase in loss was unexpected.
```

The first edit chooses the adapter as the intended antecedent. If the baseline converged first, the correct repair differs. The second edit names the observation rather than asking `this` to summarize an uncertain stretch of text. **Trap.** An editor cannot infer the intended antecedent reliably from grammar alone. Ask the author or retain alternatives when the evidence is missing. **Drill pointer:** 8 and 20.

`This increase`, `this comparison`, and `this limitation` often work better than bare `this`. The noun classifies the preceding information. `It` can also be a grammatical placeholder, as in `It is useful to inspect the mask`; no antecedent is necessary there. A linter that flags every sentence beginning with `it` cannot distinguish these functions reliably. Treat its report as a question about reference, not an instruction to ban pronouns.

### W1.2.5 Attach modifiers to the entity they describe

**Rule.** Make the grammatical subject the actor of an introductory action phrase, and place other modifiers beside their intended targets. **Why.** Readers assign an opening participial phrase to the subject that follows it.

**Before → after; constructed.**

```text
Before: Using a learning rate of 1e-3, the loss diverged.
After: When we used a learning rate of 1e-3, the loss diverged.
Before: We only evaluated the decoder on the held-out set.
After: We evaluated the decoder only on the held-out set.
```

The loss cannot use a learning rate. The first repair supplies the researchers as the actors. In the second, the edit makes the dataset restriction explicit. If `only` means that you evaluated but did not train the decoder, place it before `evaluated` and explain the contrast. **Trap.** Moving a modifier can change which experiment the sentence describes. **Drill pointer:** 9 and 21.

Check `using`, `based on`, `after training`, and `compared with` at sentence openings. Check `only`, `almost`, `respectively`, and `in the final layer` inside sentences. Read each modifier beside every plausible target. If two readings remain scientifically plausible, replace the compressed phrase with a clause that names its subject.

### W1.2.6 Coordinate grammatical equals and comparable quantities

**Rule.** Use parallel forms for parallel functions, and compare entities of the same kind. **Why.** Readers interpret coordination as an instruction to align items.

**Before → after; constructed.**

```text
Before: We tokenize the corpus, training the model, and evaluation is repeated.
After: We tokenize the corpus, train the model, and repeat the evaluation.
Before: Our model's latency is lower than the baseline.
After: Our model's latency is lower than the baseline's latency.
```

The list now contains three verbs governed by `we`. The comparison now aligns latency with latency, rather than latency with a model. **Trap.** Parallel grammar can conceal unequal experimental conditions. Similar sentence shapes do not establish matched hardware, datasets, or budgets. **Drill pointer:** 10 and 22.

For `both ... and`, `either ... or`, and `not only ... but also`, place corresponding elements after each half. Compare `both reduces memory and latency` with `reduces both memory use and latency`. The latter makes the objects parallel. Use `respectively` only when the two ordered lists are short and their alignment is unmistakable. Otherwise state the pairs directly.

## W1.3 Tense, voice, mood and person

> **Mental model:** Verb choices locate claims in time, assign agency, and mark how strongly evidence supports them.
> **Replace:** Scientific prose requires past tense, passive voice, and no personal pronouns everywhere.
> **Do now:** Label a draft sentence as observation, standing claim, document navigation, or hypothesis.

**Tense** relates a verb to time. **Aspect** describes how an event unfolds or relates to another time, as in the completed experience signaled by the present perfect. **Voice** changes how participants occupy subject and object positions. **Mood** distinguishes assertions, instructions, and possibilities or counterfactuals. You need not memorize every grammatical label before writing. You do need to notice when a change in form changes the claim.

### W1.3.1 Choose tense from the claim's role

**Rule.** Use present tense for the paper's contents and claims you present as currently applicable. Use past tense for completed procedures and observations. Use present perfect for relevant prior activity without a specific finished time. **Why.** These choices separate the enduring document from events in its experimental history.

**Before → after; constructed.**

```text
Before: Section 3 described the encoder. Yesterday, we train it.
After: Section 3 describes the encoder. Yesterday, we trained it.
Before: Several studies evaluated this hypothesis over the years and continue to do so.
After: Several studies have evaluated this hypothesis.
```

The second edit focuses on accumulated work relevant now; it does not claim the work has stopped. A dated study can take the simple past: `The study evaluated the hypothesis in its original setting`. **Trap.** Present tense can accidentally universalize a result from one run. **Drill pointer:** 11 and 23.

A results paragraph may legitimately mix tenses. `Loss decreased` reports an observation. `Figure 2 shows the decrease` describes the document. `The decrease suggests sensitivity to initialization` gives the present interpretation. Consistency means that each choice has a reason, not that every verb has the same form. Avoid switching tense midway through one procedure without a change in temporal viewpoint.

### W1.3.2 Use voice to control attention and responsibility

**Rule.** Prefer active voice when the actor matters; use passive voice when the object should remain the topic or the actor is unknown or irrelevant. **Why.** Voice changes the information order without necessarily changing the event.

**Before → after; constructed.**

```text
Before: The outliers were removed.
After: We removed runs that exceeded the predeclared divergence threshold.
Before: Someone corrupted the checkpoint during transfer.
After: The checkpoint was corrupted during transfer; the cause remains unknown.
```

The first repair states responsibility and a criterion. The repair requires an actual predeclared criterion; otherwise remove that word. The second avoids inventing a human cause. **Trap.** Active voice is not automatically honest, and passive voice is not automatically evasive. **Drill pointer:** 12 and 24.

A passive generally combines a form of `be` with a past participle, often allowing a `by` phrase. `The model was trained by our team` is passive. `The model was unstable` contains a linking verb and adjective, not passive voice. Some participles behave as adjectives, making the boundary contextual. The linter cannot settle that boundary. Preserve a suitable passive and explain the decision in your error log.

### W1.3.3 Use person to state contribution accurately

**Rule.** Let `I` identify an individual action and `we` identify a real collective or an explicitly inclusive explanation. **Why.** Personal pronouns can clarify responsibility more efficiently than phrases such as `the present author`.

**Before → after; constructed.**

```text
Before: The author conducted the implementation independently.
After: I implemented the model independently.
Before: We collected the dataset. [Only one thesis author did so.]
After: I collected the dataset; the group designed the annotation protocol.
```

A thesis can distinguish the candidate's contribution from collaborative work. An inclusive `we` can invite a reader through a derivation, but should not blur experimental authorship. **Trap.** Do not replace every `we` in a coauthored paper with `I` when adapting it into a thesis. State the chapter's provenance and individual contribution. **Drill pointer:** 25.

Institutional permission for first person is **(unverified)** here. The [Carnegie Mellon University doctoral handbook](https://ml.cmu.edu/current-students/mld-doctoral-student-handbook-f24.pdf) was reachable, but did not establish a general pronoun rule. The browsing tool could not retrieve the [Cambridge research student guide](https://www.cst.cam.ac.uk/files/cpgs_guide_2025-26.pdf). Neither supports a claim that all theses must use `I` or `we`. Check your current departmental handbook and supervisor's convention. For dissertation structure, continue to [PhD research 2, §P2.10](00_phd_research_2_the_craft_of_doctoral_research.md#p210-the-dissertation-as-an-artefact).

### W1.3.4 Match mood and hedging to evidence

**Rule.** State observations directly, and mark hypotheses, possibilities, and generalizations with the uncertainty they deserve. **Why.** A reader needs to distinguish what happened from your explanation of why it happened.

**Before → after; constructed.**

```text
Before: The lower loss proves that the architecture generalizes better.
After: The lower validation loss suggests better generalization on this split.
Before: The method clearly and significantly improves performance.
After: The method reduced validation loss in this comparison.
```

The first correction narrows the inference. The second removes unsupported emphasis but still needs the measured values and comparison conditions. `May` expresses possibility; `can` often expresses ability; `should` can express expectation or recommendation. Name the intended relation. **Trap.** Adding `may` to an unsupported claim does not supply evidence. **Drill pointer:** 13 and 26.

Use `we hypothesize` before a mechanism you have not established. Use `would` for a consequence under a stated condition. Reserve `proves` for an actual proof with stated assumptions. Statistical significance requires a defined analysis, not an enthusiastic adjective. The linter only checks for nearby cue words; it cannot verify the test. Read [Chapter 63](63_evaluating_research_claims.md) for statistical and evidential judgment. Here your task is to make the sentence accurately reveal that judgment.

## W1.4 Articles and determiners

> **Mental model:** Determiners tell the reader whether a noun denotes a kind, an instance, or an identifiable thing.
> **Replace:** Articles merely decorate completed technical content.
> **Do now:** Circle each singular count noun in a draft paragraph and check what introduces it.

A **determiner** helps specify a noun's reference. Articles are `a`, `an`, and `the`; other determiners include `this`, `each`, `some`, and possessives such as `our`. A **count noun** names things treated as separate instances: a model, two models. A **mass noun** names something treated as an undivided quantity or concept: information, attention, software. Some nouns have both uses. `An experience` names an event; `experience` can name accumulated knowledge.

### W1.4.1 Supply a determiner for a singular count noun

**Rule.** A singular common count noun normally needs an article or another determiner. **Why.** The reader needs to know how the instance enters the discourse.

**Before → after; constructed.**

```text
Before: We trained transformer on corpus.
After: We trained a transformer on a corpus.
Before: We evaluated a our model.
After: We evaluated our model.
```

The first correction introduces unspecified instances. Replace `a` with `the` when the reader can already identify the transformer or corpus. The second removes competing determiners. **Trap.** Proper names and noun modifiers follow different patterns; `transformer training` does not require an article before `transformer`. **Drill pointer:** 14 and 27.

Choose `a` or `an` by the next sound, not the next letter. Say `an encoder`, `a decoder`, and `an attention layer`. An acronym pronounced with an initial vowel sound takes `an`; one pronounced with a consonant sound takes `a`. Write the phrase as you would say it. Do not let a silent initial letter determine the article.

### W1.4.2 Use the definite article for identifiable reference

**Rule.** Use `the` when the reader can identify the intended instance from earlier text, shared context, or a defining phrase. **Why.** Definite reference asks the reader to retrieve rather than introduce an entity.

**Before → after; constructed.**

```text
Before: We trained a decoder. A decoder used tied embeddings.
After: We trained a decoder. The decoder used tied embeddings.
Before: We report a loss of the selected checkpoint. [Only one loss is under discussion.]
After: We report the loss of the selected checkpoint.
```

The first edit prevents the accidental introduction of another decoder. The second identifies a particular quantity. `The` can appear on first mention when identification is already sufficient: `the final checkpoint in the archive`. **Trap.** A first mention does not always require `a`, and a later mention does not always require `the`. **Drill pointer:** 28 and 35.

The article also affects scope. `A model that fits the training data can still fail on new data` states a possibility about a member of a class. `The model that fits the training data failed on new data` identifies a particular model and reports an event. Neither is a stylistic improvement of the other. Select the form that matches the intended proposition.

### W1.4.3 Use zero article for appropriate generic and mass reference

**Rule.** Use no article for generic plural nouns and many abstract or mass nouns, unless a determiner specifies a particular instance or quantity. **Why.** An unnecessary article can imply a bounded object that you have not introduced.

**Before → after; constructed.**

```text
Before: The attention can combine information across positions. [General mechanism.]
After: Attention can combine information across positions.
Before: We used a training data.
After: We used training data.
Before: Transformer require positional information. [Generic plural claim.]
After: Transformers require positional information.
```

The last sentence is a grammar example, not a universal architecture theorem. A scientific version must specify the task and what positional information means. **Trap.** `The attention mechanism` is legitimate because `mechanism` is a singular count noun and the reference may be identifiable. **Drill pointer:** 29.

Prefer `a dataset`, `an example`, or `a data point` when you need an individual countable item. Avoid `an information` and `a software`; use `a piece of information` or `a program`. These choices are lexical conventions, so a dictionary can help when intuition is uncertain. Learning a technical noun together with a natural phrase often works better than memorizing it alone.

### W1.4.4 Distinguish proper names from architecture classes

**Rule.** Preserve a model's proper name, and let the surrounding noun phrase determine whether an article belongs. **Why.** Names identify particular systems; common nouns identify categories.

**Before → after; constructed.**

```text
Before: We evaluated the GPT-2. [Model name used alone.]
After: We evaluated GPT-2.
Before: We evaluated GPT-2 checkpoint from the archive.
After: We evaluated the GPT-2 checkpoint from the archive.
```

A proper name often stands without `the`; a following common noun such as `checkpoint` can require it. `The Transformer` can refer to the architecture introduced in the original paper. Lowercase `transformer` can denote a member of the broader class. **Trap.** No universal rule says never to use an article before a model name. The name may modify an ordinary noun. **Drill pointer:** 30.

Document your naming choice once, then use it consistently. Distinguish a model family from an exact checkpoint and a software library from an architecture. Capitalization cannot repair an underspecified referent. If two checkpoints have the same family name, give the revision or a local identifier when reproducibility requires it.

## W1.5 Punctuation, exactly

> **Mental model:** Punctuation exposes the sentence's grammatical boundaries and logical attachments.
> **Replace:** Put a comma wherever you would pause for breath.
> **Do now:** Explain the grammatical job of every comma in one sentence.

Speech pauses depend on emphasis, speed, and breathing. Written punctuation must also work for a reader who hears a different rhythm. Start with clause structure. Locate the independent clause, dependent clauses, coordinated items, and parenthetical material. Then choose marks that show those relations. Read aloud afterward as a diagnostic, not as the sole punctuation rule.

The public-domain Strunk text teaches possessives, series commas, parenthetical commas, clause boundaries, and parallel form. Its compact prescriptions are useful starting points, but a modern technical writer must distinguish grammar from preference. [from docs: Strunk, *The Elements of Style*, 1920 printing, [Project Gutenberg text](https://www.gutenberg.org/cache/epub/37134/pg37134-images.html), accessed 2026-12-08]. We constructed the examples below for this course; they are not quotations from that book.

### W1.5.1 Use commas to expose structure

**Rule.** Separate series items, introductory dependent clauses, and coordinate adjectives; place a comma before a coordinating conjunction joining substantial independent clauses. **Why.** These boundaries help readers group words before they must interpret the whole sentence.

**Before → after; constructed.**

```text
Before: After the run ended we archived the weights logs and tokenizer.
After: After the run ended, we archived the weights, logs, and tokenizer.
Before: We used a small noisy dataset.
After: We used a small, noisy dataset.
Before: The loss fell but the held-out accuracy remained unchanged.
After: The loss fell, but the held-out accuracy remained unchanged.
```

Coordinate adjectives independently modify the noun; inserting `and` usually preserves their relation. Cumulative modifiers build a unit, as in `small language model`, and do not automatically take commas. **Trap.** Never separate a subject from its verb merely because the subject is long. **Drill pointer:** 15 and 36.

We use the serial comma before the final `and` in a list. Other styles permit omission in uncomplicated lists, but consistency helps. A short introductory phrase may not need a comma; an introductory dependent clause generally does. Avoid adding a comma before every `and`. In `We trained and evaluated the model`, the verbs share a subject and do not form independent clauses.

### W1.5.2 Distinguish restrictive and supplementary relative clauses

**Rule.** Leave identifying relative clauses unbracketed; set supplementary relative clauses off with commas. Our house style uses `that` for restrictive clauses about things and `which` for supplementary clauses. **Why.** The comma decision can change which objects a statement concerns.

**Before → after; constructed.** Intended meaning: we excluded only diverged runs.

```text
Before: The runs, which diverged, were excluded.
After: The runs that diverged were excluded.
```

The original presents divergence as additional information about the already identified runs. The edit uses divergence to select a subset. **Trap.** Replacing `which` with `that` without inspecting commas and intended scope can leave the real error untouched. **Drill pointer:** 37.

Restrictive `which` also has a long-established place in English, particularly outside strict American house styles. That construction is not inherently ungrammatical. The essential meaning distinction is restrictive versus supplementary, not a magical property of one word. [from docs: Merriam-Webster, [which and that](https://www.merriam-webster.com/grammar/when-to-use-that-and-which); (unverified) on 2026-12-08, see Sources]. Use `who` for people when natural. Use `whose` for possession, including inanimate possession where appropriate. For an entire preceding proposition, `which` can be ambiguous; name the observation instead.

### W1.5.3 Use semicolons and colons for different relationships

**Rule.** A semicolon can join closely related independent clauses; a colon introduces an explanation, expansion, or list after a complete introductory clause. **Why.** The marks tell readers whether two units balance or the second unfolds the first.

**Before → after; constructed.**

```text
Before: The tokenizer stayed fixed; because the comparison required a shared vocabulary.
After: The tokenizer stayed fixed because the comparison required a shared vocabulary.
Before: We changed: the batch size, schedule, and seed.
After: We changed three settings: the batch size, schedule, and seed.
Before: Loss fell, however, accuracy remained unchanged.
After: Loss fell; however, accuracy remained unchanged.
```

A semicolon cannot ordinarily attach a dependent `because` clause to its main clause. A colon should not split a verb from its required object in ordinary prose. **Trap.** `However` is not a coordinating conjunction. A comma before it does not repair a splice. **Drill pointer:** 38.

Semicolons also separate complex list items that already contain commas. Use that function when it prevents a reader from confusing within-item and between-item boundaries. If the list becomes difficult to scan, use bullets instead. In headings and form labels, colons can serve labeling functions without a complete sentence before them. Do not apply the running-prose rule indiscriminately to interface text.

### W1.5.4 Distinguish hyphens, en dashes, and em dashes

**Rule.** Use a hyphen inside suitable compounds, an en dash for selected relations or textual ranges, and alternative punctuation instead of em dashes in this course's prose. **Why.** The marks differ in grammatical function; visual similarity does not make them interchangeable.

**Before → after; constructed.**

```text
Before: The run failed—the checkpoint survived.
After: The run failed, but the checkpoint survived.
Before: See pages 10-12 for the encoder decoder comparison.
After: See pages 10–12 for the encoder–decoder comparison.
```

The first edit states the contrast explicitly. The second uses en dashes for a page range and a relation between two components. For measured quantities, prefer `to` as explained in W1.6.2. **Trap.** The minus sign in mathematics is neither an en dash nor a hyphen. **Drill pointer:** 39.

An em dash is acceptable punctuation in many styles. Our avoidance is a teaching choice that encourages you to name relations with clauses, commas, parentheses, or colons. Do not replace every em dash with a comma; that can create a splice. Reconstruct the sentence's syntax before selecting the replacement. Preserve dashes inside exact quotations and identifiers.

### W1.5.5 Hyphenate compounds to prevent misgrouping

**Rule.** Hyphenate temporary compound modifiers before nouns when needed for grouping, and preserve established spellings. **Why.** Readers need to know which words form a single modifier.

**Before → after; constructed.**

```text
Before: We compared a state of the art model with a pre-trained baseline.
After: We compared a state-of-the-art model with a pretrained baseline.
Before: We will fine tuning the model after pretraining.
After: We will fine-tune the model after pretraining.
```

Use `the state of the art` when the phrase functions as a noun. Use `fine-tune` as a verb and `fine-tuning` as a noun or participle. Our house spelling closes `pretrained`; another style can choose otherwise. **Trap.** Do not hyphenate an adverb ending in `-ly` to its adjective: `carefully tuned model`. **Drill pointer:** 40.

Chicago's public notes say that prefix compounds usually close, while acknowledging dictionary variants. They do not establish a universal rule for every technical term. [from docs: Chicago Manual of Style, [prefix compounds](https://www.chicagomanualofstyle.org/qanda/data/faq/topics/HyphensEnDashesEmDashes/faq0154.html); (unverified) on 2026-12-08, see Sources]. Check a dictionary for established compounds and a venue's style sheet for required choices. Hyphens clarify grouping, but rephrasing can work better than an extended chain of modifiers. Prefer `a model trained on a small dataset` to a densely stacked invented label.

### W1.5.6 Mark possession without inventing plurals

**Rule.** Use apostrophes for possession and contractions, not ordinary plurals. **Why.** Apostrophes distinguish a noun's relationship from its number.

**Before → after; constructed.**

```text
Before: The models loss increased, and the GPU's stopped.
After: The model's loss increased, and the GPUs stopped.
Before: The two model's outputs differed.
After: The two models' outputs differed.
Before: The decoder changed it's output.
After: The decoder changed its output.
```

A singular possessive normally adds apostrophe plus `s`. A regular plural ending in `s` adds the apostrophe after that `s`. `Its` is possessive; `it's` contracts `it is` or `it has`. **Trap.** Acronym plurals do not need apostrophes. **Drill pointer:** 41.

Some proper names and classical names have style-dependent possessive forms. Avoid making that exception central to technical prose when a simple `of` phrase works. Possession need not imply legal ownership: `the model's output` describes a relation. If an apostrophe-heavy phrase becomes hard to parse, recast it as `the output of the selected model`. Clarity takes priority over preserving one grammatical construction.

### W1.5.7 Use quotations and abbreviations consistently

**Rule.** Quote exact language accurately; use the house punctuation convention while keeping code tokens exact. Write `e.g.,` for examples and `i.e.,` for restatement. **Why.** Readers need to distinguish literal text, examples, definitions, and comparisons.

**Before → after; constructed.**

```text
Before: We tested several optimizers, i.e. Adam and momentum SGD.
After: We tested several optimizers, e.g., Adam and momentum SGD.
Before: The command prints "done." [The literal output is done without punctuation.]
After: The command prints `done`.
```

The first edit changes an incorrect exhaustive restatement into an example list. If those are the only optimizers, write `namely` or a direct list. **Trap.** Quotation punctuation must not alter executable strings or claimed outputs. **Drill pointer:** 42.

In American prose style, periods and commas normally go inside closing quotation marks. Colons and semicolons normally go outside. Question marks depend on whether the quotation itself asks the question. Logical punctuation is common in technical contexts; use code formatting to make literal tokens unambiguous. `Et al.` means additional authors; only `al.` takes a period. `Cf.` invites comparison rather than meaning an ordinary `see`. Prefer `versus` or `compared with` in prose when `vs.` creates an unnecessary abbreviation.

### W1.5.8 Keep parentheses and capitalization subordinate to meaning

**Rule.** Use parentheses for genuinely secondary material and preserve the capitalization of proper model, dataset, and software names. Use sentence case for course headings. **Why.** Typography should help the reader distinguish structure and identity.

**Before → after; constructed.**

```text
Before: We evaluate Bert on the Dataset (the held-out split contains no training examples).
After: We evaluate BERT on the dataset. The held-out split contains no training examples.
Before: Training Setup And Results
After: Training setup and results
```

The split statement matters enough to become a sentence. The model name retains its established capitals; an ordinary noun does not become a proper name merely because it is technical. **Trap.** Parentheses can hide a limitation that changes the interpretation of the main claim. **Drill pointer:** 43.

Punctuation belongs inside parentheses when an entire standalone sentence occupies them. When a parenthetical phrase sits inside a sentence, the sentence's final punctuation normally follows the closing parenthesis. Avoid nested parentheses when separate sentences can expose the hierarchy. Preserve exact dataset spellings in prose, and preserve case-sensitive filenames in code formatting. A polished capitalization pattern cannot compensate for naming the wrong dataset version.

### W1.5.9 Use whitespace as typography, not emphasis

**Rule.** Use one interword space in prose and ordinary paragraph breaks between paragraphs. **Why.** Extra spaces create inconsistent rendering and complicate diffs without adding meaning.

**Before → after; constructed.**

```text
Before: The decoder  predicts tokens.  The mask restricts attention.
After: The decoder predicts tokens. The mask restricts attention.
```

The change affects presentation, not the claim. The linter ignores indentation at the edge of a line but flags doubled spaces between visible characters. **Trap.** Literal output, aligned tables, and code can legitimately contain extra spaces. Keep those regions in code fences rather than editing the data to satisfy a prose checker. **Drill pointer:** 44.

Whitespace conventions also affect how readers scan lists. Put each substantive instruction on its own line when order matters. Keep paragraphs separate when their claims differ. Do not use repeated spaces to imitate columns in ordinary Markdown; use a table or fenced literal output. Render the document once before calling the formatting complete.

## W1.6 Numbers, units, symbols and math in prose

> **Mental model:** A quantitative sentence names a quantity, its value, its conditions, and the uncertainty attached to it.
> **Replace:** Digits alone guarantee precision.
> **Do now:** Find one number in your draft and identify its quantity, unit or scale, and comparison conditions.

A writer can copy a number perfectly and still mislead. A rate without a denominator, an improvement without a baseline, or an uncertainty without a definition leaves the scientific statement incomplete. Grammar helps attach these components to the correct quantity. Grammar cannot recover evidence that the experiment never recorded.

We constructed all numerical teaching examples below. The small arithmetic demonstration in the code verifies the percentage conversion; it does not turn the example into an experiment. Real observed values appear only with their repository source or command transcript. Follow [Writing 2](00_writing_2_the_research_paper.md#w29-results-report-the-comparison-that-answers-the-question) for complete results sections and [Writing 3](00_writing_3_from_draft_to_published.md#w33-figures-are-measurements-arranged-for-a-reader) for table and figure production.

### W1.6.1 Choose a consistent notation for each purpose

**Rule.** Use numerals for measured quantities and exact settings; write ordinary small counts in words when readability benefits. Recast prose sentences that begin with numerals. **Why.** Readers should distinguish narrative counts from values they may need to reproduce.

**Before → after; constructed.**

```text
Before: 3 runs used a learning rate of 1e-3; another used 10^-3.
After: Three runs used a learning rate of 0.001; another used the same rate.
Before: We trained for five s.
After: We trained for 5 s.
```

Use scientific notation when it makes magnitude easier to inspect. In executable code, preserve the language's notation. In prose, avoid mixing `1e-3` with `10^-3` for the same role unless you explicitly explain the equivalence. **Trap.** In some programming languages, a caret does not mean exponentiation. **Drill pointer:** 45.

A publication's number style may differ from ours. The Chicago public number guidance describes alternatives rather than one convention shared by all technical publications. [from docs: Chicago Manual of Style, [numbers](https://www.chicagomanualofstyle.org/qanda/data/faq/topics/Numbers.html); (unverified) on 2026-12-08, see Sources]. Our preference for numerals with units follows the practical needs of a reproducible method. Do not rewrite a configuration key or a quoted command to match a prose convention.

### W1.6.2 Attach units and range endpoints unambiguously

**Rule.** Put a space between a numerical value and an SI unit symbol, and make the unit's scope clear across ranges and uncertainties. **Why.** A unit belongs to a quantity, not just to the final number on the line.

**Before → after; constructed.**

```text
Before: The interval was 5-10ms; accuracy was 90%.
After: The interval was 5 ms to 10 ms; accuracy was 90 %.
Before: The delay was 5 ± 1 s.
After: The delay was (5 ± 1) s.
```

These follow the National Institute of Standards and Technology (NIST) guidance on spacing, percentages, `to` for quantity ranges, and grouping quantities with shared units. Plane-angle symbols have a special spacing exception. [from docs: NIST, [Guide to the SI, Chapter 7](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-7-rules-and-style-conventions-expressing-values), sections 7.2, 7.7 and 7.10.2, accessed 2026-12-08]. **Trap.** The typography of `±` does not explain whether the spread is a standard deviation or something else. **Drill pointer:** 46.

Unit symbols do not take plural endings or ordinary abbreviation periods. [from docs: NIST, [Guide to the SI, Chapter 6](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-6-rules-and-style-conventions-printing-and-using), sections 6.1.3 and 6.1.4]. Use `5 s`, not `5 secs.` in a unit expression. Keep case exact because prefixes and symbols are case-sensitive. A memory size may require a distinction between decimal and binary units; state the convention rather than assuming readers infer it. In an adjectival quantity containing a unit symbol, retain the number–unit space rather than inserting an English compound hyphen.

### W1.6.3 Distinguish a change by from a change to

**Rule.** Name the starting value, ending value, and denominator when reporting a change. **Why.** Absolute differences, relative changes, and percentage-point changes answer different questions.

**Before → after; constructed.**

```text
Before: Accuracy improved by 90 % from 80 %.
After: Accuracy increased from 80 % to 90 %, a gain of 10 percentage points.
Before: Error decreased to 20 % from 40 %, a decrease of 20 %.
After: Error decreased from 40 % to 20 %, a relative decrease of 50 %.
```

For the first example, the relative increase is the difference divided by the original accuracy. For the second, the relative decrease uses the original error as its denominator. The example script prints these calculations. **Trap.** `Twice as low` has no stable quantitative interpretation. Give values or a ratio instead. **Drill pointer:** 47.

Be careful with metrics whose direction differs. Lower loss and higher accuracy can both indicate improvement, but their numerical changes have opposite signs. A phrase such as `improved by` can conceal that direction. Prefer `reduced mean loss from ... to ...` or `increased accuracy from ... to ...`, then identify the evaluation set and aggregation. If the baseline is zero, a relative percentage change may lack a defined or appropriate interpretation.



Replay literal examples with `code/writing/examples.py --show N`; omit `--show` for the constructed arithmetic and abstract count. **[run here]**

```text
{"abstract_after_words": 150, "accuracy_gain_percentage_points": "10", "accuracy_relative_increase_percent": "12.500", "error_relative_decrease_percent": "50.0", "literal_example_blocks": 82}
```

### W1.6.4 Report only justified precision and defined uncertainty

**Rule.** Round displayed values to a resolution supported by the measurement and uncertainty, while retaining raw values in the data. Define every error bar or interval. **Why.** Extra decimal places can imply knowledge the experiment does not supply.

**Before → after; constructed.**

```text
Before: The score was 0.812734 ± 0.04.
After: The mean score was 0.81; the sample standard deviation across seeds was 0.04.
Before: The interval is [0.78, 0.84].
After: The bootstrap confidence interval for mean accuracy is [0.78, 0.84].
```

The second correction still requires the confidence level, sampling unit, and bootstrap method in the surrounding text. A writing edit must mark those as missing if the record does not provide them. **Trap.** A standard deviation is not a confidence interval, and neither automatically captures dataset shift. **Drill pointer:** 48.

Significant figures count meaningful digits; decimal places count positions after the decimal point. They answer different formatting questions. Exact counts can retain all digits even when measured times need rounding. Do not round intermediate values before computing a final statistic unless the method requires it. Compare rounded displays against the underlying table, especially when two methods appear tied. For inference and intervals, use [Chapter 63](63_evaluating_research_claims.md).

### W1.6.5 Integrate notation into the sentence

**Rule.** Define variables before or immediately at first use, and let an equation occupy a grammatical role in a complete sentence. **Why.** Symbols are compact nouns and relations, not an escape from syntax.

**Before → after; constructed.**

```text
Before: We scale by d_k. Where d_k key dimension.
After: Let d_k denote the key dimension. We divide each dot product by the square root of d_k.
Before: The cost equals x y. [Multiplication is intended.]
After: The cost equals x × y.
```

In rendered mathematics, write $d_k$ and use a proper multiplication symbol or standard mathematical juxtaposition. Avoid the letter `x` as a multiplication sign when it could be a variable. **Trap.** Improving grammar must not silently change a formula, its index range, or its normalization. **Drill pointer:** 49.

An equation can complete a sentence introduced by `is`, `equals`, or `we obtain`. Place a period after it when the sentence ends. Place a comma when a following `where` clause continues the sentence. Lowercase `where` when it continues that same sentence. Keep one symbol for one quantity within a scope, and announce any reuse. A notation table helps retrieval but does not replace a readable first definition.

### W1.6.6 Write captions that identify what the reader sees

**Rule.** Give captions complete sentences that identify the object, comparison, metric, and meaning of uncertainty where relevant. **Why.** Readers often encounter a figure without the paragraph that introduced it.

**Before → after; constructed.**

```text
Before: Training curves. Better with warmup.
After: Validation loss decreases during training with warmup. Curves show seed means, and shaded bands show sample standard deviations across seeds.
```

The correction still needs the number of seeds, dataset, and comparison if the figure does not identify them. Add details from the experiment, not from expectation. **Trap.** A caption can overclaim by calling a visual difference an improvement without naming what the curves measure. **Drill pointer:** 50.

Self-contained does not mean that the caption repeats the entire method. Supply enough information to interpret marks, axes, conditions, and uncertainty. Define local abbreviations that a reader cannot recover from the figure. Use the main text to explain the broader inference. See [Chapter 54, §54.6](54_communicating_like_a_researcher.md#546-writing-for-other-researchers) for the communication contract and Part 3 for figure design.

## W1.7 Words that carry the right claim

> **Mental model:** A technical word selects a proposition, not merely a tone.
> **Replace:** More formal synonyms make prose more scientific.
> **Do now:** Replace one vague result verb with the exact quantity and direction it describes.

Precision comes from selecting the right distinction. `We observed`, `we estimated`, `we assumed`, and `we proved` announce different evidential acts. `Validation loss`, `latency`, and `accuracy` name different measurements. Fancy vocabulary can obscure these distinctions just as easily as casual vocabulary. Choose the ordinary word when it preserves the technical meaning.

### W1.7.1 Give result verbs explicit objects and comparisons

**Rule.** Name the metric and baseline behind `improves`, `outperforms`, `matches`, and `reduces`. **Why.** These verbs otherwise leave the reader to choose the dimension of success.

**Before → after; constructed.**

```text
Before: The adapter outperforms the baseline.
After: The adapter has lower mean validation loss than the baseline at the same training budget.
Before: Our model matches the reference.
After: Our model's rounded accuracy equals the reference's rounded accuracy on this split.
```

The second edit avoids implying statistical equivalence from matching displayed digits. A formal equivalence claim requires its own criterion and analysis. **Trap.** A model can improve one metric while worsening another. Do not let `performance` conceal the tradeoff. **Drill pointer:** 51.

Use `accuracy` only for a defined correctness proportion or another explicitly named accuracy metric. Use `performance` as a broad category only when the paragraph then names its components. For time measurements, distinguish latency, throughput, and total training duration. A statement about one does not automatically imply a statement about the others. Replacing a broad noun with the measured quantity often makes an entire sentence easier to verify.

### W1.7.2 Separate magnitude, statistical evidence, and optimality

**Rule.** Use `substantial` for a justified practical magnitude, `statistically significant` for a specified statistical result, and `optimal` only relative to a defined objective and feasible set. **Why.** These words make distinct claims.

**Before → after; constructed.**

```text
Before: The optimal learning rate significantly improved the model.
After: The best learning rate among those tested reduced mean validation loss.
Before: The difference is substantial. [No practical threshold is stated.]
After: The difference exceeds our predeclared practical threshold.
```

The second repair is valid only if such a threshold exists. Otherwise state the difference and let the missing practical criterion remain visible. **Trap.** The best point on a grid does not establish the continuous optimum. **Drill pointer:** 52.

A mathematical optimum depends on an objective, constraints, and assumptions. A search result depends on the candidates evaluated and the measurement noise. Name those limits. `Best observed` is often the right phrase for an experiment. Even a statistically detectable difference can be too small to matter in deployment, while an uncertain estimate can be practically important enough to motivate another measurement.

### W1.7.3 Define acronyms where readers first need them

**Rule.** Expand an unfamiliar acronym on first substantive use, then use it consistently and maintain an acronym list for long documents. **Why.** The abbreviation saves space only after the reader learns what it denotes.

**Before → after; constructed.**

```text
Before: SGD trains the MLP.
After: Stochastic gradient descent (SGD) trains the multilayer perceptron (MLP).
```

Do not invent an acronym for a phrase you use only once. A thesis may need definitions again in an independently readable chapter or abstract. **Trap.** An acronym list at the end does not remove the cost of an unexplained first occurrence. **Drill pointer:** 53.

The linter checks all-capital tokens with at least three letters and recognizes a preceding expansion followed by the acronym in parentheses. The checker cannot reliably distinguish acronyms from dataset names, Roman numerals, or shouted headings. The checker also misses mixed-case abbreviations. Record justified exceptions instead of forcing absurd expansions into ordinary names. In code references, preserve identifiers and use inline code formatting. Define central processing unit (CPU) and graphics processing unit (GPU) in reader-facing explanations when your audience needs those terms.

### W1.7.4 Cut redundancy without cutting the experimental conditions

**Rule.** Remove words that duplicate an existing relation, but retain words that restrict scope or explain evidence. **Why.** Economy lowers reading effort only when the proposition survives.

**Before → after; constructed.**

```text
Before: In order to perform an evaluation, we used the same identical split.
After: To evaluate the model, we used the same split.
Before: Due to the fact that the run diverged, we stopped it.
After: Because the run diverged, we stopped it.
```

`In order to` can often become `to`; `the fact that` often disappears; `same identical` repeats a meaning. **Trap.** Removing `on this split`, `under these assumptions`, or `among tested settings` can turn a bounded result into an overclaim. **Drill pointer:** 54.

Watch `very`, `clearly`, `obviously`, `remarkably`, and `interestingly`. They often tell the reader how to react rather than what happened. Sometimes `very` belongs inside a quoted scale or `clear` describes a visual property; context matters. Replace evaluative emphasis with the observation that warrants it. For a nominalization audit, search `evaluation`, `comparison`, `implementation`, `measurement`, `optimization`, and `explanation`, then inspect their verbs rather than deleting the nouns automatically.

### W1.7.5 Choose affect, effect, comprise, and compose deliberately

**Rule.** Use the word whose grammatical function and meaning fit the claim. **Why.** Near-familiar words can reverse a relationship or replace an action with its consequence.

**Before → after; constructed.**

```text
Before: Dropout effects validation loss. [Influences is intended.]
After: Dropout affects validation loss.
Before: The layers comprise the encoder. [Whole-to-parts wording is intended.]
After: The encoder comprises the layers.
Alternative: The layers compose the encoder.
```

`Affect` commonly means influence as a verb; `effect` commonly names a result as a noun. `Effect` can also be a verb meaning bring about. [from docs: Merriam-Webster, [affect and effect](https://www.merriam-webster.com/grammar/affect-vs-effect-usage-difference); (unverified) on 2026-12-08, see Sources]. **Trap.** The noun-versus-verb shortcut has exceptions. **Drill pointer:** 55.

For conservative house usage, let the whole `comprise` its parts and the parts `compose` the whole. `Consists of` is another clear option. Merriam-Webster records broader uses, including `comprised of`; avoid presenting an editorial preference as a universal ban. [from docs: [comprise](https://www.merriam-webster.com/dictionary/comprise); (unverified) on 2026-12-08, see Sources]. When a sentence lists architecture components, the main concern is whether the list is exhaustive and whether the hierarchy is correct.

### W1.7.6 Keep common technical distinctions intact

**Rule.** Select words by the distinction they encode rather than by superficial similarity. **Why.** A small lexical substitution can change a scientific explanation.

**Before → after; constructed.**

```text
Before: The principle investigator inferred that our results imply a mechanism we directly observed. [Main investigator is intended.]
After: The principal investigator inferred a mechanism from our results.
Before: We tuned the learned parameters before training. [Learning rate is intended.]
After: We tuned the learning-rate hyperparameter before training.
```

`Principal` means main or a person in charge; `principle` names a rule. Evidence can `imply`; a reasoner can `infer`. A learned parameter and a hyperparameter occupy different roles in an optimization procedure. **Trap.** Nested optimization can blur the parameter boundary, so state the level of the procedure. **Drill pointer:** 56.

Use `fewer` with countable items and `less` with amounts: fewer tokens, less memory. Measurements treated as a single quantity can take `less`, even with a plural unit expression. `Alternative` names another option; `alternate` often describes taking turns or every other occurrence, though regional usage overlaps. `Continuous` describes uninterrupted change or extension; `continual` often describes repeated recurrence. Do not call periodic evaluation continuous monitoring unless that distinction is unimportant and clear from context.

### W1.7.7 Keep spelling and terminology consistent across the document

**Rule.** Choose a spelling variety and a term for each concept, then preserve proper names and quotations as exceptions. **Why.** Unmotivated variation makes readers wonder whether two words name two things.

**Before → after; constructed.**

```text
Before: We optimize the model and analyse the resulting behavior.
After: We optimize the model and analyze the resulting behavior.
Before: The validation set measures dev performance. [Both names denote one split.]
After: The validation set measures validation performance.
```

A British version could consistently use `optimise`, `analyse`, and `behaviour`. The choice is less important than consistency and venue compliance. **Trap.** Never alter an official title, dataset name, or imported code identifier merely to match your preferred spelling. **Drill pointer:** 57.

Terminological consistency matters more than cosmetic consistency. Do not alternate between `test` and `validation` if those words have distinct experimental roles. Do not call the same collection a `corpus`, `benchmark`, and `task` without explaining the relation. Keep a small glossary with the preferred term, definition, and allowable abbreviation. Use it during the word pass, after you have established that the claims themselves are correct.

## W1.8 Paragraphs and flow

> **Mental model:** A paragraph develops one claim through connected sentences whose relationships the reader can recover.
> **Replace:** A paragraph is a block of sentences about roughly the same topic.
> **Do now:** Write the claim of each draft paragraph in the margin without copying its opening sentence.

A topic can be broad: attention, scaling, data quality. A claim says something about that topic: a particular intervention isolates the value pathway. Paragraph unity depends on the claim, not merely on repeated vocabulary. A paragraph containing several facts about attention can still lack a governing point. Conversely, a paragraph may mention several mechanisms because they support one comparison.

### W1.8.1 Give the paragraph a governing claim

**Rule.** State or make readily inferable the claim that the paragraph develops, usually near its beginning. **Why.** The reader needs a reason to retain the supporting details.

**Before → after; constructed.**

```text
Before: We fixed the queries. We fixed the keys. We changed a value. The weights stayed fixed. The output changed.
After: The intervention isolates the value pathway. We held queries and keys fixed and changed one value coordinate. The weights therefore stayed fixed, while the output changed through the value mixture.
```

The edit names what the details collectively establish. The edit also makes the relationship between the controlled variables and the observation explicit. **Trap.** A topic sentence must not assert more than the supporting sentences warrant. **Drill pointer:** 58.

The claim need not always come first. A short transition can establish the question before the claim appears. A carefully staged explanation can build toward a conclusion. For a beginner's technical draft, however, an early governing claim makes revision easier. If you cannot write it, the paragraph may contain two claims or no claim at all. Split or develop it before polishing individual words.

### W1.8.2 Build a known–new chain

**Rule.** Connect new information to a term or relation the preceding sentence has already made available. **Why.** Readers can move forward when each sentence supplies a usable starting point for the next.

**Before → after; constructed.**

```text
Before: We introduced a causal mask. Future positions are unavailable. A softmax normalizes scores. The mask changes scores.
After: We introduced a causal mask that excludes future positions. The mask changes the corresponding scores before softmax. Softmax then assigns those positions zero weight.
```

The chain moves from mask to scores to weights. The final statement assumes an exact masking formulation; a numerical implementation needs its own qualification if that assumption fails. **Trap.** Mechanical repetition can make a paragraph dull without making it coherent. Repeat the concept the reader needs, not every noun. **Drill pointer:** 59.

In related work, maintain a known–new contract: first identify the shared problem, then the distinguishing assumption or result. Do not begin every sentence with a new author name and leave the comparison implicit. Sentence-level continuity belongs here; the taxonomy and argumentative structure of a related-work section belong in [Writing 2](00_writing_2_the_research_paper.md#w25-related-work-place-the-contribution-fairly). A citation supports a claim but cannot supply an unstated logical bridge.

### W1.8.3 Use transitions only when their logic holds

**Rule.** Choose a transition that names the actual relation: consequence, contrast, addition, example, or qualification. **Why.** A connective commits you to a relationship, not merely to smoothness.

**Before → after; constructed.**

```text
Before: The validation loss fell. Therefore, the tokenizer changed.
After: The tokenizer changed, and validation loss fell. The comparison does not isolate the tokenizer's effect.
Before: The model is smaller. Moreover, its latency is higher.
After: The model is smaller. However, its latency is higher.
```

The first edit removes an unsupported causal inference. The second highlights a contrast relevant to a likely expectation. **Trap.** `Therefore` cannot manufacture causality, and `however` cannot make two unrelated facts a useful contrast. **Drill pointer:** 60.

Use `because` when you assert a reason, `although` when a fact holds despite another, and `whereas` for a direct contrast. `Meanwhile` describes temporal overlap rather than disagreement. `For example` introduces an instance, not a second independent argument. When no specific relationship exists, a transition word will not fix the paragraph. Reorder the claims or remove the stray sentence.

### W1.8.4 Let paragraph length follow the reasoning task

**Rule.** End a paragraph when its governing claim has enough support or the question changes. **Why.** Paragraph breaks signal conceptual boundaries.

**Before → after; constructed.**

```text
Before: The mask blocks future positions. We next describe the optimizer. Its momentum state persists across updates.
After, paragraph one: The mask blocks future positions.
After, paragraph two: The optimizer maintains momentum state across updates.
```

The example is deliberately short so that the topic switch is visible. In a real draft, the first paragraph likely needs evidence or explanation before it can stand alone. **Trap.** A fixed sentence count cannot determine paragraph quality. **Drill pointer:** 58 through 60.

A long paragraph may be appropriate for one sustained derivation, but its internal steps must remain visible. A short paragraph can emphasize a boundary or limitation, but repeated single-sentence paragraphs may fragment the argument. Use a reverse outline: summarize each paragraph's function, then inspect the sequence. If adjacent summaries duplicate each other, merge or distinguish them. If one summary needs `and also`, consider splitting.

## W1.9 Genres in this program: full worked edits

> **Mental model:** Genre changes the reader's immediate task, while grammar continues to protect the same claims.
> **Replace:** A formal voice can turn any text into a paper, review, or thesis.
> **Do now:** Name the action your reader should be able to take after reading your paragraph.

The following edits focus on sentences, reference, and quantitative scope. They do not teach a paper's full architecture or a submission workflow. For those tasks, continue to Parts 2 and 3. Read [Chapter 50](50_producing_public_work.md) for public artifacts and [Chapter 54](54_communicating_like_a_researcher.md) for claims, explanations, and talks. Read [PhD research 3, §P3.6](00_phd_research_3_phd_research_in_ai.md#p36-becoming-a-reviewer) for review practice.

Several source passages are already good prose. Editing them for a different immediate audience demonstrates choice, not correction of a named author's mistakes. Each panel identifies its provenance. Constructed genre variants are teaching text and make no claim that a real notebook, email, or review contained those words. Keep that distinction when creating your own examples.

### Lab notebook: make the control retrievable

**Source before:** `runs/research/reference/ch06/reference_abstract.md`, exact excerpt.

```text
We measure a controlled value intervention in the chapter’s three-token attention example. Queries and keys remain fixed while the first coordinate of the final value increases by ten.
```

**Diagnosis.** W1.3.1 asks whether the entry records a completed action or describes a standing demonstration. W1.2.2 favors explicit experimental verbs. W1.2.4 asks which value vector changes. The original is suitable abstract prose; a notebook can emphasize the action and its control.

**After; adaptation of the cited excerpt.**

```text
I held the queries and keys fixed in the chapter's three-token attention example. I increased the first coordinate of the final token's value vector by ten. The intervention changes transmitted content while preserving the matching scores.
```

**What changed.** Past tense records the action; first person assumes an individual notebook author. The final sentence interprets the control rather than inventing another measurement. Copy the `I` statement into your notebook only after you carry out the intervention. Add the command, configuration, and output path from your own run. The edit's success criterion is whether your future self can identify what changed and what stayed fixed.

### Repository instructions: use direct imperatives

**Source before:** `code/writing/README.md`, the Part 1 command block and the exact header sentence below. The repository instructions accompany this course.

```text
Run commands from the repository root with `.venv/bin/python`.
```

**Diagnosis.** W1.2.1 permits an imperative with an understood subject, `you`. W1.1.4 suggests separating distinct actions. The source is correct but broad; a focused how-to can pair one command with its output location.

**After; adaptation.**

```text
Open a terminal in the repository root. Run the linter on your draft with `.venv/bin/python code/writing/prose_lint.py work/writing/draft.md --stats`. Read the report in `work/writing/lint.md`.
```

**What changed.** The revision names the input and output and separates navigation, execution, and inspection. The instruction does not imply that the draft already exists. Full repository instructions should state that prerequisite nearby. Avoid passive instructions such as `the script should be executed`, which leave the user to infer the action. Preserve command spelling exactly; a prose editor must not replace a hyphen or quotation mark inside an executable command.

### Results paragraph: retain measured values and name missing uncertainty

**Source before:** `runs/research/reference/ch07/reference_abstract.md`, exact excerpt.

```text
After aligning outputs, maximum errors without positions were at most 1.55431e-15. Moving positions with content also preserved agreement, with errors at most 1.33227e-15. Keeping positions fixed produced discrepancies of 1.03685, 0.743742, and 1.09989.
```

**Diagnosis.** W1.6.4 distinguishes an upper bound from a mean and spread. W1.7.1 asks what the errors compare. The source's preceding sentences provide that context; an isolated results paragraph needs some of it restored.

**After; adaptation.**

```text
Across the three seeds, maximum aligned-output errors without positions were at most 1.55431e-15. Moving positions with content also preserved agreement, with errors at most 1.33227e-15. With positions fixed to slots, the discrepancies were 1.03685, 0.743742, and 1.09989. These are per-seed observations, not a mean with an error bar.
```

**What changed.** The revision restores the seed context and protects the meaning of `at most`. The adaptation does not manufacture a standard deviation from an upper bound. An error-bar sentence requires an actual aggregation and its definition.

**Constructed error-bar variant.**

```text
Before: Loss was 2.10 ± 0.05, which proves robustness.
After: Mean validation loss was 2.10. The sample standard deviation across seeds was 0.05. Seed variation alone does not establish robustness to dataset shift.
```

The variant demonstrates W1.3.4 and W1.6.4. Its values are teaching values, not measurements from the cited abstract. Keep the number of seeds and the precise validation protocol with any real version.

### Abstract: a complete sentence-level revision

**Source before:** The file below stores the following constructed abstract verbatim: `runs/research/reference/writing/part1/abstract_before.md`. The abstract describes a proposed editing procedure, not an executed scientific study. The matching after version contains exactly 150 whitespace-delimited words, verified by the code.

```text
We performed an evaluation of sentences in a technical writing course and this was very useful. The sentences were looked at by us using a rule system, which improved them. The data is about grammar and style and it proves that clear writing is better. We used a linter and an editor, and significantly improved performance. The framework is optimal for every paper. We discuss results and limitations and future work. Using the rules, the abstract became more precise. This demonstrates the importance of our approach. Writers will record claims before revising their paragraphs. They will preserve quantities, comparisons, conditions, and limitations. Readers will paraphrase each version, and we will compare those interpretations against the recorded claims. This planned comparison has not yet produced observations. The checker cannot determine whether an edited sentence remains scientifically correct, so human review will remain necessary even when every warning disappears from its report.
```

**Diagnosis.** W1.2.2 catches hidden actions. W1.2.4 catches vague pointers. W1.2.5 catches the dangling modifier. W1.3.4 rejects fabricated proof and unsupported significance. W1.7.1 asks what improved. The rewrite changes the rhetorical posture from unsupported findings to an explicit proposal; it does not claim to preserve invalid factual assertions.

**After; constructed proposal.**

```text
We propose a sentence editing exercise for researchers who write about learning systems. The exercise separates grammatical repairs from changes to scientific claims. Writers first record the quantities, comparisons, conditions, and limitations that their drafts must preserve. They then revise subjects, verbs, modifiers, and references before inspecting terminology and punctuation. A small prose linter identifies patterns that warrant review, including long sentences and possible passive constructions. Its warnings are prompts for judgment rather than evidence that a sentence is wrong. Writers compare the revised passage with their claim ledger and explain every accepted change. The proposed assessment combines a comprehension check with an audit of preserved claims. It does not measure research quality or establish that shorter sentences always communicate better. A useful next study would compare reader interpretations before and after editing while keeping the underlying evidence fixed. Any claimed benefit would require observations from that comparison and review.
```

**What changed.** The revision specifies an editing intervention, a comparison, and a limitation without inventing measurements. The revision makes agency explicit and separates the checker from human judgment. The word target is a constraint on this exercise, not a universal venue requirement. Verify the count using the provided example script. A real abstract edit should preserve supported claims, flag unsupported ones, and ask for missing evidence rather than silently inventing a study.

### Thesis introduction paragraph: preserve the boundary between local and general

**Source before:** `runs/research/reference/ch03/reference_abstract.md`, exact closing excerpt.

```text
This experiment does not validate every parameter or every training state. Repeating the audit at initialization and on additional layers would test that broader claim before treating a decreasing training loss as sufficient evidence of correctness.
```

**Diagnosis.** W1.2.4 suggests naming the experiment when the excerpt stands alone. W1.1.3 favors a readily recoverable subject and action. W1.3.4 preserves the conditional status of future evidence. The original already handles scope carefully.

**After; adaptation for a thesis introduction.**

```text
The first-layer gradient audit supports a local implementation check. It does not validate every parameter or every training state. Audits at initialization and on additional layers would test broader correctness claims. A decreasing training loss alone would not supply that validation.
```

**What changed.** The edit gives a standalone reader the topic and breaks the long closing relation into separate moves. The revision retains the limitation rather than polishing it away. The local implementation check does not become the thesis's central contribution. Part 2 teaches the introduction's argument; here the lesson is how sentence boundaries preserve the scope of that argument.

### Figure caption: identify the control without inventing a figure

**Source before:** `runs/research/reference/ch06/reference_abstract.md`, exact excerpt used as caption material.

```text
Under the causal mask, the corresponding weight and both earlier-position changes were zero.
```

**Diagnosis.** W1.2.4 identifies `corresponding` as dependent on earlier context. W1.6.6 requires enough context for a standalone caption. The source sentence is not itself a figure caption, so the adaptation must name the proposed plotted quantities.

**After; caption adaptation for a figure of the cited intervention.**

```text
The causal mask blocks the tested value intervention from reaching earlier positions. The attention weight on the intervened value and both earlier-position output changes equal zero in this example.
```

**What changed.** The caption names the intervention and the affected positions. The adaptation makes no claim about shaded bands or repeated trials because the source provides neither. If you create the figure, verify that its marks display exactly these quantities. A caption should never describe an imagined visual encoding just because that encoding is conventional.

### Reviewer comment: criticize the inference rather than the writer

**Source before:** Constructed comment about the limitation in `runs/research/reference/ch07/reference_abstract.md`.

```text
The authors obviously do not understand order and their experiment is weak.
```

**Diagnosis.** W1.3.4 removes unsupported mind reading. W1.7.1 asks which aspect of the experiment limits the claim. W1.2.4 asks what `their experiment` refers to in a multi-experiment review.

**After; constructed.**

```text
The permutation experiment uses randomly initialized encoders. It therefore does not establish that training uses the available order signal. Please either narrow the claim to representational sensitivity or add a matched training comparison.
```

**What changed.** The revision identifies the evidence, the inferential gap, and two possible repairs. The request remains demanding without making a claim about competence or motive. Do not ask for an experiment merely because it would be interesting; explain which current claim needs it. A reviewer comment is a claim about a manuscript and should meet the same precision standard as a manuscript sentence.

### Rebuttal sentence: answer the actual criticism

**Source before:** Constructed response to the preceding reviewer comment.

```text
The reviewer is wrong because it is clearly demonstrated in our results.
```

**Diagnosis.** W1.2.4 finds an unspecified `it`; W1.3.4 finds unsupported emphasis; W1.7.1 asks which result supports which statement.

**After; constructed.**

```text
We agree that the current experiment tests sensitivity in randomly initialized encoders. We have narrowed the claim accordingly; a matched training comparison remains future work.
```

**What changed.** The edit states the scope and the concrete textual response. Use the present-perfect completion claim only after making the revision; otherwise write `We will narrow`. Grammar does not excuse a false report of completed work. Part 3 teaches rebuttal organization. The sentence-level exercise teaches accurate tense, clear reference, and an answer that a reviewer can verify.

### Commit message: name the change

**Source before:** Constructed message for a hypothetical writing-tool change.

```text
Various improvements were made to it.
```

**Diagnosis.** W1.2.2 seeks the action, W1.2.4 seeks the referent, and W1.3.2 seeks responsibility. A commit subject normally uses an imperative-style fragment, so W1.2.1 does not demand a conventional complete sentence here.

**After; constructed.**

```text
Reject prose-lint reports inside the author reference directory
```

**What changed.** The subject names a behavior and its scope. A commit body could explain the risk and validation. Do not claim `fix grammar` when the change merely adjusts one regular expression. Do not list every edited file when a behavioral description better explains the patch. The course does not ask you to create a commit; this is a genre exercise.

### Bug report: distinguish symptom from explanation

**Source before:** Constructed report about a possible acronym-checking bug.

```text
The checker is broken and it always fails because regex is bad.
```

**Diagnosis.** W1.7.1 asks what failed; W1.2.4 asks what `it` denotes; W1.3.4 rejects an unsupported universal and cause.

**After; constructed.**

```text
The checker flags an acronym after its expansion in the same sentence. I expected the expansion to define the acronym before the later occurrence. The attached minimal input reproduces the warning; I have not identified its cause.
```

**What changed.** The revision separates observed behavior, expected behavior, reproduction evidence, and unknown cause. Attach the actual command and output when filing a real report. Do not silently generalize from one input to `always`. The grammar of uncertainty matters here because a premature causal explanation can send a maintainer toward the wrong repair.

### Email to a professor: state the question and evidence

**Source before:** Constructed email about the Chapter 3 gradient-check example.

```text
I did your topic and it was amazing. Can you explain why this is wrong and give me research?
```

**Diagnosis.** W1.2.4 finds several unresolved references. W1.7.4 removes praise that substitutes for information. W1.1.4 separates the technical question from a broad request for an opportunity.

**After; constructed draft, not sent.**

```text
I reproduced the first-layer gradient audit in my local notebook. Large perturbations crossed activation boundaries, while smaller perturbations agreed more closely with the analytic gradient. Is checking boundary crossings the right next diagnostic before attributing the discrepancy to backpropagation? I can share the command, output, and a short explanation of my current reasoning.
```

**What changed.** The email names the work, observation, and bounded question. Use the first sentence only after actually reproducing the audit. The request offers inspectable evidence and does not demand an open-ended mentorship commitment. Follow the PhD course for advisor outreach strategy; this example concerns the sentences that help a reader answer a technical question.

### Architecture, training, dataset, limitation, and safety prose

We **constructed** these final panels. Their purpose is to practice sentence-level distinctions that recur in descriptions of learning systems. They do not report additional runs or deployment evaluations.

**Architecture, W1.2.4 and W1.2.6.**

```text
Before: The encoder sends it to the decoder, which attends to it and this improves it.
After: The decoder attends to the encoder's output states. The sentence does not yet specify which measured quantity this connection improves.
```

The edit refuses to guess three pronoun referents. Describe data movement first, then support any result claim separately. Shapes and tensor names belong where they disambiguate the objects; an unexplained shape tuple adds symbols without resolving reference.

**Training setup, W1.2.5 and W1.3.1.**

```text
Before: Using Adam, the learning rate was warmed up and then it decayed.
After: We trained the model with Adam. We increased the learning rate during warmup and then decreased it according to the stated schedule.
```

The actor now performs the optimization, and the schedule controls the learning rate rather than an unspecified `it`. A real methods sentence still needs the actual schedule and settings. The grammatical repair cannot supply them.

**Dataset, W1.4.2 and W1.7.7.**

```text
Before: We train on the data and evaluate on data, and the test validation split is clean.
After: We train on the training split and evaluate on the validation split. We checked the splits for duplicate examples using the stated procedure.
```

The revision names the split roles and replaces an undefined cleanliness claim with a specific check. Use the second sentence only if the check exists. Otherwise say that duplicate checking remains incomplete.

**Limitation, W1.3.4 and W1.7.2.**

```text
Before: Although small, this proves the method works generally.
After: The experiment tests the method on one small corpus. Whether the result transfers to other corpora remains unknown.
```

The original concession does not constrain its universal conclusion. The revision makes the tested domain and untested extension separate propositions. A limitation should tell the reader what inference remains unavailable.

**Safety consideration, W1.2.4 and W1.7.1.**

```text
Before: It is safe because the benchmark was passed.
After: The model met the stated threshold on this benchmark. The benchmark does not establish safety outside its tested conditions.
```

The edit names the system and limits the conclusion. Safety is not a free-floating property inferred from one score. For threat models, harm analysis, and evaluation design, see [Chapter 55](55_safety_alignment_and_responsible_research.md). Your sentence should accurately express the scope of that analysis rather than replace it with reassurance.

## W1.10 Editing method

> **Mental model:** Editing is a sequence of claim-preserving transformations with checks between passes.
> **Replace:** Polishing every sentence in order is the fastest route to a reliable draft.
> **Do now:** Save a before copy and write the claims that must survive the edit.

A **claim ledger** is a short list of statements you must preserve or explicitly question. Include quantities, directions, denominators, uncertainty, conditions, citations, and known limitations. The ledger need not be elaborate. Its purpose is to expose a change such as `best tested` becoming `optimal`, or `validation` becoming `test`, even when the revised sentence sounds smoother.

### W1.10.1 Use three passes with different questions

**Rule.** Edit structure, then sentences, then words. **Why.** Polishing individual words wastes effort if the paragraph later moves or disappears.

**Before → after; constructed editing plan.**

```text
Before: Replace every repeated word, then decide what the paragraph claims.
After: Identify the paragraph's claim. Repair its sentence relationships. Then remove redundant wording and standardize terminology.
```

In the structure pass, write a reverse outline of paragraph functions. In the sentence pass, locate actors, verbs, antecedents, modifiers, and comparisons. In the word pass, inspect precision, spelling, units, acronyms, and punctuation. **Trap.** A structure pass here concerns paragraph coherence; it does not replace Part 2's paper-level argument design. **Drill pointer:** 58 through 60.

Read aloud during the sentence pass. Mark places where you restart, lose the subject, or supply a missing word unconsciously. Then read the sentence silently and diagnose the syntax. Reading aloud can reveal a problem without identifying it. Finally, read the quantities separately from the surrounding prose. That unusual pass makes it easier to notice an altered sign, endpoint, or denominator hidden inside otherwise fluent language.

### W1.10.2 Cut a fifth as an experiment, not a commandment

**Rule.** Try removing roughly one fifth of a draft passage, then restore every word needed for meaning, evidence, or reader orientation. **Why.** A temporary compression target forces you to question habits that ordinary rereading overlooks.

**Before → after; constructed.**

```text
Before: It is important to note that we performed an evaluation of the model on the same validation split.
After: We evaluated the model on the same validation split.
```

The edit preserves the action and shared split. The edit removes a demand for attention and a nominalization. **Trap.** The target is not a quota. A concise passage may need expansion to define its notation or state a missing condition. **Drill pointer:** 54 and 60.

Track what you cut. If most deletions remove evidence or qualifications, the passage may not contain much redundancy. If most remove throat-clearing phrases, keep a list of those habits for future drafts. Compare the compressed version against the claim ledger before choosing it. Ask a reader to restate the claim from both versions; shorter prose is useful only when the restatement remains accurate.

### W1.10.3 Use a linter as a queue of questions

**Rule.** Inspect each warning, classify it, and retain an explanation for accepted exceptions. **Why.** Heuristics can find recurring patterns faster than they can judge those patterns.

**Before → after; constructed decision.**

```text
Before: Remove all passive sentences until the report is empty.
After: Inspect each possible passive. Keep object-focused sentences when their agents are irrelevant, and record that reason.
```

Run the linter on the draft, not only on isolated sentences. Acronym definitions and spelling consistency depend on earlier text. **Trap.** Do not hide prose in code fences to lower your score. Course fences contain literal teaching examples and deliberate errors; reader drafts should contain ordinary prose. **Drill pointer:** 59 and 60.

The tool scans Markdown, LaTeX, and plain text with small extraction rules. The extractor skips Markdown code fences and inline code, strips link destinations, and approximates LaTeX prose. The extractor joins soft-wrapped lines before measuring sentences. The extractor recognizes common abbreviations and decimals, but unusual formulas, bibliography entries, and extracted tables can distort counts. A passive percentage is the percentage of extracted sentence units with a heuristic match. The percentage is not a linguistic annotation of every clause.

The report includes physical line numbers and course rules. Its acronym check recognizes expansions such as `multilayer perceptron (MLP)`, but does not establish that an expansion is correct. Its significance check looks for a cue in the same sentence; a lone `p` can suppress a warning without supplying a valid analysis. Its output guard follows symlinks and refuses paths under the reference directory. A nonzero flag-budget exit asks for review; it does not establish that the document is unpublishable.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/prose_lint.py work/writing/draft.md --stats --max-flags 10
OMP_NUM_THREADS=4 .venv/bin/python code/writing/prose_lint.py code/research/paper_skeleton/main.tex --stats --out /tmp/writing-template-lint.md
```

The template deliberately states that evidence remains pending. Preserve that limitation. A cleaner sentence must not turn a proposed study into an executed study. See Part 3 for a complete publication workflow; the linter here addresses local prose only.

### W1.10.4 Constrain language-model editing and verify the result

**Rule.** Ask a large language model (LLM) for local edits with an explicit preservation contract, then inspect every change yourself. **Why.** Fluent rewrites can alter claims, resolve ambiguities incorrectly, or invent missing details.

**Before → after; constructed prompt.**

```text
Before: Make this sound like a top conference paper.
After: Edit grammar and sentence clarity. Preserve every supported claim and flag missing evidence. Return each proposed change with its reason and any possible meaning change.
```

**Trap.** A model's assurance that it preserved meaning is not evidence that it did. **Drill pointer:** 60.

Use this fuller template with your claim ledger:

```text
Task: edit the following prose for grammar and sentence clarity.
Audience: a technically trained reader unfamiliar with this experiment.
Preserve: all quantities, units, comparisons, dataset roles, uncertainty,
conditions, citations, and distinctions between planned and completed work.
Do not add facts, references, tests, settings, results, or claimed novelty.
If a pronoun or modifier has multiple readings, ask a focused question.
Return a table: original | proposed | rule | possible meaning change.
Separate grammar repairs from optional house-style changes.
Then list unsupported claims and missing information without filling them in.
Claim ledger: [paste your verified claims and their evidence locations]
Draft: [paste the passage]
```

Afterward, compare every number and symbol against the original. Check the subject of every action, all comparison denominators, the tense of every reported procedure, and every uncertainty qualifier. Verify citations against the actual source rather than trusting a plausible title. Inspect whether a restriction moved so far from its claim that readers may miss it. Keep a diff or the side-by-side table with your editing log. Part 3 covers venue disclosure policies; this section makes no universal claim about permission to use editing tools.

### W1.10.5 Stop when further changes cease to improve the reader's task

**Rule.** Stop a local edit when grammar is sound, references resolve, claims match evidence, and a reader can accurately restate the passage. **Why.** Endless synonym changes can degrade consistency without improving understanding.

**Before → after; constructed decision.**

```text
Before: Replace every repeated occurrence of validation loss with a synonym.
After: Keep validation loss as the stable metric name and revise only sentences that create a real reading problem.
```

**Trap.** A clean linter score is insufficient, but an unresolved stylistic preference need not block the next draft. **Drill pointer:** 60.

Use a stopping checklist with two kinds of residue. An unresolved factual ambiguity blocks the claim until you verify it. An acceptable stylistic alternative can remain if the document is consistent. Save the final version and its ledger, then move on to the next research task. If a reader's paraphrase exposes a new ambiguity, reopen the relevant sentence rather than restarting the whole editing process.


## W1.11 The drill set and done-when gates

> **Mental model:** Mastery means diagnosing a new passage and defending a meaning-preserving edit.
> **Replace:** Recognizing the model answer is the same as producing it.
> **Do now:** Attempt a drill before opening its solution.

The catalog contains sixty exercises with prompts, model answers, reasons, and rule identifiers. We constructed all drill passages. Multiple repairs can be correct. An alternative must preserve the intended claim or explicitly identify an ambiguity that prevents a unique repair.

| Level | Drills | Task | Done when |
|---|---|---|---|
| 1 | 1–15 | Identify errors or justify a valid construction | Explain each diagnosis without looking at the key. |
| 2 | 16–45 | Repair sentences | Preserve actors, conditions, and claim strength in each repair. |
| 3 | 46–57 | Rewrite paragraphs | Connect sentences and retain every supplied quantity and limitation. |
| 4 | 58–60 | Edit complete abstracts | Produce a claim ledger, revision, and defense of every substantive change. |

Write answers in `work/writing/drills/NN.md`. Each needs `## Answer`, `## Reason`, and `## Rule` sections. The completion checker requires substantive text and the relevant rule. The checker does not evaluate semantic correctness. Compare with the key afterward and obtain critique. Keep corrections beside your original attempt so the error log shows learning rather than a copied solution.

```bash
bash code/writing/drills/drill.sh 1
bash code/writing/drills/drill.sh 1 --check
bash code/writing/drills/drill.sh 1 --solution
```

### Compact prompt and answer key

The following literal exercise block contains deliberate errors. Each line gives the drill number, rule, prompt text, and a model answer. The machine-readable catalog also explains the reasoning. For level 1, identify the issue before proposing the repair; for later levels, produce the complete rewrite.

```text
01 [W1.1.1] Future access is prevented by the mask.
Answer: The mask prevents future access.

02 [W1.1.2] The decoder blocks future access in this implementation.
Answer: In this implementation, the decoder blocks future access.

03 [W1.1.3] The encoder, after several preprocessing operations, receives tokens.
Answer: The encoder receives tokens after several preprocessing operations.

04 [W1.1.4] We trained it, the tokenizer changed, and the plot is blue.
Answer: We trained the model with the revised tokenizer.

05 [W1.2.1] Because the loss increased.
Answer: We stopped because the loss increased.

06 [W1.2.2] We performed an evaluation of the decoder.
Answer: We evaluated the decoder.

07 [W1.2.3] The set of models are small.
Answer: The set of models is small.

08 [W1.2.4] We compared the adapter with the baseline after it converged.
Answer: After the adapter converged, we compared it with the baseline.

09 [W1.2.5] Using Adam, the loss decreased.
Answer: When we used Adam, the loss decreased.

10 [W1.2.6] We tokenize, training, and evaluation follows.
Answer: We tokenize, train, and evaluate.

11 [W1.3.1] Yesterday we train the model.
Answer: Yesterday we trained the model.

12 [W1.3.2] The checkpoint was corrupted during transfer.
Answer: The checkpoint was corrupted during transfer.

13 [W1.3.4] The result proves generalization everywhere.
Answer: The result supports generalization on this split.

14 [W1.4.1] We trained transformer.
Answer: We trained a transformer.

15 [W1.5.1] After training ended we saved logs weights and settings.
Answer: After training ended, we saved logs, weights, and settings.

16 [W1.2.1] Loss fell, accuracy stayed constant.
Answer: Loss fell, but accuracy stayed constant.

17 [W1.2.2] We made a comparison of checkpoints.
Answer: We compared checkpoints.

18 [W1.2.3] Each of the runs are complete.
Answer: Each of the runs is complete.

19 [W1.2.3] Neither the encoder nor the decoder converge.
Answer: Neither the encoder nor the decoder converges.

20 [W1.2.4] The tokenizer changed and loss rose. This surprised us.
Answer: The tokenizer changed and loss rose. The increase in loss surprised us.

21 [W1.2.5] We only evaluated the model on the held-out set.
Answer: We evaluated the model only on the held-out set.

22 [W1.2.6] Our latency is lower than the baseline.
Answer: Our latency is lower than the baseline's latency.

23 [W1.3.1] Section 3 described the method used yesterday.
Answer: Section 3 describes the method we used yesterday.

24 [W1.3.2] The exclusion decision was made by us.
Answer: We decided which runs to exclude.

25 [W1.3.3] The present author implemented the model alone.
Answer: I implemented the model alone.

26 [W1.3.4] The method clearly improves performance.
Answer: The method reduced validation loss in this comparison.

27 [W1.4.1] We used a encoder and an decoder.
Answer: We used an encoder and a decoder.

28 [W1.4.2] We trained a model. A model used tied embeddings.
Answer: We trained a model. The model used tied embeddings.

29 [W1.4.3] We used an information from a training data.
Answer: We used information from training data.

30 [W1.4.4] We evaluated the GPT-2.
Answer: We evaluated GPT-2.

31 [W1.1.1] The mask is the topic. Future access is prevented by it.
Answer: The mask prevents future access.

32 [W1.1.2] The key result is no leakage. Future access was blocked in our test.
Answer: In our test, the mask blocked future access.

33 [W1.1.3] The model, despite the revised tokenizer and changed padding convention, converged.
Answer: The model converged despite the revised tokenizer and changed padding convention.

34 [W1.1.4] We use Adam, the dataset contains text, and limitations follow.
Answer: We use Adam to optimize the model on the text dataset. The next paragraph states the limitations.

35 [W1.4.2] We selected a checkpoint. A checkpoint had minimum validation loss.
Answer: We selected the checkpoint with minimum validation loss.

36 [W1.5.1] The small noisy corpus contains code prose and tables.
Answer: The small, noisy corpus contains code, prose, and tables.

37 [W1.5.2] The runs, which diverged, were excluded. Only diverged runs were excluded.
Answer: The runs that diverged were excluded.

38 [W1.5.3] Loss fell, however, accuracy did not.
Answer: Loss fell; however, accuracy did not.

39 [W1.5.4] The run failed—the checkpoint survived.
Answer: The run failed, but the checkpoint survived.

40 [W1.5.5] The pre-trained model uses a pretrained tokenizer.
Answer: The pretrained model uses a pretrained tokenizer.

41 [W1.5.6] The models output changed. The GPU's stopped.
Answer: The model's output changed. The GPUs stopped.

42 [W1.5.7] Several optimizers, i.e. Adam and SGD, were candidates.
Answer: Several optimizers, e.g., Adam and SGD, were candidates.

43 [W1.5.8] Training Setup And Results
Answer: Training setup and results

44 [W1.5.9] The model  converged.
Answer: The model converged.

45 [W1.6.1] 3 runs used 1e-3 and another used 10^-3.
Answer: Three runs used a learning rate of 0.001, and another used the same rate.

46 [W1.6.2] The delay was 5-10ms. Accuracy was 90%.
Answer: The delay ranged from 5 ms to 10 ms. Accuracy was 90 %.

47 [W1.6.3] Accuracy rose from 80 % to 90 %. It rose by 10 %.
Answer: Accuracy rose from 80 % to 90 %, a gain of 10 percentage points. The relative increase was 12.5 %.

48 [W1.6.4] Mean score was 0.812734 ± 0.04. The spread is the sample standard deviation across seeds.
Answer: Mean score was 0.81. The sample standard deviation across seeds was 0.04.

49 [W1.6.5] We divide by d_k. Where d_k key dimension. The intended denominator is its square root.
Answer: Let d_k denote the key dimension. We divide by the square root of d_k.

50 [W1.6.6] Loss curves. Better. Bands are sample standard deviations across seeds.
Answer: The curves show validation loss over training. Bands show sample standard deviations across seeds.

51 [W1.7.1] Our model wins. It is better. We measured lower mean latency at the same batch size.
Answer: Our model has lower mean latency than the baseline at the same batch size.

52 [W1.7.2] We found the optimal rate. We tested a finite grid.
Answer: We found the best learning rate among the tested settings. The grid does not establish a continuous optimum.

53 [W1.7.3] SGD trained the model. The acronym means stochastic gradient descent.
Answer: Stochastic gradient descent (SGD) trained the model.

54 [W1.7.4] In order to compare results, we used the same identical split. This was very useful.
Answer: To compare results, we used the same split.

55 [W1.7.5] Dropout effects loss. The encoder is comprised of layers.
Answer: Dropout affects loss. The encoder comprises layers.

56 [W1.7.6] The principle investigator tuned a parameter. The value was the learning rate selected before training.
Answer: The principal investigator selected the learning-rate hyperparameter before training.

57 [W1.7.7] We optimize the decoder. We analyse dev accuracy on the validation set.
Answer: We optimize the decoder. We analyze validation accuracy.

58 [W1.8.1] We changed a value. We used attention. The queries stayed fixed. The keys stayed fixed. We measured the output. This is important for interpretation. We do not change embeddings. We do not establish semantic explanation. The weights stayed fixed. The experiment is a controlled demonstration.
Answer: We study a controlled intervention in an attention computation. Holding queries and keys fixed preserves the attention weights. We change one value coordinate and measure the output response. The intervention therefore isolates the value pathway within this fixed computation. It does not simulate an embedding change, which would also affect queries and keys. The demonstration supports a local statement about information routing rather than a general claim about semantic explanation. Further interventions would need to separate matching changes from content changes.

59 [W1.8.2] A mask is tested by us. It changes scores. Future positions are blocked. Output changes are measured. This proves safety. We alter a future value. Earlier outputs do not change in this example. The weights on future positions are zero. Generalization is clear. Training remains untested.
Answer: We test a causal mask by changing a future token value. The mask excludes future positions from the attention mixture. Their attention weights are zero, so the tested intervention leaves earlier outputs unchanged. The observation checks the intended routing restriction in this example. It does not establish safety or learned generalization. The experiment does not test training behavior. A broader evaluation would need additional inputs and a stated criterion for the property under investigation. We therefore report a local mechanism check with explicit limits.

60 [W1.8.3] We performed an evaluation of sentences in a technical writing course and this was very useful. The sentences were looked at by us using a rule system, which improved them. The data is about grammar and style and it proves that clear writing is better. We used a linter and an editor, and significantly improved performance. The framework is optimal for every paper. We discuss results and limitations and future work. Using the rules, the abstract became more precise. This demonstrates the importance of our approach. Writers will record claims before revising their paragraphs. They will preserve quantities, comparisons, conditions, and limitations. Readers will paraphrase each version, and we will compare those interpretations against the recorded claims. This planned comparison has not yet produced observations. The checker cannot determine whether an edited sentence remains scientifically correct, so human review will remain necessary even when every warning disappears from its report.
Answer: We propose a sentence editing exercise for researchers who write about learning systems. The exercise separates grammatical repairs from changes to scientific claims. Writers first record the quantities, comparisons, conditions, and limitations that their drafts must preserve. They then revise subjects, verbs, modifiers, and references before inspecting terminology and punctuation. A small prose linter identifies patterns that warrant review, including long sentences and possible passive constructions. Its warnings are prompts for judgment rather than evidence that a sentence is wrong. Writers compare the revised passage with their claim ledger and explain every accepted change. The proposed assessment combines a comprehension check with an audit of preserved claims. It does not measure research quality or establish that shorter sentences always communicate better. A useful next study would compare reader interpretations before and after editing while keeping the underlying evidence fixed. Any claimed benefit would require observations from that comparison and review.

```

### 🔬 Do: an experiment, end to end

Keep this experiment in `work/writing/`. Hypothesis: a sentence pass reduces reader misunderstandings without changing supported claims. Predict the direction before editing. Use your own paragraph as the baseline; preserve a before copy and create an after copy. Change sentence wording while holding claims and evidence fixed.

Measure two outcomes: correctly recovered claims in a reader's paraphrase and unintended claim changes in your ledger audit. Record linter flags as a secondary diagnostic. Reader familiarity, reading order, and your own memory are variance sources. Ask a second reader when possible; otherwise reread after a delay and label the assessment as self-review.

```bash
mkdir -p work/writing
# Write before.md and after.md yourself before running these commands.
OMP_NUM_THREADS=4 .venv/bin/python code/writing/prose_lint.py work/writing/before.md --stats --out work/writing/before_lint.md
OMP_NUM_THREADS=4 .venv/bin/python code/writing/prose_lint.py work/writing/after.md --stats --out work/writing/after_lint.md
```

| Version | Correctly recovered claims / total | Unintended changes | Flags | Reader and order |
|---|---|---|---|---|
| Before | fill from paraphrase | audit | command output | record |
| After | fill from paraphrase | audit | command output | record |

A lower flag count with worse claim recovery would change your mind about the edit's value. Any unintended claim change requires repair before accepting the passage. The archived linter demonstration below measures checker behavior only; reader comprehension remains your experiment, not an author-provided result.

**[run here]** Course self-check, with literal teaching examples excluded by the documented Markdown extractor:

```text
$ OMP_NUM_THREADS=4 .venv/bin/python code/writing/prose_lint.py tutorial/00_writing_1_grammar_and_style.md --stats --out /tmp/writing-course-lint.md
{"flags": 1, "mean_length": 8.9, "passive_percent": 0.0, "sentences": 1423, "words": 12668}
1 flags; budget 10; report: /tmp/writing-course-lint.md
```

The remaining nominalization prompt concerns explanatory wording about the training setup; its actor and action remain explicit. The reference directory contains the isolated gate demonstration and the paper, abstract, and template reports.

### 📓 Act: the researcher's log

Save `work/writing/error_log.md` with date, question, prediction, result, surprise, and next action. Record your baseline, revision, claim ledger, reader paraphrase, and accepted linter exceptions. Score the prediction against comprehension, not just flag reduction. Identify one recurring grammar habit and one claim-preservation risk.

Open questions: Does the edit help an unfamiliar reader as much as a collaborator? Does defining the metric repair more confusion than shortening sentences? Does the same habit recur in a caption? Continue to Chapter 54 for reader-centered explanation and Chapter 63 for claim assessment.

**Submit for critique.** Paste your log, abstract, and result table with `code/research/critique_prompt.md`. Request critique against `code/research/rubric.md`. Record the critique and your response in `work/writing/error_log.md`. Defend a disputed edit with its intended meaning and evidence rather than with the linter's authority.

A final gate requires your own `draft.md`, `claim_ledger.md`, and completed drills. Run the gate below. An empty checkout fails because it has no reader draft. Completion does not replace the critique or establish scientific validity.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/drills/gate.py
```

## W1.12 Troubleshooting index and frequently asked questions

> **Mental model:** A recurring symptom points to a small family of grammatical or evidential decisions.
> **Replace:** Every unclear sentence needs a complete rewrite.
> **Do now:** Find your most frequent symptom below and practice its rule again.

### Troubleshooting index

| Symptom | Rule to inspect |
|---|---|
| Reader cannot locate the topic | W1.1.1 |
| Key result disappears at the end | W1.1.2 |
| Reader forgets the subject | W1.1.3 |
| Sentence makes unrelated moves | W1.1.4 |
| Dependent clause stands alone | W1.2.1 |
| Comma joins complete sentences | W1.2.1 |
| Actions hide inside nouns | W1.2.2 |
| Verb follows the nearest noun | W1.2.3 |
| Each takes a plural verb | W1.2.3 |
| Pronoun has competing antecedents | W1.2.4 |
| Loss appears to use an optimizer | W1.2.5 |
| List mixes grammatical forms | W1.2.6 |
| Comparison aligns unlike entities | W1.2.6 |
| Procedure changes tense midway | W1.3.1 |
| Exclusion hides its decision maker | W1.3.2 |
| Thesis obscures individual contribution | W1.3.3 |
| Observation becomes a universal proof | W1.3.4 |
| Singular count noun lacks a determiner | W1.4.1 |
| Second mention introduces another model | W1.4.2 |
| Mass noun takes an indefinite article | W1.4.3 |
| Commas change the selected subset | W1.5.2 |
| However joins clauses with a comma | W1.5.3 |
| Compound grouping remains ambiguous | W1.5.5 |
| Apostrophe creates an ordinary plural | W1.5.6 |
| Percent symbol touches the number | W1.6.2 |
| Relative and absolute changes conflict | W1.6.3 |
| Spread lacks a definition | W1.6.4 |
| Symbol appears before its meaning | W1.6.5 |
| Result verb lacks a metric | W1.7.1 |
| Paragraphs lack a logical bridge | W1.8.2 |

### Frequently asked questions: is it X or Y?

| Choice | Answer |
|---|---|
| `Data is` or `data are`? | Both occur in standard usage; house style chooses plural. |
| Which or that? | Scope and commas matter; house style prefers restrictive `that`. |
| Affect or effect? | Usually influence as a verb versus result as a noun; exceptions exist. |
| Comprise or compose? | Conservative choice: whole comprises parts; parts compose whole. |
| Fewer or less? | Countable items versus amounts; unit expressions need judgment. |
| Principal or principle? | Main/person versus rule. |
| Imply or infer? | Evidence implies; a reasoner infers. |
| Alternate or alternative? | Taking turns versus another option, subject to regional usage. |
| Continuous or continual? | Uninterrupted versus recurring. |
| Parameter or hyperparameter? | Learned value versus setting of the learning procedure; specify the level. |
| A or an? | Follow the next sound. |
| A model or the model? | Introduce an instance versus retrieve an identifiable instance. |
| Attention or the attention? | General mechanism versus a specified instance or noun phrase. |
| I or we? | Match actual contribution and institutional convention. |
| Present or past? | Document/standing claim versus completed procedure. |
| Active or passive? | Choose the actor or object as the topic deliberately. |
| Significant or substantial? | Statistical evidence versus practical magnitude. |
| Optimal or best tested? | Defined optimum versus observed search result. |
| Accuracy or performance? | Specific correctness metric versus a broad category. |
| By or to? | Size of change versus endpoint. |
| Percent or percentage points? | Relative proportion versus difference between percentages. |
| `Pretrained` or `pre-trained`? | Both spellings occur; house style closes the compound. |
| Fine-tune or fine-tuning? | Base verb versus noun or participle. |
| Its or it's? | Possession versus a contraction. |
| `e.g.` or `i.e.`? | Examples versus restatement; house style adds the following comma. |

### Source boundaries

The Association for Computational Linguistics (ACL) formatting guide distinguishes author-led citations from parenthetical citations used as sentence constituents. The guide also requires captions for figures and tables. These are useful sentence-level constraints, not a complete grammar. [from docs: [formatting guide](https://acl-org.github.io/ACLPUB/formatting.html)].

The NeurIPS checklist asks authors to align claims with contributions, assumptions, limitations, and evidence. Its uncertainty guidance reinforces the need to define error bars. [from docs: [paper checklist](https://neurips.cc/public/guides/PaperChecklist)]. Formatting and submission details belong in Parts 2 and 3. The official formatting archive specifies a single abstract paragraph, sparing footnotes, and captions that explain their figures. [from docs: [NeurIPS 2026 author kit](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip)].

## ✅ Check yourself

1. What controls agreement in `the set of models`? *The singular head `set`.*
2. Why can an introductory `using` phrase dangle? *Its implied actor may differ from the following subject.*
3. Must every passive disappear? *No; object focus or an unknown agent may justify it.*
4. Does restrictive `which` always violate grammar? *No; our preference for `that` is a house choice.*
5. What does an article change? *Whether a noun introduces, retrieves, or generalizes a referent.*
6. Can a comma alone join independent clauses? *Ordinarily no; use a conjunction, semicolon, or period.*
7. What must accompany an error bar? *Its definition and the source of variation or uncertainty.*
8. Does matching rounded accuracy establish equivalence? *No; equivalence requires its own criterion and evidence.*
9. What must survive a concise edit? *Claims, conditions, comparisons, quantities, uncertainty, and limitations.*
10. What does a clean linter report establish? *Only that its heuristics found no budget-breaking patterns in extracted prose.*

## Sources

Access date for every link below: 2026-12-08. The evidence file is `runs/review_20261208/aud-phd-writing/sources_checked_writing.md`.

**Primary sources**

1. Gopen and Swan, *The Science of Scientific Writing*, American Scientist 78, pages 550–558, 1990. [Reprint](https://www.cs.tufts.edu/comp/150FP/archive/george-gopen/sci.html). Used in W1.1.
2. Strunk, *The Elements of Style*, 1920 printing. [Project Gutenberg text](https://www.gutenberg.org/cache/epub/37134/pg37134-images.html). Used in W1.5.
3. NIST Special Publication 811, *Guide for the Use of the International System of Units*, [Chapter 6](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-6-rules-and-style-conventions-printing-and-using) and [Chapter 7](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-7-rules-and-style-conventions-expressing-values). Used in W1.6.2.
4. ACL, [formatting guide for papers](https://acl-org.github.io/ACLPUB/formatting.html). Used in W1.12.
5. NeurIPS, [paper checklist guidelines](https://neurips.cc/public/guides/PaperChecklist). Used in W1.12.
6. Vaswani and coauthors, *Attention Is All You Need*, 2017, local text `paper/attention_is_all_you_need.txt`. Used in W1.1.

**Secondary sources to expand with**

- Williams and Bizup, *Style: Lessons in Clarity and Grace*. A book-length treatment of topic, stress, and nominalization.
- Huddleston and Pullum, *A Student's Introduction to English Grammar*. A descriptive reference for clause structure.
- Swales and Feak, *Academic Writing for Graduate Students*. Genre practice for research writers.
- Higham, *Handbook of Writing for the Mathematical Sciences*. Notation and equations in prose.

**Unverified claims**

- The four Merriam-Webster pages cited in W1.2.3, W1.5.2, and W1.7.5 refused the fetch tool with a 403 response on the access date. The lesson labels the claims they support `(unverified)` inline. Open the pages in a browser to confirm them.
- The two Chicago Manual of Style pages cited in W1.5.5 and W1.6.1 redirected to a login page on the access date. The lesson labels those claims `(unverified)` inline.
- The NeurIPS 2026 author kit cited in W1.12 is a zip archive. Nobody opened that archive on the access date.
- First-person permission in theses remains `(unverified)`, as W1.3.3 states.

Next: [Writing 2: The research paper →](00_writing_2_the_research_paper.md)
