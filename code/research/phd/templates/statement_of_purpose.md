# Template: statement of purpose for an AI/ML PhD (PhD course, Part 1 §P1.6)

Fill the {{SLOTS}} with `code/research/render_template.py`, for example:

    .venv/bin/python code/research/render_template.py code/research/phd/templates/statement_of_purpose.md \
        OPENING_QUESTION=work/phd/sop/opening.txt ... > work/phd/sop_draft.md

Each value may be literal text or a path to a file holding a paragraph. Unfilled slots stay visible
as {{SLOT}} and are listed on the terminal, so a half-written draft is never mistaken for a finished one.

What programmes actually ask for ([from docs], fetched 2026-10-06; re-read the live page for your cycle):
- Stanford CS: at most two pages; "concise, focused, and well written"; reasons for applying, preparation,
  research interests and career plans. https://www.cs.stanford.edu/admissions/graduate-application-checklists
- CMU CSD: "a concise one- or two-page essay describing your primary research interests, related experiences
  and objective in pursuing a Ph.D." https://www.csd.cs.cmu.edu/academics/doctoral/admissions
- Berkeley Graduate Division: roughly 500–1,000 words; for each research experience say with whom, the
  project title, your responsibilities and the outcome.
  https://grad.berkeley.edu/admissions/application-process/writing-your-statements/
- MIT EECS asks for two essays instead of one ("Research Activities and Goals"; "Academic and Intellectual
  Journey"). https://www.eecs.mit.edu/academics/graduate-programs/admission-process/graduate-admissions-faqs/
  Map the sections below onto whatever structure the programme names; never send one statement everywhere.

Rules this template enforces (my estimate of what a reader on an admissions committee can check in five minutes):
- Every claim about your ability points at an artefact a reader can open (a repository, a write-up, a reproduction).
- Every research paragraph says: the question, what *you* did, the result with a number, and what it taught you.
- The future-research section names a question, not a topic, and says why this department's people are the right ones.
- No paragraph about having loved computers since childhood. Start with the question.
- Your own words. Some programmes forbid AI-written application content (see Chapter 53 §53.2).

=====
## Statement of purpose: {{APPLICANT_NAME}}, {{PROGRAMME_AND_TERM}}

{{OPENING_QUESTION}}

### What I have done (research experience)

**{{PROJECT_1_TITLE}}** ({{PROJECT_1_WHERE_AND_WITH_WHOM}}; {{PROJECT_1_LINK}}).
Question: {{PROJECT_1_QUESTION}}
What I did: {{PROJECT_1_MY_CONTRIBUTION}}
Result: {{PROJECT_1_RESULT_WITH_NUMBER_AND_CAVEAT}}
What it taught me: {{PROJECT_1_LESSON}}

**{{PROJECT_2_TITLE}}** ({{PROJECT_2_WHERE_AND_WITH_WHOM}}; {{PROJECT_2_LINK}}).
Question: {{PROJECT_2_QUESTION}}
What I did: {{PROJECT_2_MY_CONTRIBUTION}}
Result: {{PROJECT_2_RESULT_WITH_NUMBER_AND_CAVEAT}}
What it taught me: {{PROJECT_2_LESSON}}

### Preparation (how I learned what I know)

{{PREPARATION_PARAGRAPH}}

### What I want to work on next

{{RESEARCH_QUESTION_FOR_THE_PHD}}

{{WHY_THIS_QUESTION_MATTERS_AND_WHAT_WOULD_COUNT_AS_PROGRESS}}

### Why this department

{{FACULTY_1_AND_THE_SPECIFIC_CONNECTION}}

{{FACULTY_2_AND_THE_SPECIFIC_CONNECTION}}

{{RESOURCES_OR_GROUPS_THAT_MATTER}}

### After the PhD

{{CAREER_GOAL_ONE_OR_TWO_SENTENCES}}
=====

Self-review before anyone else sees it (write answers in work/phd/log.md):
1. Word count: `wc -w` on the filled draft. Is it inside the programme's stated limit?
2. Link check: does every artefact link open, with no login, for a stranger?
3. Swap test: replace the department name with another programme's. Which sentences are still true? Rewrite them.
4. Number test: does every Result line contain a number and the condition it was measured under?
5. Critique: paste the draft with `code/research/critique_prompt.md` (variant: abstract-only, dimensions 1 and 4)
   and record the critique and your three-line response.
