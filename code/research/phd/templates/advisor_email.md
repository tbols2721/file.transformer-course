# Template: a first email to a potential PhD advisor (PhD course, Part 1 §P1.6)

Fill the {{SLOTS}} with `code/research/render_template.py`, for example:

    .venv/bin/python code/research/render_template.py code/research/phd/templates/advisor_email.md \
        PROFESSOR="Dr Example" PAPER="their 2025 paper on X" ... > work/phd/advisor_email_draft.md

Before you send anything, read the programme's own admissions page. Some departments say
plainly that contacting faculty is unnecessary for admission (§P1.6 cites two); some UK/EU
programmes expect you to identify a supervisor before applying (§P1.6 cites those too).
Send this only where contact is normal, and only after you have read the person's recent work.

Rules this template enforces:
- 150–200 words in the body. A busy professor reads the first two sentences on a phone.
- One specific paper of theirs, named, with one specific question about it that shows you read past the abstract.
- One piece of your own evidence with a link that opens in one click (a repository, a write-up, a reproduction).
- One concrete ask that can be answered with yes or no.
- No flattery adjectives, no life story, no attachment they must open to understand you.
- Your own words. Some programmes forbid AI-written application content (see Chapter 53 §53.2); this template structures your thinking, it does not write for you.

=====
Subject: {{SUBJECT_LINE}}

Dear {{PROFESSOR}},

I am applying to {{PROGRAMME}} for the {{ENTRY_TERM}} intake, and I am writing because of {{PAPER}}. {{ONE_SENTENCE_WHAT_YOU_LEARNED_FROM_IT}}

{{YOUR_SPECIFIC_QUESTION_ABOUT_THE_PAPER}}

My own closest work is {{YOUR_EVIDENCE_ONE_SENTENCE}} ({{YOUR_EVIDENCE_LINK}}). {{WHAT_THE_EVIDENCE_SHOWS_WITH_ONE_NUMBER}}

{{THE_RESEARCH_DIRECTION_YOU_WANT_TO_PURSUE_ONE_SENTENCE}}

{{THE_YES_NO_ASK}}

Thank you for reading this.

{{YOUR_NAME}}
{{YOUR_PUBLIC_PAGE_LINK}}
=====

Before sending, answer in your log (work/phd/log.md):
1. Which sentence would still be true if I sent this to a different professor? Delete or replace it.
2. Does the ask cost them more than two minutes? Shrink it.
3. Have I checked that this programme does not tell applicants not to email faculty?
