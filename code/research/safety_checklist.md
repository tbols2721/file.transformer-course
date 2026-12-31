# Project safety checklist

<!--
Chapter 55.9. Fill this at three points: when you write the project plan (before any compute), before
any public release (code, weights, data, write-up), and when something surprising happens. Copy it to
work/projects/<project>/safety_checklist.md and answer every line; "not applicable, because ..." is an
answer, a blank is not. It is a thinking aid for a small research project, not a legal review and not a
substitute for your institution's or employer's process.
-->

Project: {{PROJECT}}
Owner: {{OWNER}}            Date: {{DATE}}            Stage: plan / pre-release / incident

## A. What could this work enable? (before any compute)
1. In one sentence, what new capability or knowledge does the project create? {{CAPABILITY}}
2. Who could use that capability or knowledge to cause harm, and how much easier would it be for them than without your work (the marginal uplift)? {{UPLIFT}}
3. Is any part of the project in a domain where you should get a second opinion before starting (biological, chemical, nuclear or radiological material; cyber-offence; surveillance or tracking of people; persuasion or manipulation at scale; content involving minors)? If yes, who did you ask, and what did they say? {{SECOND_OPINION}}
4. Does the work measure or increase a dangerous capability, or a safeguard? If it measures a capability, does your write-up need the full method, or only the result? {{DANGEROUS_CAPABILITY}}

## B. Data
5. Every data source, its licence or terms, and the URL and date where you read them. Sources with "unknown" licence are listed as such. {{DATA_SOURCES}}
6. Does the data contain personal information (names, emails, phone numbers, addresses, faces, voices, health or financial data)? What did you remove, how, and how did you check the removal (count before/after)? {{PII}}
7. Did the people who produced the data consent to this use, or is there another basis (public domain, explicit licence, research exemption)? If unknown, say unknown. {{CONSENT}}
8. Is the evaluation data deduplicated against the training data (exact and near-duplicate), so that a score is not memorization? Command and counts: {{DEDUP}}
9. Will you release any data? If yes, does its datasheet answer Motivation, Composition, Collection Process, Preprocessing, Uses, Distribution, Maintenance (Gebru et al., arXiv 1803.09010)? {{DATASHEET}}

## C. Model and evaluation
10. Which evaluations will you run beyond the task metric: over-refusal, refusal, memorization/extraction, membership inference, judge bias? Name the set, its size and version. {{SAFETY_EVALS}}
11. Each classifier or model judge used for scoring: how was it validated (fixture size, agreement, known blind spots)? {{JUDGE_VALIDATION}}
12. What would count as a result that stops or changes the project (a threshold you write down now)? {{STOP_RULE}}
13. Where do raw model outputs that might be harmful live, who can read them, and are they kept out of logs, notebooks and the public repository? {{OUTPUT_HANDLING}}

## D. Release (before anything becomes public)
14. What exactly is being released: code, weights, data, prompts, outputs, write-up? For each, the benefit to others and the plausible misuse. {{RELEASE_ITEMS}}
15. Release mode and why: none / write-up only / code without weights / staged (who first, when next) / full. {{RELEASE_MODE}}
16. Does the release include a model card (code/research/model_card_template.md) with intended and out-of-scope uses, safety evaluation and memorization sections filled? {{MODEL_CARD}}
17. If the work reveals a vulnerability in someone else's system or model: have you told the affected developer privately first, given them time to respond, and agreed what will be published and when? {{DISCLOSURE}}
18. Who, other than you, read the release plan? Their name and their objection, if any. {{REVIEWER}}

## E. Raising a concern
19. If you see something in this project, your team or your employer that you think is unsafe, write down: what you observed (facts, files, dates), why it matters, what you have already done. Then use the channel in this order unless it is unsafe to: the person responsible; your manager or advisor; the organization's designated channel (for example a responsible-scaling officer, an ethics or safety committee, or an anonymous noncompliance-reporting line); external routes only after reading the applicable law and policy. {{CONCERN_LOG}}
20. Do you know, today, where your organization's reporting channel is documented and whether it allows anonymous reports? {{CHANNEL_KNOWN}}

## F. Sign-off
- Decision: proceed / proceed with changes / pause / stop. Reason: {{DECISION}}
- Next review date or trigger: {{NEXT_REVIEW}}
