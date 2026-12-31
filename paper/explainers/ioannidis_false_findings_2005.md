# Why Most Published Research Findings Are False
**John P. A. Ioannidis, 2005** · 2005 · [source](https://journals.plos.org/plosmedicine/article/file?id=10.1371/journal.pmed.0020124&type=printable) · `paper/09_research_craft/ioannidis_false_findings_web.pdf`
**Read this when you reach:** [Chapter 63.1](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 4/5 · **Time:** ~10 min

## The problem (what was broken before)

A statistically significant result is often treated as if it were probably true. Ioannidis asks what fraction of claimed relationships would actually be true when a field investigates a mixture of real and nonexistent effects. The answer depends on the research process, including how plausible the hypotheses were before testing them.

The title is deliberately broad, but the paper's evidence is a mathematical framework and scenarios. It is not a census that checked every published claim. Reading it carefully means following the assumptions that make false findings common, rather than repeating the title as a universal measured percentage.

## The key idea, in plain words

Count true and false discoveries together. Even a test with a modest false-positive rate can produce many false claims when true relationships are rare. Low power means missing more of the real relationships, which further reduces their share among positive results.

The paper calls the fraction of positive findings that are true the positive predictive value, or PPV. This is a different probability from the p-value attached to a particular statistical test. Confusing these quantities is the central conceptual mistake the framework helps expose.

## The method, step by step

In the basic model accompanying Table 1,

$$\mathrm{PPV}=\frac{(1-\beta)R}{(1-\beta)R+\alpha}.$$

Here $R$ is the pre-study ratio of true to null relationships, $1-\beta$ is power, and $\alpha$ is the false-positive probability under a null relationship. The numerator represents detected true relationships in relative units. The denominator adds false positives to those detected true relationships.

1. Define the family of relationships being investigated. Its mixture of true and null effects determines the prior odds.
2. Specify the test's power and false-positive rate under the model's assumptions.
3. Count expected positive results from each type of relationship.
4. Divide true positives by all positives to obtain PPV.
5. Examine extensions for bias and multiple teams. The paper's later tables change the research process, so the basic formula cannot be applied unchanged to every scenario.

This framework is useful for understanding why a benchmark search through many weak ideas differs from a focused test of a well-supported prediction. It does not tell you the actual prior odds of your ML hypothesis without further justification.

## What they measured (and what they did not)

Table 4 gives illustrative scenario outputs. An adequately powered randomized-trial scenario uses power **0.80**, prior odds **1:1**, and bias parameter **0.10**, yielding PPV **0.85**. An adequately powered exploratory epidemiological scenario uses power **0.80**, prior odds **1:10**, and bias **0.30**, yielding PPV **0.20**.

These are model-based values under the table's assumptions, including its bias extension. They are not observed replication rates and should not be recomputed using only the simpler no-bias formula above. Their contrast shows why power alone does not determine the credibility of a positive claim.

## What to take away

A threshold-crossing result gains meaning from design, prior evidence, analytic choices, and reporting. Improving any one component may help without solving the others. More samples cannot automatically repair selective reporting or a badly defined comparison.

The article's corollaries are useful prompts for an audit: small effects, flexible analyses, competing teams, and interests can affect the production of claims. They do not license dismissing a particular paper without inspecting its evidence. Nor does a failed replication prove that an original null hypothesis was true; the relationship between studies needs examination.

For an ML reader, distinguish exploratory discovery from a later confirmatory comparison. Searching is valuable, but its selection process belongs in the explanation of why the eventual positive result should be trusted.

## Where it connects

[Button and colleagues](button_power_failure_2013.md) examine low power and its consequences in neuroscience. [Simmons and colleagues](simmons_false_positive_psychology_2011.md) demonstrate how flexible analysis changes false-positive rates. [Chapter 63](../../tutorial/63_evaluating_research_claims.md) connects these ideas to explicit claims, practical effect sizes, and experimental protocols.

## Questions to ask yourself

- Is PPV a p-value? *No; PPV concerns truth among positive findings under a research-process model.*
- Did the paper measure a universal fraction of false papers? *No; its scenarios depend on specified assumptions.*
- Can high power make a weakly controlled search reliable by itself? *No; prior odds, bias, and selection also matter.*

## One thing to try

Audit one proposed comparison. Write why its hypothesis is plausible, what effect the experiment could detect, and which selection decisions occur before the reported result.

Do not invent a numerical prior probability. Instead, identify what evidence would justify a more focused hypothesis and which analytic choices you can fix in advance. Use the resulting note to explain why a positive outcome would be informative, rather than merely publishable.
