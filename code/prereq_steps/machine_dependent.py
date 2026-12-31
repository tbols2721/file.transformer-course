"""machine_dependent.py -- the prereq snippets whose printed output is known to belong to one processor.

Every output in the lessons was recorded on one machine (x86_64; see RECORDED_ON in
code/transformer_lbl/common.py). On any other machine test_prereq_steps.py compares each printed
line with a stated tolerance: the text must be equal, and each number within one unit of its last
printed digit or 5e-6 relative. What happens to a line that differs by more than that:

* The snippet is listed here for this machine's processor: the line is not compared, and the test
  ends as a skip that quotes the line and the reason.
* Otherwise the test FAILS. That covers a new difference on a listed processor and every
  difference on a processor that has no list, for example the recording machine after an upgrade
  of a library.

A snippet that raises, times out, or prints more or fewer lines than the lesson shows fails on
every machine, listed or not.

So this file is the complete record of what is known to differ, and nothing can join it silently.
To add an entry: run the snippet on that machine, read the lines that differ, decide that they
belong to the processor and are not a fault, make the lesson say so (a paragraph "On another
machine." after the output), and add the snippet here with the reason.

Evidence for the aarch64 entries, every differing line as a DGX Spark printed it on 2026-12-08:
runs/review_20261208/spark-port/spark_head_prereq_29_snippets.txt

Entries leave the list when the snippet is changed to print the same text everywhere and a run on
that machine shows it. Six left it that way on 2026-12-08: 065-20, 068-16, 075-11 and 077-11
(runs/review_20261208/spark-port/spark_head_prereq_groupA_after_9614f5e9.txt), DOC03-08 and
NN05-19 (runs/review_20261208/spark-port/spark_head_prereq_groupB_after_81359d5c.txt).
"""
ILL = "the error of an ill-conditioned or singular problem, which multiplies a rounding difference by its condition number"
TRAINING = "the result of a training run: a difference in the last bit grows over hundreds of steps"
STOPS = "an iteration that lands exactly on its limit one step earlier"

KNOWN: dict[str, dict[str, str]] = {
    "aarch64": {
        "DOC02-27": TRAINING,
        "027-20": ILL,
        "065-22": ILL,
        "067-19": ILL,
        "067-25": ILL,
        "067-29": ILL,
        "068-21": ILL,
        "068-24": ILL,
        "068-26": ILL,
        "068-34": ILL,
        "076-19": STOPS,
        "076-20": STOPS,
        "ML02-13": ILL,
        "ML02-20": ILL,
        "NN09-13": TRAINING,
        "NN09-14": TRAINING,
        "NN09-16": TRAINING,
        "NN09-22": TRAINING,
        "NN10-03": TRAINING,
        "NN10-04": TRAINING,
        "NN10-11": TRAINING,
        "NN10-15": TRAINING,
        "NN10-23": TRAINING,
    },
}
