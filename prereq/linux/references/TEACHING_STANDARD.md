# Linux course teaching and evidence standard

The user requested a comprehensive Linux engineering and systems-programming course with Bash as the priority, including building, operating, designing, defensive work, and offensive work. Teach the complete progression rather than replacing it with a command reference, certification checklist, or security-only track.

## Every lesson

Include prerequisites, learning goals, a mental model with limits, terminology and spoken readings, translation practice, worked examples, exercises, complete worked solutions, and a checkpoint. Explain terms before relying on them. Show how source code maps to state transitions and observable effects. Define the relevant process, filesystem, memory, network, and privilege boundaries.

Use precise claims: shell source is not an argument vector; an environment is not all shell state; a process is not its executable file; a file descriptor is not a pathname; a PID is not a durable identity; a container is not a separate kernel; encryption is not authorization; a passing test is not a correctness proof.

## Bash first

Begin with argument construction, quoting, expansion, status, and descriptor semantics. Teach arrays for argument vectors, explicit handling of expected failures, ownership of child processes, and validated input contracts before production automation. Explain why a idiom works and where it fails; do not substitute a magic prologue for reasoning about errors.

Every `bash` code fence in a lesson is a complete deterministic example followed immediately by an `output` fence. It must execute in a fresh empty working directory using `bash --noprofile --norc`, a clean environment, and no user startup files. Expected failures must be captured deliberately so the example itself returns zero. Output assertions include stderr and exit status as well as stdout. Commands requiring an existing artifact or special environment belong in a clearly labeled `console` recipe with prerequisites, not an executable-example fence.

## Projects and assessments

Projects need a written interface contract, a defect model, invariants, examples, abnormal-input tests, independent expected results, and a report of actual execution. Tests must challenge assumptions: empty and malformed data, whitespace/newlines, leading hyphens, partial I/O, concurrency, failed children, resource limits, or adversarial input where applicable. A deliberately defective control must be rejected when it is useful for showing what the test detects.

Assessments require prediction, explanation, implementation, debugging, and design tradeoffs. Solutions teach the reasoning and identify remediation lessons. No status file may equate successful automation with learner mastery.

## Systems and security depth

For each design name the trust boundary, enforcement point, authority, trusted computing base, failure mode, observable evidence, and limitations. Offensive labs study concrete defects in owned disposable targets and connect exploitation to detection, remediation, and regression verification. Specify topology and privileges before execution. Kernel mutation, privileged networking, and destructive filesystem experiments belong in explicitly provisioned lab machines, not the everyday host.

Temporary working directories reduce accidental clutter; they do not contain arbitrary code. Separate host inspection, configuration, capability availability, actual workload execution, and recovery evidence. Prefer the smallest experiment that tests the stated hypothesis while preserving the full long-term course scope.

## Completion

Mark material delivered only after technical review, teaching review, executable checks, and navigation checks. Keep missing concepts and unverified environments visible in the status and manifest. Primary documentation establishes an interface; execution establishes the observed local behavior; neither alone proves all platforms or inputs.
