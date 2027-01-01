# 08: Beyond the Code — exercises and worked solutions

> [from docs] MIT Missing Semester, Anish Athalye, Jon Gjengset, Jose Javier Gonzalez Ortiz, 2026. CC BY-NC-SA 4.0. [Attribution and changes](../../README.md#attribution-and-licence).

**Program additions:** solutions, explanations, limitations and real run transcripts below. Source quotations preserve wording; link destinations are localised. Nested questions remain with their parent exercise.

[Lecture](../lectures/08_beyond-code.md) · [Map](../../MAP.md)

## Exercise 1

> 1. Browse the source code of a well-known project (e.g.,
>    [Redis](https://github.com/redis/redis) or
>    [curl](https://github.com/curl/curl)). Find examples of some of the
>    comment types mentioned in the lecture: a useful TODO, a reference to
>    external documentation, a "why not" comment explaining an avoided
>    approach, or a hard-learned lesson. What would be lost if that
>    comment was not there?

**Program solution — solved.** These are real comments from a pinned curl shallow checkout. TODOs retain known unfinished work; protocol/documentation links preserve the authority behind implementation decisions; prohibitions or inability comments warn against apparently simpler alternatives. Removing the comment would make the next maintainer reconstruct the constraint from implementation or rediscover a failure. Inspect each printed context before deciding whether it belongs to one of these categories. In altsvc.c, the RFC 7838 link preserves the protocol specification, and the alt-svc.html link preserves the persistence file format contract. Removing either makes implementation choices harder to verify. In api.c the reentrancy comment explains why one error enum cannot be converted and why that situation should not normally occur; deleting it would hide the API invariant.

[Runnable script](../solutions/08_beyond-code/08-01.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/08_beyond-code/08-01.py
```

[run here] Captured stdout (exit 0):

````text
altsvc.c:12:
 * you should have received as part of this distribution. The terms
 * are also available at https://curl.se/docs/copyright.html.
 *
 * You may opt to use, copy, modify, merge, publish, distribute and/or sell
altsvc.c:26:
 * The Alt-Svc: header is defined in RFC 7838:
 * https://datatracker.ietf.org/doc/html/rfc7838
 */
#include "curl_setup.h"
altsvc.c:231:
 * Load alt-svc entries from the given file. The text based line-oriented file
 * format is documented here: https://curl.se/docs/alt-svc.html
 *
 * This function only returns error on major problems that prevent alt-svc
altsvc.c:449:
  if(hlen != clen)
    /* they cannot match if they have different lengths */
    return FALSE;
  return curl_strnequal(host, check, hlen);
amigaos.c:12:
 * you should have received as part of this distribution. The terms
 * are also available at https://curl.se/docs/copyright.html.
 *
 * You may opt to use, copy, modify, merge, publish, distribute and/or sell
api.c:12:
 * you should have received as part of this distribution. The terms
 * are also available at https://curl.se/docs/copyright.html.
 *
 * You may opt to use, copy, modify, merge, publish, distribute and/or sell
api.c:327:
  default:
    /* Unfortunately, we cannot convert RECURSIVE_API_CALL,
     * but since the header API is reentrant, this should not happen. */
    return CURLHE_BAD_ARGUMENT;
bufq.c:12:
 * you should have received as part of this distribution. The terms
 * are also available at https://curl.se/docs/copyright.html.
 *
 * You may opt to use, copy, modify, merge, publish, distribute and/or sell
````

## Exercise 2

> 1. Pick an open-source project you're interested in and look at its
>    recent commit history (`git log`). Find one commit with a good
>    message that explains *why* the change was made, and one with a weak
>    message that only describes *what* changed. For the weak one, look at
>    the diff (`git show <hash>`) and try to write a better commit message
>    following the Problem → Solution → Implications structure. Notice how
>    much work is required to reassemble the necessary context after the
>    fact!

**Program solution — solved.** A message needs causal context, not merely a long body. The candidates and actual diff below make the assessment reviewable. Rewrite the weak message with Problem (the observed gap), Solution (the specific edit), and Implications (compatibility or validation); when motivation is absent from the diff, state that it requires author confirmation rather than inventing history. The rich 78c5061 message ties architecture/compiler choices to failing valgrind tests and identifies tested mitigations. For e164492, a better message is: Problem: the pinned Debian base digest differs from the newly selected bookworm-slim image. Solution: update only the Dockerfile FROM digest to 7c7b2c9, retaining the distribution tag. Implications: future builds consume different base-image bytes; application source and build steps are unchanged. The reason this particular digest is preferable (such as security fixes) cannot be recovered from the one-line diff and must be confirmed with its author.

[Runnable script](../solutions/08_beyond-code/08-02.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/08_beyond-code/08-02.py
```

[run here] Captured stdout (exit 0):

````text
21b9f03 GHA/linux: run `randcurl` step in the background
To make the `address-sanitizer` and `memory-sanitizer` jobs finish
earlier.

Not every run seems to be benefitting, but in some runs it save about 1
minute per job.

Closes #23204

63f67c8 tool: add Unicode and long-filename support to `--create-dir` (Windows)
Example:
```
> curl --create-dirs --etag-save aßcő/very-long-....-dir/etags.txt https://curl.se/
```

Ref: https://learn.microsoft.com/cpp/c-runtime-library/reference/mkdir-wmkdir

Closes #23289

65685bf tool_util: add Unicode support to `tool_execpath()`
To fix opening `.curlrc`/`_curlrc` next to the curl tool, and to make
the CA safe search built-time option find `curl-ca-bundle.crt` as
expected when the curl tool resides on a non-ASCII path when using
a Unicode-enabled build.

The CA safe search build-time option is disabled by default. The issue
has been discovered while working on enabling it by default.

Follow-up to d40f4e15e73f906cd06919da84e535f52637c1a1
Follow-up to 78882e46429e05c2a258a5440f06644f588cc224

Cherry-picked from #23277

Closes #23287

0673aa2 url: check syntax before applying default-protocol
Otherwise a non-conformant URL could be turned into a valid one by
prepending the scheme, causing surprises.

Verified by test 4039 and 4040

Reported-by: Samuel Henrique
Closes #23273

aeb3e9f curl_multi_perform: doc update
- fix typo
- reference CURLMOPT_NOTIFYFUNCTION use

Closes #23283

ed9a5f9 cshutdown: use ptrarray instead of llist
Replace the llist used so far in connection shutdown handling with
a new `ptrarray`, removing the llist nodes from `struct connectdata`.

Add unit tests of `ptrarray` in unit3211.

Closes #23234

42376a7 pytest: set `PerSourcePenalties no` when sshd supports it
Also:
- limit sshd version detection to the `major.minor` value, ignore `p*`
  (and similar) suffixes.
- show sshd version on pytest startup.

Follow-up to e351db113dc031d55700dea0da87c90380e9643d #23253

Closes #23259

e164492 GHA: update debian:bookworm-slim Docker digest to 7c7b2c9
Closes #23279

4ff20ec DEPRECATE: Common Name support in TLS certificates for OpenSSL
We remove support after 8.23.0

Closes #23280

fe880e5 cookie: cookies for a PSL domain from jar just limits tailmatch
We can set cookies for the PSL itself, just not tailmatch. This also
works fine with the particular quirk that psl_is_public_suffix() returns
true even for dotless domains such as "my-machine".

Verified by test 2582

Follow-up to 95c1e8915dce64606bd753fd4

This regression shipped in 8.22.0

Reported-by: Rémi NICOLE
Fixes #23261
Closes #23281

45aea42 CI: sort target file information by filename
To ease comparing CI logs.

Follow-up to 4cf43508e8e60d0d8acef1beecb0f76040609543 #20355
Follow-up to 55f3ba447fe85f94964f5bbe989b2fd6c3719b99 #16001

Closes #23278

78c5061 GHA/https3-linux: isolate and mitigate arm64 compiler optimization bugs with openssl and quiche
Allow building quiche and OpenSSL H3 jobs on arm64 runner machines, by
avoiding compiler optimization bugs that make runtests 2500, 2501, 2502,
2503 fail with valgrind.

- build quiche with `CARGO_PROFILE_RELEASE_OPT_LEVEL=0` on arm64.
  The next optimization level (1) reproduces the failure.
  Dropping the `--release` option from `cargo build` also works. Seen
  with quiche 0.30.0, rustc 1.98.1 (48a229cea 2026-09-01).
  FTR with optimizations disabled runtests runs at the same speed as
  optimized Intel, and pytests is still noticeably faster than Intel.

- build OpenSSL 3/4 with clang.
  With gcc-15/16 it also works to pass `--debug` to `./Configure`, or to
  set `CFLAGS=-O2`, when building on/for arm64.
  Seen with OpenSSL 4.0.3, 3.5.9, 3.6.5, ubuntu-26.04-arm runner,
  gcc 15.1.0, gcc 16-20260322-1ubuntu1.

- switch openssl-prev jobs to arm64. (Identical performance)

Refs:
https://doc.rust-lang.org/cargo/reference/config.html#command-line-overrides
https://doc.rust-lang.org/cargo/reference/config.html#profile
https://doc.rust-lang.org/cargo/reference/profiles.html#opt-level
https://doc.rust-lang.org/cargo/reference/profiles.html#release

Bug: https://github.com/curl/curl/pull/23214#issuecomment-5955447836
Follow-up to 6c7237191cd31774ec8c15f441f00934066c9947 #23214
Fixes #23237

Closes #23275


context-rich candidate: 78c5061d2d2a748917bd65a8b15c0504ca821f2c GHA/https3-linux: isolate and mitigate arm64 compiler optimization bugs with openssl and quiche
Allow building quiche and OpenSSL H3 jobs on arm64 runner machines, by
avoiding compiler optimization bugs that make runtests 2500, 2501, 2502,
2503 fail with valgrind.

- build quiche with `CARGO_PROFILE_RELEASE_OPT_LEVEL=0` on arm64.
  The next optimization level (1) reproduces the failure.
  Dropping the `--release` option from `cargo build` also works. Seen
  with quiche 0.30.0, rustc 1.98.1 (48a229cea 2026-09-01).
  FTR with optimizations disabled runtests runs at the same speed as
  optimized Intel, and pytests is still noticeably faster than Intel.

- build OpenSSL 3/4 with clang.
  With gcc-15/16 it also works to pass `--debug` to `./Configure`, or to
  set `CFLAGS=-O2`, when building on/for arm64.
  Seen with OpenSSL 4.0.3, 3.5.9, 3.6.5, ubuntu-26.04-arm runner,
  gcc 15.1.0, gcc 16-20260322-1ubuntu1.

- switch openssl-prev jobs to arm64. (Identical performance)

Refs:
https://doc.rust-lang.org/cargo/reference/config.html#command-line-overrides
https://doc.rust-lang.org/cargo/reference/config.html#profile
https://doc.rust-lang.org/cargo/reference/profiles.html#opt-level
https://doc.rust-lang.org/cargo/reference/profiles.html#release

Bug: https://github.com/curl/curl/pull/23214#issuecomment-5955447836
Follow-up to 6c7237191cd31774ec8c15f441f00934066c9947 #23214
Fixes #23237

Closes #23275


weak candidate: e164492f3cfdd5d5069cb659aeaedb6370651fee GHA: update debian:bookworm-slim Docker digest to 7c7b2c9
Closes #23279


commit e164492f3cfdd5d5069cb659aeaedb6370651fee
Author: renovate[bot] <29139614+renovate[bot]@users.noreply.github.com>
Date:   Tue Oct 6 04:21:22 2026 +0000

    GHA: update debian:bookworm-slim Docker digest to 7c7b2c9
    
    Closes #23279

diff --git a/Dockerfile b/Dockerfile
index df7b206..e52e1b5 100644
--- a/Dockerfile
+++ b/Dockerfile
@@ -24,7 +24,7 @@
 #   $ ./scripts/maketgz 8.7.1
 
 # To update, get the latest digest e.g. from https://hub.docker.com/_/debian/tags
-FROM debian:bookworm-slim@sha256:3783cc01769c7b2b1b83a5c5ad96c815348e28ed7da68e2e3687004faa906251
+FROM debian:bookworm-slim@sha256:7c7b2c966bc9ee8cedfeef67e0e279108992c77681fa595db4a9d65c06ccc587
 
 RUN apt-get update -qq && apt-get install -qq -y --no-install-recommends \
     build-essential make autoconf automake libtool git perl zip zlib1g-dev gawk && \

````

## Exercise 3

> 1. Compare the READMEs of three GitHub projects with 1000+ stars. Are
>    all of them equally useful? Look for things that come across mostly
>    as noise to you as a lesson for future READMEs you write yourself.

**Program solution — solved.** curl emphasizes building and broad platform support, Redis explains the server and its distribution/licensing context, and Requests foregrounds an immediately usable Python request example. They serve different readers, so equal length is not equal usefulness. For a small CLI README, copy the concrete quick start and contribution/documentation links; repeated badges and exhaustive platform or marketing detail become noise when they obscure the first working command. Counts and README snapshots are cached for offline replay.

[Runnable script](../solutions/08_beyond-code/08-03.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/08_beyond-code/08-03.py
```

[run here] Captured stdout (exit 0):

````text
https://github.com/curl/curl stars: 43122
README headings: ['# [![curl logo](https://curl.se/logo/curl-logo.svg)](https://curl.se/)', '## Open Source', '## Contact', '## Commercial support', '## Website', '## Source code', '## Security problems', '## Backers', '## Sponsors']
README introduction: <!--
Copyright (C) Daniel Stenberg, <daniel@haxx.se>, et al.

SPDX-License-Identifier: curl
-->

# [![curl logo](https://curl.se/logo/curl-logo.svg)](https://curl.se/)

curl is a command-line tool for transferring data from or to a server using
URLs. It supports these protocols: DICT, FILE, FTP, FTPS, GOPHER, GOPHERS,
HTTP, HTTPS, IMAP, IMAPS, LDAP, LDAPS, MQTT, MQTTS, POP3, POP3S, RTSP, SCP,
SFTP, SMTP, SMTPS, TELNET, TFTP, WS and WSS.

Learn how to use curl by reading [the
man page](https://curl.se/docs/manpage.html) or [everything
curl](https://everything.curl.dev/).

Find out how to install curl by reading [the INSTALL
document](https://c
Useful onboarding signals: {'install': True, 'build': False, 'documentation': False, 'contribut': True, 'license': True}
https://github.com/redis/redis stars: 76633
README headings: ['## Table of contents', '## What is Redis?', '### Key use cases', '## Why choose Redis?', '## What is Redis Open Source?', '## Getting started', '### Redis starter projects', '### Using Redis with client libraries', '### Using Redis with redis-cli', '### Using Redis with Redis Insight', '## Redis data types, processing engines, and capabilities', '## Cloud hosted Redis']
README introduction: [![codecov](https://codecov.io/github/redis/redis/graph/badge.svg?token=6bVHb5fRuz)](https://codecov.io/github/redis/redis)

This document serves as both a quick start guide to Redis and a detailed resource for building it from source.

- New to Redis? Start with [What is Redis](#what-is-redis) and [Getting Started](#getting-started)
- Ready to build from source? Jump to [Build Redis from Source](#build-redis-from-source)
- Want to contribute? See the [Code contributions](#code-contributions) section
  and [CONTRIBUTING.md](./CONTRIBUTING.md)
- Looking for detailed documentation? Navigate to [redis.io/docs](https://redis.io/docs/)

## Table o
Useful onboarding signals: {'install': True, 'build': True, 'documentation': True, 'contribut': True, 'license': True}
https://github.com/psf/requests stars: 54493
README headings: ['# Requests', '## Installing Requests and Supported Versions', '## Supported Features & Best–Practices', '## Cloning the repository']
README introduction: # Requests

[![Version](https://img.shields.io/pypi/v/requests.svg?maxAge=86400)](https://pypi.org/project/requests/)
[![Supported Versions](https://img.shields.io/pypi/pyversions/requests.svg)](https://pypi.org/project/requests)
[![Downloads](https://static.pepy.tech/badge/requests/month)](https://pepy.tech/project/requests)
[![Contributors](https://img.shields.io/github/contributors/psf/requests.svg)](https://github.com/psf/requests/graphs/contributors)
[![Documentation](https://readthedocs.org/projects/requests/badge/?version=latest)](https://requests.readthedocs.io)

**Requests** is a simple, yet elegant, HTTP library.

```python
>>> impo
Useful onboarding signals: {'install': True, 'build': True, 'documentation': True, 'contribut': True, 'license': False}
````

## Exercise 4

> 1. Find an open issue on a project you use (check the "good first issue"
>    or "help wanted" labels if they have it). Evaluate the issue against
>    the criteria from the lecture: does it seem like it values the
>    maintainer's time and contains all the information necessary to debug
>    it, or do you expect that the maintainer may need to go multiple
>    rounds of questions with the submitter to get to the root problem?

**Program solution — solved.** Evaluate the printed issue as a maintainer: can the exact command/input reproduce it, are curl/library versions and platform supplied, and are observed versus expected results clear? The keyword checklist is a navigation aid, not an automatic quality score. A missing concrete reproducer should prompt one focused question; detailed environment dumps alone do not substitute for the failing command. This read-only snapshot avoids posting any issue. curl issue 23291 is actionable: it names MidnightBSD 4.0.4, supplies the failed CI run, explains the masked mport exit status, states expected fail-fast behavior, and cites the relevant commit. A maintainer can inspect the workflow without asking for a generic machine dump. The missing pipefail support rationale may require one focused follow-up; the platform keyword heuristic below misses BSD, illustrating why human reading matters.

[Runnable script](../solutions/08_beyond-code/08-04.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/08_beyond-code/08-04.py
```

[run here] Captured stdout (exit 0):

````text
https://github.com/curl/curl/issues/23291
title: *BSD CI workflow runs despite package install failing
### I did this

A MidnightBSD CI PR run [failed](https://github.com/curl/curl/actions/runs/37528498201/job/112491511237?pr=23290) for me with a confusing error message (`cmake: not found`). The reason cmake wasn't found was that the preceding "install prereqs" step failed to install cmake.

### I expected the following

The "install prereqs" step should have failed immediately, making the job failure reason obvious.

The workflow "mport install" action at the heart of the issue does not cause the workflow to fail. Rather, its output it piped to grep masking mport return code (since pipefail is not set, if it were available on this OS). Furthermore, if grep fails, the step still masks the failure with a `|| true`.

It's not clear what the rationale for these extra steps in the pipeline are, but IMHO an install failure should immediately stop the job. Failing to do so could result in later tests being skipped unknowingly, resulting in low test coverage, as well as confusing failures like this one.

See commit bf29c3e17.

### curl/libcurl version

DEV

### operating system

MidnightBSD 4.0.4
Evidence checklist: {'version': True, 'reproduction': True, 'expected/actual': True, 'platform': False}
````

## Exercise 5

> 1. Think of a bug you've encountered in software you use (or find one in
>    an issue tracker). Practice creating a minimal reproducible example:
>    strip away everything unrelated to the bug until you have the
>    smallest case that still demonstrates the problem. Write up what you
>    removed and why.

**Program solution — solved.** The minimized bug report is: Python re captures JSON syntax rather than the decoded name when values contain escaped quotes; expected output is the JSON parser result, actual output is the regex capture. Remove unrelated fields to isolate escaping, and retain the multi-field form separately to reproduce greediness. The run prints both failure modes and a correct standard-library reference.

[Runnable script](../solutions/08_beyond-code/08-05.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/08_beyond-code/08-05.py
```

[run here] Captured stdout (exit 0):

````text
original input: {"name": "Alyssa \" Hacker", "college": "MIT", "unused": [1, 2, 3]}
greedy regex result: Alyssa \" Hacker", "college": "MIT", "unused
JSON parser result: Alyssa " Hacker
minimal input: {"name": "Alyssa \" Hacker"}
greedy regex result: Alyssa \" Hacker
JSON parser result: Alyssa " Hacker
Remove the unused list and college field for the escaping bug; retain the escaped quote because it triggers incorrect regex decoding.
````

## Exercise 6

> 1. Find a merged pull request on a project you're familiar with that has
>    substantive review comments (not just "LGTM"). Read through the
>    review. Were all the comments equally productive? If you were the PR
>    author, how would you find the experience of getting all those
>    comments?

**Program solution — solved.** A productive comment identifies a concrete code location, explains an invariant or failure, and offers a fix or a focused question. Stylistic requests can be reasonable when they enforce documented project conventions, but terse unexplained commands cost the author context switching. As the author, address correctness blockers first, ask for rationale when unclear, and acknowledge actionable suggestions without treating every preference as a defect. The transcript includes the actual merged review for comparison. curl PR 23275 was integrated manually as commit 78c5061 (the checkout log confirms the reference); GitHub records Closed rather than its formal Merged flag. The suggestion to switch OpenSSL to clang is actionable but initially underexplained. Subsequent compiler/build comparisons provide evidence for the suggestion, and the final commit says clang retains optimization and cross-platform configuration. As author, I would welcome this technical direction and ask why it is preferable before spending time on build variants. Comments diagnosing release-only failure and providing CI links are more informative than the initial terse suggestion. This is substantive review in the PR conversation, not a formal approving-review event.

[Runnable script](../solutions/08_beyond-code/08-06.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/08_beyond-code/08-06.py
```

[run here] Captured stdout (exit 0):

````text
https://github.com/curl/curl/pull/23275
GHA/https3-linux: isolate and mitigate arm64 compiler optimization bugs with openssl and quiche
https://github.com/curl/curl/pull/23275
PR conversation None
Allow building quiche and OpenSSL H3 jobs on arm64 runner machines, by
avoiding compiler optimization bugs that make runtests 2500, 2501, 2502,
2503 fail with valgrind.
build quiche with
CARGO_PROFILE_RELEASE_OPT_LEVEL=0
on arm64.
The next optimization level (1) reproduces the failure.
Dropping the
--release
option from
cargo build
also works. Seen
with quiche 0.30.0, rustc 1.98.1 (48a229cea 2026-09-01).
FTR with optimizations disabled runtests runs at the same speed as
optimized Intel, and pytests is still noticeably faster than Intel.
build OpenSSL 3/4 with clang.
With gcc-15/16 it also works to pass
--debug
to
./Configure
, or to
set
CFLAGS=-O2
, when building on/for arm64.
Seen with OpenSSL 4.0.3, 3.5.9, 3.6.5, ubuntu-26.04-arm runner,
gcc 15.1.0, gcc 16-20260322-1ubuntu1.
switch openssl-prev jobs to arm64. (Identical performance)
Refs:
https://doc.rust-lang.org/cargo/reference/config.html#command-line-overrides
https://doc.rust-lang.org/cargo/reference/config.html#profile
https://doc.rust-lang.org/cargo/reference/profiles.html#opt-level
https://doc.rust-lang.org/cargo/reference/profiles.html#release
Bug:
#23214 (comment)
Follow-up to
6c72371
#23214
Fixes
#23237
maybe mitigate by switching to clang instead?
https://github.com/curl/curl/pull/23275
PR conversation None
maybe mitigate by switching to clang instead?
https://github.com/curl/curl/pull/23275
PR conversation None
Yeps, this only affects release builds (same versions everything, including tools, as above):
https://github.com/curl/curl/actions/runs/37353704669/job/111913010107?pr=23275
I might be triangulating further with compilers,
compiler versions and settings.
https://github.com/curl/curl/pull/23275
PR conversation None
After introducing clang/gcc variations in release mode to openssl jobs,
clang/gcc curl builds with clang-built openssl do work, while
clang/gcc curl builds with gcc 15.2.0-built openssl fail:
https://github.com/curl/curl/actions/runs/37360911706/job/111935778061?pr=23275
edit, same with gcc-16 (16-20260322-1ubuntu1):
https://github.com/curl/curl/actions/runs/37364388049/job/111950223962?pr=23275
This hints it's a gcc-15 arm64-specific compiler issue when compiling
OpenSSL 3/4.
The quiche issue is different: curl and quiche + boringssl are all built
with clang. This points to a Rust or llvm issue specific to arm64, when
using built with
--release
.
````

## Exercise 7

> 1. Go to Stack Overflow and find a question in a technology you know
>    that has a highly-voted answer. Then find one that was closed or
>    heavily downvoted. Compare them against the advice from the lecture;
>    was it predictable which question would get better answers?

**Program solution — solved.** The high-scoring question is assessed for scope, searchable terminology, concrete examples and clear expected behavior; the low-scoring or closed question for missing context or unclear scope. Those features help predict answerability, but vote totals also depend on age and audience. Evaluate the displayed examples rather than treating popularity as proof of correctness. Cached Stack Exchange snapshots retain scores, question text and links. The yield question includes real code and precise semantic questions, which makes targeted explanation possible. The closed combinations question supplies an input/output example, so it is not devoid of useful information, but mixes substring and noncontiguous subsequence terminology and shows no attempted implementation or failure. That makes a request to clarify research/effort predictable; its -34 score alone does not establish that the underlying task is bad.

[Runnable script](../solutions/08_beyond-code/08-07.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/08_beyond-code/08-07.py
```

[run here] Captured stdout (exit 0):

````text
Highly voted answer: https://stackoverflow.com/a/231855 score: 18318
https://stackoverflow.com/questions/231767/what-does-the-yield-keyword-do-in-python
score: 13135 closed: False answers: 51
What does the &quot;yield&quot; keyword do in Python?
What functionality does the yield keyword in Python provide?
For example, I'm trying to understand this code1:
def _get_child_candidates(self, distance, min_dist, max_dist):
    if self._leftchild and distance - max_dist < self._median:
        yield self._leftchild
    if self._rightchild and distance + max_dist >= self._median:
        yield self._rightchild  

And this is the caller:
result, candidates = [], [self]
while candidates:
    node = candidates.pop()
    distance = node._get_dist(obj)
    if distance <= max_dist and distance >= min_dist:
        result.extend(node._values)
    candidates.extend(node._get_child_candidates(distance, min_dist, max_dist))
return result

What happens when the method _get_child_candidates is called?
Is a list returned? A single element? Is it called again? When will subsequent calls stop?



1. This piece of code was written by Jochen Schulz (jrschulz), who made a great Python library for metric spaces. This is the link to the complete source: Module mspace. 

https://stackoverflow.com/questions/27885020/find-all-possible-combinations-of-letters-in-a-string-in-python
score: -34 closed: True answers: 1
find all possible combinations of letters in a string in python
I have a string in python,
I need to find all the possible ways any substring of that string (including itself)
could be selected. A substring (for my purposes) does not have to be contiguous, in the original string -- it could have gaps. 
Eg: "frogman" is one of the many substrings of "froghuman' under this definition.
For example of the would function:
If my string is "abcd", the output should be:
[ "a", "b", "c", "d", "ab", "ac", "ad", "bc", "bd", "cd", "abc", "abd", "acd", "bcd", "abcd" ]


````

