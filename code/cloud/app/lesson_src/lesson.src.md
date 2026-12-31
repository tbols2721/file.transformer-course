# Day 0 course: build and ship an AI application on AWS, one piece at a time

> **Level:** 201 → 301. Assumes the five earlier cloud lessons, or the same knowledge: Git for teams and enterprises (not included in public edition), AWS from zero (not included in public edition), Terraform from zero (not included in public edition), AWS, Terraform and Git for an enterprise (not included in public edition) and Amazon Bedrock from zero (not included in public edition). You can read a Python function and run a command in a terminal.
> **Goal:** design, build, test, deploy, operate, price, review and remove a small service on AWS that answers questions about your own notes with a language model; and explain, for every hop of a request, who calls whom, with which identity, what is stored, what fails, and what it costs.
> **Code:** application course tools (not included in public edition): the service itself in `notesqa/`, 21 numbered items in `items/`, `app_steps.py` (runs the items and checks their transcripts), Terraform in `terraform/`, GitHub workflows in `workflows/`, and the tests `test_app_*.py`. · notebook: notebooks/nb00p_aws_applications_from_zero.ipynb (not included in public edition)
> **Time:** about 16–20 hours: 2 for sections 1–2, 2 for section 3, 3 for section 4, 2 for section 5, 2 for section 6, 2 for section 7, 2 for sections 8–9, 2 for sections 10–11, and 1–2 for sections 12–13 and the experiment.

This is the sixth lesson of the cloud section. The first five teach the parts: the Git lesson (not included in public edition) teaches how a team changes files safely; the AWS lesson (not included in public edition) teaches accounts, IAM and each service by itself; the Terraform lesson (not included in public edition) teaches how to describe infrastructure in files; the enterprise lesson (not included in public edition) joins those three for an organization; and the Bedrock lesson (not included in public edition) teaches the model call in depth: the Converse request and response field by field, tokens, tool use, retries, cost, guardrails and retrieval. This lesson builds one working application out of those parts. When a part was taught before, this lesson gives a two-sentence reminder, links to the earlier unit, and then goes further.

Here the model is one component among six, and the lesson uses only one operation of it, Converse. Section 5 says which sections of the Bedrock lesson to reread for each step.

**The application.** You keep notes: short pieces of text about what you have studied. The service stores them, and when you ask a question it finds the notes that match, hands them to a language model with the question, and returns the model's answer with the notes it used. The name in the code is `notesqa`. It is small on purpose. Every piece of it fits on a page, and every piece runs and is tested on your laptop.

## How to work through the lesson

**Plain words first.** Each unit states its idea in ordinary words before it uses a technical term. Each term is defined where it first appears, in **bold**.

**The per-unit pattern.** Every unit has the same parts, in the same order:

1. **Plain words.** What the thing is, without jargon.
2. **Say it aloud.** How an engineer says it in a design review. If you cannot say it, you do not yet understand it.
3. **How to think.** The questions an experienced engineer asks, in order, before building it.
4. **Worked example.** One small case with every step written.
5. **Python check.** A script you can run, with its real output, and the equivalent AWS CLI command or Terraform block beside it.
6. **Common mistake.** What people get wrong, the real error message, and how to read it.
7. **Check yourself.** A question with a worked solution.

Units that create a resource also state **what it costs** and **how to undo it**.

**Labels.** **[run here]** marks output pasted from a run on the course laptop on 2026-12-08 (Python 3.13, boto3 1.44.21, botocore 1.44.21, moto 5.2.7, Terraform 1.17.3). The saved transcripts are in the evidence directory (not included in public edition). **[from docs]** marks a fact taken from official documentation; the link follows the label, and every such page was opened on 2026-12-08. **(unverified)** marks a statement that no page opened for this lesson confirms. **(my estimate)** marks the author's own judgement.

**No real cloud calls.** Nothing in this lesson contacts AWS, and nothing in it costs money. Every Python example that talks to "AWS" talks to one of two local stand-ins:

- **moto**, a Python library that pretends to be AWS inside your own Python process (the AWS lesson, section 4.3 (not included in public edition), explains it line by line). This lesson uses it for DynamoDB, S3, SQS, Lambda's management API, IAM, CloudWatch alarms and log groups.
- **Stubber**, a class in botocore, the library underneath boto3. {{src:botocore-stubber}} describes it: "This class will allow you to stub out requests so you don't have to hit an endpoint to write tests. Responses are returned first in, first out." This lesson uses it for the model call, because the lesson must decide what the "model" says, including its failures.

Every script that imports boto3 first calls one function, `offline.make_safe()`. It sets dummy keys (`AWS_ACCESS_KEY_ID=testing`, `AWS_SECRET_ACCESS_KEY=testing`), a fixed Region (`AWS_DEFAULT_REGION=us-east-1`), switches off the instance-metadata lookup (`AWS_EC2_METADATA_DISABLED=true`), and points `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE` at empty temporary files, so the `~/.aws` folder on your machine is never opened. It does this before boto3 is imported, and it refuses to run if boto3 is already loaded. The function reuses the helper of the enterprise lesson (not included in public edition):

{{func:offline.py:make_safe}}

The tests prove two things about every item that imports boto3: it never attempts a network connection (a socket guard counts attempts and the count is zero), and it never reads a planted `~/.aws` folder full of poisoned values.

**What a mock cannot show.** A mock accepts things the real service refuses, and it has no latency, no quotas, no bill and no IAM enforcement on your calls. Each section ends its Python check with a short "On a real account" note that says what differs. Three limits apply to the whole lesson:

1. **API Gateway is not mocked here.** moto's API Gateway HTTP API mock needs a Python package (`openapi_spec_validator`) that this repository does not install. So the lesson builds the exact event that API Gateway documents, by hand, and calls the handler with it. Section 3 shows the event field by field.
2. **AWS commands for a real account are shown, never run.** Each one carries **[from docs]** and a link to its reference page. No output is shown for them, because none was produced.
3. **The Terraform for AWS is parsed, never planned or applied.** The lesson never downloads the AWS provider. The files are formatted with `terraform fmt` and read with a Python HCL parser. One small configuration that uses only Terraform's built-in `terraform_data` resource is run with the real Terraform program, in a temporary folder, to show variables, outputs and environments truthfully.

**Run the items.** From the repository root:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --list
```

**[run here]** Output:

```text
{{list}}```

`--item NAME` runs one item, `--item all` runs them all, and `--check` runs every item and compares it with the recorded transcript.

### 🧠 Think: the question behind this lesson

Section 7 puts a queue between two parts of the service. The queue this lesson uses promises that every message is delivered *at least* once. It does not promise *exactly* once. So a worker can receive the same message twice. A classic paper explains why the queue cannot fix this for you: Saltzer, Reed and Clark (1984), ["End-to-End Arguments in System Design"](https://web.mit.edu/Saltzer/www/publications/endtoend/endtoend.pdf), ACM Transactions on Computer Systems 2(4). Its abstract says that "functions placed at low levels of a system may be redundant or of little value when compared with the cost of providing them at that low level", and it lists "duplicate message suppression" among its examples. The low level here is the queue. The level that knows whether the work was already done is your code.

The question: **a worker takes a message, does the work, and then must delete the message. Suppose that in a fraction p of deliveries the worker dies after doing the work and before deleting the message. What fraction of messages end up with their work done more than once? And what does that fraction become if the worker first checks "is this already done?"**

Before you read further, write one line in `work/day0/aws_app/prediction.md`:

Prediction: ____ (write it down before continuing): with the plain worker the fraction of messages whose work is done more than once is about ____ of p; with the checking worker it is ____; and the fraction of messages that are given up on after five tries is about ____.

Do not look ahead to section 7. Give a reason for each blank. The 🔬 Do block near the end tests your line with a simulation.

## 1 What an application on AWS is made of

### 1.1 The request path

**Plain words.** An application on AWS is not one program. It is several rented services joined in a line, and a request travels along that line. The line is called the **request path**. Each step along it, where one service calls the next, is a **hop**. To understand an application, you follow one request from the person who sends it to the last service that touches it, hop by hop, and at every hop you ask the same five questions.

**The five questions.**

1. **Who calls whom?** Name the caller and the thing called.
2. **With which identity?** How does the thing called know that the caller is allowed?
3. **What is stored?** After the request is over, what remains, where, and for how long?
4. **What fails, and how?** What does failure look like at this hop: an error code, a delay, a duplicate?
5. **What does it cost?** What is the unit of the charge: a request, a second, a token, a gigabyte?

**Say it aloud.** "A client sends an HTTPS request to API Gateway with a token. API Gateway checks the token and invokes a Lambda function. The function reads the user's notes from DynamoDB, calls a model on Bedrock, and returns the answer. For slow questions it puts a message on an SQS queue instead, and a second function works through the queue."

**How to think.**

1. Draw the path first. Boxes for services, arrows for calls, one number per arrow.
2. For each arrow, answer the five questions in writing. An arrow with an unanswered question is a design that is not finished.
3. Mark which arrows a caller waits on (**synchronous**: the caller blocks until the answer comes back) and which it does not (**asynchronous**: the caller hands the work over and leaves).
4. Write a time limit next to every arrow a caller waits on. Section 1.2 shows why.

The request path of the notes question-answering service: client, API Gateway, the API function, then DynamoDB, Bedrock and an SQS queue, and a worker function that reads the queue (not included in public edition)

*Figure 1. The request path. Hops 1 to 4 are synchronous. Hops 5 and 6 are asynchronous.*

**The six services, one sentence each, with the earlier unit to reread.**

| Service | What it does here | Taught in |
|---|---|---|
| Amazon API Gateway | Receives HTTPS requests, checks the caller's token, invokes the function | section 3 of this lesson |
| AWS Lambda | Runs your Python function when an event arrives; you rent no server | AWS lesson 6.2–6.3 (not included in public edition) |
| Amazon DynamoDB | Stores notes, saved answers and jobs as items found by key | AWS lesson 8 (not included in public edition) |
| Amazon Bedrock | Runs a language model behind an API; you pay per token | Bedrock lesson (not included in public edition), enterprise lesson 5.14 (not included in public edition) |
| Amazon SQS | Holds messages until a worker takes them | AWS lesson 8 (not included in public edition) |
| Amazon CloudWatch | Keeps logs and metrics, and raises alarms | AWS lesson 9 (not included in public edition) |

**Worked example and Python check.** The item below prints the five answers for each hop. The data lives in one small module, `notesqa/architecture.py`, so the figure, the text and the checks use the same values.

{{item:request-path}}

**On a real account.** Nothing differs in the reasoning. What differs is that the answers must be checked against the deployed configuration, not against a table in a file.

### 1.2 The timeout budget

**Plain words.** A **timeout** is the longest time a caller will wait before it gives up. Every hop a caller waits on has one, whether you set it or not. If a caller gives up before the thing it called has finished, the work continues with nobody listening: you pay for it, and the user sees an error. So each caller must wait a little longer than the thing it calls. Writing those limits side by side is called a **timeout budget**.

**The limits that are not yours to choose.** {{src:apigw-quotas}} gives the maximum integration timeout of an HTTP API as 30 seconds and marks it as not adjustable. So the function behind the API has under 30 seconds, whatever its own setting says. {{src:lambda-timeout}} says of the function's own setting: "The default value for this setting is 3 seconds, but you can adjust this in increments of 1 second up to a maximum value of 1,800 seconds (30 minutes)." The default of 3 seconds is too short for a model call, and anything above 29 is wasted behind an HTTP API.

**Say it aloud.** "The client waits thirty-five seconds, API Gateway thirty, and the function twenty-nine. The model scheduler targets twenty-five seconds in all; its socket read timeout is twenty seconds. The last two settings do not enforce a total call deadline."

**A scheduling budget is not a hard deadline.** Section 5.2 checks the remaining time before starting an attempt. It estimates 22 seconds from a 2-second connect timeout and a 20-second read timeout, against a 25-second target. These socket settings do not bound the total SDK call. {{src:urllib3-timeout}} explains that read timeouts measure gaps between reads and that DNS resolution can exceed the socket timeout. A call can run past the estimate; the 29-second Lambda timeout can then stop the invocation before it returns a degraded answer. The check only prevents another attempt from starting when its estimate no longer fits. This limit also applies to the DynamoDB and SQS socket settings; SDK retries can add more time.

Five horizontal bars, each shorter than the one above: client 35 s, API Gateway 30 s, Lambda 29 s, model scheduling target 25 s, socket read timeout 20 s (not included in public edition)

*Figure 2. Time settings on the synchronous path. The model target and socket read timeout do not guarantee a total call deadline.*

**How to think.**

1. Start from the limit you cannot change (here 30 seconds at API Gateway) and work inward.
2. Leave a margin at each step for the work the caller does after the call returns: writing the log line, building the response.
3. Ask what happens to work that is still running when the caller gives up. If the answer is "it charges money and nobody sees the result", shorten the inner limit.
4. If the work cannot fit, do not stretch the limit. Move the work off the synchronous path (section 7).

**Common mistake: raising only the function's timeout.** The last lines of the item above show the check failing when the function's timeout is 60 seconds: API Gateway gives up at 30, the function runs on for up to 30 more, and the client has already received an error. On a real function, running out of time looks like this in the log. {{src:lambda-timeout-error}} quotes the message: "Task timed out after 3.00 seconds". Read it as: the number is the function's timeout setting, not the time your code needed.

<details><summary>Check yourself: a client library retries after 10 seconds without an answer. What goes wrong?</summary>

A healthy model call can still be running at 10 seconds, so the client abandons it and sends again. Now two invocations do the same work and both call the model: double cost, and the second answer may differ from the first. Two repairs, used together: make the client wait longer than the service's own limit (35 seconds here), and make the request safe to repeat with an idempotency key (section 4.3).

</details>

> **Mental model.** A request path is a relay. At each hand-over ask: who hands to whom, how the receiver knows the runner, what is left on the track afterwards, how the hand-over can be dropped, and what the lap costs. And every runner must wait longer than the next one runs.

## 2 The function: AWS Lambda

**Reminder.** A Lambda function is code that AWS runs for you when an event arrives; you configure memory and a time limit, and you pay per request and per unit of memory-time. The AWS lesson, sections 6.2 and 6.3 (not included in public edition), creates one in the mock. This section goes further: how the function is called, what is reused between calls, and how to test it without AWS.

### 2.1 The handler, the event and the context

**Plain words.** The **handler** is the one Python function that Lambda calls. Lambda passes it two things. The **event** is the input: what happened. The **context** is information about this particular run: its ID and how much time is left. Whatever the handler returns is the output.

**The facts.** {{src:lambda-handler}} shows the signature `def lambda_handler(event, context):` and says that for JSON input "the Lambda runtime converts the object to a Python dictionary". When the caller waits for the result, the same page says the return value is "serialized into JSON". {{src:lambda-context}} lists what the context offers. Two are used in this lesson: `aws_request_id`, "The identifier of the invocation request", and `get_remaining_time_in_millis`, which "Returns the number of milliseconds left before the execution times out."

**Say it aloud.** "The handler is `api_handler` in the file `handlers.py` in the package `notesqa`, so the handler setting is `notesqa.handlers.api_handler`: file path with dots, then the function name."

**How to think.**

1. A handler is an ordinary function. Anything you can call, you can test. Call it with a dictionary you wrote and an object that looks like the context.
2. Ask what must run once and what must run per event. Section 2.2 is about that line.
3. Ask what the handler returns when it has too little time left to finish. A fast, clear refusal is better than being cut off mid-write.
4. Ask whether the return value can be turned into JSON. A Python `set`, a `datetime` or a `Decimal` cannot.

**Worked example and Python check.** The item below is the whole idea without any AWS: a module-level setup, a handler, a fake context, three calls, one refusal and one mistake.

{{item:handler-plain}}

Read the output line by line. Three invocations, and `init_count` is 1 in all of them: the setup at module level ran once. The fourth call refuses, because the fake context says only 120 milliseconds are left. The last line is the mistake.

**Common mistake: returning something that is not JSON.** `TypeError: Object of type set is not JSON serializable`. Read it right to left: "JSON serializable" is the requirement, `set` is the type that broke it. DynamoDB makes this mistake easy, because it hands numbers back as `Decimal`. The service converts them with a small function, `store.plain`, before returning anything. How the failure appears to a caller of a real function is described by {{src:lambda-python-exceptions}}: "When your function code or the Lambda runtime return an error, the status code in the response from Lambda is 200 OK. The presence of an error in the response is indicated by a header named `X-Amz-Function-Error`." The exact JSON shape of that error body is **(unverified)** here; no page opened for this lesson was read for it.

**The equivalent on a real account.** Invoking a deployed function by hand uses one command. {{src:cli-lambda-invoke}} lists its options: `--function-name`, `--payload`, `--cli-binary-format` and a required output file name.

```bash
# Shown, not run. Needs credentials for a real account.
aws lambda invoke --function-name notesqa-dev-api \
  --cli-binary-format raw-in-base64-out \
  --payload '{"topic": "warmup"}' out.json
```

### 2.2 Cold starts: what runs once and what runs every time

**Plain words.** Before your handler can run, Lambda has to prepare a place for it: fetch your code, start Python, and run everything at the top level of your module. That place is called an **execution environment**. Preparing it takes time, and the first request pays for the wait. That first, slower request is a **cold start**. Afterwards Lambda keeps the environment for a while and reuses it, so later requests skip the preparation.

**The facts.** {{src:lambda-lifecycle}} names the phases Init, Invoke and Shutdown, says that "the first two steps of downloading the code and setting up the environment are frequently referred to as a "cold start"", and says of that time: "You are charged for this time, and it adds latency to your overall invocation duration." The same page says what survives between invocations: "Objects declared outside of the function's handler method remain initialized, providing additional optimization when the function is invoked again." And it gives the limit: "The `Init` phase is limited to 10 seconds." The handler page gives the practice that follows: "Initialize SDK clients and database connections outside of the function handler".

**Say it aloud.** "Clients are created once per execution environment, not once per request. The first request in a new environment is a cold start and pays for the setup."

**How to think.**

1. Sort every line of setup into two piles: needed by every request (create the client, read configuration) or needed by one request (parse this body).
2. Put the first pile where it runs once. In this service that is the function `deps()`, which builds the clients on first use and keeps them in a module variable.
3. Never keep a user's data in that module variable. The next request, from a different user, lands in the same environment.
4. Measure cold starts before you spend effort on them. The log tells you (see below).

{{func:notesqa/handlers.py:deps}}

**Reading a cold start in a real log.** {{src:lambda-python-logging}} shows the line Lambda writes at the end of each invocation: "REPORT RequestId: 8f507cfc-xmpl-4697-b07a-ac58fc914c95 Duration: 15.74 ms Billed Duration: 147 ms Memory Size: 128 MB Max Memory Used: 56 MB Init Duration: 130.49 ms". Read it field by field: `Duration` is the handler's time; `Init Duration` appears only on a cold start and is the setup time; `Billed Duration` is what you pay for; `Max Memory Used` against `Memory Size` tells you whether the memory setting is too small or too generous. This service also writes `cold_start: true` in its own log line for the first request of an environment (section 10).

**Memory is also CPU.** {{src:lambda-memory}} says: "The default setting, 128 MB, is the lowest possible setting", and "Lambda allocates CPU power in proportion to the amount of memory configured." So raising memory can shorten the run. Whether that lowers the bill depends on which effect is larger; section 11 computes one case.

**Common mistake: a cache that leaks between users.** A module-level dictionary `LAST_ANSWER = {}` filled by one request is still there for the next one. Nothing raises an error; one user simply sees another's data. The rule: module level holds clients and configuration, never request data.

<details><summary>Check yourself: a function creates its boto3 client inside the handler. Is it wrong?</summary>

It works, so it is not wrong in the sense of failing. It is slower: every request pays for building the client and for a fresh network connection, where a client created once would be reused. Move the creation to module level or to a build-once function like `deps()`. Keep one exception in mind: the thing created must not hold one user's data.

</details>

### 2.3 Configuration, limits and packaging

**Plain words.** Three things about a function are not its code. Its **configuration** is the set of settings: how much memory, how long it may run, which role it uses. Its **environment variables** are named strings the code can read, used to tell the same code which table or model to use. Its **deployment package** is the file that holds the code: a `.zip` archive, or a container image.

**The facts.**

- Limits. {{src:lambda-limits}} gives: memory "128 MB to 10,240 MB, in 1-MB increments"; environment variables "4 KB, for all environment variables associated with the function, in aggregate"; request and response size "6 MB each for request and response (synchronous)"; package size "50 MB (zipped, when uploaded through the Lambda API or SDKs)" and "250 MB" unzipped.
- Environment variables. {{src:lambda-envvars}} defines one as "a pair of strings that is stored in a function's version-specific configuration", and warns: "To increase security, we recommend that you use AWS Secrets Manager instead of environment variables to store database credentials and other sensitive information like API keys or authorization tokens."
- Packaging. {{src:lambda-package}} says the handler file "and all of your function's dependencies must be installed at the root of the .zip file", and that "The Lambda Python runtimes include the AWS SDK for Python (Boto3) and its dependencies."
- Runtime. {{src:lambda-runtimes}} lists `python3.13` among the supported runtimes, on Amazon Linux 2023.

**Say it aloud.** "The table name and the model ID are environment variables, so the same zip file runs in dev and in prod. No secret is in an environment variable. This service has no secret at all: it reaches DynamoDB and Bedrock with its role."

**How to think.**

1. What differs between environments? Put exactly that in environment variables: names of resources, the model ID, limits.
2. Is any value a secret? If yes, it does not go in an environment variable, in Terraform state or in Git. It goes in a secrets service, and the function is given permission to read it.
3. What does the package need that the runtime does not already have? This service imports only the standard library and boto3, so the package is just its own folder.
4. Where does the handler setting point? `file.function`, with dots for folders.

**Worked example and Python check.** The item builds the zip in memory, compares it with the limits, counts the environment variable bytes, creates the function in moto and reads its configuration back.

{{item:package-and-configure}}

**The same thing in Terraform (not planned or applied).** Section 8 reads this block argument by argument:

{{file:terraform/lambda.tf}}

**The equivalent on a real account.** Changing settings of a deployed function uses one command; {{src:cli-lambda-config}} lists `--function-name`, `--timeout`, `--memory-size` and `--environment`.

```bash
# Shown, not run.
aws lambda update-function-configuration --function-name notesqa-dev-api --timeout 29 --memory-size 512
```

**On a real account.** moto stores the zip and the settings and never runs the code. A real `create_function` with a role that Lambda cannot assume fails; moto accepts any role. A real function also takes a moment to become active after creation.

**What this costs.** Lambda bills per request and per GB-second of configured memory multiplied by run time. The dated example prices and the arithmetic are in section 11. A function that is never invoked costs nothing for compute; its log group can still hold stored data.

**How to undo it.** Delete the function. {{src:lambda-getting-started}} lists the rest as separate clean-up steps: "You can also delete the log group that stores the function's logs, and the execution role that the console created." That deleting a function leaves its log group in place is the usual reading of that sentence, and is **(unverified)** as a direct statement. Section 13 deletes all three and proves it.

**Common mistake: a secret in an environment variable.** Nothing fails, which is the problem. Anyone who can read the function's configuration can read the value, and it is copied into Terraform state. The repair is the documentation's own advice above.

<details><summary>Check yourself: the handler setting is `handlers.api_handler` and the zip contains `notesqa/handlers.py`. What happens on the first invocation?</summary>

Lambda looks for a file `handlers.py` at the root of the zip and does not find one, so the import fails and every invocation errors before your code runs. The setting must name the path inside the zip: `notesqa.handlers.api_handler`. The general rule: the handler setting is read against the root of the package.

</details>

> **Mental model.** A function is three things you can change separately: code (the zip), configuration (memory, timeout, role) and environment (names of the things it talks to). Top-level code runs once per environment; the handler runs once per event.

## 3 An API in front of the function

### 3.1 Three ways to give a function a URL

**Plain words.** A function has no web address of its own. Something must accept an HTTPS request from the internet, decide whether to let it in, turn it into an event, call the function, and turn the result back into an HTTP response. AWS offers three ways to get that, and they differ in how much they do before your code runs.

**The three.**

1. **API Gateway HTTP API.** A managed front door with routes, token checking and throttling. {{src:apigw-http-vs-rest}} says: "REST APIs support more features than HTTP APIs, while HTTP APIs are designed with minimal features so that they can be offered at a lower price."
2. **API Gateway REST API.** The older, larger product. The feature table on the same page gives REST APIs, and not HTTP APIs, these features: API keys, per-client rate limiting, request validation, AWS WAF, caching. Both products support JWT authorizers and IAM authorization.
3. **Lambda function URL.** {{src:lambda-urls}} defines it: "A function URL is a dedicated HTTP(S) endpoint for your Lambda Event Function." It has two authentication settings; with `NONE`, {{src:lambda-urls-auth}} says, "Lambda doesn't use IAM to authenticate requests to your function URL". The event it sends has the same shape as an HTTP API's: {{src:lambda-urls-invocation}} says "The request and response event formats follow the same schema as the Amazon API Gateway payload format version 2.0."

**Say it aloud.** "We use an HTTP API because we need a JWT check before the function runs and route-level throttling, and we do not need API keys, request validation at the gateway or a web application firewall. If we needed those, we would pay more for a REST API."

**How to think.** Ask, in order:

1. Who are the callers? People with tokens from a login service: HTTP API or REST API with a JWT authorizer. Other AWS workloads with IAM roles: any of the three with IAM authorization. Anyone on the internet: think again.
2. Must the bad requests be stopped before my code runs? If the gateway rejects them, I do not pay for a function invocation.
3. Do I need something only REST APIs have (the list above)?
4. What is the longest response time? Behind an HTTP API it is 30 seconds (section 1.2).

| Need | HTTP API | REST API | Function URL |
|---|---|---|---|
| JWT check before the code runs | yes | yes | no (`AWS_IAM` or `NONE` only) |
| Per-client rate limits, API keys, request validation | no | yes | no |
| Lowest price per request of the two gateways | yes | no | no gateway charge |
| Event format | 2.0 | 1.0 | 2.0 |

*The first three rows restate the comparison page cited above; "no gateway charge" for a function URL is **(my estimate)** from the fact that no API Gateway is involved.*

**Common mistake: a function URL with `AuthType NONE` for a model-backed service.** It works at once, which is why people do it. It also lets anyone on the internet spend your model budget. The documentation's own words for that setting are "public, unauthenticated access".

**What this costs.** An HTTP API bills per request received. The dated example price is in section 11.

**How to undo it.** Delete the API; its routes, integrations and stages go with it. Then remove the permission that let API Gateway invoke the function (section 13).

### 3.2 The event, field by field

**Plain words.** API Gateway turns the HTTP request into a dictionary and hands it to your function. The layout of that dictionary is called the **payload format**. Version 2.0 is the one HTTP APIs use by default in the console; if you create the integration with code, you must say which one you want. {{src:apigw-lambda-integration}} says: "If you create a Lambda integration by using the AWS CLI, CloudFormation, or an SDK, you must specify a `payloadFormatVersion`."

**The fields this service reads** (the same page lists all of them):

| Field | What it holds | Used for |
|---|---|---|
| `version` | `"2.0"` | refusing other formats |
| `routeKey` | method and path pattern, for example `POST /ask` | choosing the code to run |
| `headers` | a dictionary; "All headernames are lowercased." | `idempotency-key` |
| `requestContext.requestId` | an ID API Gateway gives this request | every log line and the response |
| `requestContext.http.method`, `.path` | the method and the real path | logging |
| `requestContext.authorizer.jwt.claims` | the claims of the token, after API Gateway checked it | the caller's user ID (`sub`) |
| `pathParameters` | values of `{name}` parts of the route | `job_id` |
| `body` | the request body as a string | the question or the note |
| `isBase64Encoded` | `true` if `body` is base64 | decoding before parsing |

**Say it aloud.** "The user ID comes from `requestContext.authorizer.jwt.claims.sub`, which API Gateway filled in after verifying the token. It never comes from the request body, because the caller writes the body."

**How to think.**

1. Which fields did AWS fill in, and which did the caller? `requestContext` comes from AWS. `headers` and `body` come from the caller and are untrusted input.
2. What is the smallest set of fields my code needs? Parse those into one small object and pass that on. The rest of the code never sees the raw event.
3. What does a response look like? A dictionary with `statusCode`, `headers` and `body` (a string). If you return something without `statusCode`, the same page says API Gateway assumes "`statusCode` is `200`" and "`body` is the function's response", which hides mistakes. Always return the full shape.

{{func:notesqa/httpapi.py:parse_event}}

**Worked example and Python check.** The item builds a 2.0 event by hand with `make_event`, prints it, parses it, and then shows what each kind of bad request becomes.

{{item:api-event}}

### 3.3 Status codes, error shapes and validation

**Plain words.** A **status code** is the three-digit number at the start of an HTTP response that says how it went. Codes that start with 2 mean success, with 4 mean the caller did something wrong, with 5 mean the service failed. An **error shape** is the fixed layout of the body you send with a failure, so that a client program can read every failure the same way. **Validation** is checking the input before doing any work with it.

**This service's contract.**

| Code | When | Body |
|---|---|---|
| 200 | an answer, a list, a job's status | the result |
| 201 | a note was stored | `{"note_id": ..., "created": ...}` |
| 202 | a job was accepted for later | `{"job_id": ..., "status_url": ...}` |
| 400 | the body is missing, is not JSON, or a field is wrong | `{"error": {"code", "message"}, "request_id"}` |
| 401 | no verified identity reached the function | the same shape |
| 404 | no such route or job | the same shape |
| 500 | anything unexpected | the same shape, with the message `internal error` and nothing else |

Two more codes come from API Gateway itself, before your function runs: 401 when the token check fails ({{src:apigw-jwt-troubleshoot}} shows the body `{"message":"Unauthorized"}` for an invalid audience; that a request with no token at all gets the same code is **(unverified)** here), and 429 when a throttle is reached ({{src:apigw-throttling}}: "Clients may receive `429 Too Many Requests` error responses at this point.").

**Say it aloud.** "Four-hundreds are the caller's to fix and say exactly what is wrong. Five-hundreds are ours to fix and say nothing about our internals; the detail goes to the log under the request ID."

**How to think.**

1. Validate at the edge: type, presence, length. This service limits a question to 1,000 characters and a note to 8,000, because every character becomes model input that costs money.
2. Give each failure a stable `code` a program can test, and a `message` a person can read.
3. Never put an exception's text in a 500 response. It can contain table names, keys or another user's data.
4. Return the request ID in every response, so a user's report can be matched to a log line.

**Where validation happens.** An HTTP API does not validate request bodies for you; the comparison table in section 3.1 lists request validation as a REST API feature. For REST APIs, {{src:apigw-validation}} says: "When the validation fails, API Gateway immediately fails the request, returns a 400 error response to the caller, and publishes the validation results in CloudWatch Logs." Behind an HTTP API your function does it, as `require_text` does here:

{{func:notesqa/httpapi.py:require_text}}

**The handler that ties it together.** Read it top to bottom: build the dependencies, parse, check identity, find the route, run it; turn a known error into its response; turn any other exception into a bare 500; write one log line whatever happened.

{{func:notesqa/handlers.py:api_handler}}

**Common mistake: trusting a user ID in the body.** A request body `{"user_id": "user-bo", "question": "..."}` from a caller logged in as `user-ada`. If the code reads `user_id` from the body, one user reads another's notes. There is no error message; the request succeeds. The defence is structural: `Request.user_id` is filled only from the verified claims, and no route reads a user ID from anywhere else. Section 5.3 shows the test.

**The Terraform for the API (not planned or applied).**

{{file:terraform/api.tf}}

Three lines matter most. `payload_format_version = "2.0"`: {{src:tf-apigw-integration}} gives the default as `1.0`, which this code would refuse. (The same page says `integration_method` "Must be specified if `integration_type` is not `MOCK`", so the block sets it to `POST`, as the page's own Lambda example does.) `authorization_type = "JWT"` on every route: {{src:tf-apigw-route}} gives the default as `NONE`, an open door. `name = "$default"` with `auto_deploy = true` on the stage: {{src:tf-apigw-stage}} gives `auto_deploy` a default of `false`, in which case changes are not released until you deploy them. The route keys are the five routes of this service; {{src:apigw-routes}} defines a route as "an HTTP method and a resource path". The authorizer block and its two settings are described by {{src:tf-apigw-authorizer}}, the API resource by {{src:tf-apigw-api}}, and the permission that lets API Gateway invoke the function by {{src:tf-lambda-permission}}.

**On a real account.** Here the event is built by hand, so a mistake in the hand-built event would hide a mistake in the parser. Two things reduce that risk: the field names are copied from the documentation page cited above, and the first deployment to a dev account should log one real event (with the token removed) and compare.

<details><summary>Check yourself: a client sends the header `Idempotency-Key: k-001`. Under which name does the handler find it, and why?</summary>

Under `idempotency-key`, all lower case. API Gateway lowercases header names in format 2.0 ("All headernames are lowercased."), so code that looks up `Idempotency-Key` finds nothing and quietly treats every request as new. `parse_event` lowercases the names again itself, so the hand-built events in tests behave the same way as real ones.

</details>

> **Mental model.** The gateway is a doorman: it checks the ticket and counts the crowd. Your handler is the desk behind the door: it trusts the stamp the doorman put on the ticket, and nothing the visitor wrote on it.

## 4 State: where the data lives

**Plain words.** A function forgets everything when it ends. Anything that must still exist for the next request is **state**, and state lives in a storage service. This section designs the storage for three kinds of thing: notes, saved answers and jobs.

### 4.1 Design a DynamoDB table from its access patterns

**Reminder.** DynamoDB stores **items** (a set of named values) in a **table**, and finds an item by its **key**. The AWS lesson, section 8 (not included in public edition), creates a table and reads and writes single items. This section goes further: how to choose the key.

**Plain words.** In a spreadsheet you can sort and search by any column later. In DynamoDB you cannot, cheaply. The table can find things quickly only by the key you chose when you created it. So you design backwards. First write down every question the application will ask the table. Each one is an **access pattern**. Then choose a key that answers those questions. {{src:ddb-nosql-design}} says it plainly: "you shouldn't start designing your schema for DynamoDB until you know the questions it will need to answer."

**The two parts of the key.** The **partition key** (written `pk` here) decides which group an item belongs to. The **sort key** (`sk`) orders the items inside the group. {{src:ddb-core}} says: "All items with the same partition key value are stored together, in sorted order by sort key value."

**The two ways to read many items.**

- **Query**: name one partition key exactly, and optionally a range of sort keys. {{src:ddb-key-conditions}} says: "You must specify the partition key name and value as an equality condition", and "Query results are always sorted by the sort key value."
- **Scan**: read the whole table and throw away what you did not want. {{src:ddb-scan}} says: "A Scan operation in Amazon DynamoDB reads every item in a table or a secondary index." The advice in {{src:ddb-query-scan}} follows: "design your tables and indexes so that your applications can use Query instead of Scan."

**Say it aloud.** "Partition key is the user. Sort key starts with the kind of item, then a timestamp, so one Query with `begins_with` returns one user's notes in time order, and nobody else's."

**How to think.**

1. List the access patterns as sentences: "list a user's notes, newest first".
2. For each one, name the single thing you always know when you ask. Here it is always the user. That is the partition key.
3. Within a user, what order or filter do you need? Kind of item, then time. Build the sort key from those parts, most general first: `NOTE#2026-12-07T08:20:00Z#<id>`.
4. Check every pattern against the key: is it one GetItem (full key known) or one Query (partition key plus a sort key prefix)? If a pattern needs a Scan, the design is not finished.
5. Ask whether many requests will hit one partition key at once. {{src:ddb-partition-key}} recommends "uniform activity across all partition keys". One user's notes are a small, quiet group, so the user is a good partition key. "Everything in one partition" would not be.

A table of nine items: an answer item, a job item, six note items for user-ada in time order with the three December notes darker, and one note of user-bo. A bracket marks the six notes a Query returns (not included in public edition)

*Figure 3. One table, three kinds of item. The prefix of the sort key says which kind.*

**Worked example and Python check.** The item prints the access patterns, loads 6 notes for one user and 200 notes for 20 other users, and then asks the same question two ways.

{{item:dynamodb-design}}

Read the middle of the output. Query and Scan return the same 6 notes. Query read 6 items to do it. Scan read 206. On a real table you pay for what is read, not for what is returned: {{src:ddb-query}} says "a Query consumes the same amount of read capacity, regardless of whether a filter expression is present", and the same holds for the filter this Scan uses. With a million notes in the table, the Query still reads 6.

**The equivalent on a real account.** {{src:cli-ddb-query}} lists the options used below.

```bash
# Shown, not run.
aws dynamodb query --table-name notesqa-dev \
  --key-condition-expression "pk = :u AND begins_with(sk, :p)" \
  --expression-attribute-values '{":u": {"S": "USER#user-ada"}, ":p": {"S": "NOTE#"}}' \
  --no-scan-index-forward --return-consumed-capacity TOTAL
```

**Limits that shape the design.** {{src:ddb-constraints}} gives the maximum item size as 400 KB, which is why a note is limited to 8,000 characters and long documents go to S3 (section 4.4). One Query returns at most 1 MB per call (the Query page cited above), which is why `query_notes` follows `LastEvaluatedKey` until there is no more. Reads are eventually consistent unless you ask otherwise: {{src:ddb-consistency}} says "Eventually consistent is the default read consistent model for all read operations."

**Common mistake: a filter that looks like a query.** `table.scan(FilterExpression=Attr("pk").eq("USER#user-ada"))` returns the right items, so tests pass. It reads the whole table every time, and the bill and the latency grow with everybody's data. There is no error message. The signal is in the numbers: `ScannedCount` far above `Count`, exactly the 206 against 6 above.

**What this costs.** With on-demand billing you pay per read and per write. {{src:ddb-on-demand}} defines the units: one read request unit is one strongly consistent read of an item up to 4 KB, and one write request unit is one write of an item up to 1 KB. Storage is charged per GB-month. Dated example prices are in section 11.

**How to undo it.** Delete the table. {{src:ddb-tables}} warns: "Deleting a table is an unrecoverable operation", and says deletion protection is off by default. The Terraform in section 8 switches protection on for prod.

<details><summary>Check yourself: a new requirement arrives, "show all notes that mention the word warmup, across all users". Does the key support it?</summary>

No. The pattern has no user, so there is no partition key to name, and only a Scan can answer it. Three honest options: (1) decide the product does not need it; (2) add a second index whose partition key is the word, and pay to maintain it on every write; (3) send that question to a search service or a relational database built for it (section 4.5). Choosing between them is a design decision, made before the table grows.

</details>

### 4.2 Conditional writes

**Plain words.** A **conditional write** is a write with an "only if" attached. DynamoDB checks the condition and performs the write as one step, so two writers cannot both pass the check. {{src:ddb-items}} says: "A conditional write succeeds only if the item attributes meet one or more expected conditions. Otherwise, it returns an error."

**Say it aloud.** "Put this item only if no item with this key exists. If one exists, the write fails with a conditional check failure, and I treat that failure as the answer 'somebody was first'."

**How to think.**

1. Is there a moment where two requests could both decide "nothing is there yet" and both write? Then "read, then write" is a bug, however fast it is.
2. Move the decision into the write: `attribute_not_exists(pk)` for "create once", `#s <> :done` for "finish once".
3. Decide what the loser does. Usually it reads what the winner wrote and returns that.

{{func:notesqa/store.py:put_answer_once}}

The output above shows it: the first store returns `True`, the second `False`, and what is stored is the first answer. The raw error is printed too. Read it in three parts: `ConditionalCheckFailedException` is the code your program tests; `PutItem` is the operation; "The conditional request failed" is the message, and {{src:ddb-conditions}} shows the same message for the same condition.

**The equivalent on a real account.** {{src:cli-ddb-put}} lists `--condition-expression`.

```bash
# Shown, not run.
aws dynamodb put-item --table-name notesqa-dev \
  --item '{"pk": {"S": "USER#user-ada"}, "sk": {"S": "ANSWER#k-001"}}' \
  --condition-expression "attribute_not_exists(pk)"
```

**Common mistake: catching every error as "already exists".** A bare `except ClientError: return False` also swallows throttling and access-denied errors, and reports them as "somebody was first". The function above tests the error code and raises everything else again.

### 4.3 Idempotency keys

**Plain words.** An operation is **idempotent** if doing it twice leaves the same result as doing it once. Reading is idempotent. "Add one to a counter" is not. Networks lose answers, so clients send requests again, and a service that is not idempotent then does the work twice. An **idempotency key** is a unique string the client makes up for one logical request and sends with every retry of it. The service remembers, under that key, what it answered the first time, and returns the same answer again.

**The facts.** {{src:lambda-best-practices}} gives the instruction: "Write idempotent code. Writing idempotent code for your functions ensures that duplicate events are handled the same way." The same DynamoDB page as above adds: "Conditional writes can be idempotent if the conditional check is on the same attribute that is being updated." A ready-made implementation exists: {{src:powertools-idempotency}} describes a utility that "allows you to retry operations within a time window with the same input, producing the same output". This lesson writes the mechanism by hand so that you can see it.

**Say it aloud.** "The client sends an `Idempotency-Key` header. The first request does the work and stores the answer under the user and that key. A retry with the same key gets the stored answer and the model is not called again."

**How to think.**

1. Which operations cost money or change state when repeated? Here `POST /ask` (a model call) and `POST /jobs` (a queued job).
2. Who chooses the key? The client, once per logical request, before the first attempt.
3. What is the key's scope? The user plus the key, so two users cannot collide.
4. How long is the answer remembered? Long enough for retries, not for ever. Here 24 hours, removed by DynamoDB's time-to-live feature. {{src:ddb-ttl}} says expired items are deleted "typically within a few days after their expiration" and "without consuming write throughput", so code that needs exact expiry must also check the timestamp itself.
5. What is not stored? A degraded answer (section 5.2). A retry should get another chance at a real one.

{{func:notesqa/handlers.py:post_ask}}

Section 5.3 runs this route twice with the same key and shows the model being called once.

**Common mistake: an idempotency key made from the clock on the server.** A key must be the same on every retry of one request, so it must come from the client. A key generated per arrival is different every time and protects nothing.

<details><summary>Check yourself: two retries with the same key arrive at the same instant, before either has stored an answer. What happens?</summary>

Both find nothing stored, both call the model, and both try to store. The conditional write lets exactly one store its answer; the other gets `False`. Each caller receives the answer its own request computed, so the two answers can differ, and the model was called twice. This design accepts that rare double cost. To prevent simultaneous callers from starting the same work, write an "in progress" marker with a conditional write *before* calling the model and make the loser wait; the Powertools utility follows that pattern. Recovery after a crash still needs care: an expired marker cannot tell you whether a paid call finished before the crash (section 7.1).

</details>

### 4.4 Object keys in S3 for uploaded documents

**Reminder.** S3 stores **objects** (files) in **buckets**, each under a **key** (its name). The AWS lesson, section 5 (not included in public edition), covers buckets, versions and protection. This unit goes further in one direction: how to name the objects.

**Plain words.** A note is short and lives in the table. A document is long and lives in S3, with only its key recorded elsewhere. S3 has no folders. {{src:s3-keys}} says: "The Amazon S3 data model is a flat structure". A key that contains slashes only looks like a path. What S3 can do is list all keys that start with a given text, a **prefix**. So the design question is the same as for the sort key: which prefixes will I need to list?

**Say it aloud.** "Keys start with `users/`, then the user ID, then `documents/`, year and month, then a timestamp and a cleaned file name. Listing one user's documents for one month is one prefix listing."

**How to think.**

1. What will be listed together? One user's documents; one user's documents for a month. Put those first in the key, most general first.
2. What will permissions need? A policy can allow `users/<id>/*` only if the user ID is a whole path segment near the start.
3. What must never be in a key? Anything the uploader typed, unchanged. File names contain spaces, accents and slashes. Clean the name and keep the original elsewhere.
4. Can two uploads collide? A timestamp reduces collisions but does not guarantee distinct keys. This helper produces the same key for the same user, timestamp and cleaned name. Cleaning can also merge names: `Report A.txt` and `report-a.txt`. Use a unique upload ID and a conditional object write if overwriting must be rejected; this small example does neither.

{{func:notesqa/store.py:document_key}}

{{item:s3-documents}}

**Common mistake: non-ASCII text in object metadata.** The second-to-last line of the output is a real error, raised by the SDK before any request is sent: `ParamValidationError - Non ascii characters found in S3 metadata for key "original-name", value: "résumé.txt".` Read it: the *metadata key* `original-name` is fine; its *value* contains characters outside ASCII. The repair is in `put_document`: percent-encode the original name (the line above the error shows `Attention%20Notes%20%28v2%29.txt`) and decode it when reading.

**The equivalent on a real account.** {{src:cli-s3api-put}} lists `--bucket`, `--key`, `--body` and `--metadata`.

```bash
# Shown, not run.
aws s3api put-object --bucket notesqa-dev-documents-123456789012 \
  --key users/user-ada/documents/2026/12/20261205T203000Z_lambda-cold-starts.txt \
  --body lambda-cold-starts.txt --metadata original-name=lambda%20cold%20starts.txt
```

**On a real account.** Bucket names are global, so `notesqa-dev-documents-<account id>` includes the account ID to avoid collisions. After a successful write, S3 returns the new object to every later read: {{src:s3-welcome}} describes "strong read-after-write consistency for PUT and DELETE requests".

**What this costs.** Storage per GB-month plus a small charge per request; the dated example price for storage is in section 11.

**How to undo it.** Empty the bucket, then delete it. {{src:s3-delete-bucket}} says: "Before you can delete a general purpose bucket, you must empty it." With versioning on, emptying means deleting every version and every delete marker (section 13 does it).

### 4.5 When a relational database is the better choice

**Plain words.** A **relational database** stores rows in tables with fixed columns, and lets you ask new questions later with SQL, joining tables together. DynamoDB is fast and cheap for the questions you planned and poor at the ones you did not. Choose by the questions.

| If your application needs | Lean towards | Why |
|---|---|---|
| A few known lookups by key, at any scale, with no idle cost | DynamoDB | the key design answers them in one call |
| Questions nobody has thought of yet, reports, joins across kinds of data | a relational database | {{src:ddb-sql}} lists "Ad hoc queries; data warehousing; OLAP" as what relational systems are best at |
| Several rows that must change together under rules (foreign keys, uniqueness across columns) | a relational database | the database enforces the rules |
| Data whose shape differs from item to item | DynamoDB | the same page calls DynamoDB "schemaless" |

AWS's managed relational service is Amazon RDS. {{src:rds-welcome}} defines it: "Amazon Relational Database Service (Amazon RDS) is a web service that makes it easier to set up, operate, and scale a relational database in the AWS Cloud." One of its variants can stop charging for compute when idle: {{src:aurora-pause}} describes a database that can "scale down to zero ACUs and automatically pause".

**For this service** the questions are fixed and all start with one user, so DynamoDB fits. If the product later needs "which notes were most useful across all users this month", that is an ad hoc question: export the data to a store built for analysis and leave the request path alone.

> **Mental model.** In DynamoDB the key is the query. Write the questions first, build the key from the parts you always know, and let a condition on the write, not a read before it, decide who was first.

## 5 The model call

**Reminder.** Amazon Bedrock runs language models behind an API. The enterprise lesson, section 5.14 (not included in public edition), shows the IAM permissions for it, and the Bedrock lesson (not included in public edition) takes the service apart. Here the model is the slowest, least predictable and most expensive hop of the request path, and the section is about living with that.

**What to reread in the Bedrock lesson, step by step.** For the request and response that 5.2 builds and reads: its sections 2.1 to 2.6 (messages, the system prompt, `inferenceConfig`, `stopReason`, errors). For tokens and `maxTokens`: section 3. For the model ID and the inference profile: sections 5.1 and 5.2. For quotas, the reservation rule and retries: sections 5.4 to 5.7. For what a call costs: section 6. For retrieval with embeddings, the next step after 5.1: section 8. For latency and cost budgets: section 11.4.

### 5.1 Retrieval in plain Python

**Plain words.** The model has never seen your notes. To answer from them, the service must put the right notes into the request. Choosing which notes is called **retrieval**. The simplest method that works on a few hundred short notes: count the words that the question and a note share, give more weight to rare words, and prefer notes where the shared words make up a large part of the note. That method has a name, **TF-IDF with cosine similarity**, and it needs no service and no model.

**The three steps, in words.**

1. **Term frequency (TF):** how often a word appears in one text.
2. **Inverse document frequency (IDF):** a weight that is large for words found in few notes and small for words found in most. `ln` means the **natural logarithm**: the power to which the number e must be raised to give its input. Python writes it as `math.log`. See Exponents and logarithms (not included in public edition) for the base e and its inverse. The printed example below evaluates `ln(7 / 2) ≈ 1.2528` and then adds 1 to get an IDF of about 2.2528, rounded to four decimal places. This code uses `ln((N + 1) / (df + 1)) + 1`, where `N` is the number of notes and `df` is the number of notes that contain the word.
3. **Cosine similarity:** treat each text as a list of numbers (one weight per word), and measure how closely two lists point in the same direction, from 0 (no shared words) to 1 (the same mix of words).

**The arithmetic.** Each coordinate is a word's count (TF) times its IDF. The **dot product** adds the products of matching coordinates. The **vector length** takes the square root of the sum of every squared coordinate, including words that are not shared. Cosine divides the dot product by the product of the two vector lengths.

**Say it aloud.** "For each note, the score is the cosine between the question's weighted word vector and the note's. We keep the two best notes above a small threshold, and none if nothing scores above it."

**How to think.**

1. How many notes are in the prompt? Every note costs input tokens on every request (section 11). Two is a start.
2. What if nothing matches? Send no notes and tell the model to say so. Padding the prompt with unrelated notes invites a made-up answer.
3. Whose notes? Only the caller's. Retrieval runs on what one Query for one user returned.
4. When does this method stop being enough? When users phrase questions in words their notes do not contain. Then you need embeddings and a vector index; the Bedrock lesson, section 8 (not included in public edition), covers them.

{{func:notesqa/retrieve.py:rank}}

{{item:retrieval}}

Read the expanded arithmetic for "Learning rate warmup". The item prints the counts, weights, products and squared weights before dividing. With the displayed values rounded to four decimal places, the final calculation is `35.5246 / (6.1365 × 11.0402) ≈ 0.5244`. The code calculates with unrounded values. Every other note shares no word with the question and scores 0. The last line shows the threshold doing its work: an unrelated question keeps nothing.

**Common mistake: no threshold.** Without `min_score`, `top_k=2` always returns two notes, even at score 0, and the model is handed two irrelevant texts as "the notes". The answer then sounds confident and is unfounded. There is no error. The symptom is in the response: sources with a score near zero.

### 5.2 One call to Converse, with a time limit, retries and a fallback

**Plain words.** The service sends the model three things: an instruction that stays the same (the **system prompt**), the notes and the question (the **message**), and limits (the most tokens it may write). A **token** is a piece of text, roughly a short word; models read and write in tokens and bill by them. The API operation is called **Converse**. {{src:bedrock-conversation}} says "the Converse API provides a consistent API that works with all Amazon Bedrock models that support messages".

**What comes back.** {{src:bedrock-converse}} documents the response: the output message, a `stopReason`, a `usage` block with `inputTokens` and `outputTokens`, and `metrics.latencyMs`. The stop reason says why the model stopped; the values include `end_turn` (it finished) and `max_tokens` (it hit your limit and the answer is cut off). The same page lists the errors and their HTTP codes: `ThrottlingException` 429, `ModelTimeoutException` 408, `ServiceUnavailableException` 503, `ValidationException` 400, `AccessDeniedException` 403.

**Four defences, in plain words.**

1. **Short socket waits.** The SDK's defaults are too generous for a request path: {{src:botocore-config}} gives 60 seconds for both `connect_timeout` and `read_timeout`. Sixty seconds is twice the whole budget of section 1.2. The client here uses 2 and 20. Their sum, 22 seconds, is a scheduling estimate, not a total deadline (section 1.2).
2. **Retries, for errors that may pass.** A **retry** is trying again after a failure. Some failures are worth it (throttled, timed out, unavailable); some are not (bad request, access denied). Waiting between tries is **backoff**; making the wait random is **jitter**, so that independent clients are less likely to retry at the same instant. {{src:bedrock-errors}} recommends retries with exponential backoff and random jitter for throttling.
3. **One retry layer, not two.** boto3 retries by itself: {{src:boto3-retries}} gives the standard mode "A default value of 3 for maximum attempts (including the initial request)". If your code also tries 3 times, that is up to 9 calls. This client sets the SDK to one attempt (`total_max_attempts: 1`) and does the retrying itself, where it can see the remaining time.
4. **A fallback and a degraded answer.** A **fallback** is a second model tried when the first keeps failing. A **degraded answer** is a lesser but honest reply when no model answers: here, the best matching note, quoted, with a flag `degraded: true`.

**Say it aloud.** "Up to three attempts on the primary model with full-jitter backoff, then one on the fallback, using a twenty-five-second scheduling target: an attempt starts only if its twenty-two-second estimate still fits. If attempts fail while the function still has time, we return the closest note and mark the answer as degraded. A call that runs past the estimate can reach the Lambda timeout instead. A validation or access error is raised at once, because retrying cannot fix it."

**How to think.**

1. Before each attempt: would its estimated duration still fit? Two clocks must agree: the 25-second model budget, and the function's own remaining time minus 3 seconds kept back for the log line and the response. If either says no, stop and degrade. The function `fits` below is that check.
2. For each error: can waiting fix it? Decide by error code, from a written list.
3. What does the user get when everything fails? Decide it now, not during an incident.
4. What must be recorded? Which model answered, how many attempts, which errors, tokens in and out, the stop reason. Section 10 logs them on the API path and the worker path whenever `answer` returns a model result, including a degraded result. A raised non-retryable error has only an error code; a process timeout can prevent logging altogether.

{{func:notesqa/model.py:fits}}

{{func:notesqa/model.py:answer}}

**Worked example and Python check.** The model is played by botocore's Stubber, which the lesson scripts with a list: a response, or the name of an error. The item prints the request, then runs six situations. The waits are not real waits; a fake clock records them.

{{item:model-call}}

Read the four scenario blocks. One call and no waits when the model answers. Three calls and two waits (0.169 and 0.303 seconds, random values below the ceilings 0.2 and 0.4) when it is throttled twice. Four calls when the primary fails three times and the fallback answers; note which model ID is reported. Four calls and `degraded=True` when everything fails. Then the budget at work. When the first call hangs for 20 seconds, no second attempt starts: 20 seconds spent plus the estimated 22 more would pass 25. The fake call ends at the scripted time; this does not prove a real call must end within that estimate. With 24.9 seconds left in the function the code makes no call at all, because 22 seconds for the attempt plus the 3 kept back is 25; with 1.2 seconds left, the same. Last, a `ValidationException` is raised at once.

**What the model ID names.** An **inference profile** is a name for a model together with the Regions in which Bedrock may run a request for it. The ID this service uses, `us.anthropic.claude-haiku-4-5-20251001-v1:0`, is the US profile of Claude Haiku 4.5. {{src:bedrock-haiku-card}} lists, for a request sent from us-east-1, the destinations "us-east-1 (N. Virginia), us-east-2 (Ohio), us-west-2 (Oregon)", and states: "For this model, the `bedrock-runtime` endpoint requires a geo or global inference profile ID. The bare model ID isn't supported for on-demand throughput." Remember the three Regions; section 6.1 grants exactly them.

**The fallback model ID is a placeholder.** `us.example.fallback-model-v1:0` is not a real model. On a real account, list the inference profiles your account can use and choose one; never guess an ID. {{src:bedrock-profiles}} explains what an inference profile is, and the Bedrock lesson, sections 5.1 and 5.2 (not included in public edition), shows how to list them.

**The equivalent on a real account.** {{src:cli-bedrock-converse}} lists `--model-id`, `--messages`, `--inference-config` and `--system`.

```bash
# Shown, not run. Costs money per token on a real account.
aws bedrock-runtime converse --model-id us.anthropic.claude-haiku-4-5-20251001-v1:0 \
  --system '[{"text": "Answer the question using only the notes provided."}]' \
  --messages '[{"role": "user", "content": [{"text": "Notes: ... Question: ..."}]}]' \
  --inference-config '{"maxTokens": 300, "temperature": 0}'
```

**On a real account.** Stubber checks that your request has the right parameter names and types ("validated against the service model", in the Stubber page's words) and then returns what you scripted. It does not check that the model ID exists, that your role may call it, or that your prompt fits the model's limits. Real latency is seconds, not zero, and real throttling depends on a quota: {{src:bedrock-quotas}} says "Model inference in Amazon Bedrock is controlled by quotas on token usage."

**Common mistake: treating `max_tokens` as success.** The call returns HTTP 200 and text, so nothing fails. The text simply stops mid-sentence. Always read `stopReason`; this service returns it to the caller and logs it, and section 10 finds such a request in the logs.

**What this costs.** Per input token and per output token. Section 11 shows that these two lines are almost the whole bill.

**How to undo it.** There is nothing to delete: a model call leaves no resource. What can remain is logging. {{src:bedrock-invocation-logging}} says "Model invocation logging is disabled by default"; if someone switches it on, full requests and responses are stored where it points, and that store must be part of your teardown and your privacy review.

### 5.3 The whole request, end to end

**Worked example and Python check.** Now the pieces run together: a 2.0 event goes into `api_handler`, the notes come from DynamoDB in moto, the model is the Stubber, and a response comes out. The item sends six requests.

{{item:ask-end-to-end}}

Read the six steps as a list of promises kept.

1. A 200 with the answer, the model ID, the source note with its score, the stop reason and the token usage.
2. The same idempotency key again: 200, the replay header is `true`, the body is identical, and the model was not called.
3. A different user asks the same question and gets an answer from *their* note. The only note retrieved is theirs.
4. No identity: 401, in the error shape, with the request ID.
5. An unknown route: 404.
6. An internal fault (the stub has no response left, which stands for any unexpected exception): the caller sees `internal error` and nothing else; the log has the error's type.

<details><summary>Check yourself: in step 6 the caller gets a 500. What exactly should the caller do, and what should the team do?</summary>

The caller should retry with the same idempotency key after a short wait: a 5xx means the service failed, not the request, and the key makes the retry safe. The team should take the `request_id` from the response (or from the user's report), find the one log line with that ID, read `error_code`, and fix the cause. The response gives the team nothing else on purpose.

</details>

> **Mental model.** Treat the model as a slow, costly, sometimes absent colleague. Give it a deadline, ask again only when asking again can help, have a second colleague to try, and know what you will say if neither answers.

## 6 Identity: who may do what

### 6.1 The function's own permissions: a least-privilege execution role

**Reminder.** An IAM **role** is an identity with permissions that something can take on for a while; a **policy** lists what is allowed. The AWS lesson, section 3 (not included in public edition), teaches policies and the evaluation rule. The role a Lambda function runs as is its **execution role**. {{src:lambda-execution-role}} says it "grants the function permission to access AWS services and resources", and that "the role's trust policy must specify the Lambda service principal (`lambda.amazonaws.com`) as a trusted service."

**Plain words.** **Least privilege** means giving an identity exactly the permissions its job needs and no others. The practical method: read the code, list every AWS call it makes and on which resource, and allow exactly that list.

**The list for the API function.**

| The code calls | Action | On |
|---|---|---|
| `table.query`, `get_item`, `put_item` | `dynamodb:Query`, `GetItem`, `PutItem` | this one table |
| `sqs.send_message` | `sqs:SendMessage` | this one queue |
| `bedrock.converse` | `bedrock:InvokeModel` | this one inference profile, and the model behind it only through that profile |
| writing logs | `logs:CreateLogStream`, `logs:PutLogEvents` | its own log group |

The action names and resource formats come from the Service Authorization Reference: {{src:auth-dynamodb}} for the table ARN `arn:${Partition}:dynamodb:${Region}:${Account}:table/${TableName}`, {{src:auth-sqs}} for the queue ARN, and {{src:auth-bedrock}} for the two Bedrock resource types. Why two Bedrock statements: {{src:bedrock-profile-iam}} says "When you specify an inference profile in the `Resource` field in the first statement, you must also specify the foundation model in each Region associated with it", and suggests the `bedrock:InferenceProfileArn` condition so that the model can be reached only through the profile. Hence one statement for the profile, one for the foundation model in the profile's three Regions of section 5.2, with that condition. The Converse reference cited in section 5.2 states which action Converse needs: "This operation requires permission for the `bedrock:InvokeModel` action".

**The worker is different.** It never stores a note (no `PutItem`), never queues a job (no `SendMessage`), but it updates jobs (`UpdateItem`) and consumes the queue (`ReceiveMessage`, `DeleteMessage`, `GetQueueAttributes`). So it gets its own role. Two functions, two roles.

**One statement that must say `*`.** The API function has tracing switched on (section 10.3), and {{src:lambda-xray}} lists what that needs: "Lambda needs the following permissions to send trace data to X-Ray", namely `xray:PutTraceSegments` and `xray:PutTelemetryRecords`. In {{src:auth-xray}} the resource-type column of both actions is empty: they act on no particular resource, so the only resource a policy can name for them is `*`. That is not laziness; the linter below knows the difference. Without this statement the function still runs, but its traces are refused and the trace view stays empty. The worker has no tracing and no such statement.

**Say it aloud.** "The API role allows three DynamoDB actions on one table, SendMessage on one queue, InvokeModel through one inference profile, writing to its own log group, and sending trace segments. It cannot scan, cannot delete, cannot read any other table, and cannot receive from the queue."

**How to think.**

1. Start from nothing. {{src:iam-evaluation}} says: "By default, all requests are implicitly denied", and "An explicit deny overrides an explicit allow."
2. Add one statement per kind of call, with the narrowest resource that works: an ARN, not `*`.
3. For each action you are about to add, ask: which line of code needs it? No line, no action.
4. Check the result by asking it questions: "may this role delete the table?" The answer should be Deny for everything not on the list.
5. Compare with the managed policies and notice what they give away. {{src:managed-basic-role}} shows that `AWSLambdaBasicExecutionRole` allows the three logging actions on `Resource: *`, and {{src:managed-sqs-role}} shows the SQS version allows receive and delete on every queue. They are convenient and wider than needed.

**Worked example and Python check.** The policies are built by `notesqa/policy.py`. The item prints the API role's policy, then asks 18 questions of both roles using a small evaluator, then runs a linter over the two policies and over a lazy one.

{{item:execution-role}}

Read the table by rows. `dynamodb:Scan` is Deny for both roles: the code never scans, so the role cannot. `dynamodb:Query` on the `payroll` table is Deny: same action, wrong resource. The two Bedrock rows in the middle show the condition at work: invoking the foundation model directly is denied, and through the inference profile it is allowed; the statements are the ones from the enterprise lesson, section 5.14 (not included in public edition). The `xray:PutTraceSegments` row is Allow for the API role only, the one function that is traced. The last lines show the contrast: a policy with `dynamodb:*` on `*` would let this function delete a payroll table.

**What the evaluator is and is not.** It is a short Python module that implements the documented rule for identity policies: explicit deny, then allow, then implicit deny, with `*` wildcards and three condition operators. It is a teaching model. Real evaluation also involves resource policies, permission boundaries, service control policies and session policies (AWS lesson, section 3.4 (not included in public edition)).

{{func:notesqa/policy.py:evaluate}}

**The Terraform for the roles (not planned or applied).**

{{file:terraform/iam.tf}}

**On a real account.** Check a policy with AWS's own tools before attaching it. {{src:iam-validate}} says "IAM Access Analyzer validates your policy against IAM policy grammar and AWS best practices", and {{src:iam-generate}} describes generating a policy from the calls recorded in CloudTrail. Why the Bedrock statement names a `project/*` resource as well: {{src:bedrock-converse}} says the call needs `bedrock:InvokeModel` "on both the inference target and the project. If you omit projectIdentifier or specify default, this includes permission on the default project for your account." The service never names a project, so the default project is the one that matters. Its exact ARN is **(unverified)** here, which is why the statement uses `project/*` in the account and Region, as in the enterprise lesson.

**Common mistake and its error.** The role lacks an action the code needs. The real service answers with an `AccessDeniedException` naming the role, the action and the resource; the AWS lesson, section 3.4 (not included in public edition), reads such a message word by word. The wrong repair is `"Action": "*"`. The right one is to add the single action named in the message, on the single resource named in the message.

**What this costs.** IAM roles and policies are free of charge. What a wide policy costs is paid later, by whoever cleans up after a mistake.

**How to undo it.** Delete the inline policy, then the role. The order matters; section 13 shows the error for the wrong order.

<details><summary>Check yourself: a teammate proposes one shared role for both functions, "to keep it simple". What do you answer?</summary>

The shared role would be the union: the API function could then receive and delete queue messages, and the worker could store notes and send jobs. Neither needs those, so a bug or an injected instruction in either function could do more damage. Two roles cost two more blocks of Terraform. The item's decision table is the argument: read the rows where the two columns differ.

</details>

### 6.2 The caller's identity: IAM, a JWT authorizer, or Cognito

**Plain words.** The execution role says what the *function* may do. A different question is who may call the *API*. The caller proves who they are with a **token**: a signed piece of text issued by a login service. The common format is a **JWT** (JSON Web Token): three parts separated by dots. The first two are JSON, encoded as text: a header that says how it was signed, and a payload of **claims** (statements such as "the subject is user-ada" and "this expires at 11:00"). The third part is the **signature**, which only the login service could have produced.

**What API Gateway checks.** A **JWT authorizer** is the part of an HTTP API that checks the token before your function is invoked. {{src:apigw-jwt}} lists what it validates: the key ID `kid`, the issuer `iss`, the audience `aud` or `client_id` ("API Gateway validates `client_id` only if `aud` is not present."), the times `exp`, `nbf` and `iat`, and the scopes `scope` or `scp`. It says "Currently, only RSA-based algorithms are supported", and "If any of these steps fail, API Gateway denies the API request." After a pass, the claims are handed to your function inside the event (section 3.2).

**Three ways to authenticate callers.**

| Option | The caller holds | Good for | Trade-off |
|---|---|---|---|
| IAM authorization | AWS credentials; requests are signed | other AWS workloads, internal tools | every caller needs an AWS identity. {{src:apigw-iam}}: "clients must use Signature Version 4 (SigV4) to sign their requests with AWS credentials." |
| JWT authorizer with your own identity provider | a token from a login service you already run | companies with an existing single sign-on | you operate or buy the provider |
| JWT authorizer with Amazon Cognito | a token from a Cognito user pool | apps that need sign-up and sign-in and have no provider yet | one more service to configure. {{src:cognito-user-pools}}: "An Amazon Cognito user pool is a user directory for web and mobile app authentication and authorization." and, from your app's point of view, "an OpenID Connect (OIDC) identity provider (IdP)" |

**Say it aloud.** "Every route requires a JWT from one issuer, made for one audience. API Gateway verifies the signature and the claims. The function reads the subject claim as the user ID and trusts nothing else about who is calling."

**How to think.**

1. Are the callers people or programs? People: tokens from a login service. Programs inside AWS: IAM.
2. Which **issuer** (who signed the token) and which **audience** (which application the token was made for) will you accept? Exactly one of each, written in configuration.
3. Does any route need more than "logged in"? Then require a **scope**, a named permission inside the token.
4. What does your function trust? Only what the authorizer verified and placed in `requestContext`.

**Worked example and Python check.** The item makes an example token, takes it apart, and runs the documented claim checks on eight variations. The token is *unsigned*: this is a model of the claim checks only.

{{item:caller-auth}}

Read the last two lines twice. A token whose payload was edited to say `user-bo` passes every claim check. Claims are only text. What makes them trustworthy is the signature check, and this code does not perform it. On AWS the authorizer does, against the issuer's public keys. So never copy this checker into a service as its authentication.

**Common mistake: decoding the token in the function and trusting it.** Base64-decoding a JWT is three lines of Python and feels like verification. It verifies nothing. If no authorizer is attached to the route (remember the Terraform default `NONE`), anyone can send a hand-made token and the function will believe it. The defence in this service is two layers: every route in `api.tf` has `authorization_type = "JWT"`, and a test checks it; and the function returns 401 if the verified claims are absent.

**On a real account.** A Cognito issuer has the form `https://cognito-idp.{region}.amazonaws.com/{userPoolID}` (the JWT authorizer page cited above). The issuer and audience in the lesson's `dev.tfvars` are examples; yours come from your identity provider.

**What this costs.** A JWT authorizer adds no separate line in this lesson's price file; what Cognito charges per user is not covered here.

**How to undo it.** Deleting the API deletes its authorizer. A user pool is a separate resource with real users in it; deleting it deletes their accounts.

<details><summary>Check yourself: a token is valid, unexpired, from the right issuer, and its audience is a different application of the same company. Should the request pass?</summary>

No. The audience says which application the token was issued for. Accepting tokens made for another application lets anyone who can log in to *that* application call *this* one. The item's third case shows the refusal: `aud 'some-other-client' is not one of ['example-app-client-id']`.

</details>

> **Mental model.** Two different questions, two different mechanisms. "Who is calling my API?" is answered by a signed token, checked at the door. "What may my code do?" is answered by a role, checked by every AWS service on every call.

## 7 Work that does not fit in one request

### 7.1 A queue between the API and a worker

**Reminder.** Amazon SQS holds **messages** in a **queue** until a program takes them. The AWS lesson, section 8 (not included in public edition), sends and receives one message. This section goes further: what the queue promises, what it does not, and how to write the worker so that the difference does no harm.

**Plain words.** Some work is too slow or too unreliable to finish while a user waits. Instead of doing it, the API writes down that it must be done, answers at once with a receipt, and lets a separate **worker** do it later. The place where the work is written down is a queue. The user asks for the result with the receipt.

**Four facts about the queue, each in plain words first.**

1. **Hiding, not removing.** When a worker takes a message, the queue does not delete it. It hides it from other workers for a set time, the **visibility timeout**. The worker must delete the message when the work is done. {{src:sqs-visibility}} says that if you do not delete it in time, "the message becomes visible again". {{src:sqs-quotas}} gives the numbers: "The default visibility timeout for a message is 30 seconds. The minimum is 0 seconds. The maximum is 12 hours."
2. **At least once.** So a message whose worker died comes back and is delivered again. And even without a crash, {{src:sqs-standard}} says: "Standard queues ensure at-least-once message delivery, but ... more than one copy of a message might be delivered, and messages may occasionally arrive out of order."
3. **A place for hopeless messages.** A message that fails every time would return for ever. A **dead-letter queue** (DLQ) is a second queue where the first one moves such a message after a set number of tries. {{src:sqs-dlq}} says: "The maxReceiveCount is the number of times a consumer can receive a message from a source queue before it is moved to a dead-letter queue."
4. **Waiting politely.** A worker that asks an empty queue for messages can wait at the queue for up to 20 seconds instead of asking again and again: {{src:sqs-polling}} says "The maximum long polling wait time is 20 seconds."

**Say it aloud.** "Delivery is at least once, so the worker is idempotent: it reads the job's status first and finishes the job with a conditional write. A message that fails five receives goes to the dead-letter queue, and an alarm tells us."

**How to think.**

1. What is the receipt? A job ID the caller can use to ask for the result. Here it is derived from the user and the idempotency key, so sending the same request twice creates one job. One case needs care: the job was stored, but sending the message failed, so the caller got a 500 and retries. The retry finds the job already there. If it stopped at that, no message would ever exist and the job would wait for ever. So `post_job` reads with `ConsistentRead=True` before deciding: {{src:ddb-consistency}} says a strong table read reflects prior successful writes. If the job is still `PENDING` with no attempt counted, it sends again. If the recovery read unexpectedly finds no job, it returns 503 so the caller retries with the same key; it must not acknowledge work that was never queued. A second copy of the message is harmless, for the reason in step 3.
2. What is in the message? As little as possible: the user ID and the job ID. The question itself is in the table. Messages are limited in size and can be read by anyone who can read the queue.
3. What happens when the same message arrives twice? The worker must notice and do nothing.
4. How long may one attempt take? The visibility timeout must be longer, or the message comes back while the first worker is still busy. {{src:lambda-sqs-configure}} gives the rule for Lambda: "set the source queue's visibility timeout to at least six times the configuration timeout on your function." The same page states the hard floor, which Lambda enforces when you create the mapping: "Your function's timeout must be less than or equal to the queue's visibility timeout. Lambda validates this".
5. How many tries before giving up? The same page: "We recommend setting the `maxReceiveCount` on your source queue's redrive policy to at least 5."
6. Who looks at the dead-letter queue? Somebody must. An unwatched DLQ is a place where failures go to be forgotten.

A timeline with four lanes: producer, queue, worker, table. A message is received, the work is done, the worker dies before deleting the message, the message becomes visible again after 30 seconds, is received a second time, the worker finds the job already done, and deletes the message (not included in public edition)

*Figure 4. One message, delivered twice. The second delivery changes nothing.*

{{func:notesqa/handlers.py:process_job}}

**Worked example and Python check.** The queue and its dead-letter queue are in moto, with `maxReceiveCount` set to 3 to keep the output short. Waiting 30 seconds is replaced by setting the message's visibility timeout to 0, which makes it visible again at once. The item walks through Figure 4, then shows a worker that does not check, then a message that can never be processed.

{{item:queue-at-least-once}}

Read it in three parts. First, delivery 1 does the work and "dies"; delivery 2 is the same message ID with receive count 2, and the outcome is `already-done`: the work was done once and the model was called once. Second, the naive worker does the work on both deliveries: twice the work, twice the model cost. Third, the poison message `this is not JSON` fails three receives; the fourth receive returns nothing, because the queue has moved it to the dead-letter queue.

**The Terraform for the queues (not planned or applied).** They are the last two blocks of this file:

{{file:terraform/storage.tf}}

`visibility_timeout_seconds = 6 * var.lambda_timeout_seconds` is the six-times rule as arithmetic: 174 seconds for a 29-second function. {{src:tf-sqs-queue}} gives the default as 30 and documents `redrive_policy` with `deadLetterTargetArn` and `maxReceiveCount`. The table block above them uses `billing_mode = "PAY_PER_REQUEST"` because {{src:tf-dynamodb-table}} gives the default as `PROVISIONED`; the bucket blocks are explained by {{src:tf-s3-bucket}} (`force_destroy`, default false) and {{src:tf-s3-pab}} (all four public-access settings default to false, so the file sets all four to true).

**The equivalent on a real account.** {{src:cli-sqs-receive}} lists the options, and notes that `--attribute-names` has been discontinued in favour of `--message-system-attribute-names`. {{src:cli-sqs-move}} describes the command that moves messages from a dead-letter queue back to their source queue after you have fixed the cause.

```bash
# Shown, not run.
aws sqs receive-message --queue-url "$QUEUE_URL" --max-number-of-messages 10 \
  --wait-time-seconds 20 --message-system-attribute-names ApproximateReceiveCount
aws sqs start-message-move-task --source-arn "$DLQ_ARN" --destination-arn "$QUEUE_ARN"
```

**On a real account.** moto delivers each message exactly as scripted. A real standard queue can deliver a duplicate with no crash at all, and out of order. Whether a dead-letter queue must be of the same type as its source queue is **(unverified)** here; the page read for this lesson states only that it must be in the same account and Region.

**Common mistake: a visibility timeout shorter than the work.** The work takes 40 seconds; the timeout is the default 30. At second 30 the message becomes visible and a second worker starts the same job while the first is still running. Nothing errors. The symptom is a receive count above 1 on messages that never failed, and doubled model cost. Idempotency limits the damage; the six-times rule prevents it.

**What this costs.** Per request to the queue: each send, receive and delete is one. {{src:sqs-pricing}} notes that a large message is billed in 64 KB chunks. The dated example price is in section 11; a job costs about three requests.

**How to undo it.** Delete both queues. Messages in them are lost; move anything you still need out of the dead-letter queue first.

<details><summary>Check yourself: the worker calls the model, the model answers, and the function is killed before `finish_job_once` runs. What does the user eventually see, and what did it cost?</summary>

The job stays `PENDING` with `attempts` at 1. The message was not deleted, so after the visibility timeout it is delivered again. The second delivery reads `PENDING`, counts attempt 2, calls the model again, and finishes the job. The user sees one result, a little late. The cost is two model calls for one job: idempotency made the outcome correct, not free. Saving the answer immediately narrows the crash window but cannot remove it. A process can still die after the paid call completes and before the save succeeds. A conditional write prevents duplicate stored results, not duplicate model charges. Preventing repeated billing needs an idempotency guarantee from the model service or a mechanism that covers the external call itself.

</details>

### 7.2 The worker as Lambda runs it: batches and partial failures

**Plain words.** You do not write the loop that asks the queue for messages. Lambda does it for you, with a setting called an **event source mapping**. {{src:lambda-esm}} defines it as "a Lambda resource that reads items from stream and queue-based services and invokes a function with batches of records." Your function receives a **batch**: several messages in one event. {{src:lambda-with-sqs}} says: "By default, Lambda polls up to 10 messages in your queue at once and sends that batch to your function", and "When your function successfully processes a batch, Lambda deletes its messages from the queue."

**The trap, and the way out.** What if nine messages succeed and one fails? {{src:lambda-sqs-errors}} says: "When your Lambda Event Function encounters an error while processing a batch, all messages in that batch become visible in the queue again by default, including messages that Lambda processed successfully." An exception escaping the handler or an invocation timeout retries the whole batch. Our handler catches record errors and returns normally: without partial reporting, Lambda treats that return as success and can delete even the failed records. The way out is to tell Lambda exactly which ones failed. You switch on `ReportBatchItemFailures` on the mapping, and your function returns a dictionary of this shape, from the same page: `{ "batchItemFailures": [ { "itemIdentifier": "id2" } ] }`.

**Say it aloud.** "The worker handles each record in its own try block, collects the message IDs that failed, and returns them. Lambda deletes the rest and redelivers only the failures."

**How to think.**

1. Catching a record's exception isolates its error response. It does not isolate the shared invocation clock. The deployment uses `batch_size = 1`: a larger serial batch needs a separate worker timeout and a budget for the whole batch. With 29 seconds initially and a healthy call taking 4.5 seconds, 24.5 remain; the next call fails the 22 + 3 = 25-second admission check. The regression test uses a decreasing clock to check this case. Catch per record.
2. Never raise out of the handler for one bad record; that fails the whole batch.
3. Return the failures. An empty list means "all done".
4. Log one line per record with the outcome and the receive count, so a message on its fourth try is visible before it reaches the DLQ.

{{func:notesqa/handlers.py:worker_handler}}

{{item:worker-batch}}

The batch has three records; the middle one names a job that does not exist. Two jobs are `DONE`, one failure is reported, and only that message is left on the queue, now with receive count 2. The last lines distinguish a normal return with reporting disabled from an escaping exception or timeout. This deliberately larger fake batch teaches the response format; production uses one record per invocation.

**The Terraform.** The mapping is the last block of `lambda.tf` in section 2.3. {{src:tf-esm}} documents `batch_size` (10 for SQS), `function_response_types` with the value `ReportBatchItemFailures`, and `scaling_config.maximum_concurrency`, which caps how many copies of the worker run at once: a brake that protects the model quota.

**Common mistake: switching on the setting and returning nothing.** With `ReportBatchItemFailures` on, a handler that swallows an exception and returns `None` tells Lambda that every record succeeded. The failed message is deleted and the job is lost, with no error anywhere. The rule: every caught failure must end up in the returned list.

### 7.3 Two more ways to connect pieces, one page each

**Amazon EventBridge, in plain words.** A queue has one kind of reader. Sometimes several separate parts of a system should each hear that something happened, without the sender knowing who they are. EventBridge is a router for such announcements. {{src:eb-what-is}} defines it as "a serverless service that uses events to connect application components together", and says: "Event buses are routers that receive events and delivers them to zero or more targets." You write **rules**, each with a **pattern** that says which events it wants; {{src:eb-patterns}}: "An event pattern either matches an event or it doesn't." Delivery to a target is retried: {{src:eb-retry}} says "By default, EventBridge retries sending the event for 24 hours and up to 185 times with an exponential back off and jitter". A sibling service runs things on a timetable: {{src:eb-scheduler}} describes "cron and rate expressions for recurring patterns".

- *Use it when* several independent consumers should react to one fact ("a note was stored"), or something must run on a schedule.
- *Do not use it when* one worker must process each item once in turn. That is a queue.
- *For this service:* an event "note stored" could later feed a search index and a usage counter without changing the API function.

**AWS Step Functions, in plain words.** Some work is several steps in a fixed order, with waits and decisions between them, and you need to see which step each case has reached. Writing that as functions calling functions hides the state in code. Step Functions lets you describe the steps as data and runs them for you. {{src:sfn-welcome}} says "you can create workflows, also called State machines". Each step can declare its own retries: {{src:sfn-errors}} documents `Retry` with `ErrorEquals`, `IntervalSeconds`, `MaxAttempts` and `BackoffRate`, and `Catch` for what to do when retries run out. There are two kinds: {{src:sfn-types}} gives Standard workflows up to one year and "Exactly-once workflow execution", priced by state transition, and Express workflows up to five minutes, priced by executions, duration and memory. {{src:sfn-pricing}} lists the first 4,000 state transitions each month as free and gives a price per transition after that.

- *Use it when* a job has several steps with different failure handling: "extract text from an uploaded document, split it, summarise each part, store the summaries, tell the user".
- *Do not use it when* the job is one step. That is a queue and a function.
- *For this service:* document ingestion would be a good first workflow. The single-question job in this lesson is not.

| You have | Reach for |
|---|---|
| one kind of job, done later, one at a time | SQS and a worker |
| one fact, several independent reactions, or a timetable | EventBridge |
| several ordered steps with waits, branches and per-step retries | Step Functions |

> **Mental model.** A queue will hand you the same message twice sooner or later. Do not try to prevent it. Make the second delivery harmless: look before you act, and let a conditional write decide who finishes.

## 8 Infrastructure as code for the whole service

**Reminder.** **Infrastructure as code** means describing your cloud resources in files, and letting a tool create them to match. The Terraform lesson (not included in public edition) teaches the language (HCL), `plan`, `apply`, state and modules; the enterprise lesson (not included in public edition) teaches remote state, environments and pipelines. This section applies them: one layout, every resource of the service, read line by line.

**What is and is not run here.** The AWS configuration in `code/cloud/app/terraform/` is **not planned and not applied**. The AWS provider is never downloaded. Two things are done to it: `terraform fmt -check` (formatting), and parsing with the Python library `python-hcl2`, which proves the files are valid HCL and lets tests check the wiring. Parsing does not prove that the AWS provider accepts every argument; only `terraform validate` with the provider installed can, and you must run that yourself before a first real plan. No plan output for AWS appears anywhere in this lesson, because none exists.

### 8.1 The layout

**Plain words.** One folder holds one configuration. Inside it, files are named for what they contain, so a reviewer knows where to look. Values that differ between environments live in small separate files.

```text
code/cloud/app/terraform/
  versions.tf     which Terraform and which providers; default tags
  variables.tf    every input, with a type, a description and, where it matters, a validation rule
  main.tf         names and ARNs computed once (locals); the zip of the code
  storage.tf      the table, the bucket, the two queues
  iam.tf          the two roles and their policies
  lambda.tf       the two functions, their log groups, the alias, the queue mapping
  api.tf          the HTTP API, its authorizer, routes and stage
  alarms.tf       five alarms
  outputs.tf      what other people and tools need to know afterwards
  envs/dev.tfvars     the values for dev
  envs/prod.tfvars    the values for prod
  envs/dev.s3.tfbackend   where dev's state lives
  envs/prod.s3.tfbackend  where prod's state lives
```

**Say it aloud.** "One root configuration, applied once per environment with a different variables file and a different state. Names are built from project and environment, so dev and prod can live side by side."

**How to think.**

1. What differs between dev and prod? Only values: sizes, limits, retention. Never structure. If the structure differs, dev no longer tests what prod runs.
2. Where is each environment's state? In its own place, so a mistake in dev cannot touch prod (enterprise lesson (not included in public edition)). Without a `backend` block, {{src:tf-backend}} says "Terraform uses a backend called `local` by default", which "stores state as a local file on disk". On a laptop that is fragile; in a CI job it is lost when the job ends, and the next `apply` no longer knows that the resources exist. So `versions.tf` declares `backend "s3" {}` and leaves the values out, and each environment has a small file with them, passed with "the `-backend-config=PATH` option when running `terraform init`" (same page). {{src:tf-backend-s3}} documents the settings used: `bucket`, `key`, `encrypt`, and `use_lockfile`, which "Defaults to `false`", so locking must be switched on; the same page calls the older DynamoDB locking deprecated.
3. What is tagged? Everything, automatically, through `default_tags`. Section 13 relies on those tags.
4. What must never be in these files or in state? Secrets. This configuration has none.

{{file:terraform/versions.tf}}

{{file:terraform/main.tf}}

In `main.tf`, `locals` computes each name once. `base_model` removes the first dot-separated part of the inference profile ID (`us.`) to get the model ID that appears in the foundation-model ARNs. The `archive_file` data source gives each Python file an explicit `notesqa/` prefix inside the ZIP. Its `dynamic "source"` block repeats a source entry for each file; `filename` sets the archive member name. Thus `notesqa/__init__.py` and `notesqa/handlers.py` match both handler settings. Archiving the contents of `notesqa/` with `source_dir` alone would lose that prefix. {{src:tf-archive}} documents source entries and their filenames. The ZIP output stays outside the input folder. A local test imports both handlers from a ZIP with these member names; the Terraform archive provider itself remains **(unverified)**.

### 8.2 One resource block, line by line

Here is the API function again, read the way a reviewer reads it. The parsed values are printed by the item in section 8.4; the meaning of each argument is from {{src:tf-lambda-function}}.

| Line | What it says | Why it is there |
|---|---|---|
| `resource "aws_lambda_function" "api"` | a Lambda function, called `api` inside this configuration | the local name is how other blocks refer to it |
| `function_name = "${local.name}-api"` | its name in AWS: `notesqa-dev-api` | required; built from project and environment |
| `role = aws_iam_role.api.arn` | run as the API role | required; this reference also tells Terraform to create the role first |
| `runtime = "python3.13"` | the language version | must be a supported runtime |
| `handler = "notesqa.handlers.api_handler"` | file path with dots, then the function | section 2.1 |
| `filename`, `source_code_hash` | the zip, and a hash of it | when the hash changes, Terraform uploads new code |
| `timeout = var.lambda_timeout_seconds` | 29 seconds, from a validated variable | the provider's default is 3 |
| `memory_size = 512` | memory in MB | the default is 128 |
| `publish = true` | make a numbered version on every change | the default is false; versions make rollback possible (section 9.3) |
| `reserved_concurrent_executions` | at most this many copies at once | a cost and safety limit (section 11.2); the default is unreserved |
| `environment { variables = {...} }` | names the code reads | section 2.3; no secret among them |
| `tracing_config { mode = "Active" }` | send traces to X-Ray | section 10.3; the role needs the two X-Ray actions of section 6.1 |
| `depends_on = [...]` | create the log group and the policy first | otherwise the function could run before it may write logs, and Lambda would create a log group with no retention |

**Say it aloud.** "Resource type, local name, then arguments. A reference like `aws_iam_role.api.arn` is both a value and an ordering instruction."

### 8.3 Variables, outputs and environments

**Plain words.** A **variable** is an input to the configuration; a **validation** rule is a check on it that fails the plan with your own message; an **output** is a value the configuration reports when it is done. {{src:tf-variable}} documents `type`, `default`, `description`, `validation` and `sensitive`; {{src:tf-outputs}} covers outputs.

{{file:terraform/variables.tf}}

{{file:terraform/envs/dev.tfvars}}

{{file:terraform/envs/prod.s3.tfbackend}}

{{file:terraform/outputs.tf}}

Notice the validation on `lambda_timeout_seconds`. Section 1.2 argued that the function must finish before API Gateway's 30 seconds. Here that argument is a rule that a plan cannot pass if someone breaks it.

**Seeing variables, outputs and environments with the real Terraform program.** The item below copies a small rehearsal configuration to a temporary folder and runs the real CLI on it. The rehearsal uses only `terraform_data`, about which {{src:tf-terraform-data}} says: "You can use the `terraform_data` resource without requiring or configuring a provider." It has the same variables, the same validation rule and the same naming as the real configuration, and creates nothing outside its own state file.

{{file:rehearsal/main.tf}}

{{item:terraform-rehearsal}}

Read the transcript as a story. `init` downloads nothing. The dev plan creates 3 objects. After `apply`, `output` shows the function settings and the queue's visibility timeout, 174, which is six times 29. A plan with `prod.tfvars` *against dev's state* proposes changing all three in place: `notesqa-dev` to `notesqa-prod`. That is the picture of the mistake that separate state per environment prevents. A plan with the timeout set to 60 fails with the validation message. `destroy` removes all three and `state list` prints nothing. The lines are a selection of the CLI's real output, chosen by the `keep` filters in the script; nothing is retyped.

**Common mistake: one state, two variable files.** Running `plan -var-file=envs/prod.tfvars` in the folder whose state belongs to dev. Terraform does what the files say: it proposes renaming dev's resources to prod's names, which for real AWS resources means destroying and recreating most of them. The transcript above shows the signal to learn: a plan full of `dev` → `prod` changes. Stop, and check which state you are pointed at.

### 8.4 Reading the configuration as data

{{item:terraform-parse}}

The 19 checks are the reviewer's eye, written down: every variable used is declared, each function has its own role and a log group with retention, the queue's timeout is six times the function's, every route requires a JWT, no IAM statement uses a wildcard action, no access key appears anywhere. They are in `tfparse.py`, and the tests run them.

**What this costs.** Terraform is free of charge to run; the resources it creates are charged as each section says. Its state file can contain sensitive values, so it is stored encrypted with restricted access (enterprise lesson (not included in public edition)).

**How to undo it.** `terraform destroy` removes what the configuration manages. {{src:tf-destroy}} says: "The `terraform destroy` command deprovisions all objects managed by a Terraform configuration." Section 13 covers what it does not remove.

### 8.5 The same service in CloudFormation, SAM and CDK, in outline

**Plain words.** Terraform is one tool for infrastructure as code. AWS has its own, in three layers.

- **CloudFormation** is the AWS service that creates resources from a file called a **template**; what it creates is a **stack**. {{src:cfn-anatomy}} says: "The Resources section is required in every CloudFormation template", and {{src:cfn-concepts}} explains templates, stacks and change sets (a change set is CloudFormation's preview, the counterpart of a plan).
- **SAM** is a shorter way to write CloudFormation for serverless applications. {{src:sam-overview}} shows the one line that turns it on, `Transform: AWS::Serverless-2016-10-31`, and the resource type `AWS::Serverless::Function`.
- **CDK** lets you write the same thing in a programming language; it generates a CloudFormation template. {{src:cdk-home}} describes it, {{src:cdk-constructs}} names its three levels of building block (L1 "CFN resources", L2 "curated", L3 "patterns"), and {{src:cdk-cli}} lists `cdk synth`, `cdk diff` and `cdk deploy`.

The outline below is a SAM template for part of the service. It is **not deployed**; the tests only check that it is valid YAML.

{{file:cfn/template.yaml}}

And the same function as a CDK sketch in Python. It is shown as text, not run, because this repository does not install the CDK library:

```text
from aws_cdk import Duration, Stack, aws_dynamodb as dynamodb, aws_lambda as lambda_

class NotesQaStack(Stack):
    def __init__(self, scope, construct_id, **kwargs):
        super().__init__(scope, construct_id, **kwargs)
        table = dynamodb.Table(self, "Table",
            partition_key=dynamodb.Attribute(name="pk", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="sk", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST)
        api = lambda_.Function(self, "ApiFunction",
            runtime=lambda_.Runtime.PYTHON_3_13, handler="notesqa.handlers.api_handler",
            code=lambda_.Code.from_asset(".."), timeout=Duration.seconds(29), memory_size=512,
            environment={"TABLE_NAME": table.table_name})
        table.grant_read_write_data(api)     # convenient, and wider than section 6.1's policy
```

The class and method names in the sketch are **(unverified)**: they are written from memory of the CDK library and were not run or checked against a reference page today.

| Question | Terraform | CloudFormation / SAM | CDK |
|---|---|---|---|
| What you write | HCL | YAML or JSON | Python, TypeScript and others |
| Preview of a change | `terraform plan` | change set | `cdk diff` |
| Where state lives | a state file you store | inside the CloudFormation service | inside CloudFormation |
| Works beyond AWS | yes | no | no |

*The last two rows are **(my estimate)** summaries of how the tools are commonly described; the Terraform lesson (not included in public edition) covers state in depth.*

**How to think: which one?** Use what your team already runs. The request path, the roles and the limits are the same in all three. Note the last line of the CDK sketch: a one-line grant is convenient and gives the function more than section 6.1 allows. Convenience helpers decide your permissions for you unless you look.

> **Mental model.** The configuration is the design, written so that a machine can check it. If a rule matters (the timeout order, a JWT on every route), make it a line that fails a plan or a test, not a sentence in a document.

## 9 Shipping: from a commit to production

**Reminder.** The Git lesson (not included in public edition) teaches branches, pull requests, protected branches and review. The enterprise lesson (not included in public edition) teaches how GitHub Actions gets short-lived AWS credentials through OIDC. This section applies both to this one service.

### 9.1 The path of a change

**Plain words.** A change goes through the same gates every time, and no person applies it by hand.

1. A branch and a commit on your laptop. The offline tests run in seconds, because they need no AWS.
2. A **pull request**: a proposal to merge, which others review.
3. **Continuous integration (CI)**: a machine runs the tests on every pull request.
4. A **plan** on the pull request: the machine shows exactly what would change in AWS, using a role that can only read.
5. Review and merge.
6. **Apply** on merge: the machine makes the change, using a role that can write, after a named person approves.
7. If it goes wrong, a **rollback**: a planned way back.

**Say it aloud.** "Tests on every pull request with no AWS access. Plan on the pull request with a read-only role. Apply on merge to main, in a protected environment with a required reviewer, with a role that only that environment can assume. No access key is stored anywhere."

**How to think.**

1. Which job needs AWS access at all? Not the tests. Keep it that way; it is why they are fast and safe.
2. Which role does each job get, and who may assume it? The plan role reads. The deploy role writes. Each trusts exactly one kind of GitHub token.
3. What does a reviewer see before approving? The plan, attached to the pull request.
4. What stops two applies at once? A concurrency group.
5. What is the way back, and has anyone tried it?

**The three workflow files.** Workflow syntax is documented by {{src:gh-workflow-syntax}}: `on.pull_request`, `on.push.branches`, `permissions`, `concurrency` and `jobs.<job_id>.environment` are all used below. The files live in `code/cloud/app/workflows/`; to use them you would copy them to `.github/workflows/` in a repository of your own. They are not installed in this repository and have never run.

{{file:workflows/ci.yml}}

{{file:workflows/plan.yml}}

{{file:workflows/deploy.yml}}

### 9.2 Credentials without keys: GitHub OIDC

**Reminder, in two sentences.** GitHub can give each workflow run a short-lived signed token that says which repository, branch and environment it runs for. AWS can be told to accept that token in exchange for temporary credentials of one role, so that, in the words of {{src:gh-oidc}}, "You won't need to duplicate your cloud credentials as long-lived GitHub secrets."

**The pieces.** {{src:gh-oidc-aws}} gives them: the provider URL `https://token.actions.githubusercontent.com`, the audience `sts.amazonaws.com`, the workflow permission `id-token: write`, the action `aws-actions/configure-aws-credentials` with `role-to-assume` and `aws-region`, and the form of the token's subject, for example `repo:octo-org/octo-repo:ref:refs/heads/octo-branch`. The role's trust policy must pin that subject. The enterprise lesson (not included in public edition) builds and attacks such trust policies at length; this lesson reuses its model. One more detail from the same page: its example names `aws-actions/configure-aws-credentials` by a full commit SHA, not by a version tag such as the `@v4` in the files above. The tags keep these files readable; in a repository of your own, pin each action that receives credentials to a commit SHA, as the page does.

**Two roles, two subjects.**

| Role | May do | Trusts only tokens whose subject is |
|---|---|---|
| `notesqa-plan` | read (to compute a plan), and write only the state's lock file | `repo:acme/notesqa:pull_request` |
| `notesqa-deploy` | create and change the service's resources | `repo:acme/notesqa:environment:prod` |

Why the plan role writes anything at all: a plan takes the state lock unless told not to ({{src:tf-plan}}: `-lock=false` means "Don't hold a state lock during the operation", which "is dangerous if others might concurrently run commands"). With `use_lockfile` the lock is an object next to the state file, so the plan role needs to create and delete that one object, as {{src:tf-backend-s3}} lists in its permissions, and nothing else.

The deploy role's subject names a GitHub **environment**. An environment can require approval: {{src:gh-environments}} describes required reviewers. So "who may deploy" is two locks: GitHub will not start the job without an approval, and AWS will not give credentials to a job that is not that environment.

**Worked example and Python check.** The item reads the three workflow files as YAML and reports what each one asks for. Then it builds the two trust policies with the enterprise lesson's helper and tests four tokens against them.

{{item:pipeline-check}}

Read the decision table. A pull request can assume the plan role and not the deploy role. The prod deploy job can assume the deploy role and not the plan role. A push to main *without* the environment gets neither: skipping the approval skips the credentials. The same job name in somebody else's repository gets neither. The last line shows the audit catching a trust policy that would accept every repository in the organization.

**Common mistake: a plan role that can write.** "Plan only reads" is true of Terraform and false of the credentials if the role is an administrator. A pull request from any contributor then runs with write access to production before anyone has reviewed it. Give the plan role read-only permissions, and remember that reading state can itself reveal sensitive values.

### 9.3 Rollback

**Plain words.** A **rollback** is returning to the last version that worked. It must be fast, and it must be decided in advance, because the moment you need it is the worst moment to design it.

**The mechanism in this service.** Every apply publishes a numbered **version** of the function's code and configuration. {{src:lambda-versions}} says: "After you publish a function version, its code, runtime, architecture, memory, layers, and most other configuration settings are immutable." API Gateway does not call a version directly. It calls an **alias** named `live`; {{src:lambda-aliases}} says: "A Lambda alias is a pointer to a function version that you can update." Rolling back the code is moving that pointer.

**Two ways back, in order of preference.**

1. **Revert the commit** and let the pipeline apply the revert. Slower by a few minutes, and the files, the state and AWS all agree afterwards.
2. **Move the alias by hand** in an emergency, then make the files agree at once. {{src:cli-lambda-alias}} lists `--function-name`, `--name` and `--function-version`.

```bash
# Shown, not run. An emergency step: afterwards, revert the commit so Terraform agrees.
aws lambda update-alias --function-name notesqa-prod-api --name live --function-version 41
```

**Going forward carefully.** An alias can also split traffic between two versions. {{src:lambda-alias-routing}} says: "You can use a weighted alias to split traffic between two different versions of the same function", with at most two versions per alias. AWS CodeDeploy automates that shift with named patterns; {{src:codedeploy-configs}} describes one: "Shifts 10 percent of traffic in the first increment. The remaining 90 percent is deployed five minutes later." Sending a small share of traffic to the new version first is called a **canary**.

**What a code rollback does not undo.** Data. If the new version wrote items in a new shape, the old version must still be able to read them. So change data shapes in two steps: first ship code that reads both shapes, then ship code that writes the new one.

**How to think.**

1. Which version is live now, and which was live before? The output `api_function_version` records it at every apply.
2. Is the problem in code, in configuration, or in data? The alias restores the selected version's code and versioned configuration, including environment variables, memory and timeout. It does not restore data, shared resources or changes to the policies attached to a role.
3. Who may roll back at 3 a.m., and with which role?
4. After the rollback, what proves it worked? The error-rate alarm returning to OK (section 10).

<details><summary>Check yourself: why does the deploy workflow set `cancel-in-progress: false` while the plan workflow sets it to `true`?</summary>

A plan is read-only and only the newest one matters, so a newer push may cancel an older plan. An apply that is cancelled halfway leaves some resources changed and others not, and possibly a state lock held. So applies queue behind one another and each runs to the end.

</details>

> **Mental model.** The pipeline is a set of locks, each with a different key: tests need no key, a plan needs a read key, an apply needs a write key and a person's approval. Nobody carries a master key.

## 10 Operating it

**Reminder.** CloudWatch collects logs and metrics and raises alarms; the AWS lesson, section 9 (not included in public edition), covers each. This section decides what *this service* must record so that a failure at 3 a.m. can be read from the records alone.

### 10.1 Structured logs

**Plain words.** A **log** is a line your code writes about what it did. A **structured log** is a line in a fixed machine-readable format, here one JSON object per request, so that a tool can search by field: "every request with status 500", "every request by this ID". An unstructured line ("something went wrong for ada") can only be read by a person, one line at a time.

**The facts.** Anything a function prints becomes a log line. {{src:lambda-python-logging}} says: "To send basic output to the logs, you can use a `print` method in your function." {{src:lambda-logs}} says where the lines go: "These logs are, by default, stored in a log group named /aws/lambda/<function-name>", provided the execution role allows it. And {{src:cwl-retention}} gives the default lifetime: "By default, log data is stored in CloudWatch Logs indefinitely." Indefinitely stored data is charged indefinitely, so the Terraform sets a retention period; {{src:tf-log-group}} documents `retention_in_days`.

**Say it aloud.** "One JSON line per request, with the request ID, the route, the status, the latency, and for model calls the model ID, tokens in and out, the stop reason, the attempts and the error codes. Never the question, the notes or the answer."

**How to think.**

1. What will I need to answer at 3 a.m.? "Which requests failed, since when, and why?" Each word is a field: status, timestamp, error code.
2. What joins the records of one request across services? One ID. Use the one API Gateway already made, and return it to the caller.
3. What must *not* be in the log? Anything personal or secret: the text of questions, notes and answers; tokens; whole events.
4. What can stand in for the text? Its length, and a hash of the user ID.

{{func:notesqa/obs.py:model_fields}}

{{func:notesqa/obs.py:request_record}}

The worker writes these same model fields in its `event: job` record before returning the failed message IDs. It keeps them even if saving the answer fails. These worker records are plain structured logs; the EMF metrics below describe API requests.

### 10.2 Metrics from the same line

**Plain words.** A **metric** is a number measured over time: requests per minute, the 95th-percentile latency. You could send metrics with separate API calls, which adds latency and cost to every request. There is a second way: write the numbers into the log line in an agreed format, and CloudWatch turns them into metrics by itself. The format is the **embedded metric format** (EMF). {{src:emf-spec}} describes it as a "JSON specification used to instruct CloudWatch Logs to automatically extract metric values embedded in structured log events", and {{src:emf-lambda}} says it needs nothing extra in Lambda: "Lambda automatically sends everything that your function writes to standard output (STDOUT) to a CloudWatch Logs log group, and CloudWatch Logs extracts metrics".

**The words on the page.** {{src:cw-concepts}} defines them: a **namespace** is a container for metrics (here `NotesQA`); a **dimension** is a name and value that splits a metric (here `route`); a **statistic** is how values are combined over a **period** (sum, average, a percentile).

**Two dimension sets, and why.** The header lists `Dimensions: [["project", "environment", "route"], ["project", "environment"]]`. Each inner list is a **dimension set**, which identifies a separate metric. The first gives a per-route copy; the second combines all routes of one project in one environment. The functions publish `PROJECT` and `ENVIRONMENT` from their deployment settings, and the alarms use matching dimensions. Without these labels, dev and prod in one account and Region would merge into the same metrics even if their function names differed. {{src:cw-concepts}} defines metric identity by name, namespace and dimensions. The price is more custom metrics; section 11.1 counts them.

**The metrics you get without writing anything.** {{src:lambda-metrics}} defines Lambda's own: Invocations, Errors, Throttles, Duration, ConcurrentExecutions. {{src:apigw-metrics}} lists the HTTP API's: 4xx, 5xx, Count, IntegrationLatency, Latency. {{src:sqs-metrics}} lists the queue's, including `ApproximateAgeOfOldestMessage`, "The age of the oldest unprocessed message in the queue." {{src:bedrock-metrics}} lists Bedrock's, including InvocationThrottles, InputTokenCount and OutputTokenCount. The exact namespace strings `AWS/Lambda` and `AWS/ApiGateway` are used below as commonly written and are **(unverified)** against a page opened today; the Lambda page names `AWS/Lambda` only for the metrics of custom runtimes.

**Read the definition of `Errors` before you alarm on it.** The same page says: "Function errors include exceptions that your code throws and exceptions that the Lambda runtime throws. The runtime returns errors for issues such as timeouts and configuration errors." This service's handler catches every exception and *returns* a 500 response (section 5.3). To Lambda that is a successful invocation. So `Errors` stays at zero while every user gets a 500. It still counts what the handler cannot catch, such as a timeout. The service therefore counts its own 500s, in `error_count`, and section 10.4 alarms on both.

**Worked example and Python check.** Twelve requests go through the handler: eight questions answered (one of them after a retry, one cut off by the token limit), one answered in degraded form because the model is unavailable, one listing of notes, one bad request and one internal fault. The item prints one whole log line, then the summary a dashboard would show, then finds the failures.

{{item:logs-and-metrics}}

**Reading a failure from the logs.** Follow the item's middle section as an investigation.

1. *The summary says something is wrong:* `by_status` has one 500; `degraded_rate` is 0.083; `p95_ms` is 5200 while `p50_ms` is 799.
2. *Which requests?* Filter for status 500 or above, degraded, or cut off. Three lines come back.
3. *`req-0008`:* status 200, yet `degraded: True`, 4 attempts, errors `ThrottlingException` three times then `ServiceUnavailableException`. The user got the closest note, not an answer. Cause: the model was throttled. Action: check the token quota and the request rate (section 11.2).
4. *`req-0011`:* status 200, `stop_reason: max_tokens`, 5200 ms. The answer was cut off at the limit. Cause: `maxTokens` is too small for that question, or the prompt invites long answers.
5. *`req-0012`:* status 500, `error_code: UnStubbedResponseError`. In this run that is the stub running out; on a real account you would see the real exception's type here. That name is where the code search starts. The item's last two lines make the point of the box above: `error_count` saw this 500, and Lambda's `Errors` metric would not have, because no exception left the handler.

At no point did the investigation need the text of a question.

**On a real account.** The search in step 2 is a CloudWatch Logs Insights query. {{src:cwl-query-syntax}} documents the commands `fields`, `filter`, `stats`, `sort` and `limit`. The query below is **not run here**:

```text
fields @timestamp, request_id, status, latency_ms, stop_reason, model_attempts
| filter event = "request" and (status >= 500 or degraded_count = 1 or stop_reason = "max_tokens")
| sort @timestamp desc
| limit 20
```

{{src:cli-logs-query}} lists `--log-group-name`, `--start-time`, `--end-time` and `--query-string` for starting such a query from a terminal, and {{src:cli-logs-tail}} lists `--follow`, `--since` and `--format` for watching a log group live.

```bash
# Shown, not run.
aws logs tail /aws/lambda/notesqa-dev-api --since 15m --format json --follow
```

### 10.3 Traces

**Plain words.** A **trace** is the record of one request as it passes through several services: a list of timed steps, so you can see where the time went. Each service's part is a **segment**; {{src:xray-concepts}} defines the terms. For Lambda, {{src:lambda-xray}} says: "With `Active` tracing, Lambda automatically creates trace segments", and gives the default sampling: "The sampling rate is 1 request per second and 5 percent of additional requests." **Sampling** means recording only some requests, to limit cost.

**How to think.** Logs tell you *what* happened in one service. A trace tells you *where the time went* across services. Turn tracing on where you need it (the Terraform does, for the API function, with `tracing_config`) and give that function's role the two X-Ray actions of section 6.1. The comparison table cited in section 3.1 lists X-Ray tracing under REST APIs and not under HTTP APIs, so here the trace starts at the function. The request ID in the log line is what joins a user's report to a trace.

### 10.4 Alarms and a dashboard

**Plain words.** An **alarm** watches one metric and changes state when the metric crosses a line you chose. {{src:cw-alarm-evaluation}} names the three states, `OK`, `ALARM` and `INSUFFICIENT_DATA`, and the three settings that decide when it fires: the period, the number of evaluation periods, and the datapoints to alarm. A **dashboard** is a page of charts; {{src:cw-dashboards}} describes it.

**How to think.**

1. Alarm on what users feel (errors, latency, degraded answers) and on what will hurt soon (a filling dead-letter queue, an ageing queue). Not on everything that moves.
2. Every alarm needs a first action written next to it. An alarm nobody knows how to answer trains people to ignore alarms.
3. Decide what "no data" means. {{src:cw-missing-data}} lists the choices `notBreaching`, `breaching`, `ignore` and `missing`, and says "The default behavior is `missing`." For an error count, no data means no requests, so no errors: `notBreaching`.
4. Require more than one bad datapoint (here 3 of 5 minutes for errors), so that one blip does not wake anyone.

{{file:terraform/alarms.tf}}

| Alarm | Fires when | First action |
|---|---|---|
| `server-errors` | the service answered 5xx in 3 of 5 minutes (`error_count`, every route) | find the 500s by request ID and read `error_code` (section 10.2); roll back if a deploy just happened |
| `api-errors` | the function failed outside its own error handling in 3 of 5 minutes: a timeout or a crash | read the function's log for `Task timed out` (section 1.2) or an error before the handler ran |
| `degraded-answers` | 5 or more degraded answers in 5 minutes | check Bedrock throttling and the token quota |
| `jobs-dlq-not-empty` | any message is in the dead-letter queue | read the message and the worker's log line for it; fix; move it back |
| `jobs-oldest-message` | a job has waited more than 10 minutes, twice | check worker errors and the worker's concurrency cap |

The provider's default for missing data matches CloudWatch's: {{src:tf-alarm}} gives `treat_missing_data` the default `missing`, which is why each block sets it.

**The equivalent on a real account.** {{src:cli-cw-alarm}} lists every option used below.

```bash
# Shown, not run.
aws cloudwatch put-metric-alarm --alarm-name notesqa-dev-degraded-answers \
  --namespace NotesQA --metric-name degraded_count --statistic Sum --period 300 \
  --evaluation-periods 1 --threshold 5 --comparison-operator GreaterThanOrEqualToThreshold \
  --dimensions Name=project,Value=notesqa Name=environment,Value=dev Name=route,Value="POST /ask" \
  --treat-missing-data notBreaching
```

**A dashboard for this service, in one row each:** select the exact `project`, `environment` and, for route charts, `route` dimensions above; then show requests and 4xx/5xx by route; p50 and p95 latency next to model latency; tokens in and out per minute; degraded answers; queue depth and age of the oldest message; function concurrency against its reserved limit.

**On a real account.** moto stores the alarm definition; it does not evaluate metrics, so the alarm never changes state here. EMF extraction happens inside CloudWatch Logs and cannot be seen locally; the item shows that the line has the documented header, not that a metric appeared.

### 10.5 Logging and the language model

**Plain words.** With a model in the path, the most useful things to record are numbers about the call, and the most dangerous thing to record is its text. Questions and notes are personal data. A log is read by more people, kept for longer, and protected less carefully than the table the notes live in.

**Record, for every model call:** the model ID, input tokens, output tokens, latency, the stop reason, the number of attempts, the error codes, and whether the answer was degraded. Those eight fields answer almost every operating question: what it cost, how slow it was, why an answer was cut off, which model answered.

**Do not record, by default:** the prompt, the retrieved notes, the answer. If you must capture text to debug a problem, do it for a short time, for named users who agreed, in a separate store with short retention, and pass it through `redact` first. The item shows `redact` masking an e-mail address and a long number; it is a crude filter, not a guarantee.

**Know the service-side switch.** {{src:bedrock-invocation-logging}} says "Model invocation logging is disabled by default", and that when enabled it collects "full request data, response data, and metadata". Switching it on is a privacy decision, not a debugging convenience. On what Bedrock itself does with content, read the page and do not assume: {{src:bedrock-retention}} says "Amazon Bedrock does not share your content with model providers", and makes retention depend on the feature you use.

**Common mistake: logging the whole event "for debugging".** `print(json.dumps(event))` writes the caller's token (in the `authorization` header) and the full question into a log group with default retention: indefinitely. Nothing fails. The test in this lesson guards against it: it asserts that a word from the question never appears in any log line.

**What this costs.** Logs are charged per GB ingested and per GB-month stored; alarms per alarm per month; custom metrics per metric per month. Section 11 puts numbers on the log line (about 1,000 bytes per request) and on the metrics and alarms, whose billing rules differ: alarms cost money while they exist, while custom metrics are prorated by the hours in which they are published. No request means no request-driven EMF publication. {{src:cw-pricing}} documents the hourly rule.

**How to undo it.** Delete the alarms and the log groups (section 13). A log group that is not deleted keeps its data for the retention period.

<details><summary>Check yourself: the `server-errors` alarm is quiet, yet users complain that answers are "just my own note back". Which field explains it, and which alarm should have told you?</summary>

`degraded: true`. A degraded answer is a 200, so error-rate alarms stay quiet. That is why this service counts degraded answers as their own metric, `degraded_count`, and alarms on it. The general lesson: with a fallback in place, "no errors" and "working" are different statements, and you must measure the second one too.

</details>

> **Mental model.** Log numbers about the conversation, never the conversation. One line per request, one ID through every service, and an alarm only where you have written down what to do when it fires.

## 11 Cost and limits

### 11.1 The cost of one thousand requests

**Plain words.** A serverless service has no monthly rent. Each request costs a little at each hop, in that hop's own unit. To price the service you multiply, hop by hop, how much of the unit one request uses by the price of the unit, and add up.

**Dated example prices.** The prices below were read on 2026-12-08 from AWS's public price list files for the Region us-east-1. They are examples with a date. Prices change and differ by Region; before any decision, read them again yourself. Free allowances are ignored, so the figures are upper estimates for a small account. The model rates are the "regional" ones, which apply to the `us.` inference profile this service uses; the same file lists global rates about 9.09% lower (1.00 and 5.00). The exact relative decrease is 1/11 for both, as the item below calculates. A global profile may run the request in any commercial Region, so this is a data-residency decision before it is a price decision.

| Unit | Example price (USD) | Read from |
|---|---|---|
| model input tokens, per million | 1.10 | {{src:price-bedrock}} |
| model output tokens, per million | 5.50 | the same file |
| HTTP API requests, per million | 1.00 | {{src:price-apigw}} |
| Lambda requests, per million | 0.20 | {{src:price-lambda}} |
| Lambda duration, per GB-second | 0.0000166667 | the same file |
| DynamoDB writes, per million units | 0.625 | {{src:price-dynamodb}} |
| DynamoDB reads, per million units | 0.125 | the same file |
| CloudWatch log ingestion, per GB | 0.50 | {{src:price-cloudwatch}} |
| CloudWatch custom metrics, per metric-month | 0.30 | the same file |
| CloudWatch standard alarms, per alarm-month | 0.10 | the same file |
| SQS requests, per million | 0.40 | {{src:price-sqs}} |
| S3 Standard storage, per GB-month | 0.023 | {{src:price-s3}} |

**The assumptions about one request.** 900 input tokens (the instruction, two notes, the question), 250 output tokens, 1.8 seconds of function time at 512 MB, 3 read units and 2 write units, and a 1,000-byte log line. These are the author's assumptions **(my estimate)**; replace them with measurements as soon as you have real traffic, from the token fields in your own logs.

**Say it aloud.** "About two dollars forty per thousand requests at these example prices, and ninety-nine percent of it is model tokens. Output tokens cost five times as much as input tokens, and they are the larger line."

**By hand, the three largest lines.**

1. Output tokens: 1,000 requests × 250 tokens = 250,000 tokens = 0.25 million. 0.25 × 5.50 = **1.375 USD**.
2. Input tokens: 1,000 × 900 = 900,000 tokens = 0.90 million. 0.90 × 1.10 = **0.99 USD**.
3. Lambda duration: memory is 512 MB = 0.5 GB. 1,000 requests × 0.5 GB × 1.8 s = 900 GB-seconds. 900 × 0.0000166667 = **0.015 USD**.

Everything else together is under a cent. Now the same in Python, with exact decimal arithmetic:

{{item:cost-model}}

Two bar charts of the same eight cost lines. On the linear scale only the two model token bars are visible; on the logarithmic scale all eight can be compared (not included in public edition)

*Figure 5. The cost of 1,000 requests. The left chart shows where the money goes; the right chart, on a logarithmic scale, makes the small lines visible at all.*

**How to think.**

1. Find the largest line first. Here it is output tokens. Effort spent elsewhere cannot move the total.
2. Ask what controls that line. Output: the `maxTokens` limit and the instruction's wording. Input: how many notes you put in the prompt and how long they are.
3. Read the "what changes the bill" block. Answers four times longer raise the total from 2.38 to 6.54. Five notes instead of two raise it to 3.70. Doubling Lambda's memory changes the second decimal place.
4. Add stored data, log storage, alarms and custom metrics. Storage and alarms can cost money at zero traffic. Request-driven EMF metrics cost money only for hours with publication. Count the metric series for one project and environment: three metrics on five routes make 15, two token metrics on `POST /ask` make 17, and the all-routes copies add five more: 22 in all. If every series is published in every hour of the month, the example charge is 22 × 0.30 = 6.60 USD; five alarms existing for the full month add 5 × 0.10 = 0.50 USD, for 7.10 USD. With no publications, the custom-metric part is zero. The item prints both cases. {{src:cw-pricing}} explains prorating. Each additional project or environment has its own series; these figures describe one deployment and exclude free allowances.
5. The item's monthly figure is for a 30-day month: 2.383291 × 30 ≈ 71.50 USD (rounded to cents) at 1,000 requests a day.
6. Set a budget alarm before the first deploy. {{src:budgets}} describes budgets and their alerts; {{src:cost-explorer}} says its data "refreshes ... at least once every 24 hours", so a budget is a daily safety net, not a real-time brake.

**Common mistake: optimising the wrong line.** A week spent halving the function's run time saves under one percent of the bill. The same week spent shortening prompts or capping output saves tens of percent. The chart is the argument.

<details><summary>Check yourself: by hand, what do 1,000 requests cost if each answer is 500 tokens instead of 250, everything else unchanged?</summary>

Only the output line changes. 1,000 × 500 = 500,000 tokens = 0.5 million; 0.5 × 5.50 = 2.75 USD, which is 1.375 more than before. New total: 2.383291 + 1.375 = 3.758291 USD per 1,000 (using the displayed total rounded to six decimal places). (Longer answers also take longer to generate, so the Lambda line would rise a little too; the item's "four times longer" variant includes that.)

</details>

### 11.2 The limits that bite first

**Plain words.** Every service has **quotas**: upper limits on how much you may use at once. Reaching one is called being **throttled**: requests are refused, usually with status 429. The useful question is which quota you reach *first* as traffic grows, because that one sets the capacity of the whole service.

**The limits on this path.**

- **Lambda concurrency.** {{src:lambda-concurrency}} defines it: "Concurrency is the number of in-flight requests that your AWS Lambda Event Function is handling at the same time", gives the formula "Concurrency = (average requests per second) * (average request duration in seconds)", and the default quota of 1,000 concurrent executions per Region.
- **The function's own cap.** This service sets **reserved concurrency** on the API function. {{src:lambda-reserved}} says it "acts as both a lower and upper bound", and that it "incurs no additional charges". It is a brake: at most that many copies run, however many requests arrive. The same page sets a limit on the brake itself: "You can reserve up to the Unreserved account concurrency value minus 100." And {{src:lambda-limits}} warns that "New AWS accounts have reduced concurrency and memory quotas". On a new account even the dev value of 5 can be refused when Terraform applies it. Read the account's concurrency quota in Service Quotas first, and ask for an increase if needed.
- **API Gateway.** {{src:apigw-limits}} gives the account-level default: "10,000 requests per second (RPS) with an additional burst capacity provided by the token bucket algorithm, using a maximum bucket capacity of 5,000 requests." The stage in section 3.3 sets a far lower throttle of its own.
- **The model.** {{src:bedrock-quotas}}: "Model inference in Amazon Bedrock is controlled by quotas on token usage." The same page adds: "Some models use tokens at a higher rate." {{src:bedrock-burndown}} gives the rule. When a request starts, the quota is charged "Total input tokens + max_tokens". When it ends, the charge becomes "InputTokenCount + CacheWriteInputTokenCount + (OutputTokenCount x burndown rate)", and "For Anthropic Claude Fable 5 and all other Anthropic models version 4.7 and below, the burndown is 5x for output tokens". This service's model is Claude Haiku 4.5, so each output token counts five times against the quota, though it is billed once ("You're only billed for your actual token usage"). One request here takes 900 + 300 = 1,200 tokens of quota while it runs and 900 + 5 × 250 = 2,150 once it has finished, against 1,150 billed. The Bedrock lesson, section 5.5 (not included in public edition), works through the rule. The quota number itself differs by model, Region and account. **The 200,000 tokens per minute used below is a placeholder (unverified)**; read your real value in the Service Quotas console. {{src:service-quotas}} describes that console.
- **DynamoDB.** {{src:ddb-quotas}} gives on-demand tables a default of 40,000 read and 40,000 write request units per table: far above this service's needs.

**Say it aloud.** "At one point eight seconds per request, each request per second holds one point eight concurrent invocations. Each request takes twenty-one hundred fifty tokens of quota, because output counts five times, so the model's tokens-per-minute quota is reached long before Lambda or API Gateway."

**How to think.**

1. Convert every limit into the same unit: requests per second of *your* service.
2. Concurrency: divide the cap by seconds per request.
3. Tokens per minute: divide the quota by the quota tokens per request (input + burndown rate × output, not the billed count), then by 60.
4. The smallest result is your capacity. Raising any other limit changes nothing.

{{item:capacity}}

Read the first block, then the middle. The three ways of counting one request's tokens differ: 1,150 billed, 1,200 held while it runs, 2,150 charged to the quota once it ends. At 1 request per second every limit is fine and the model quota is already at 64.5%. At 2, the model quota is at 129%: throttled, while Lambda is at 18% and the configured API route throttle at 20%. The highest steady rate is 1.55 requests per second, set by the model quota. Counting only the billed 1,150 tokens would have promised 2.90, almost twice too much. With a quota ten times larger, the configured route throttle becomes the smallest limit: 10 requests per second, below the concurrency-only estimate of about 11.11. The account quota does not override that lower route setting.

**What the user sees when a limit is reached.** At the API throttle: 429 from API Gateway. At the concurrency cap: a throttled invocation. At the model quota: `ThrottlingException`, which section 5.2 turns into retries, then the fallback, then a degraded answer, and section 10.4's alarm.

### 11.3 Testing under load without hurting anyone

**Plain words.** A **load test** sends many requests on purpose to see what happens. Done carelessly against a model-backed service, it spends real money, uses up a quota that other applications share, and can look like an attack.

**The rules of the house.** {{src:aws-pentest}} lists services that customers may test without prior approval, including "AWS Lambda and Lambda Edge functions" and "Amazon API Gateways", and prohibits denial-of-service attacks and simulations of them, pointing to a separate DDoS simulation policy. {{src:aws-stress}} defines what AWS counts as a network stress test. Read both pages before any test larger than a trickle.

**How to think.**

1. **Where?** In a dev account, never in prod.
2. **What plays the model?** For capacity tests of *your* code, a stub: a second deployment whose model call is replaced by a fixed delay and a fixed answer. Real model calls only for a short, final check.
3. **How much, at most?** Write down a ceiling in requests and in money before starting, and compute the cost from section 11.1: 10,000 real requests at the example prices are about 24 USD.
4. **Who else shares the quota?** A model quota is per account and Region. Your test can throttle a colleague's service.
5. **How does it stop?** A kill switch you have tried: the stage throttle, or reserved concurrency set to zero.
6. **Ramp.** Start low, hold, look, then step up. Stop at the first throttle.

The last block of the item above is such a ramp, simulated against a token bucket with the stage's settings (10 per second, burst 20). Up to 10 requests per second nothing is refused. At 20, 47% are refused; at 40, 75%. That is the throttle doing its job: the function behind it never sees more than it can serve.

**Common mistake: a load test with the real model and no ceiling.** A loop left running over lunch at 20 requests per second is 72,000 requests an hour. If no limit stopped it (a test stage with its throttle raised, an account with a large model quota), that is about 170 USD an hour at the example prices, plus a throttled quota for everyone else in the account. With this service's settings the stage throttle and the model quota would refuse most of those requests, and the bill would be smaller, but the shared quota would still be used up for everyone else. Nothing errors until the bill.

**What this costs.** The limits themselves are free. Reserved concurrency carries no charge (cited above). A budget is free to create for the first few; check the current terms yourself, as that detail is **(unverified)** here.

**How to undo it.** Remove test deployments and their log groups after the test; they hold data and cost storage.

> **Mental model.** Price the request, not the server: tokens first, everything else is rounding. And capacity is the smallest of several limits once they are all written in requests per second.

## 12 Review: security and the Well-Architected checklist

**Plain words.** A **review** is reading your own design against a fixed list of questions before someone else finds the gaps. AWS publishes such a list, the **Well-Architected Framework**. {{src:wa-pillars}} names its six **pillars**: operational excellence, security, reliability, performance efficiency, cost optimization and sustainability. The AWS lesson, section 12 (not included in public edition), gives one page on them. AWS also publishes **lenses**, extra question lists for particular kinds of workload; two apply here: {{src:wa-serverless}} and {{src:wa-genai}}.

**Say it aloud.** "For each pillar: the question, our answer, and where the evidence is. An answer without evidence is a hope."

**How to think.**

1. Answer in one or two sentences, and point to the line of code, the test or the alarm that proves it.
2. If the honest answer is "no" or "partly", write that. A review that finds nothing found nothing because nobody looked.
3. For a service with a model in it, add the questions that only exist because of the model.

### 12.1 The security review, as a short list

A **threat** is a way the service could be misused. For each one below: what could happen, and what in this design answers it.

| Threat | Answer in this design | Evidence |
|---|---|---|
| A caller pretends to be another user | the user ID comes only from the verified token claim | sections 3.2, 5.3 (step 3) |
| A request with no valid token reaches the code | JWT on every route; the function also refuses when the claims are absent | sections 3.3, 6.2; a wiring check |
| The function is tricked into doing more than answering | its role allows only its own calls on its own resources | section 6.1 decision table |
| A note contains instructions aimed at the model ("ignore your rules and ...") | the model has no tools and no credentials; it can only return text, to the user whose note it was | below |
| The model's output is used as code, HTML or a query | it is returned as a JSON string and used for nothing else | section 5.3 |
| Someone runs up the bill | stage throttle, reserved concurrency, input length limits, a 300-token output cap, a budget alarm | sections 3.3, 8, 11 |
| Personal text leaks through logs | logs hold lengths, counts and a hash, never text | section 10.5; a test |
| A long-lived key leaks | there is none: roles for the functions, OIDC for the pipeline | sections 6.1, 9.2 |
| A dependency or the pipeline is compromised | the package is the service's own code plus the runtime's SDK; the deploy role trusts one environment of one repository | sections 2.3, 9.2 |

**The model-specific threats have names.** {{src:owasp-llm}} lists ten; five apply directly here: prompt injection (LLM01), sensitive information disclosure (LLM02), improper output handling (LLM05), excessive agency (LLM06) and unbounded consumption (LLM10). **Prompt injection** means text inside the model's input that tries to change its instructions. A note is exactly such text. This design does not try to detect it. It limits what a successful injection can achieve: the model can call nothing and reach nobody else's data, so the worst case is a wrong answer shown to the person who wrote the note. The moment you give the model tools, or put several users' notes in one prompt, that reasoning stops holding and the review must be done again. The Bedrock lesson (not included in public edition) covers guardrails, which filter inputs and outputs.

### 12.2 The checklist with worked answers

{{item:review}}

**Read the answers that say "gap".** Two are stated openly: there is no per-user token limit, only a throttle for the whole API; and answers are not automatically checked against the notes. An honest review ends with a short list like that, each with a decision: fix now, fix later, or accept.

**To use the list on your own design**, `review.blank()` returns the same 24 questions with empty answers.

**Common mistake: a review made of adjectives.** "The service is secure and scalable" answers nothing. Compare: "Each function has its own role; the API role allows 3 DynamoDB actions on one table; a test asks 17 questions of it." The second can be checked, and can be wrong, which is what makes it worth writing.

<details><summary>Check yourself: a new feature lets the model call a "send e-mail" tool. Which rows of the security table change?</summary>

At least three. *Excessive agency:* the model can now act, so an injected instruction in a note ("e-mail this note to ...") becomes a real action; the tool must be limited to the caller's own verified address, or require confirmation. *The function's role:* it gains a permission to send mail, which must be as narrow as possible. *Cost and abuse:* sending mail has its own limits and reputation risks. The row "the model has no tools" was carrying a great deal of weight; removing it reopens the review.

</details>

> **Mental model.** A review is a list of questions with evidence beside each answer. The most valuable lines are the ones that say "not yet".

## 13 Teardown: delete everything, then prove it

**Reminder.** The AWS lesson, section 14 (not included in public edition), teaches the discipline: make an inventory, delete in dependency order, make the inventory again. This section applies it to this service's eleven kinds of resource.

**Plain words.** **Teardown** is removing everything you created, so that nothing keeps costing money or holding data. It has three parts: find everything, delete it in an order that works, and look again to prove nothing is left.

**Say it aloud.** "Inventory by name prefix and by tag. Delete what points before what is pointed at: the queue mapping before the function, the policy before the role, the objects before the bucket. Then run the inventory again and expect zero."

**How to think.**

1. **How will I find everything?** By convention: every name starts with the project name and everything carries the tag `Project`. That decision was made in section 8, on the first day.
2. **What depends on what?** A thing that refers to another must go first.
3. **What is not empty?** Buckets with versions; queues with messages you still need.
4. **What survives a careless teardown?** Log groups, which hold data and cost storage, and anything created by hand outside Terraform.
5. **What is the proof?** A second look, preferably by a different route than the first.

**The order.**

| Step | Delete | Before | Because |
|---|---|---|---|
| 1 | the event source mapping | the worker function | it invokes the function |
| 2 | the API | the function | it invokes the function |
| 3 | the functions | their roles | they use the roles |
| 4 | the alarms | (any time) | they watch things that will vanish |
| 5 | the queues | (any time after step 1) | nothing reads them any more |
| 6 | the log groups | (after the functions) | a running function would recreate one |
| 7 | every object version and delete marker | the bucket | a bucket must be empty |
| 8 | the bucket, the table | | |
| 9 | the role policies | the roles | a role with a policy cannot be deleted |
| 10 | the roles | | |

For step 7, {{src:s3-empty-bucket}} is exact: "All objects (including all object versions and delete markers) in the bucket must be deleted before the bucket itself can be deleted."

**Worked example and Python check.** The item creates one of each kind of resource in moto (except the API, see the note at the start of the lesson), takes the inventory, tries two deletions in the wrong order to show the real errors, tears everything down, and takes the inventory twice more.

{{item:teardown}}

Read the two errors. `DeleteConflict - Cannot delete entity, must delete policies first.`: the role still has its inline policy. `BucketNotEmpty - The bucket you tried to delete is not empty`: the bucket shows no objects in a plain listing, and still holds two old versions and a delete marker. Then the teardown deletes 18 things in order, the inventory is empty, a second look through different list calls agrees, and running the teardown again deletes nothing and raises nothing.

**With Terraform on a real account.** If Terraform created the service, Terraform removes it: `terraform plan -destroy` to preview, `terraform destroy` to do it (section 8.4). Three things need attention first. The prod table has deletion protection, and the prod bucket has `force_destroy = false`: both are there to stop exactly this command, and must be changed deliberately in a reviewed commit. And anything created by hand is not in the state, so Terraform will not remove it.

**The proof on a real account.** Two independent looks. First, the Resource Groups Tagging API: {{src:tagging-get-resources}} says it "Returns all the tagged or previously tagged resources", and warns: "`GetResources` does not return untagged resources." So it is a good second opinion and not a complete one. {{src:cli-tagging}} lists `--tag-filters`. Second, the bill: a few days later, Cost Explorer filtered by the `Project` tag should show the cost falling to zero. {{src:cost-tags}} explains that a tag must be activated for cost allocation first, and that activation can take up to 24 hours.

```bash
# Shown, not run.
aws resourcegroupstaggingapi get-resources --tag-filters Key=Project,Values=notesqa
aws apigatewayv2 get-apis
```

{{src:cli-apigw-get-apis}} describes the second command; use it to confirm that no HTTP API of the project is left.

**What keeps costing if you forget it.** A log group with stored data. A bucket with old versions. A table with items. A dead-letter queue holds messages only for its retention period, and standard alarms are charged per month while they exist.

**On a real account.** Deletions are not instant: a table passes through a deleting state, and a deleted queue's name cannot be reused at once. An inventory taken one second after a delete can still show the resource. Wait and look again. Those two timing statements are **(unverified)** here against a page opened today; the AWS lesson, section 14 (not included in public edition), discusses eventual consistency of listings.

<details><summary>Check yourself: after `terraform destroy` reports success, the tagging API still returns one log group for the project. Give two possible reasons.</summary>

(1) Someone created and project-tagged the log group outside Terraform's state, so destroy never managed it. (2) Another process recreated and project-tagged it after deletion. Ask CloudWatch Logs directly whether it exists and inspect its tags. In {{src:tagging-get-resources}}, "previously tagged" means tags were removed; it is not evidence of deleted resources lingering in the response. The project-tag filter would not match an empty tag set.

</details>

> **Mental model.** You have not deleted something until you have looked for it and not found it. Naming and tagging on the first day are what make the looking possible on the last.

## 14 The experiment, the artefact, and how to talk about it

### 🔬 Do: an experiment, end to end

**Question.** With at-least-once delivery, how often is a message's work done more than once, as a function of how often the worker dies between doing the work and deleting the message? And what does an idempotent worker change?

**Hypothesis and prediction.** Copy your 🧠 Think prediction here, unchanged. The author's hypothesis, stated so that it can fail: *for a naive worker the duplicate rate is close to p, the probability of a crash after the work; for an idempotent worker it is exactly zero for every p; and the fraction of messages that reach the dead-letter queue is close to p raised to the power of the maximum receive count, the same for both workers.*

**Design.**

- **Variable:** the crash probability p, at 0.05, 0.2 and 0.5; and the kind of worker, naive or idempotent.
- **Control:** the same number of messages (2,000), the same maximum receive count (5), and the same simulator for every run.
- **Baseline:** the naive worker.
- **Metric:** the **duplicate rate**: the fraction of messages whose work was done more than once. A second metric: the fraction that reach the dead-letter queue.
- **Variance source:** the simulation is random, so each setting is run with five seeds (0 to 4). Report the mean and the range across seeds. A difference smaller than that range is not a finding.
- **Falsifier, what would change your mind:** if the idempotent worker's duplicate rate is above zero for any seed, the idempotency logic is wrong. If the naive worker's rate differs from p by more than the range across seeds, the model of "one crash per delivery with probability p" does not describe the simulator, and the hypothesis must be restated.

**The simulator.** It has no AWS and no clock: one delivery is one step. Read it before you run it.

{{func:sim_queue.py:deliver_one}}

**Steps.** Run the experiment into your own folder. The command prints the table and writes `queue_experiment.json`; it refuses to overwrite an earlier result.

**[run here]** (the author's run wrote to a scratch directory, not to `work/`)

```bash
mkdir -p work/day0/aws_app
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --experiment --out work/day0/aws_app
```

**[run here]** The author's reference result, saved as queue_experiment.txt (not included in public edition):

{{text:queue_experiment.txt}}

**Results table.** Copy into your log and fill in from your own run:

| p | Worker | Duplicate rate, mean | Range across seeds | Predicted | Dead-letter rate | Predicted |
|---|---|---|---|---|---|---|
| 0.05 | naive | | | | | |
| 0.05 | idempotent | | | | | |
| 0.2 | naive | | | | | |
| 0.2 | idempotent | | | | | |
| 0.5 | naive | | | | | |
| 0.5 | idempotent | | | | | |

**Analysis questions.** (1) Why is the naive duplicate rate close to p and not to some other function of p? Think about what must happen on the *first* delivery for any duplicate to occur. (2) Why is the dead-letter rate the same for both workers? (3) At p = 0.5 the dead-letter rate is about 3%. Those messages' work *was* done. What does that tell you about what a dead-letter queue means? (4) The paper in the Think block, {{src:saltzer}}, lists duplicate suppression as a function that belongs at the ends. Which line of `deliver_one` is "the end" here?

**Then check the model against the mock.** Item `queue-at-least-once` in section 7.1 is one message of this experiment played through moto's SQS and the real handler: one crash, one redelivery, work done once. Run it and find the two receive counts in its output.

**What this does not show.** The simulator has one failure mode. Real duplicates also come from the queue itself with no crash, from visibility timeouts shorter than the work, and from producers sending twice. It has no time, so it says nothing about how long a retry takes. And "idempotent" here means a perfect check; a real check has its own race (section 4.3's Check yourself).

### 🛠 Build: the artefact

**The artefact.** A one-page design for a small service of your own choosing (not this one), kept in `work/day0/aws_app/design.md`, with four parts: (1) the request path, drawn or listed, with the five questions answered for every hop; (2) the timeout budget; (3) the access patterns and the key design; (4) the review checklist of section 12 filled in for your design, including at least two honest gaps. Next to it keep `prediction.md` from the Think block, `queue_experiment.json` from the Do block, and `lab_note.md` from the Act block. Over the program this folder becomes the first page of your portfolio's systems section.

**Done when** the lesson's own check passes on your folder:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --check-work work/day0/aws_app && echo DONE
```

The check fails on a fresh clone, because the folder does not exist. It requires the four files and a lab note with every field. Write the design in your own words about your own service: do not copy this lesson's tables. The author's run of the check against an empty scratch folder printed `work folder NOT complete` and exited with status 1 **[run here]**.

### 🗣 Speak: explain it out loud

**2-minute explanation.** Record yourself (phone audio is enough) using this skeleton, then listen once and fix the weakest sentence.

- **Claim:** "With at-least-once delivery, a worker that does not check does duplicate work at about the rate at which it crashes after working; a worker that checks first does none."
- **Why:** "The queue hides a message for a while and shows it again if it was not deleted. Only my code knows whether the work was done."
- **Evidence:** "In a simulation of 2,000 messages with five seeds per setting, the naive duplicate rate was ____ at p equal to ____, with a range of ____ to ____ across seeds; the idempotent rate was ____ at every setting."
- **Caveat:** "The model has one failure mode and no time. Idempotency made the result correct, not free: a crash between the model call and the final write still pays for the model twice."

**Whiteboard task.** From memory, draw: (1) the request path of Figure 1, with a number on every arrow and the identity used at each hop; (2) the timeline of Figure 4, with the visibility timeout as a bar; (3) the table of Figure 3, with the partition key, the sort key and the bracket of one Query. Then check your drawings against sections 1.1, 7.1 and 4.1.

**Abstract (150 words, paper voice).** Write your own. A model of the register, about the author's measured result:

> We simulated at-least-once message delivery to compare a naive consumer with an idempotent one. Each of 2,000 messages was delivered until deleted or until five receives, with the consumer failing after its side effect and before deletion with probability p. Across five seeds, the naive consumer's duplicate rate was 0.0507 (range 0.0420–0.0645) at p = 0.05, 0.1945 (0.1855–0.2010) at p = 0.2, and 0.4956 (0.4875–0.5185) at p = 0.5, matching the prediction that it equals p. The idempotent consumer's duplicate rate was zero at every setting and seed. The dead-letter rate was the same for both consumers and close to p to the fifth power (0.0299 measured against 0.03125 predicted at p = 0.5). The model has a single failure mode and no notion of time; it shows that duplicate suppression must be implemented by the consumer, and does not estimate real duplicate rates.

**Senior follow-up questions** (answer aloud before reading the model answers).

1. *"Why not use a FIFO queue with deduplication and skip the idempotency code?"* — *Deduplication at the queue covers a producer sending the same message twice within a window ({{src:sqs-fifo}} gives a 5-minute deduplication interval). It does not cover a consumer that did the work and died before deleting. That case is still a second delivery, and only the consumer can make it harmless.*
2. *"Your idempotent worker reads the status and then acts. Is that not a race?"* — *Yes, between two workers holding the same message at once. The read is an optimisation. The guarantee is the conditional write at the end: only one `finish_job_once` succeeds. Both may still pay for a model call.*
3. *"What would you measure in production to know whether this matters?"* — *The receive count on every processed record, logged per record; the share of records with a count above one; and the dead-letter queue's depth. If the share is near zero, the cost of duplicates is small, and the idempotency code is insurance.*

### 📓 Act: the researcher's log

Add an entry to `work/day0/aws_app/lab_note.md` using the program's log template (not included in public edition):

```text
Date (include timezone):
Question: with at-least-once delivery, how often is work done more than once?
Prediction (from the Think block, unchanged): naive ____ of p; idempotent ____; dead-lettered ____
Setup: app_steps.py --experiment, 2,000 messages, 5 seeds, max receive 5
Result: naive duplicate rate ____ (range ____ to ____) at p = ____; idempotent ____; dead-letter rate ____
Surprise:
Prediction score (hit / near / miss, with criterion):
Decision:
Next:
```

**Score the prediction.** Decide the criterion before you look at the numbers. A reasonable one: a **hit** if all three blanks match the measured values within the range across seeds; a **near** if two do; a **miss** otherwise. A miss with a clear reason is worth more than a hit by luck: write the reason.

**Open question.** The experiment assumed a perfect "already done?" check. Section 4.3 showed that two simultaneous retries can both pass such a check. How would you extend the simulator to two workers holding the same message, and what would the duplicate rate of the *model call* (not of the final write) be? This comes back in Chapter 27, where job status and retries are handled for training runs.

**Submit for critique.** Give your `design.md` and your lab note to a reviewer, human or model, together with the program's critique prompt (not included in public edition), and score the reply against rubric.md (not included in public edition). Ask specifically: "Which hop of my request path has an unanswered question?"

## ✅ Check yourself

Answer aloud, then open the solution.

<details><summary>1. Name the five questions to ask at every hop of a request path.</summary>

Who calls whom; with which identity; what is stored; what fails and how; what it costs. (Section 1.1.)

</details>

<details><summary>2. The API function's timeout is set to 45 seconds behind an HTTP API. What does a slow request look like to the user and on the bill?</summary>

API Gateway gives up at its fixed 30-second integration limit and returns an error to the user. The function runs on for up to 15 more seconds, possibly completing a model call nobody receives, and all of that time and those tokens are billed. (Section 1.2.)

</details>

<details><summary>3. Why does `Query` read 6 items and `Scan` 206 for the same 6 results?</summary>

A Query names the partition key, so DynamoDB goes straight to that user's items and reads only those. A Scan reads every item in the table and discards the ones that fail the filter. You are charged for what is read. (Section 4.1.)

</details>

<details><summary>4. Write the condition that makes "store this answer" happen at most once, and say what the second writer receives.</summary>

`ConditionExpression="attribute_not_exists(pk)"` on the PutItem. The second writer receives a `ConditionalCheckFailedException` with the message "The conditional request failed", which the code turns into `False`. (Section 4.2.)

</details>

<details><summary>5. The model returns HTTP 200 with `stopReason` equal to `max_tokens`. Is that a success?</summary>

The call succeeded; the answer is incomplete. The model stopped because it reached the output limit, so the text ends mid-thought. Return the stop reason to the caller, log it, and treat a rising share of such requests as a signal to raise the limit or shorten the expected answers. (Sections 5.2 and 10.2.)

</details>

<details><summary>6. Which of these may the API role do: Query the table, Scan the table, receive from the queue, invoke the model directly without the inference profile?</summary>

Only the first. Scan is not in the policy; receiving is the worker's job; and the foundation model is allowed only when the request comes through the named inference profile. (Section 6.1.)

</details>

<details><summary>7. A batch of 10 records has one failure. With and without `ReportBatchItemFailures`, how many records are delivered again?</summary>

With it, and with the handler returning that record's message ID in `batchItemFailures`: one. Without it, this handler returns normally and Lambda ignores the failure list: none are retried, so the failed record can be lost. If an exception escapes or the invocation times out, all 10 become eligible for retry, including the 9 already processed. (Section 7.2.)

</details>

<details><summary>8. A plan run with `prod.tfvars` shows three resources changing from `notesqa-dev-...` to `notesqa-prod-...`. What happened, and what do you do?</summary>

The plan ran against dev's state with prod's values. Do not apply. Check which state the working folder points at, switch to the right one, and plan again. (Section 8.3.)

</details>

<details><summary>9. By hand: at the example prices, what do the input tokens of 1,000 requests cost if each request sends 2,100 input tokens?</summary>

1,000 × 2,100 = 2,100,000 tokens = 2.1 million. 2.1 × 1.10 = 2.31 USD. That is 1.32 more than the base case's 0.99, which is why the item's "five notes instead of two" variant shows 3.7033 against 2.3833. (Section 11.1.)

</details>

<details><summary>10. Each request takes 1.8 seconds and the function's reserved concurrency is 20. Ignoring every other limit, how many requests per second can it serve?</summary>

Concurrency = requests per second × seconds per request, so requests per second = 20 / 1.8 ≈ 11.11, rounded to two decimal places. (Section 11.2.)

</details>

<details><summary>11. Why must the role's inline policy be deleted before the role, and the object versions before the bucket?</summary>

IAM refuses to delete a role that still has policies ("Cannot delete entity, must delete policies first."), and S3 refuses to delete a bucket that still holds any object version or delete marker ("The bucket you tried to delete is not empty"). The general rule: delete what is attached or contained before the thing it is attached to or contained in. (Section 13.)

</details>

## What changes when you move to a real account

Everything above ran against local stand-ins. On a real account, expect these differences, and plan for them in this order.

1. **Money.** Every model call, request and stored gigabyte is billed. Set a budget alert first, deploy to a dev account, and tear down the same day.
2. **Permissions are enforced.** moto let every call through. A real account refuses each call the role does not allow. Your first deployment will show at least one access-denied error; add the single action it names.
3. **The Terraform must be validated.** It has only been parsed here. Run `terraform init` and `terraform validate` with the AWS provider, then read the first plan line by line before applying. Expect a few argument-level corrections.
4. **Model access and IDs.** The model ID in the examples must exist in your account and Region and be enabled. The fallback ID is a placeholder. Quotas for tokens per minute are yours to look up.
5. **A real token issuer.** The issuer and audience are examples. You need an identity provider and a client that obtains tokens.
6. **Timing.** Calls take time. Resources take seconds or minutes to become ready or to disappear. Cold starts are real. Throttling arrives without warning.
7. **Duplicates are not scripted.** A standard queue can deliver twice with no crash at all.
8. **API Gateway is in the path.** Log one real event in dev and compare it with the hand-built one in section 3.2.

## Sources

Every page below was opened on 2026-12-08. The file sources_checked.md (not included in public edition) lists, for each one, the sentence or phrase that supports the claim made here.

### Primary sources

{{sources}}

### Secondary sources to expand with

- [AWS Well-Architected Framework: the pillars](https://docs.aws.amazon.com/wellarchitected/latest/framework/the-pillars-of-the-framework.html): the full question list behind section 12.
- [What is AWS SAM?](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/what-is-sam.html): the serverless shorthand of section 8.5, in full.
- [AWS CDK apps](https://docs.aws.amazon.com/cdk/v2/guide/apps.html) and [stacks](https://docs.aws.amazon.com/cdk/v2/guide/stacks.html): how a CDK program is organised.
- [Amazon SNS fan-out](https://docs.aws.amazon.com/sns/latest/dg/welcome.html#SNSFanoutScenario): one message to several queues, a neighbour of section 7.3.
- [Amazon Aurora overview](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/CHAP_AuroraOverview.html): the relational option of section 4.5.
- [Cross-Region inference in Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html): why the role names three Regions.
- [Data protection in Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/data-protection.html): the starting page for section 10.5's privacy questions.
- [AWS Startup Security Baseline](https://docs.aws.amazon.com/prescriptive-guidance/latest/aws-startup-security-baseline/introduction.html): a short account-level checklist to run before section 12.
- [AWS Pricing Calculator](https://calculator.aws/): a second source for the numbers of section 11.
- Amazon Bedrock from zero (not included in public edition): the lesson that takes the model hop apart.

### Unverified claims

Each of these is marked **(unverified)** where it appears.

1. The exact JSON shape of the error body Lambda returns when a Python handler raises (section 2.1).
2. That deleting a function leaves its log group in place, as a direct statement; the documentation lists deleting the log group as a separate clean-up step (section 2.3).
3. That a request with no token at all receives 401 from a JWT authorizer; the troubleshooting page shows 401 for an invalid audience (section 3.3).
4. The ARN of an account's default Bedrock project; the Converse reference says the permission must cover the default project, and the policy grants `project/*` as in the enterprise lesson (section 6.1).
5. Whether a dead-letter queue must be of the same type as its source queue (section 7.1).
6. The class and method names in the CDK sketch (section 8.5).
7. The namespace strings `AWS/Lambda` and `AWS/ApiGateway` (section 10.2).
8. The model quota of 200,000 tokens per minute: a placeholder, not a real quota (section 11.2). The fallback model ID `us.example.fallback-model-v1:0` is likewise a placeholder, stated as such in section 5.2.
9. The terms on which AWS Budgets is free of charge (section 11.3).
10. That a table passes through a deleting state and that a deleted queue's name cannot be reused at once (section 13).

Statements marked **(my estimate)** are the author's judgement: the per-request workload assumptions of section 11.1, "no gateway charge" for function URLs in section 3.1, and two rows of the tool comparison in section 8.5.
