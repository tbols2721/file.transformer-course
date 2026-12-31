# Day 0 course: AWS from zero, one service at a time, in Python

> **Level:** 101 → 201. Assumes you can run a command in a terminal and a Python file ([Python primer](00_primer_python.md), [Linux and Bash primer](00_primer_linux_bash.md)). No cloud experience is assumed.
> **Goal:** explain what AWS sells and who is responsible for what; read an ARN and an IAM policy aloud and predict its decision; write boto3 code for S3, EC2, Lambda, VPC, DynamoDB, SQS, SNS, CloudWatch and CloudTrail and run it safely against a local mock; estimate a monthly bill from prices you looked up; and find and delete everything you created.
> **Code:** [AWS course tools](../code/cloud/aws/): `aws_steps.py` (runs the 24 numbered items, checks transcripts, prices a workload), the item scripts in `items/`, and `test_aws_steps.py`. · notebook: [notebooks/nb00p_aws_from_zero.ipynb](../notebooks/nb00p_aws_from_zero.ipynb)
> **Time:** about 18–19 hours (my estimate): 3 for sections 1–2, 4 for IAM (section 3), 2 for section 4, 6 for the service sections 5–9, 2 for cost, and 1–2 for sections 11–14 and the experiment.

This course is the second of four lessons that form one section of the program. Read them in this order: [Git for teams and enterprises](00_git_for_teams_and_enterprises.md), this lesson, [Terraform from zero](00_terraform_from_zero.md), and [AWS, Terraform and Git for an enterprise](00_aws_terraform_git_enterprise.md). This lesson assumes nothing from the Git lesson except one idea: a secret (a password or a key) never goes into a Git repository, because a repository keeps every old version forever. Section 3.7 explains why that matters for AWS keys. The Terraform lesson assumes this one: Terraform describes AWS resources in text files, so you must first know what a bucket, a role and a subnet are. The enterprise lesson assumes all three.

Two earlier lessons touch the cloud. The [clusters and cloud primer](00_primer_clusters_and_cloud.md) gives a 90-minute vocabulary and six `aws s3` commands. [Chapter 34](34_brev_cloud_gpus.md) rents real GPUs through NVIDIA Brev. This course goes underneath both: it teaches the AWS account itself, one service at a time, and it never asks you to spend money.

## How to work through the course

**Plain words first.** Each unit states its idea in ordinary words before it uses a technical term. Each term is defined the first time it appears, in **bold**.

**The per-unit pattern.** Every unit has the same parts, in the same order:

1. **Plain words.** What the thing is, without jargon.
2. **Say it aloud.** How an engineer reads the command, ARN or policy out loud. Saying it aloud is a test: if you cannot say it, you do not yet understand it.
3. **How to think.** The questions an experienced engineer asks, in order, before touching this resource.
4. **Worked example.** One small case with every step written.
5. **Python check.** A script you can type, its real output, and the equivalent AWS CLI command beside it.
6. **Common mistake.** What people get wrong, what the error looks like, and how to read it.
7. **Check yourself.** A question with a worked solution hidden until you try.

Units that create a resource also state **what it costs** and **how to undo it**.

**Labels.** **[run here]** marks output pasted from a run on the course laptop on 2026-12-08 (Python 3.13, boto3 1.44.21, botocore 1.44.21, moto 5.2.7). The saved transcripts live in the evidence directory (local/historical artifact omitted). **[from docs]** marks a fact taken from official documentation; the link follows the label, and every such page was opened on 2026-12-08. **(unverified)** marks a claim that no official page confirmed. **(my estimate)** marks a judgment. AWS CLI commands in this lesson are shown with **[from docs]** and were **not run**: there is no real account here, so there is no real output to paste.

**No real cloud calls.** Every Python example that talks to "AWS" talks to **moto**, a Python library that pretends to be AWS inside your own Python process. **[from docs]** [moto getting started](https://docs.getmoto.org/en/latest/docs/getting_started.html) (accessed 2026-12-08) says it "intercepts HTTP requests using a custom event handler that hooks into botocore's event-system". In plain words: boto3 builds the request as usual, and moto answers it before anything leaves your computer. Section 4.3 explains the safety preamble that sits at the top of every such script, line by line, and section 4.3 also lists what a mock cannot show you. When the mock behaves differently from real AWS, the unit says so. Those differences are part of the lesson: a mock is evidence about your code, not about AWS.

**Running the items.** Each Python check is a file in `code/cloud/aws/items/`. Type it yourself, or run the stored copy by name from the repository root:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --list
```

```text
section  1  forgotten-resource       items/s01_forgotten_resource.py
section  2  arn-parser               items/s02_arn_parser.py
section  2  regions-and-zones        items/s03_regions_and_zones.py
section  3  policy-read-aloud        items/s04_policy_read_aloud.py
section  3  policy-evaluator         items/s05_policy_evaluator.py
section  3  iam-users-groups-roles   items/s06_iam_users_groups_roles.py
section  3  sts-assume-role          items/s07_sts_assume_role.py
section  4  who-am-i                 items/s08_who_am_i.py
section  4  credential-precedence    items/s24_credential_precedence.py
section  4  errors-and-retries       items/s09_errors_and_retries.py
section  5  s3-walkthrough           items/s10_s3_walkthrough.py
section  5  s3-protect-and-share     items/s11_s3_protect_and_share.py
section  6  ec2-launch               items/s12_ec2_launch.py
section  6  lambda-handler-local     items/s13_lambda_handler_local.py
section  6  lambda-deploy-mock       items/s14_lambda_deploy_mock.py
section  7  cidr-arithmetic          items/s15_cidr_arithmetic.py
section  7  vpc-build                items/s16_vpc_build.py
section  8  dynamodb                 items/s17_dynamodb.py
section  8  messaging                items/s18_messaging.py
section  9  cloudwatch               items/s19_cloudwatch.py
section  9  cloudtrail               items/s20_cloudtrail.py
section 10  cost-estimator           items/s21_cost_estimator.py
section 10  budget-alerts            items/s22_budget_alerts.py
section 14  inventory-teardown       items/s23_inventory_teardown.py
```

`--item NAME` runs one item; `--item all` runs every item; `--check` reruns every item and compares the output with the saved transcript. Resource IDs such as `i-240847c35fc45f01c` change on every run, so the comparison replaces them with `i-<id>`. Your IDs will differ from the ones printed below; everything else should match.

**Where your work goes.** Your notes, log and artefacts go in `work/day0/aws/`. Create it with `mkdir -p work/day0/aws`. Nothing in this course writes there for you, and the course scripts refuse to write under `runs/`, which holds the author's evidence.

### 🧠 Think: the question behind this chapter

In 2009 a group at Berkeley asked whether renting computers by the hour could be cheaper than owning them, and under what conditions ([Armbrust et al. (2009), "Above the Clouds: A Berkeley View of Cloud Computing"](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2009/EECS-2009-28.html), UC Berkeley technical report UCB/EECS-2009-28). Their answer depended on usage: pay-per-use wins when demand is uneven, and loses when a machine runs all month. Your bill depends on the same thing. The question for this course is concrete: **for a small, always-on workload of the kind section 10 builds (a Lambda function, a VPC with a NAT gateway, one public IPv4 address, a little S3 storage), which single line dominates the monthly bill, and roughly what share of it**?

Before you read further, write one line in `work/day0/aws/log.md`:

Prediction: ____ (write it in your log before continuing): the line I expect to be largest is ____, and its share of the priced total is ____.

Do not look ahead to section 10. Most beginners guess the compute. Write down your own guess and the reason for it; the 🔬 Do block near the end tests it.

## 1 What a cloud provider sells

### 1.1 Renting computers, storage and networks by the second

**Plain words.** A **cloud provider** is a company that owns data centres and rents parts of them to you over the internet. You do not buy a server. You ask for one through a web page or a program, use it, and hand it back. **[from docs]** [What is cloud computing](https://aws.amazon.com/what-is-cloud-computing/) (accessed 2026-12-08) defines cloud computing as "the on-demand delivery of IT resources over the Internet with pay-as-you-go pricing". **Amazon Web Services (AWS)** is one such provider.

What AWS rents falls into four groups:

| Group | What you get | Example service in this course |
|---|---|---|
| **Compute** | Processors and memory that run your program | EC2 (virtual machines), Lambda (functions) |
| **Storage** | Places to keep bytes | S3 (objects), EBS (disks for EC2) |
| **Network** | Addresses, routes and connections between machines | VPC, internet gateway, NAT gateway |
| **Managed services** | A finished system that AWS operates for you | DynamoDB, SQS, SNS, CloudWatch |

A **service** is one product with its own API, such as S3. A **resource** is one thing you create inside a service, such as one bucket. An **API** (application programming interface) is the set of requests a program can send to a service and the answers it gets back.

**Say it aloud.** "I create a resource in a service, I pay while it exists or while I use it, and I delete it when I am done."

**How to think.** Before you create anything, ask in this order: (1) Which group does it belong to: compute, storage, network or managed? (2) Is it billed while it exists, or only while it does work? (3) Who deletes it, and how will I know it is gone?

**Worked example.** You train a small model for two hours on a rented machine. With a physical server you pay for the whole machine even when it sits idle. With a rented machine you pay for two hours of compute, the disk while it exists, and any data you send out of AWS. If you forget to delete the machine, you keep paying for hours you do not use. The arithmetic below uses a **placeholder** price of USD 0.10 per hour. It is not an AWS price; section 10 teaches you to look real prices up.

**Python check.** Item `forgotten-resource` is plain Python with no AWS at all. It multiplies an hourly price by the hours in a month.

File: [`items/s01_forgotten_resource.py`](../code/cloud/aws/items/s01_forgotten_resource.py)

```python
# Pay-per-use arithmetic. The hourly price is a PLACEHOLDER you replace
# with a price you look up; it is not an AWS price.
hourly_price_usd = 0.10                 # placeholder price per hour
hours_per_month = 24 * 365 / 12         # average hours in one month

print(f"hours in an average month: {hours_per_month:.0f}")
for months in (1, 6, 12):
    cost = hourly_price_usd * hours_per_month * months
    print(f"left running for {months:>2} month(s): ${cost:,.2f}")

# Ten copies started by a loop you forgot to stop:
print(f"ten copies for one month: ${10 * hourly_price_usd * hours_per_month:,.2f}")
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item forgotten-resource
```

**[run here]** Output:

```text
hours in an average month: 730
left running for  1 month(s): $73.00
left running for  6 month(s): $438.00
left running for 12 month(s): $876.00
ten copies for one month: $730.00
```

Read the output line by line. A year has 24 × 365 = 8,760 hours; divided by 12 that is 730 hours in an average month. At the placeholder price, one forgotten resource costs USD 73.00 a month and USD 876.00 a year. Ten copies started by a loop cost ten times as much.

**Common mistake.** Thinking "stopped" means "free". A stopped virtual machine stops paying for compute, but its disk still exists and is still billed. The [clusters and cloud primer](00_primer_clusters_and_cloud.md) gives the same warning for GPU droplets on another provider. There is no error message for this mistake. The only signal is the bill, which is why section 10 sets up an alert before you create anything.

**Check yourself.** A resource costs a placeholder USD 0.02 per hour. You create it on the 1st of a 30-day month and forget it. What does it cost by the end of that month?

<details><summary>Worked solution</summary>

A 30-day month has 30 × 24 = 720 hours. 720 × 0.02 = USD 14.40. The 730-hour figure is an average over a year; a specific month has its own hour count.

</details>

### 1.2 The shared responsibility model

**Plain words.** When you rent from AWS, security is split. AWS secures the buildings, the hardware and the software that runs its services. You secure what you put on top: your data, who can access it, and how you configure each service. **[from docs]** [Shared Responsibility Model](https://aws.amazon.com/compliance/shared-responsibility-model/) (accessed 2026-12-08) calls this security "of" the cloud versus security "in" the cloud. It also says the customer's share "will be determined by the AWS Cloud services that a customer selects."

**Say it aloud.** "AWS is responsible for security *of* the cloud. I am responsible for security *in* the cloud: my data, my identities, my configuration."

**How to think.** For each service, ask: (1) What does AWS operate for me here? (2) What is left for me to configure? (3) If this resource were exposed or deleted tomorrow, whose mistake would that be?

**Worked example.** Compare two ways to run a database.

| Task | Database on an EC2 machine you run | DynamoDB (managed) |
|---|---|---|
| Physical security of the data centre | AWS | AWS |
| Patching the operating system | You | AWS |
| Patching the database software | You | AWS |
| Choosing who may read the table | You | You |
| Deciding whether data is encrypted | You | You (AWS encrypts by default, you choose keys and access) |

The more managed the service, the more rows move to AWS. The access row never moves: deciding who may read your data is always yours.

**Python check.** This idea has no API to call. Its Python counterpart is the IAM work in section 3 and the bucket protection in item `s3-protect-and-share` (section 5.3): both are "in the cloud" tasks that only you can do.

**Common mistake.** "It is on AWS, so it is secure." A bucket that you make public is public; AWS did not make that choice. The bill and the breach report both arrive at your account.

**Check yourself.** You run a training job on EC2 and the operating system has an unpatched vulnerability. Who is responsible?

<details><summary>Worked solution</summary>

You are. On EC2 you manage the guest operating system. AWS is responsible for the hardware and the virtualisation layer underneath it.

</details>

### 1.3 Pay-per-use and why bills surprise people

**Plain words.** **Pay-per-use** means each service counts something (hours, gigabytes, requests) and charges a price per unit. Each counted quantity is a **pricing dimension**. Bills surprise people for four reasons:

1. **Things that exist cost money even when idle.** A NAT gateway, a public IPv4 address and a disk are charged by the hour or by the gigabyte-month while they exist.
2. **Many small dimensions add up.** One service can have five or six dimensions. You might know the hourly price and forget the per-gigabyte price.
3. **Data leaving AWS is charged.** **[from docs]** [EC2 On-Demand pricing, data transfer](https://aws.amazon.com/ec2/pricing/on-demand/) (accessed 2026-12-08) lists a free allowance of outbound data and per-gigabyte charges above it. **[from docs]** [AWS Global Network FAQ](https://aws.amazon.com/about-aws/global-infrastructure/global-network/faqs) (accessed 2026-12-08) says that data sent from the internet into AWS has no charge.
4. **Automation multiplies mistakes.** A loop that creates one resource per run creates hundreds if nobody deletes them.

**Say it aloud.** "This resource is billed per hour while it exists, plus per gigabyte it processes."

**How to think.** For every resource: (1) What are its pricing dimensions? (2) Which ones run while I am asleep? (3) Which one grows with traffic? (4) What alert tells me early?

**Worked example.** Section 10's workload has five priced lines. You will compute them in item `cost-estimator`. For now, notice the shape: two lines are charged per hour of existence, one per gigabyte processed, one per request, and one per GB-second of function duration.

**Python check.** Item `forgotten-resource` (section 1.1) already showed how an hourly charge becomes a monthly one. Section 10.3 builds the full estimator.

**Common mistake.** Reading only the headline price. The fix is to list every dimension from the service's pricing page before you create the resource. Section 10.1 gives a table.

**Check yourself.** Name two charges that continue while your code is not running.

<details><summary>Worked solution</summary>

Any two of: a NAT gateway (hourly), a public IPv4 address (hourly), an EBS disk or S3 data (per gigabyte-month), a stopped instance's disk. Each is charged for existing, not for doing work.

</details>

## 2 Accounts, Regions and names

### 2.1 The AWS account and the root user

**Plain words.** An **AWS account** is a container for resources and a unit of billing. Everything you create lives in exactly one account, and that account receives the bill. When you sign up, you get one identity with complete power. **[from docs]** [AWS account root user](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_root-user.html) (accessed 2026-12-08) says this identity "has complete access to all AWS services and resources in the account" and "is called the AWS account root user". The same page says: "We strongly recommend that you don't use the root user for your everyday tasks".

Why lock it away? You cannot attach an identity-based policy or a permissions boundary to root. That does not exempt root from all access controls. Applicable resource policies and VPC endpoint policies can restrict its requests. AWS Organizations can also impose service control policies (SCPs) on member-account identities and resource control policies (RCPs) on supported member-account resources. **[from docs]** [Policies and the root user](https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies.html#access_policies-root) (accessed 2026-12-08) describes these distinctions. Some recovery actions have exceptions: **[from docs]** [S3 DeleteBucketPolicy](https://docs.aws.amazon.com/AmazonS3/latest/API/API_DeleteBucketPolicy.html) (accessed 2026-12-08) lets a bucket's account root get, replace or delete its bucket policy despite a deny in that policy; endpoint and Organizations policies can still block those actions. If someone steals its password, they own the account, its data and its bill. So you use it for the few tasks that need it, then put it away. The same page lists those tasks under **[from docs]** [Tasks that require root user credentials](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_root-user.html#root-user-tasks) (accessed 2026-12-08); examples are changing the account's root email and password, closing the account, and activating IAM access to the Billing console.

**[from docs]** [Root user best practices](https://docs.aws.amazon.com/IAM/latest/UserGuide/root-user-best-practices.html) (accessed 2026-12-08) adds the rules that matter on day one. It says "All AWS account types (standalone, management, and member accounts) require MFA to be configured for their root user", with a grace period of 14 days after the first sign-in attempt, and it says "We strongly recommend that you do not create access keys for your root user". MFA, multi-factor authentication, means a second proof of identity beyond the password; section 3.7 explains it.

**Say it aloud.** "The root user is the account's master key. I protect it with a strong password and MFA, I never give it access keys, and I sign in with it only for root-only tasks."

**How to think.** (1) Is this task on the root-only list? If not, use a normal identity. (2) Is root MFA on? (3) Does the root email go to a mailbox more than one person can reach, so the account survives one person leaving?

**Worked example.** Your first session in a new account, in order: sign in as root; register MFA for root; create an administrative identity for daily work (AWS recommends IAM Identity Center, section 3.7); set a budget alert (section 10.2); sign out of root. From then on you sign in as the administrative identity.

**Python check.** None: the root user should never run code. The opposite case is item `who-am-i` (section 4.2), which shows how to ask AWS which identity your code is using, so you notice if it is ever the root user. A root user's ARN ends in `:root`; section 2.3 shows how to read that.

**Common mistake.** Creating root access keys "just to get started" and pasting them into a script. Those keys carry root privileges. You cannot limit them with an identity-based policy or a permissions boundary; the other controls and recovery exceptions above still apply. If they reach a Git repository, anyone who reads it owns your account.

**Check yourself.** Name one task that requires the root user and one common task that does not.

<details><summary>Worked solution</summary>

Requires root: closing the account (or changing the root email or password, or activating IAM access to billing). Does not require root: creating an S3 bucket, launching an EC2 instance, or creating IAM roles. A normal identity with the right permissions does those.

</details>

### 2.2 Regions, Availability Zones, and global versus regional services

**Plain words.** AWS runs data centres in many places. A **Region** is a geographic area with its own separate set of data centres, named by a code such as `us-east-1` (US East, N. Virginia). An **Availability Zone (AZ)** is one or more data centres inside a Region, with their own power and networking. **[from docs]** [AWS Availability Zones](https://docs.aws.amazon.com/global-infrastructure/latest/regions/aws-availability-zones.html) (accessed 2026-12-08) states: "Each Region has at least three Availability Zones." The same page says the code for an AZ "is its Region code followed by a letter identifier", for example `us-east-1a`, and warns that "your account might have a different number of available Availability Zones in a Region than another account does."

Most services are **regional**: a bucket, an instance or a queue lives in one Region, and you must name the Region when you call the API. A few are **global**. **[from docs]** [AWS Fault Isolation Boundaries, global services](https://docs.aws.amazon.com/whitepapers/latest/aws-fault-isolation-boundaries/global-services.html) (accessed 2026-12-08) says some services have a scope that "is considered global. This is because their resources aren't Region-specific", and lists IAM, AWS Organizations, Route 53 and CloudFront among them. An IAM role you create is visible from every Region.

A **partition** is a group of Regions with its own separate copy of AWS: `aws` for the standard Regions, `aws-cn` for China, `aws-us-gov` for GovCloud. An identity in one partition cannot act in another.

**Say it aloud.** "This bucket lives in the Region us-east-1. This instance lives in the Availability Zone us-east-1a. IAM is global, so my role exists everywhere in the aws partition."

**How to think.** (1) Which Region holds my data, and is it close to me and allowed by any rules I must follow? (2) Is this service regional or global? (3) If one AZ fails, does my workload survive? (4) When I clean up, have I checked every Region I used?

**Worked example.** You create a bucket in `us-east-1` and an instance in `eu-west-1`. A listing of instances in `us-east-1` shows nothing, and you might think the instance is gone. It is not: it is billed in `eu-west-1`. Region is part of the address of every regional resource.

**Python check.** Item `regions-and-zones` lists partitions and Regions from data files installed with botocore (no network), then asks the mock for the AZs in `us-east-1`. Every boto3 example from here on starts with the same safety preamble; section 4.3 explains it line by line. For now, read it as "use fake keys and empty config files".

File: [`items/s03_regions_and_zones.py`](../code/cloud/aws/items/s03_regions_and_zones.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import boto3
from moto import mock_aws

session = boto3.Session()
# Region lists come from data files installed with botocore: no network call.
print("partitions:", session.get_available_partitions())
ec2_regions = session.get_available_regions("ec2")
print("EC2 Regions known to this botocore:", len(ec2_regions))
print("first five:", ec2_regions[:5])
print("IAM, regional endpoints only:", session.get_available_regions("iam"))
print("IAM, including global:",
      session.get_available_regions("iam", allow_non_regional=True))

with mock_aws():                         # fake AWS, inside this process only
    ec2 = boto3.client("ec2", region_name="us-east-1")
    zones = ec2.describe_availability_zones()["AvailabilityZones"]
    for z in zones[:3]:
        print(z["ZoneName"], z["ZoneId"], z["State"])
    print("zones in the mock's us-east-1:", len(zones))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item regions-and-zones
```

**[run here]** Output:

```text
partitions: ['aws', 'aws-cn', 'aws-us-gov', 'aws-iso', 'aws-iso-b', 'aws-iso-e', 'aws-iso-f', 'aws-eusc']
EC2 Regions known to this botocore: 34
first five: ['af-south-1', 'ap-east-1', 'ap-east-2', 'ap-northeast-1', 'ap-northeast-2']
IAM, regional endpoints only: []
IAM, including global: ['aws-global', 'aws-global-fips', 'iam', 'iam-fips']
us-east-1a use1-az6 available
us-east-1b use1-az1 available
us-east-1c use1-az2 available
zones in the mock's us-east-1: 6
```

Read the output. botocore 1.44.21 knows eight partitions and 34 Regions for EC2 in the standard partition. IAM has no regional endpoints, only global ones (`aws-global`): that is what "global service" looks like in the SDK. The mock reports six AZs in `us-east-1` and prints each AZ's **AZ ID** (`use1-az6`). The AWS page above says AZ IDs identify the same physical location in every account, while AZ names such as `us-east-1a` may map differently in different accounts. The page dates this: in the oldest Regions, accounts created before November 2025 each got their own mapping of names to locations, and accounts created from November 2025 on get the same mapping. So when two accounts must agree on a location, compare AZ IDs, not AZ names. The mock's counts are the mock's; your real account may differ.

The CLI equivalent **[from docs]**, not run:

```bash
aws ec2 describe-availability-zones --region us-east-1
```

**[from docs]** [aws ec2 describe-availability-zones reference](https://docs.aws.amazon.com/cli/latest/reference/ec2/describe-availability-zones.html) (accessed 2026-12-08)

**Common mistake.** Forgetting the Region. With no Region configured, boto3 raises `botocore.exceptions.NoRegionError: You must specify a region.` Read it literally: the client does not know which Region's endpoint to call. Set `AWS_DEFAULT_REGION`, pass `region_name=`, or set `region` in a profile (section 4.2).

**Check yourself.** You created a queue yesterday and today `list_queues()` returns nothing. Give two explanations to check, in order.

<details><summary>Worked solution</summary>

First, the client is pointed at a different Region from the one you used yesterday: check `client.meta.region_name`. Second, you are using a different account or identity: run `get_caller_identity()` (section 4.2). Only after both checks should you suspect deletion.

</details>

### 2.3 ARNs taken apart, field by field

**Plain words.** Every AWS resource has a full name called an **Amazon Resource Name (ARN)**. Policies (section 3) refer to resources by ARN, so you must read ARNs fluently. **[from docs]** [IAM identifiers, ARN format](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference-arns.html#arns-syntax) (accessed 2026-12-08) gives the general format:

```text
arn:partition:service:region:account-id:resource-id
arn:partition:service:region:account-id:resource-type/resource-id
arn:partition:service:region:account-id:resource-type:resource-id
```

The fields, in order:

| Field | Meaning | Example |
|---|---|---|
| `arn` | Always the literal text `arn` | `arn` |
| partition | Which copy of AWS | `aws` |
| service | The service namespace | `iam`, `s3`, `ec2` |
| region | The Region, or empty for global resources | `us-east-1`, or nothing |
| account-id | The 12-digit account that owns it, or empty | `123456789012` |
| resource | What it is, in the service's own format | `user/johndoe` |

Some fields are empty on purpose. **[from docs]** [IAM identifiers](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_identifiers.html#identifiers-arns) (accessed 2026-12-08) says of the Region field: "For IAM resources, this is always kept blank", because IAM is global. S3 bucket and object ARNs omit both Region and account, as in `arn:aws:s3:::amzn-s3-demo-bucket`, because bucket names are already unique within the partition (**[from docs]** [How Amazon S3 works with IAM](https://docs.aws.amazon.com/AmazonS3/latest/userguide/security_iam_service-with-iam.html#using-with-s3-actions-related-to-buckets) (accessed 2026-12-08)). The two colons in a row are empty fields, not a typo.

**Say it aloud.** For `arn:aws:iam::123456789012:user/johndoe` say: "ARN, partition aws, service IAM, no Region, account one-two-three…-one-two, resource type user, name johndoe." For `arn:aws:s3:::amzn-s3-demo-bucket/photos/cat.png` say: "S3, no Region, no account, bucket amzn-s3-demo-bucket, object key photos slash cat dot png."

**How to think.** (1) Which service? (2) Is the Region empty because the service is global, or filled in? (3) Whose account? Is it mine? (4) What resource type, and does the ID contain further separators (paths, versions, aliases)?

**Worked example.** Take `arn:aws:lambda:us-east-1:123456789012:function:my-function:PROD`. Split on the first five colons only: `arn`, `aws`, `lambda`, `us-east-1`, `123456789012`, and the rest `function:my-function:PROD`. The resource part uses `:` as its separator, so the type is `function` and the ID is `my-function:PROD`, where `PROD` is an alias of the function. Splitting on every colon would break the ID into pieces; that is why the parser below splits at most five times.

**Python check.** Item `arn-parser` writes a small parser and tests it on documented formats. `arn.split(":", 5)` splits at most five times, so the resource part keeps any colons it contains. For S3 the parser reports the bucket and key, because S3 uses `/` between bucket and key rather than between type and ID.

File: [`items/s02_arn_parser.py`](../code/cloud/aws/items/s02_arn_parser.py)

```python
def parse_arn(arn):
    """Split an Amazon Resource Name into its documented fields.

    Format: arn:partition:service:region:account-id:resource
    The resource part is one of: resource-id, resource-type/resource-id,
    or resource-type:resource-id. S3 is special: "bucket/key".
    """
    parts = arn.split(":", 5)            # at most 6 pieces; the resource may contain ":"
    if len(parts) != 6 or parts[0] != "arn":
        raise ValueError(f"not an ARN: {arn!r}")
    _, partition, service, region, account, resource = parts
    if not partition or not service or not resource:
        raise ValueError(f"missing partition, service or resource: {arn!r}")
    fields = {"partition": partition, "service": service,
              "region": region, "account": account,
              "resource_type": None, "resource_id": resource}
    if service == "s3":                  # arn:aws:s3:::bucket or arn:aws:s3:::bucket/key
        bucket, _, key = resource.partition("/")
        fields.update(resource_type="bucket" if not key else "object",
                      resource_id=resource, bucket=bucket, key=key or None)
        return fields
    cut = [i for i in (resource.find("/"), resource.find(":")) if i != -1]
    if cut:                              # split at whichever separator comes first
        i = min(cut)
        fields.update(resource_type=resource[:i], resource_id=resource[i + 1:])
    return fields


examples = [
    "arn:aws:iam::123456789012:user/johndoe",
    "arn:aws:sns:us-east-1:123456789012:example-sns-topic-name",
    "arn:aws:ec2:us-east-1:123456789012:vpc/vpc-0e9801d129EXAMPLE",
    "arn:aws:s3:::amzn-s3-demo-bucket/photos/cat.png",
    "arn:aws:lambda:us-east-1:123456789012:function:my-function:PROD",
]
for arn in examples:
    f = parse_arn(arn)
    print(arn)
    print(f"  service={f['service']} region={f['region'] or '(none)'} "
          f"account={f['account'] or '(none)'}")
    print(f"  type={f['resource_type']} id={f['resource_id']}")

try:
    parse_arn("aws:s3:::missing-prefix")
except ValueError as err:
    print("ValueError:", err)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item arn-parser
```

**[run here]** Output:

```text
arn:aws:iam::123456789012:user/johndoe
  service=iam region=(none) account=123456789012
  type=user id=johndoe
arn:aws:sns:us-east-1:123456789012:example-sns-topic-name
  service=sns region=us-east-1 account=123456789012
  type=None id=example-sns-topic-name
arn:aws:ec2:us-east-1:123456789012:vpc/vpc-0e9801d129EXAMPLE
  service=ec2 region=us-east-1 account=123456789012
  type=vpc id=vpc-0e9801d129EXAMPLE
arn:aws:s3:::amzn-s3-demo-bucket/photos/cat.png
  service=s3 region=(none) account=(none)
  type=object id=amzn-s3-demo-bucket/photos/cat.png
arn:aws:lambda:us-east-1:123456789012:function:my-function:PROD
  service=lambda region=us-east-1 account=123456789012
  type=function id=my-function:PROD
ValueError: not an ARN: 'aws:s3:::missing-prefix'
```

The test file checks this parser against a table of more cases, including an IAM user with a path (`user/division/name`), a malformed ARN with too few fields, and a China-partition ARN.

**Common mistake.** Writing the S3 ARN with a Region and account, for example `arn:aws:s3:us-east-1:123456789012:my-bucket`. A policy that uses it matches nothing, so access is denied, and the error says only that access was denied. When a policy "should" work and does not, compare its ARNs field by field with the documented format.

**Check yourself.** Parse `arn:aws:ec2:eu-west-1:123456789012:instance/i-0abc` by hand. Then say which field is empty in `arn:aws:iam::123456789012:role/deploy`, and why.

<details><summary>Worked solution</summary>

Partition `aws`, service `ec2`, Region `eu-west-1`, account `111122223333`, resource type `instance`, ID `i-0abc`. In the role ARN the Region is empty because IAM is a global service; the page says the Region "is always kept blank" for IAM resources.

</details>

## 3 Identity and Access Management (IAM), in depth

Everything else in AWS depends on IAM. Every request to every service is checked by IAM before anything happens. If you understand this section, most "access denied" errors become readable.

### 3.1 Principals: users, groups and roles

**Plain words.** **IAM** is the AWS service that decides who may do what to which resource. A **principal** is an identity that can make a request: a person, a program, or an AWS service acting for you. IAM has three building blocks:

- An **IAM user** is a long-lived identity for one person or program. It can have a password for the console and **access keys** (an access key ID plus a secret access key) for programs. Those credentials do not expire on their own.
- An **IAM group** is a named collection of users. You attach permissions to the group, and every member gets them. **[from docs]** [IAM user groups](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_groups.html) (accessed 2026-12-08) explains that a group is not an identity that can be named as a principal in a policy; it only collects users.
- An **IAM role** is an identity with permissions but no password and no long-lived keys. Someone or something **assumes** the role and receives **temporary credentials** that expire. **[from docs]** [IAM roles](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles.html) (accessed 2026-12-08) describes roles this way.

A **policy** is a JSON document that grants or denies permissions; section 3.2 reads one. Permissions attach to users, groups and roles.

**Say it aloud.** "Ada is an IAM user in the group lesson-readers; the group's policy lets members read objects in the lesson bucket. The role lesson-analyst can be assumed by principals in my account; once assumed, it may list the bucket."

**How to think.** (1) Is the caller a human or a program? Humans should sign in through IAM Identity Center (section 3.7); programs running on AWS should use roles. (2) Does this identity need credentials that never expire? Almost never. (3) Should the permission live on a group or role so it can be reused and audited?

**Worked example.** A team of three people needs read access to one bucket. Bad: three users, each with a copy of the same inline policy, each with access keys. Better: one group with one policy, three members, no access keys. Best for humans: Identity Center users who receive temporary credentials when they sign in (section 3.7). For a program that runs on EC2: a role attached to the instance (section 6.1).

**Python check.** Item `iam-users-groups-roles` creates a group with a policy, a user in that group, and a role with a **trust policy** (who may assume it) and a **permissions policy** (what it may do).

File: [`items/s06_iam_users_groups_roles.py`](../code/cloud/aws/items/s06_iam_users_groups_roles.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import json

import boto3
from moto import mock_aws

with mock_aws():
    iam = boto3.client("iam")

    # A group holds permissions; users join groups. A group is not a principal.
    iam.create_group(GroupName="lesson-readers")
    iam.put_group_policy(
        GroupName="lesson-readers", PolicyName="read-lesson-bucket",
        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{
            "Effect": "Allow", "Action": "s3:GetObject",
            "Resource": "arn:aws:s3:::lesson-data-123456789012/*"}]}))
    user = iam.create_user(UserName="ada")["User"]
    iam.add_user_to_group(GroupName="lesson-readers", UserName="ada")
    print("user ARN :", user["Arn"])
    print("ada's groups:", [g["GroupName"] for g in
                            iam.list_groups_for_user(UserName="ada")["Groups"]])

    # A role has no password and no keys. Its TRUST policy says who may assume it.
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow",
        "Principal": {"AWS": "arn:aws:iam::123456789012:root"},
        "Action": "sts:AssumeRole"}]}
    role = iam.create_role(RoleName="lesson-analyst",
                           AssumeRolePolicyDocument=json.dumps(trust),
                           MaxSessionDuration=3600)["Role"]
    # Its PERMISSIONS policy says what the role may do once assumed.
    iam.put_role_policy(
        RoleName="lesson-analyst", PolicyName="list-lesson-bucket",
        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{
            "Effect": "Allow", "Action": "s3:ListBucket",
            "Resource": "arn:aws:s3:::lesson-data-123456789012"}]}))
    print("role ARN :", role["Arn"])
    print("trusted principal:",
          role["AssumeRolePolicyDocument"]["Statement"][0]["Principal"])
    print("role inline policies:",
          iam.list_role_policies(RoleName="lesson-analyst")["PolicyNames"])
    print("ada's access keys:",
          iam.list_access_keys(UserName="ada")["AccessKeyMetadata"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item iam-users-groups-roles
```

**[run here]** Output:

```text
user ARN : arn:aws:iam::123456789012:user/ada
ada's groups: ['lesson-readers']
role ARN : arn:aws:iam::123456789012:role/lesson-analyst
trusted principal: {'AWS': 'arn:aws:iam::123456789012:root'}
role inline policies: ['list-lesson-bucket']
ada's access keys: []
```

Read the output. The user ARN and role ARN both have an empty Region field, because IAM is global. The trusted principal `arn:aws:iam::123456789012:root` means "this account": any principal in the account whose own policies allow `sts:AssumeRole` on this role. It does not mean only the root user. The last line matters most: Ada has no access keys. The script never created any, and neither should you.

The CLI equivalent **[from docs]**, not run (`trust.json` and `perms.json` hold the two JSON documents from the script):

```bash
aws iam create-role --role-name lesson-analyst --assume-role-policy-document file://trust.json
aws iam put-role-policy --role-name lesson-analyst --policy-name list-lesson-bucket --policy-document file://perms.json
```

**[from docs]** [aws iam create-role reference](https://docs.aws.amazon.com/cli/latest/reference/iam/create-role.html) (accessed 2026-12-08) **[from docs]** [aws iam put-role-policy reference](https://docs.aws.amazon.com/cli/latest/reference/iam/put-role-policy.html) (accessed 2026-12-08)

**What it costs / how to undo it.** IAM users, groups, roles and policies have no charge (IAM is a feature of the account). Undo in reverse order: remove the user from the group, delete the user's inline policies, delete the user, delete the group's policy, delete the group; for the role, delete its inline policies, detach managed policies, then delete the role. Item `inventory-teardown` (section 14) shows the role order in code.

**Common mistake.** Trying to delete a role that still has policies. The [error gallery](../code/cloud/aws/mock_error_gallery.py) provokes it **[run here]**:

```text
An error occurred (DeleteConflict) when calling the DeleteRole operation: Cannot delete entity, must delete policies first.
```

Read the three parts of every boto3 error message the same way: the code in parentheses (`DeleteConflict`), the API operation that failed (`DeleteRole`), and the human message. Here the message says "children before parents": remove what is attached, then the thing itself. The gallery output is saved in the evidence directory (local/historical artifact omitted).

**Check yourself.** Why can a bucket policy not grant access to a group by naming the group as its principal? What do you do instead?

<details><summary>Worked solution</summary>

A group is not a principal: no request is ever made "as a group". Requests come from users or role sessions. Instead, attach an identity-based policy to the group (its members receive it), or name the specific users or roles in the bucket policy.

</details>

### 3.2 A policy document, read aloud statement by statement

**Plain words.** An IAM **policy** is a JSON document. **[from docs]** [IAM JSON policy elements](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements.html) (accessed 2026-12-08) defines its elements. The ones you meet first:

| Element | Meaning |
|---|---|
| `Version` | The policy language version. Use `"2012-10-17"`, the current one (**[from docs]** [Version element](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_version.html) (accessed 2026-12-08)). It is a fixed label, not today's date. |
| `Statement` | A list of statements. Each statement is one rule. |
| `Sid` | An optional statement ID: a label for humans. |
| `Effect` | `Allow` or `Deny`. |
| `Action` | Which API actions, written `service:ActionName`, such as `s3:GetObject`. |
| `Resource` | Which resources, by ARN. `*` and `?` are wildcards. |
| `Condition` | Optional extra tests on the request, such as "only over TLS". |
| `Principal` | Who the statement applies to. Only in resource-based policies (section 3.3). |

**[from docs]** [Action element](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_action.html) (accessed 2026-12-08) says: "The prefix and the action name are case insensitive. For example, `iam:ListAccessKeys` is the same as `IAM:listaccesskeys`." Resource ARNs, by contrast, are matched with their case: an S3 key `RUNS/a.json` is not `runs/a.json`.

**Say it aloud.** Read a statement as one sentence: "This statement *allows* (or *denies*) *these actions* on *these resources*, *only when these conditions hold*." Item `policy-read-aloud` does exactly this.

**How to think.** For every statement: (1) Allow or Deny? (2) Which actions, and is there a wildcard that grants more than I meant? (3) Which resources? Is the ARN exactly right (bucket ARN for bucket actions, object ARN for object actions)? (4) What conditions narrow it, and what happens when the condition's key is missing from the request?

**Worked example.** S3 has two kinds of resource: the bucket and the objects in it. `s3:ListBucket` acts on the bucket, so its resource is `arn:aws:s3:::lesson-data-123456789012`. `s3:GetObject` acts on objects, so its resource is `arn:aws:s3:::lesson-data-123456789012/runs/*`. Mixing them up is the most common S3 policy bug: the policy looks right and grants nothing.

**Python check.** Item `policy-read-aloud` parses a three-statement policy and prints each statement as an English sentence.

File: [`items/s04_policy_read_aloud.py`](../code/cloud/aws/items/s04_policy_read_aloud.py)

```python
import json

policy_text = """
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListOnlyTheLessonBucket",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::lesson-data-123456789012"
    },
    {
      "Sid": "ReadWriteObjectsUnderRuns",
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::lesson-data-123456789012/runs/*"
    },
    {
      "Sid": "DenyAnyRequestWithoutTLS",
      "Effect": "Deny",
      "Action": "s3:*",
      "Resource": ["arn:aws:s3:::lesson-data-123456789012",
                   "arn:aws:s3:::lesson-data-123456789012/*"],
      "Condition": {"Bool": {"aws:SecureTransport": "false"}}
    }
  ]
}
"""


def as_list(value):
    return value if isinstance(value, list) else [value]


def read_aloud(statement):
    verb = "allows" if statement["Effect"] == "Allow" else "denies"
    actions = " and ".join(as_list(statement["Action"]))
    resources = " and ".join(as_list(statement["Resource"]))
    sentence = f"This statement {verb} {actions} on {resources}"
    for operator, pairs in statement.get("Condition", {}).items():
        for key, value in pairs.items():
            sentence += f", only when {key} {operator} {value!r}"
    return sentence + "."


policy = json.loads(policy_text)        # a policy is JSON text; parse it first
print("Version:", policy["Version"])
for number, statement in enumerate(policy["Statement"], start=1):
    print(f"{number}. [{statement.get('Sid', 'no Sid')}]")
    print("  ", read_aloud(statement))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item policy-read-aloud
```

**[run here]** Output:

```text
Version: 2012-10-17
1. [ListOnlyTheLessonBucket]
   This statement allows s3:ListBucket on arn:aws:s3:::lesson-data-123456789012.
2. [ReadWriteObjectsUnderRuns]
   This statement allows s3:GetObject and s3:PutObject on arn:aws:s3:::lesson-data-123456789012/runs/*.
3. [DenyAnyRequestWithoutTLS]
   This statement denies s3:* on arn:aws:s3:::lesson-data-123456789012 and arn:aws:s3:::lesson-data-123456789012/*, only when aws:SecureTransport Bool 'false'.
```

Statement 3 is a guard: it denies every S3 action on the bucket and its objects when the request did not use TLS (`aws:SecureTransport` is `false`). TLS is the encryption behind `https://`. Statement 1 lists only the bucket; statement 2 reads and writes only under `runs/`.

**Common mistake.** Writing `"Version": "2026-12-08"` because it "looks like a date". The version is a fixed language label. Use `"2012-10-17"`.

**Check yourself.** Read this statement aloud and say which ARN is wrong: `{"Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::lesson-data-123456789012"}`.

<details><summary>Worked solution</summary>

"This statement allows s3:GetObject on the bucket lesson-data-123456789012." The resource is the bucket, but `GetObject` acts on objects, so it matches no object and grants nothing. Use `arn:aws:s3:::lesson-data-123456789012/*` (or a narrower prefix).

</details>

### 3.3 Identity-based and resource-based policies

**Plain words.** A policy can be attached in two places.

- An **identity-based policy** is attached to a user, group or role. It says what *that identity* may do. It has no `Principal` element, because the principal is whoever it is attached to.
- A **resource-based policy** is attached to a resource, such as a bucket policy or a queue policy. It says *who* may do what to *this resource*, so it must name a `Principal`. **[from docs]** [Principal element](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_principal.html) (accessed 2026-12-08): "You must use the `Principal` element in resource-based policies."

A role's **trust policy** is a resource-based policy on the role: it names who may assume it (section 3.6). **[from docs]** [Identity-based and resource-based policies](https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies_identity-vs-resource.html) (accessed 2026-12-08) compares the two kinds.

Within one account, an allow in either kind of policy can be enough for many services, but there are documented exceptions: role trust policies and KMS key policies must explicitly allow the principal (for a role, an identity policy that allows `sts:AssumeRole` is never enough by itself; section 3.6 gives the full rule). Across two accounts, both sides must allow: the caller's identity policy and the resource's policy (**[from docs]** [Policy evaluation basics](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic_policy-eval-basics.html) (accessed 2026-12-08)).

**Say it aloud.** "The identity policy on Ada says Ada may read the bucket. The bucket policy says the bucket refuses anyone who is not using TLS."

**How to think.** (1) Is the caller in the same account as the resource? (2) What do the caller's identity policies say? (3) Does the resource have its own policy, and does it name this caller or deny something? (4) If cross-account: do both sides allow?

**Worked example.** Item `s3-protect-and-share` (section 5.3) attaches a resource-based bucket policy with `"Principal": "*"` and `"Effect": "Deny"`. `Principal: "*"` means "anyone", which is safe here only because the effect is Deny. The same principal with Allow would make the bucket public, and Block Public Access (section 5.3) exists to stop exactly that.

**Python check.** See item `s3-protect-and-share` in section 5.3 (bucket policy) and item `iam-users-groups-roles` above (identity policies on a group and a role).

**Common mistake.** Putting a `Principal` element in an identity-based policy. The Principal page says: "You cannot use the `Principal` element in an identity-based policy." Real IAM rejects such a document (the exact error text is **(unverified)** here). The mock does not: the error gallery prints `Principal inside an identity-based policy: accepted by the mock (no error)` **[run here]**. This is a mock gap worth remembering: moto checks that your code calls the API correctly, not that your policies are valid.

**Check yourself.** Account A owns a bucket. A role in account B has an identity policy allowing `s3:GetObject` on that bucket. The bucket has no bucket policy. Can the role read the objects?

<details><summary>Worked solution</summary>

No. Across accounts both sides must allow. Account A's bucket policy must also grant the role (or its account) `s3:GetObject`.

</details>

### 3.4 How AWS decides: explicit deny, then allow, then default deny

**Plain words.** For each request, AWS collects every policy that applies and decides in three steps. **[from docs]** [Policy evaluation, deny and allow](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic_policy-eval-denyallow.html) (accessed 2026-12-08) summarises it: by default a request is denied; "An explicit deny overrides an explicit allow"; and an explicit allow overrides the default deny. As a procedure:

1. If any applicable statement **denies** the request, the answer is **explicit deny**. Stop.
2. Otherwise, if any applicable statement **allows** it, the answer is **allow**.
3. Otherwise the answer is **implicit deny**: nothing said yes, so the answer is no.

AWS's full logic has more policy types: service control policies (SCPs) and resource control policies (RCPs) from AWS Organizations, permissions boundaries, and session policies. Each can only narrow what the others allow (**[from docs]** [Policy evaluation logic](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic.html) (accessed 2026-12-08)). The enterprise lesson introduces SCPs.

Conditions follow their own rules. **[from docs]** [Conditions with multiple keys or values](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-logic-multiple-context-keys-or-values.html) (accessed 2026-12-08): several condition operators "are evaluated using a logical `AND`", and several values for one key "are evaluated using a logical `OR`". Its tables also show that when a key used in a `StringEquals` condition is missing from the request, the result is "No match". That rule has a mirror image you must know before you write a Deny. The IAM condition-operators page (<https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_condition_operators.html>, read in review on 2026-12-08) says that for ordinary operators a missing key means "the values do not match and the condition is *false*", but for a negated operator such as `StringNotEquals` or `StringNotLike`, when "the right key is not present, the condition is *true*". Think of it as a question: "is the key's value different from X?" A key that is absent is certainly not equal to X, so the answer is yes. The consequence: a Deny written with a negated operator also fires on every request that does not carry the key at all. The teaching model below covers only the four ordinary operators, where missing means no match.

**Say it aloud.** "Deny wins. Then allow. If nobody said anything, the answer is no."

**How to think.** When you predict a decision: (1) List every statement whose action, resource and condition all match the request. (2) Is any of them a Deny? Then denied. (3) Is any an Allow? Then allowed. (4) Otherwise denied by default. When a decision surprises you, step (1) is where the mistake is: an ARN or action that you thought matched does not.

**Worked example.** Ada's policies: an Allow for `s3:GetObject` on `…/runs/*` and the TLS guard from section 3.2. Request: `s3:GetObject` on `…/runs/a.json` over plain HTTP. Step 1: the guard matches (S3 action, bucket object, `aws:SecureTransport` is `false`), and it is a Deny. Answer: explicit deny. The Allow also matched, and it does not matter.

**Python check.** Item `policy-evaluator` implements the three steps for a small subset of the language. **It is a teaching model, not AWS's evaluator.** It handles one account and identity-based statements with `Effect`, `Action`, `Resource` and four condition operators. Condition-key names ignore case; value matching follows the operator, so `StringEquals` still distinguishes `Ada` from `ada`. **[from docs]** [IAM Condition element](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_condition.html) (accessed 2026-12-08). It ignores SCPs, RCPs, permissions boundaries, session policies, resource-based policies, `NotAction`, `NotResource` and policy variables. Use it to train your reading, never to decide real access.

File: [`items/s05_policy_evaluator.py`](../code/cloud/aws/items/s05_policy_evaluator.py)

```python
# A TEACHING MODEL of IAM policy evaluation for one account and
# identity-based policies only. It is NOT AWS's full logic: it ignores
# SCPs, RCPs, permissions boundaries, session policies, resource-based
# policies, NotAction/NotResource, policy variables and most operators.
import re


def as_list(value):
    return value if isinstance(value, list) else [value]


def wildcard_match(pattern, text, ignore_case=False):
    """'*' matches any run of characters, '?' matches one character."""
    regex = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c)
                    for c in pattern)
    flags = re.IGNORECASE if ignore_case else 0
    return re.fullmatch(regex, text, flags) is not None


def condition_holds(condition, context):
    """Every operator block must hold (AND); any listed value may match (OR)."""
    context = {key.casefold(): value for key, value in context.items()}
    for operator, pairs in condition.items():
        for key, wanted in pairs.items():
            key = key.casefold()         # IAM condition-key names ignore case; values do not
            if key not in context:       # a missing key never satisfies these operators
                return False
            actual, wanted = context[key], as_list(wanted)
            if operator == "StringEquals":
                ok = any(actual == w for w in wanted)
            elif operator == "StringLike":
                ok = any(wildcard_match(w, actual) for w in wanted)
            elif operator == "Bool":
                ok = any(str(actual).lower() == str(w).lower() for w in wanted)
            elif operator == "NumericLessThan":
                ok = any(float(actual) < float(w) for w in wanted)
            else:
                raise ValueError(f"operator not in this teaching model: {operator}")
            if not ok:
                return False
    return True


def statement_applies(statement, action, resource, context):
    return (any(wildcard_match(a, action, ignore_case=True)    # actions ignore case
                for a in as_list(statement["Action"]))
            and any(wildcard_match(r, resource)                 # ARNs keep case
                    for r in as_list(statement["Resource"]))
            and condition_holds(statement.get("Condition", {}), context))


def evaluate(policies, action, resource, context=None):
    """Return 'EXPLICIT DENY', 'ALLOW' or 'IMPLICIT DENY' (the default)."""
    context = context or {}
    matching = [s for p in policies for s in as_list(p["Statement"])
                if statement_applies(s, action, resource, context)]
    if any(s["Effect"] == "Deny" for s in matching):
        return "EXPLICIT DENY"           # step 1: any matching Deny wins
    if any(s["Effect"] == "Allow" for s in matching):
        return "ALLOW"                   # step 2: otherwise a matching Allow
    return "IMPLICIT DENY"               # step 3: nothing matched: denied by default


BUCKET = "arn:aws:s3:::lesson-data-123456789012"
reader = {"Version": "2012-10-17", "Statement": [
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
     "Resource": BUCKET + "/runs/*"},
    {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": BUCKET}]}
guard = {"Version": "2012-10-17", "Statement": [
    {"Effect": "Deny", "Action": "s3:*", "Resource": [BUCKET, BUCKET + "/*"],
     "Condition": {"Bool": {"aws:SecureTransport": "false"}}}]}
tls = {"aws:SecureTransport": "true"}

cases = [
    ("s3:GetObject", BUCKET + "/runs/a.json", tls),
    ("S3:getobject", BUCKET + "/runs/a.json", tls),
    ("s3:GetObject", BUCKET + "/secrets/key.txt", tls),
    ("s3:DeleteObject", BUCKET + "/runs/a.json", tls),
    ("s3:GetObject", BUCKET + "/runs/a.json", {"aws:SecureTransport": "false"}),
    ("s3:GetObject", BUCKET + "/RUNS/a.json", tls),
]
for action, resource, context in cases:
    decision = evaluate([reader, guard], action, resource, context)
    print(f"{decision:<14} {action:<16} {resource.split(':::')[1]}"
          f"  TLS={context['aws:SecureTransport']}")
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item policy-evaluator
```

**[run here]** Output:

```text
ALLOW          s3:GetObject     lesson-data-123456789012/runs/a.json  TLS=true
ALLOW          S3:getobject     lesson-data-123456789012/runs/a.json  TLS=true
IMPLICIT DENY  s3:GetObject     lesson-data-123456789012/secrets/key.txt  TLS=true
IMPLICIT DENY  s3:DeleteObject  lesson-data-123456789012/runs/a.json  TLS=true
EXPLICIT DENY  s3:GetObject     lesson-data-123456789012/runs/a.json  TLS=false
IMPLICIT DENY  s3:GetObject     lesson-data-123456789012/RUNS/a.json  TLS=true
```

Read each line against the three steps. Line 2 shows that action names ignore case. Line 3 is an implicit deny: no statement mentions `secrets/`. Line 4 is an implicit deny: nobody allowed `DeleteObject`. Line 5 is the explicit deny from the worked example. Line 6 is an implicit deny because `RUNS/` is not `runs/`: resource ARNs keep their case. The test file checks the evaluator on a larger table, including multiple condition values (OR), two operators (AND), a missing condition key, and a Deny that beats an Allow from a second policy.

**Common mistake.** Adding more Allow statements to fix an explicit deny. No Allow can override a Deny. Find the Deny (in an identity policy, a bucket policy, an SCP or a boundary) and narrow it.

**Check yourself.** Policy P1 allows `s3:*` on `arn:aws:s3:::data/*`. Policy P2 denies `s3:DeleteObject` on `arn:aws:s3:::data/*`. Decide: (a) `s3:GetObject` on `data/x`; (b) `s3:DeleteObject` on `data/x`; (c) `s3:GetObject` on `other/x`.

<details><summary>Worked solution</summary>

(a) Allow: P1 matches, no Deny matches. (b) Explicit deny: P2 matches, and deny wins over P1's allow. (c) Implicit deny: the bucket `other` matches neither policy.

</details>

### 3.5 Least privilege

**Plain words.** **Least privilege** means giving an identity exactly the permissions its task needs, and no more. **[from docs]** [IAM security best practices](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html) (accessed 2026-12-08) lists applying least-privilege permissions among its recommendations. The reason is damage control: if credentials leak or code misbehaves, the damage is bounded by what the identity could do.

**Say it aloud.** "This role may get and put objects under runs/ in one bucket, and list that one bucket. Nothing else."

**How to think.** (1) Which API calls does the code make? List them. (2) On which exact resources? (3) Can I narrow further with a condition (TLS only, one prefix, one tag)? (4) How will I notice when the code needs a new permission? (An access-denied error in a test, not a wildcard "just in case".)

**Worked example.** A script reads training data and writes checkpoints. Its calls: `ListBucket` on the data bucket, `GetObject` under `data/`, `PutObject` under `checkpoints/`. Its policy is three statements with three exact ARNs. Compare a policy that allows `"Action": "*"` on `"Resource": "*"`: that is full administrator access, and a bug in the script could delete every resource in the account. **Never use a wildcard-admin policy for code.**

**Python check.** Items `policy-read-aloud` and `policy-evaluator` use a least-privilege policy: `GetObject`/`PutObject` only under `runs/`, `ListBucket` only on one bucket. The evaluator shows the effect: everything outside those lines is an implicit deny.

**Common mistake.** Using `iam:PassRole` with `"Resource": "*"`. PassRole lets an identity hand a role to a service (for example, give an EC2 instance a role). With `*`, the identity can hand over *any* role, including an administrator role, and so become an administrator through the instance. Scope PassRole to the exact role ARNs (**[from docs]** [Grant a user permissions to pass a role](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_use_passrole.html) (accessed 2026-12-08)).

**Check yourself.** A Lambda function only writes log lines and reads one DynamoDB table with `GetItem`. Which actions does its role need?

<details><summary>Worked solution</summary>

`dynamodb:GetItem` on that one table's ARN, plus the CloudWatch Logs actions for writing logs (`logs:CreateLogStream` and `logs:PutLogEvents`, scoped to the function's log group; `logs:CreateLogGroup` if the group does not exist yet). Nothing else.

</details>

### 3.6 Assuming a role: STS, temporary credentials and trust policies

**Plain words.** **AWS STS** (Security Token Service) hands out temporary credentials. When a principal calls `AssumeRole`, STS always checks the role's **trust policy**: it must allow the caller. Whether the caller's *own* policies must also allow `sts:AssumeRole` on that role depends on how the trust policy names the caller. The AssumeRole page cited next gives the rule. If the trust policy names an **account** (the `:root` form used in this lesson) or the caller is in **another account**, the trust policy only delegates the decision to that account, so the caller's identity policies must also allow `sts:AssumeRole` on the role: two checks. If the caller is a user or role in the **same account** and the trust policy names that exact user or role ARN as its principal, the page says "no additional identity-based policy is required": the trust policy alone is enough. This is the same-account rule of section 3.3 (an allow in the resource-based policy can be enough) applied to a role. It is also why you should name an exact principal in a trust policy only when you mean to grant access by that act alone. When the checks pass, STS returns three values (an access key ID, a secret access key and a session token) plus an expiry time. **[from docs]** [AssumeRole API reference](https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRole.html) (accessed 2026-12-08) gives the duration rules: the value "can range from 900 seconds (15 minutes) up to the maximum session duration set for the role"; the maximum setting "can have a value from 1 hour to 12 hours"; "By default, the value is set to 3600 seconds." Assuming a role from another role's session is **role chaining**, and the same page says it "limits your AWS CLI or AWS API role session to a maximum of one hour."

**[from docs]** [IAM unique ID prefixes](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_identifiers.html#identifiers-prefixes) (accessed 2026-12-08) lists `AKIA` as the prefix for an access key and `ASIA` for temporary STS access keys, and warns that "Prefixes may vary based on when they were created."

**Say it aloud.** "Ada assumes the role lesson-analyst with session name ada-reading-logs for fifteen minutes. STS returns temporary keys starting with ASIA. Requests signed with them act as the assumed role."

**How to think.** (1) Who is the caller, and does the trust policy name them exactly, or only their account? (2) If it names only the account, or the caller is in another account: do the caller's own policies allow `sts:AssumeRole` on this role ARN? (3) How long should the session last? As short as the task needs. (4) Will the session name show up in CloudTrail so I can tell who did what? It will (section 9.2).

**Worked example.** Ada needs to list the lesson bucket for fifteen minutes. Her user has no S3 permission. The role does. She calls `AssumeRole` with a 900-second duration, gets three values, builds a new client with them, and that client acts as `assumed-role/lesson-analyst/ada-reading-logs`. After fifteen minutes the keys stop working, and nothing needs to be revoked.

**Python check.** Item `sts-assume-role` creates the role, assumes it for 900 seconds and calls `get_caller_identity` before and after.

File: [`items/s07_sts_assume_role.py`](../code/cloud/aws/items/s07_sts_assume_role.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import json
from datetime import datetime, timezone

import boto3
from moto import mock_aws

with mock_aws():
    iam = boto3.client("iam")
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow",
        "Principal": {"AWS": "arn:aws:iam::123456789012:root"},
        "Action": "sts:AssumeRole"}]}
    role_arn = iam.create_role(RoleName="lesson-analyst",
                               AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]

    sts = boto3.client("sts")
    print("before:", sts.get_caller_identity()["Arn"])
    response = sts.assume_role(RoleArn=role_arn,
                               RoleSessionName="ada-reading-logs",
                               DurationSeconds=900)       # 15 minutes
    creds = response["Credentials"]
    print("fields  :", sorted(creds))
    print("key id starts with:", creds["AccessKeyId"][:4])
    minutes_left = (creds["Expiration"] - datetime.now(timezone.utc)).total_seconds() / 60
    print(f"expires in about {round(minutes_left)} minutes")
    print("assumed-role ARN:", response["AssumedRoleUser"]["Arn"])

    # A new client that signs requests with the temporary credentials:
    as_role = boto3.client("sts",
                           aws_access_key_id=creds["AccessKeyId"],
                           aws_secret_access_key=creds["SecretAccessKey"],
                           aws_session_token=creds["SessionToken"])
    print("after :", as_role.get_caller_identity()["Arn"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item sts-assume-role
```

**[run here]** Output:

```text
before: arn:aws:sts::123456789012:user/moto
fields  : ['AccessKeyId', 'Expiration', 'SecretAccessKey', 'SessionToken']
key id starts with: ASIA
expires in about 15 minutes
assumed-role ARN: arn:aws:sts::123456789012:assumed-role/lesson-analyst/ada-reading-logs
after : arn:aws:sts::123456789012:assumed-role/lesson-analyst/ada-reading-logs
```

Three things to read. The response has exactly four credential fields. The key ID starts with `ASIA`, the temporary-key prefix. The identity after the switch is an **assumed-role ARN** with the session name at the end. One mock difference: the "before" line shows the mock's default identity, `arn:aws:sts::123456789012:user/moto`. For a real IAM user, `get-caller-identity` returns an ARN of the form `arn:aws:iam::<account>:user/<name>`. Also, moto does not check the trust policy or the caller's permissions here; real STS refuses with `AccessDenied` if a required check fails.

The CLI equivalent **[from docs]**, not run:

```bash
aws sts assume-role --role-arn arn:aws:iam::123456789012:role/lesson-analyst --role-session-name ada-reading-logs --duration-seconds 900
```

**[from docs]** [aws sts assume-role reference](https://docs.aws.amazon.com/cli/latest/reference/sts/assume-role.html) (accessed 2026-12-08)

In daily work you rarely call AssumeRole by hand. A profile with `role_arn` and `source_profile` in `~/.aws/config` makes the CLI and boto3 assume the role and refresh the credentials for you (**[from docs]** [CLI configuration files](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html#cli-configure-files-format-profile) (accessed 2026-12-08)).

**Common mistake.** Asking for a session longer than the role allows, for example `DurationSeconds=7200` on a role whose maximum is one hour. The AssumeRole page says that if you request more than the role's maximum, "the operation fails"; the value is not shortened for you. Read the error, then either shorten the request or raise the role's `MaxSessionDuration`.

**Check yourself.** A trust policy allows `arn:aws:iam::123456789012:root`. Bob is an IAM user in account 111122223333 with no IAM policies at all. Can Bob assume the role?

<details><summary>Worked solution</summary>

No. The trust policy allows the *account*, which means the account may delegate the permission. Bob's own identity policies must still allow `sts:AssumeRole` on the role, and he has none, so the result is an implicit deny on his side. Change one thing and the answer changes: if the trust policy named `arn:aws:iam::123456789012:user/bob` itself, and the role were in that same account, Bob could assume it with no identity policy at all, because the trust policy would then grant the access directly instead of delegating it to the account.

</details>

### 3.7 Long-lived keys, IAM Identity Center, SSO and MFA

**Plain words.** An IAM user's access keys never expire on their own. If one leaks (into a Git commit, a screenshot, a log file, a laptop backup), it works for an attacker until someone notices and deletes it. Temporary credentials expire by themselves, often within an hour. That is why **[from docs]** [IAM security best practices](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html) (accessed 2026-12-08) recommends that human users use federation with an identity provider to get temporary credentials, that workloads use IAM roles, and that people require MFA. For the cases that truly need long-term credentials, its heading now reads "Update access keys when needed for use cases that require long-term credentials".

**Single sign-on (SSO)** means you sign in once, with one identity, and reach several systems. **IAM Identity Center** is AWS's service for that. **[from docs]** [What is IAM Identity Center](https://docs.aws.amazon.com/singlesignon/latest/userguide/what-is.html) (accessed 2026-12-08) calls it "the AWS solution for connecting your workforce users to AWS managed applications" and other AWS resources, with the "Ability to manage workforce access to multiple AWS accounts". It was renamed: "On July 26, 2022, AWS Single Sign-On was renamed to AWS IAM Identity Center", which is why the CLI commands still say `sso`. With the CLI you run `aws configure sso` once and `aws sso login` when your session expires; both are described in **[from docs]** [Configuring IAM Identity Center authentication with the AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html) (accessed 2026-12-08).

**Multi-factor authentication (MFA)** asks for something you have (a device) in addition to something you know (a password). **[from docs]** [AWS MFA in IAM](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_mfa.html#id_credentials_mfa-types) (accessed 2026-12-08) lists the supported types: "Passkeys and security keys", "Virtual authenticator applications" and "Hardware TOTP tokens". The best-practices page recommends phishing-resistant MFA such as passkeys and security keys.

**Say it aloud.** "Humans sign in through Identity Center with MFA and get temporary credentials. Programs on AWS use roles. Nobody keeps long-lived keys in files."

**How to think.** (1) Is this a human or a workload? (2) Human: Identity Center with MFA. (3) Workload on AWS (EC2, Lambda, ECS): a role attached to it. (4) Workload outside AWS, such as a CI system: a role assumed through an identity provider (for GitHub Actions, OpenID Connect; the enterprise lesson shows this). (5) Only if none of these is possible: a long-lived key, scoped tightly, stored in a secrets manager, rotated, monitored.

**Before the CLI setup (from documentation; not run).** A start URL and a selectable account role must already exist. On a team account, ask its administrator for your assignment. For your own new account, the setup is:

1. Open IAM Identity Center in the Region you will keep for this service. Enable an **organization instance** from the Organizations management account. If the account is standalone, the enable flow offers to create an organization. Read its billing notice first: the linked enable guide says this upgrades a Free Tier account to a paid plan and ends its credits. This is optional account setup, not part of the offline exercises. Keep multi-account permissions enabled; a single-Region instance is sufficient here. An **account instance** grants application access; it does not provide the AWS account access needed here.
2. Keep the default directory. Under **Users**, add your user, send its password invitation, and add it to an administrator group.
3. Under **AWS accounts**, select your account and **Assign users or groups**. Assign the group a **permission set**: permissions and session settings for its account role. The initial administrator uses `AdministratorAccess`; narrow daily permissions later. Submit and wait for provisioning.
4. Require MFA in authentication settings. Accept the invitation, set your password, register MFA, and sign in to the access portal. Confirm the account and role appear. Save its start URL and Identity Center Region for `aws configure sso`.

**[from docs]** [Enable IAM Identity Center](https://docs.aws.amazon.com/singlesignon/latest/userguide/enable-identity-center.html) (accessed 2026-12-08) and **[from docs]** [Configure user access with the default directory](https://docs.aws.amazon.com/singlesignon/latest/userguide/quick-start-default-idc.html) (accessed 2026-12-08) give the console steps.

**Worked example.** Your laptop session with Identity Center, as documented (not run): `aws configure sso` asks for the start URL and Region of your Identity Center, opens a browser for sign-in and MFA, and writes a profile such as `my-dev` into `~/.aws/config`. Each morning, `aws sso login --profile my-dev` refreshes the session. Your scripts use `boto3.Session(profile_name="my-dev")`. No key is ever written into your project folder.

```bash
aws configure sso
aws sso login --profile my-dev
aws sts get-caller-identity --profile my-dev
```

**[from docs]** [Configuring IAM Identity Center authentication with the AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html) (accessed 2026-12-08) **[from docs]** [aws sso login reference](https://docs.aws.amazon.com/cli/latest/reference/sso/login.html) (accessed 2026-12-08)

**Python check.** Item `iam-users-groups-roles` ends by listing Ada's access keys: an empty list. Item `sts-assume-role` shows temporary credentials with an expiry. The test file also checks that no item script contains a string that looks like a real access key ID.

**Common mistake.** Committing a `.env` file or a notebook cell containing `aws_secret_access_key`. Deleting the file in a new commit does not remove it from history ([Git for research §3.9](00_git_and_github_for_research.md) covers repair). The correct order is: deactivate and delete the key in IAM first, then clean the history, then check CloudTrail for what the key did.

**Check yourself.** A teammate proposes an IAM user with access keys for your GitHub Actions workflow. Name the better design and the one property that makes it better.

<details><summary>Worked solution</summary>

A role that the workflow assumes through GitHub's OpenID Connect identity provider. The property: the credentials are temporary and are issued per run, so there is no long-lived secret to leak or rotate.

</details>

## 4 How you talk to AWS

### 4.1 Console, CLI and SDK: three faces of one API

**Plain words.** There are three common ways to ask AWS to do something:

- The **AWS Management Console**: the web site where you click.
- The **AWS CLI**: the `aws` command in a terminal.
- An **SDK** (software development kit): a library for a programming language. For Python it is **boto3**, built on a lower layer called **botocore**.

All three do the same thing underneath: they send an HTTPS request to a service **endpoint** (a web address such as the S3 endpoint for `us-east-1`) and read the reply. Each request is **signed**: the tool computes a cryptographic signature from your secret key and the request contents, so AWS can check who sent it and that nobody changed it on the way. **[from docs]** [AWS Signature Version 4 for API requests](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv.html) (accessed 2026-12-08) describes this signing process, called **SigV4**. The secret key itself is never sent.

**Say it aloud.** "boto3 builds a GetObject request for the S3 endpoint in us-east-1, signs it with my credentials using SigV4, sends it over HTTPS, and returns a dictionary with response metadata and a Body stream. I read that stream to get the object's bytes."

**[from docs]** [boto3 GetObject response](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html) (accessed 2026-12-08) names `Body` as a `StreamingBody`; section 5.1 reads it.

**How to think.** (1) Which service, which operation, which Region? (2) Which credentials sign the request? (3) What does the reply contain, and what errors can it return? The console hides these questions; code makes you answer them, which is why this course uses code.

**Worked example.** "Create a bucket" in each face: in the console you click Create bucket and type a name; in the CLI you run `aws s3api create-bucket --bucket NAME`; in Python you call `s3.create_bucket(Bucket="NAME")`. All three send a `CreateBucket` request to S3. CloudTrail (section 9.2) records it the same way whichever face you used.

**Python check.** Every item from section 2.2 on is an example. Item `who-am-i` in section 4.2 is the smallest one.

**Common mistake.** Believing the console and the CLI have different permissions. They use the same API and the same IAM checks. If the console shows "access denied", the CLI will too, unless it is signing with *different credentials*, which section 4.2 teaches you to check.

**Check yourself.** Why does a stolen request log not reveal your secret access key?

<details><summary>Worked solution</summary>

SigV4 sends a signature computed from the key, not the key itself. The signature is valid only for that request and a short time window, so seeing it does not let anyone sign new requests.

</details>

### 4.2 Where credentials come from: the resolution order, profiles and the first command

**Plain words.** When boto3 needs credentials, it looks in a fixed list of places and uses the first one that has them. **[from docs]** [boto3 credentials guide](https://docs.aws.amazon.com/boto3/latest/guide/credentials.html#configuring-credentials) (accessed 2026-12-08) gives the order:

1. Credentials passed as parameters to `boto3.client()`
2. Credentials passed when creating a `Session` object
3. Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`)
4. Assume role provider
5. Assume role with web identity provider
6. AWS IAM Identity Center credential provider
7. Shared credential file (`~/.aws/credentials`)
8. Login with console credentials
9. AWS config file (`~/.aws/config`)
10. Boto2 config file (`/etc/boto.cfg` and `~/.boto`)
11. Container credential provider
12. Instance metadata service on an Amazon EC2 instance that has an IAM role configured

The page introduces the list by saying that boto3 will "search through a list of possible locations and stop as soon as it finds credentials." The CLI has its own, similar list (**[from docs]** [CLI configuration precedence](https://docs.aws.amazon.com/cli/latest/userguide/cli-chap-configure.html#configure-precedence) (accessed 2026-12-08)).

A **profile** is a named set of settings (Region, credential source, role to assume) in `~/.aws/config` or `~/.aws/credentials`. In the config file a profile header is written `[profile my-dev]`; in the credentials file it is written `[my-dev]` (**[from docs]** [CLI configuration files](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html#cli-configure-files-format-profile) (accessed 2026-12-08)). You select one with `AWS_PROFILE=my-dev` or `boto3.Session(profile_name="my-dev")`. The environment variables `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE` move those two files somewhere else (**[from docs]** [CLI environment variables](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-envvars.html#envvars-list) (accessed 2026-12-08)). This course uses them to point at empty files, so nothing on this machine is ever read.

**The first command.** Before any real work, ask AWS who you are. **[from docs]** [GetCallerIdentity API reference](https://docs.aws.amazon.com/STS/latest/APIReference/API_GetCallerIdentity.html) (accessed 2026-12-08) says it returns the account, the ARN and the user ID of the caller, and that no permissions are required to call it. So it works even for an identity that can do nothing else.

```bash
aws sts get-caller-identity
```

**[from docs]** [aws sts get-caller-identity reference](https://docs.aws.amazon.com/cli/latest/reference/sts/get-caller-identity.html) (accessed 2026-12-08)

**Say it aloud.** "Which credentials did boto3 find, from which provider, and which account and ARN do they belong to?"

**How to think.** Run this check at the start of every session and every script that changes things: (1) Which provider supplied the credentials? (2) Which account? Is it the one I mean (development, not production)? (3) Which ARN? A user, an assumed role, or (danger) `:root`?

**Worked example.** You set `AWS_PROFILE=dev` in one terminal and forget about it. In a second terminal, without that variable, a script finds an old key in `~/.aws/credentials` for another account. Both terminals "work". Only `get-caller-identity` tells you they act in different accounts.

**Python check.** Item `who-am-i` shows which provider found the credentials, proves the config file is the empty temporary file, and calls `get_caller_identity` against the mock.

File: [`items/s08_who_am_i.py`](../code/cloud/aws/items/s08_who_am_i.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import boto3
from moto import mock_aws

session = boto3.Session()
creds = session.get_credentials()        # walk the credential provider chain
print("credentials found by provider:", creds.method)
print("access key id:", creds.access_key)
print("Region:", session.region_name)
config_file = session._session.get_config_variable("config_file")
print("config file is the empty temp file:", config_file == EMPTY)
print("profiles defined there:", session.available_profiles)

with mock_aws():
    identity = boto3.client("sts").get_caller_identity()
    print("Account:", identity["Account"])
    print("Arn    :", identity["Arn"])
    print("UserId :", identity["UserId"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item who-am-i
```

**[run here]** Output:

```text
credentials found by provider: env
access key id: testing
Region: us-east-1
config file is the empty temp file: True
profiles defined there: []
Account: 123456789012
Arn    : arn:aws:sts::123456789012:user/moto
UserId : EXAMPLEUSERID
```

Read it from the top. `env` means step 3 of the list, the environment variables, supplied the credentials, and they are the dummy value `testing`. The config file in use is the empty temporary file, and it defines no profiles, so nothing from `~/.aws` was read. Inside the mock, the account is moto's fixed test account `123456789012`. As section 3.6 noted, a real IAM user's ARN would read `arn:aws:iam::<account>:user/<name>`.

**Python check: which source wins.** The list above has one trap. A profile can be chosen in two ways, and the two ways sit at different places in the order. Item `credential-precedence` measures it. Inside the mock it creates two IAM users, `dev-user` and `prod-user`, and gives each an access key. The keys exist only in the mock, and the item never prints them. It writes `prod-user`'s key into a temporary credentials file as profile `[prod]`, and points `AWS_SHARED_CREDENTIALS_FILE` and `AWS_CONFIG_FILE` at its own temporary files. Then it asks three times: which provider supplied the credentials, and which ARN does `get_caller_identity()` report?

File: [`items/s24_credential_precedence.py`](../code/cloud/aws/items/s24_credential_precedence.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import shutil

import boto3
from moto import mock_aws

FOLDER = tempfile.mkdtemp(prefix="aws-lesson-")      # holds this item's own two files
atexit.register(shutil.rmtree, FOLDER, True)         # delete the folder when Python exits
CONFIG, CREDENTIALS = os.path.join(FOLDER, "config"), os.path.join(FOLDER, "credentials")


def who(session):
    """Return (provider that supplied the credentials, ARN the mock sees)."""
    creds = session.get_credentials()
    return creds.method, session.client("sts").get_caller_identity()["Arn"]


with mock_aws():
    # Two IAM users in the mock account, each with its own access key.
    # The keys exist only inside the mock. The item never prints them.
    iam = boto3.client("iam")
    key = {}
    for name in ("dev-user", "prod-user"):
        iam.create_user(UserName=name)
        key[name] = iam.create_access_key(UserName=name)["AccessKey"]

    # A shared credentials file with one profile, [prod], holding prod-user's key.
    with open(CREDENTIALS, "w") as handle:
        handle.write("[prod]\n"
                     f"aws_access_key_id = {key['prod-user']['AccessKeyId']}\n"
                     f"aws_secret_access_key = {key['prod-user']['SecretAccessKey']}\n")
    with open(CONFIG, "w") as handle:
        handle.write("[profile prod]\nregion = us-east-1\n")
    os.environ.update({"AWS_CONFIG_FILE": CONFIG, "AWS_SHARED_CREDENTIALS_FILE": CREDENTIALS})
    print("profiles in the temporary files:", boto3.Session().available_profiles)

    # Case 1: the profile is chosen by the AWS_PROFILE variable. No keys in the environment.
    del os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"]
    os.environ["AWS_PROFILE"] = "prod"
    print("1. AWS_PROFILE=prod, no environment keys      ->", *who(boto3.Session()))

    # Case 2: the same, plus dev-user's keys left in the environment.
    os.environ.update({"AWS_ACCESS_KEY_ID": key["dev-user"]["AccessKeyId"],
                       "AWS_SECRET_ACCESS_KEY": key["dev-user"]["SecretAccessKey"]})
    print("2. AWS_PROFILE=prod, dev keys in environment  ->", *who(boto3.Session()))

    # Case 3: the same environment, but the code names the profile.
    print("3. Session(profile_name='prod'), same shell   ->",
          *who(boto3.Session(profile_name="prod")))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item credential-precedence
```

**[run here]** Output:

```text
profiles in the temporary files: ['prod']
1. AWS_PROFILE=prod, no environment keys      -> shared-credentials-file arn:aws:iam::123456789012:user/prod-user
2. AWS_PROFILE=prod, dev keys in environment  -> env arn:aws:iam::123456789012:user/dev-user
3. Session(profile_name='prod'), same shell   -> shared-credentials-file arn:aws:iam::123456789012:user/prod-user
```

Read the three numbered lines as an experiment in which one thing changes each time.

1. `AWS_PROFILE=prod` and no keys in the environment. The provider is `shared-credentials-file` (step 7), and the caller is `prod-user`. The variable selected the profile, as you expect.
2. The same, plus `dev-user`'s keys in `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. The provider is now `env` (step 3), and the caller is `dev-user`. `AWS_PROFILE` still says `prod`, and it is ignored for credentials, because step 3 comes before step 7 and boto3 stops at the first source that has credentials.
3. The same environment as case 2, but the code says `boto3.Session(profile_name="prod")`. The provider is `shared-credentials-file` again, and the caller is `prod-user`. A profile named in code makes botocore skip the environment keys.

The ARNs here read `arn:aws:iam::123456789012:user/prod-user`, the form of a real IAM user. Item `who-am-i` printed `user/moto` because the key `testing` belongs to no user in the mock. These keys were created inside the mock, so the mock knows whose they are.

Say it aloud: "Environment keys beat the AWS_PROFILE variable. A profile named in code beats environment keys." Cases 2 and 3 use the same shell and reach two different users. In a real account those could be two different accounts. boto3 1.44.21 produced this output; the test `test_credential_precedence_env_keys_vs_named_profile` in `test_aws_steps.py` repeats the measurement with fake keys and no mock, so a change in a later boto3 fails the test.

**Common mistake.** An old `AWS_ACCESS_KEY_ID` left in your shell overrides the profile you think you are using, because environment variables (step 3) come before the shared files (steps 7 and 9). This is true when the profile was chosen with the `AWS_PROFILE` variable or is the `default` profile. It is **not** true when the profile is named explicitly in code or on the command line. Item `credential-precedence` above measured both: `env` and `dev-user` for `AWS_PROFILE=prod` plus environment keys (case 2), and `shared-credentials-file` and `prod-user` for `boto3.Session(profile_name="prod")` with the same environment keys (case 3). An explicit `profile_name=` makes botocore skip the environment keys, and the CLI's `--profile` option likewise comes first in the CLI precedence list cited above ("Command line options – Overrides settings in any other location"). So the same shell can give two different identities to two scripts. Do not reason about it; ask, with `get_caller_identity()`. Check with `env | grep ^AWS_` (it prints variable names and values; do this only on your own screen) and with `aws configure list`, which shows where each value came from (**[from docs]** [aws configure list](https://docs.aws.amazon.com/cli/latest/reference/configure/list.html) (accessed 2026-12-08)).

**Check yourself.** `AWS_PROFILE=prod` is set, and `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` for a dev user are also set. Which credentials does boto3 use, and how do you prove it?

<details><summary>Worked solution</summary>

The environment-variable keys (step 3), because they come before the profile's sources in the shared files. Prove it with `boto3.Session().get_credentials().method`, which prints `env`, and with `get_caller_identity()`, which shows the dev user's ARN. This is case 2 of item `credential-precedence`. The answer flips if the script says `boto3.Session(profile_name="prod")` (case 3): an explicitly named profile wins over the environment keys, and the script acts in prod. That is why the proof matters more than the rule.

</details>

### 4.3 The safety preamble, line by line, and what a mock cannot show

**Plain words.** Every boto3 item in this course starts with the same eighteen lines. They isolate credential and configuration lookup. They do not block network connections. Calls inside `mock_aws()` are intercepted by moto; a call that escapes the mock can still attempt a real connection. Here they are once more, with the reason for each.

```text
fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
```

Create an empty file and delete it when the script ends. It stands in for both AWS config files.

```text
"AWS_ACCESS_KEY_ID": "testing",
"AWS_SECRET_ACCESS_KEY": "testing",
```

Dummy credentials. The moto documentation recommends exactly these values "to ensure that botocore doesn't try to use any real credentials" (**[from docs]** [moto getting started](https://docs.getmoto.org/en/latest/docs/getting_started.html) (accessed 2026-12-08)). Because environment variables are step 3 of the resolution order, they win over anything in the files.

```text
"AWS_DEFAULT_REGION": "us-east-1",
"AWS_EC2_METADATA_DISABLED": "true",
```

A fixed Region, and no attempt to ask an EC2 metadata service for credentials (step 12).

```text
"AWS_CONFIG_FILE": EMPTY,
"AWS_SHARED_CREDENTIALS_FILE": EMPTY,
```

Point both files at the empty file, so `~/.aws` is never opened.

```text
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
```

Remove a profile name or session token left in your shell.

All of this happens **before** `import boto3`, so boto3's default session never sees anything else. Then `with mock_aws():` intercepts the demonstrated service calls. The normal item runner adds no socket guard.

The test file proves the result. It runs every boto3 item with Python's network functions replaced by a guard that records and refuses any connection attempt. Every item finishes with zero attempts. As a control, the same guard catches a boto3 call made outside the mock. The test also runs `who-am-i` with a fake home directory whose `~/.aws/credentials` holds a poisoned key, and checks that the poisoned key is never used.

**What a mock cannot show you.** moto answers like AWS, but it is not AWS. The runs in this course found these differences, each **[run here]** with moto 5.2.7:

| What you do | Real AWS (from the docs) | moto 5.2.7 |
|---|---|---|
| Call an API | May create billable resources or incur request charges; access controls apply | Free; most IAM policies are not checked |
| Ask who you are | `arn:aws:iam::<account>:user/<name>` for a user | `arn:aws:sts::123456789012:user/moto` |
| Read default bucket encryption | SSE-S3 is applied to new objects by default (section 5.3) | `ServerSideEncryptionConfigurationNotFoundError` until you set it |
| Deny with a condition in a bucket policy | The condition decides | Denied regardless of the condition (section 5.3) |
| Create a new CloudWatch alarm | Starts in `INSUFFICIENT_DATA` (section 9.1) | Reported `OK` |
| Look up CloudTrail events | Returns recorded events | `NotImplementedError` |
| Put a `Principal` in an identity policy | Rejected | Accepted |
| Name a bucket `Lesson_Data` | Invalid name (section 5.1) | Accepted |
| Deliver SNS or EventBridge messages to SQS | Needs a queue policy that allows it | Delivered without one |

What a mock *does* show: that your code calls the right operations with the right parameters, handles the replies and errors, and cleans up in the right order. That is most of what goes wrong in a first script.

**Say it aloud.** "Dummy keys and empty config files are set before boto3 is imported; the demonstrated calls go to moto inside this process; tests add a socket guard and check for connection attempts."

**How to think.** For any script you copy from the internet: (1) Where will its credentials come from? (2) Which account will it act in? (3) Can I run it first against a mock? (4) Which mock gaps could hide a real failure?

**Worked example.** You find a script that deletes "old" buckets. Before running it anywhere real, you add the preamble, wrap it in `mock_aws()`, create three buckets, and run it. It deletes all three, because its age test is wrong. You learned that for free.

**Python check.** Every boto3 item is the example. Item `who-am-i` (section 4.2) prints the evidence: provider `env`, key `testing`, the empty config file.

**Common mistake.** Importing boto3 or creating a client *before* setting the variables, in a notebook cell above. The client may already hold real credentials from `~/.aws`. Put the preamble in the first cell, restart the kernel, and only then import boto3.

**Check yourself.** Why does the preamble remove `AWS_PROFILE` even though it sets the access key variables?

<details><summary>Worked solution</summary>

A profile name in the environment makes botocore look up that profile; with an empty config file the lookup fails with a "profile not found" error. Removing it keeps the run simple and avoids any dependency on your shell's state. The access key variables would still win for credentials, but the profile could change other settings.

</details>

### 4.4 Clients and resources, pagination and waiters

**Plain words.** boto3 offers two interfaces.

- A **client** maps one Python method to one API operation and returns plain dictionaries: `s3.list_objects_v2(Bucket=...)`. Every service has one.
- A **resource** is an object-oriented layer for some services: `dynamodb.Table("lesson-runs").put_item(...)`. **[from docs]** [boto3 resources guide](https://docs.aws.amazon.com/boto3/latest/guide/resources.html) (accessed 2026-12-08) says: "The AWS Python SDK team does not intend to add new features to the resources interface in boto3. Existing interfaces will continue to operate during boto3's lifecycle." This course uses clients everywhere except DynamoDB, where the resource converts Python values for you (section 8.1).

Many list operations return results in **pages**: one reply holds part of the list plus a token for the next part. A **paginator** follows the tokens for you (**[from docs]** [boto3 paginators](https://docs.aws.amazon.com/boto3/latest/guide/paginators.html#creating-paginators) (accessed 2026-12-08)). A **waiter** polls until a resource reaches a state, such as "bucket exists" or "instance running" (**[from docs]** [boto3 clients, waiters](https://docs.aws.amazon.com/boto3/latest/guide/clients.html#waiters) (accessed 2026-12-08)).

**Say it aloud.** "Get a paginator for list_objects_v2, page through the bucket two keys at a time." "Wait until the instance is running."

**How to think.** (1) Can this list call return more than one page? If the API has a `NextToken`, `ContinuationToken` or `Marker`, assume yes, and use a paginator. (2) Is this resource ready the moment the create call returns? Often not: use a waiter. (3) Do I need every page, or only one field? `paginate(...).search("Contents[].Key")` extracts one field across pages.

**Worked example.** A bucket holds 5 keys and you ask for pages of 2. Without a paginator, one call returns 2 keys and a continuation token, and a careless script stops there, believing the bucket holds 2 objects. With a paginator you see three pages: 2, 2 and 1 keys. Item `s3-walkthrough` prints exactly that.

**Python check.** Item `s3-walkthrough` (section 5.1) uses a paginator with `PageSize: 2` and the `bucket_exists` waiter; item `ec2-launch` (section 6.1) uses the `instance_running` and `instance_terminated` waiters.

**Common mistake.** Writing your own `while "NextToken" in response` loop and forgetting to pass the token back, so the loop repeats the first page forever. Use the paginator.

**Check yourself.** A listing returns `IsTruncated: True`. What does that mean, and what do you do?

<details><summary>Worked solution</summary>

More results exist than this reply contains. Use a paginator (or pass the returned continuation token in the next call) until a reply has `IsTruncated: False`.

</details>

### 4.5 Errors and retries

**Plain words.** When AWS refuses a request, boto3 raises an exception. Most are `botocore.exceptions.ClientError`. Its `response["Error"]["Code"]` holds a short code such as `NoSuchBucket`, and `response["ResponseMetadata"]["HTTPStatusCode"]` holds the HTTP status (**[from docs]** [boto3 error handling](https://docs.aws.amazon.com/boto3/latest/guide/error-handling.html#parsing-error-responses-and-catching-exceptions-from-aws-services) (accessed 2026-12-08)). Each client also offers typed exception classes, such as `s3.exceptions.NoSuchKey`, listed in each operation's reference page (**[from docs]** [S3 get_object reference](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html) (accessed 2026-12-08)). Some errors never reach AWS: a missing required parameter raises `ParamValidationError` before any request is built.

Some failures are temporary: throttling (too many requests) or a brief server error. boto3 **retries** these automatically. **[from docs]** [boto3 retries guide](https://docs.aws.amazon.com/boto3/latest/guide/retries.html#available-configuration-options) (accessed 2026-12-08) lists three retry modes, "legacy, standard (default), and adaptive", and gives the standard mode a default of three total attempts. You can set the mode and the number of attempts with `botocore.config.Config`.

**Say it aloud.** "Catch the error only where I can do something about it; read its code; let everything else propagate."

**How to think.** (1) Is this error my mistake (bad parameter, missing resource, no permission) or the service's (throttling, 5xx)? (2) For my mistakes: fix the code, do not retry. (3) For the service's: let boto3's retries work, and set a sensible attempt count. (4) Never catch an exception just to print it and continue; that hides the failure.

**Worked example.** A script reads `notes.txt` if it exists and otherwise uses a default. The right code catches exactly `s3.exceptions.NoSuchKey` and returns the default. Any other error, such as access denied or a missing bucket, propagates, because the default would hide a real problem.

**Python check.** Item `errors-and-retries` provokes three kinds of error against the mock and prints a retry configuration.

File: [`items/s09_errors_and_retries.py`](../code/cloud/aws/items/s09_errors_and_retries.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from moto import mock_aws

with mock_aws():
    s3 = boto3.client("s3")

    # 1. The generic way: catch ClientError and read the error code.
    try:
        s3.get_object(Bucket="no-such-bucket-for-lesson", Key="a.txt")
    except ClientError as err:
        error = err.response["Error"]
        print("message:", err)
        print("code   :", error["Code"])
        print("HTTP   :", err.response["ResponseMetadata"]["HTTPStatusCode"])

    # 2. The typed way: the client exposes one exception class per error code.
    s3.create_bucket(Bucket="lesson-errors-123456789012")
    try:
        s3.get_object(Bucket="lesson-errors-123456789012", Key="missing.txt")
    except s3.exceptions.NoSuchKey as err:
        print("typed  :", type(err).__name__, "->", err.response["Error"]["Code"])

    # 3. A parameter error is caught BEFORE any request is sent.
    try:
        s3.get_object(Bucket="lesson-errors-123456789012")      # Key missing
    except Exception as err:
        print("local  :", type(err).__name__)
        for line in str(err).splitlines():
            print("        ", line)

    s3.delete_bucket(Bucket="lesson-errors-123456789012")

# Retries: how many attempts a client makes on throttling or 5xx errors.
patient = boto3.client("s3", config=Config(
    retries={"mode": "standard", "total_max_attempts": 3}))
print("retry config:", patient.meta.config.retries)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item errors-and-retries
```

**[run here]** Output:

```text
message: An error occurred (NoSuchBucket) when calling the GetObject operation: The specified bucket does not exist
code   : NoSuchBucket
HTTP   : 404
typed  : NoSuchKey -> NoSuchKey
local  : ParamValidationError
         Parameter validation failed:
         Missing required parameter in input: "Key"
retry config: {'mode': 'standard', 'total_max_attempts': 3}
```

Read each part. The generic message has the shape you will see for every AWS error: `An error occurred (CODE) when calling the OPERATION operation: MESSAGE`. The code is `NoSuchBucket` and the HTTP status is 404. The typed exception catches `NoSuchKey` by class. The third error is local: botocore refused to send a request without the required `Key`, so no request existed for AWS to answer. The retry configuration asks for standard mode with three total attempts.

**Common mistake.** `from boto3.exceptions import ClientError`. That import fails: `ClientError` lives in `botocore.exceptions`.

**Check yourself.** Which of these should you retry: `NoSuchKey`, `ThrottlingException`, `AccessDenied`, an HTTP 503?

<details><summary>Worked solution</summary>

`ThrottlingException` and the 503 are temporary, and boto3's retry modes already retry them. `NoSuchKey` and `AccessDenied` will fail the same way every time; fix the code or the permissions instead.

</details>

## 5 Storage: Amazon S3

### 5.1 Buckets, objects and keys (which are not folders)

**Plain words.** **Amazon S3** (Simple Storage Service) stores **objects**: a sequence of bytes plus a little metadata, under a name. Objects live in **buckets**. An object's name is its **key**. S3 is flat: a bucket holds keys, and nothing else. **[from docs]** [Organizing objects using prefixes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-folders.html) (accessed 2026-12-08) explains that the console shows "folders" by grouping keys that share a **prefix** up to a **delimiter**, normally `/`. The key `runs/2026-12-08/loss.csv` is one string; `runs/` is not a thing that exists by itself.

Bucket names are global. **[from docs]** [General purpose bucket naming rules](https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucketnamingrules.html#general-purpose-bucket-names) (accessed 2026-12-08) says names must be unique within a partition and be 3 to 63 characters long, using lowercase letters, numbers, dots and hyphens. The same page now describes an optional account-and-Region namespace for bucket names; this course uses plain names with the account ID added to make them unique.

**Say it aloud.** "Put an object with key runs slash 2026-12-08 slash loss dot csv into the bucket lesson-data-123456789012."

**How to think.** (1) Which bucket, in which Region, owned by which account? (2) What is my key scheme? Put the part you will list by first (`runs/<date>/…`). (3) Is versioning on, so an overwrite can be undone? (4) Who can read this bucket (section 5.3)?

**Worked example.** Five keys: `runs/2026-12-08/loss.csv`, `runs/2026-12-08/config.json`, `runs/2026-12-09/loss.csv`, `notes.txt`, `data/train.txt`. Listing with prefix `runs/` and delimiter `/` asks: "among keys starting with `runs/`, group them by the text up to the next `/`". The answer is two **common prefixes**, `runs/2026-12-08/` and `runs/2026-12-09/`. Those look like folders. They are only groups of key strings.

**Python check.** Item `s3-walkthrough` does the whole life of a bucket: create, wait, put five objects, list with a paginator, list "folders", get, turn on versioning, overwrite, delete, inspect the versions, and clean up completely.

File: [`items/s10_s3_walkthrough.py`](../code/cloud/aws/items/s10_s3_walkthrough.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import boto3
from moto import mock_aws

BUCKET = "lesson-data-123456789012"       # bucket names are global: add something unique

with mock_aws():
    s3 = boto3.client("s3")

    # 1. Create the bucket and wait until it exists.
    s3.create_bucket(Bucket=BUCKET)       # us-east-1 needs no LocationConstraint
    s3.get_waiter("bucket_exists").wait(Bucket=BUCKET)
    print("buckets:", [b["Name"] for b in s3.list_buckets()["Buckets"]])

    # 2. Put five objects. The "/" is part of each key, nothing more.
    for key in ["runs/2026-12-08/loss.csv", "runs/2026-12-08/config.json",
                "runs/2026-12-09/loss.csv", "notes.txt", "data/train.txt"]:
        s3.put_object(Bucket=BUCKET, Key=key, Body=f"contents of {key}\n".encode())

    # 3. List with a paginator, two keys per page, to see the pages.
    paginator = s3.get_paginator("list_objects_v2")
    for number, page in enumerate(
            paginator.paginate(Bucket=BUCKET, PaginationConfig={"PageSize": 2}), 1):
        print(f"page {number}:", [obj["Key"] for obj in page.get("Contents", [])])

    # 4. "Folders" are a listing trick: a prefix plus a delimiter.
    view = s3.list_objects_v2(Bucket=BUCKET, Prefix="runs/", Delimiter="/")
    print("common prefixes under runs/:", [p["Prefix"] for p in view["CommonPrefixes"]])

    # 5. Get one object back.
    with s3.get_object(Bucket=BUCKET, Key="notes.txt")["Body"] as body:
        print("notes.txt says:", body.read().decode().strip())

    # 6. Versioning: overwrite keeps the old bytes; delete adds a marker.
    s3.put_bucket_versioning(Bucket=BUCKET,
                             VersioningConfiguration={"Status": "Enabled"})
    s3.put_object(Bucket=BUCKET, Key="notes.txt", Body=b"second version\n")
    s3.delete_object(Bucket=BUCKET, Key="notes.txt")
    listing = s3.list_object_versions(Bucket=BUCKET, Prefix="notes.txt")
    print("versions of notes.txt:", len(listing.get("Versions", [])),
          "| delete markers:", len(listing.get("DeleteMarkers", [])))
    print("plain listing still shows notes.txt?",
          any(o["Key"] == "notes.txt"
              for o in s3.list_objects_v2(Bucket=BUCKET).get("Contents", [])))

    # 7. Clean up: delete every version and marker, then the empty bucket.
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=BUCKET):
        for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
            s3.delete_object(Bucket=BUCKET, Key=item["Key"], VersionId=item["VersionId"])
    s3.delete_bucket(Bucket=BUCKET)
    print("buckets after clean-up:", s3.list_buckets()["Buckets"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item s3-walkthrough
```

**[run here]** Output:

```text
buckets: ['lesson-data-123456789012']
page 1: ['data/train.txt', 'notes.txt']
page 2: ['runs/2026-12-08/config.json', 'runs/2026-12-08/loss.csv']
page 3: ['runs/2026-12-09/loss.csv']
common prefixes under runs/: ['runs/2026-12-08/', 'runs/2026-12-09/']
notes.txt says: contents of notes.txt
versions of notes.txt: 2 | delete markers: 1
plain listing still shows notes.txt? False
buckets after clean-up: []
```

Read it step by step. Pages 1–3 show the paginator at work: 2, 2 and 1 keys, in key order. The common prefixes are the two date "folders". After versioning is on, an overwrite and a delete leave **two versions** of `notes.txt` plus one **delete marker**. A delete marker is a placeholder that makes a versioned object look deleted (**[from docs]** [Working with delete markers](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DeleteMarker.html) (accessed 2026-12-08)). The plain listing no longer shows `notes.txt`, but the bytes still exist (and are still billed) until each version is deleted by its version ID. Step 7 does exactly that, then deletes the empty bucket.

The CLI equivalents **[from docs]**, not run:

```bash
aws s3api create-bucket --bucket lesson-data-123456789012 --region us-east-1
aws s3api put-object --bucket lesson-data-123456789012 --key notes.txt --body notes.txt
aws s3api list-objects-v2 --bucket lesson-data-123456789012 --prefix runs/ --delimiter /
aws s3api put-bucket-versioning --bucket lesson-data-123456789012 --versioning-configuration Status=Enabled
```

**[from docs]** [aws s3api create-bucket reference](https://docs.aws.amazon.com/cli/latest/reference/s3api/create-bucket.html) (accessed 2026-12-08) **[from docs]** [aws s3api put-object reference](https://docs.aws.amazon.com/cli/latest/reference/s3api/put-object.html) (accessed 2026-12-08) **[from docs]** [aws s3api list-objects-v2 reference](https://docs.aws.amazon.com/cli/latest/reference/s3api/list-objects-v2.html) (accessed 2026-12-08) **[from docs]** [aws s3api put-bucket-versioning reference](https://docs.aws.amazon.com/cli/latest/reference/s3api/put-bucket-versioning.html) (accessed 2026-12-08)

**What it costs / how to undo it.** S3 charges for storage (per GB-month), for requests, for data retrieval in some classes, and for data transfer out (**[from docs]** [S3 pricing](https://aws.amazon.com/s3/pricing/) (accessed 2026-12-08)); section 5.4 lists the dimensions. To undo: delete every object version and delete marker, then the bucket. **[from docs]** [Deleting a bucket](https://docs.aws.amazon.com/AmazonS3/latest/userguide/delete-bucket.html) (accessed 2026-12-08) says that for a versioned bucket "you must delete all object versions" first.

**Common mistake.** Deleting a bucket that still holds objects. The error gallery shows the reply **[run here]**:

```text
An error occurred (BucketNotEmpty) when calling the DeleteBucket operation: The bucket you tried to delete is not empty
```

In a versioned bucket, deleting the visible objects is not enough: the old versions and delete markers still count. Delete by version ID, as step 7 does.

**Check yourself.** A bucket holds the keys `a/b/c.txt`, `a/d.txt` and `e.txt`. What does a listing with `Prefix="a/"` and `Delimiter="/"` return as keys and as common prefixes?

<details><summary>Worked solution</summary>

Keys: `a/d.txt` (no further `/` after the prefix). Common prefixes: `a/b/` (the key `a/b/c.txt` is grouped up to the next `/`). `e.txt` does not start with `a/`, so it is not listed.

</details>

### 5.2 Storage classes and lifecycle rules

**Plain words.** A **storage class** is a price-and-access trade-off for an object. **[from docs]** [Understanding S3 storage classes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/storage-class-intro.html#sc-compare) (accessed 2026-12-08) lists, among others, S3 Standard (`STANDARD`), S3 Intelligent-Tiering (`INTELLIGENT_TIERING`), S3 Standard-IA (`STANDARD_IA`), S3 One Zone-IA (`ONEZONE_IA`), S3 Glacier Instant Retrieval (`GLACIER_IR`), S3 Glacier Flexible Retrieval (`GLACIER`) and S3 Glacier Deep Archive (`DEEP_ARCHIVE`). "IA" means infrequent access: cheaper storage, but you pay to read the data back. The same page gives **minimum storage durations**: 30 days for Standard-IA and One Zone-IA, 90 days for Glacier Instant Retrieval and Glacier Flexible Retrieval, 180 days for Glacier Deep Archive, and none for Standard. It says: "If you delete an object before the end of the 30-day minimum storage duration period, you are charged for 30 days."

A **lifecycle rule** moves or deletes objects automatically by age. **[from docs]** [Managing the lifecycle of objects](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lifecycle-mgmt.html) (accessed 2026-12-08) describes **transition actions** (change class) and **expiration actions** (delete).

**Say it aloud.** "Eligible objects under logs/ transition to Standard-IA after thirty days. Small objects do not transition by default. The expiration rule applies after three hundred and sixty-five days."

**How to think.** (1) How often will I read this object, and how fast must the read be? (2) How long will I keep it, and is that longer than the class's minimum duration? (3) Can a lifecycle rule do the moving and deleting for me?

**Worked example.** Training logs are read often in the first week, rarely after a month, never after a year. A rule: transition eligible objects under `logs/` to `STANDARD_IA` at 30 days, expire at 365 days. **[from docs]** [Lifecycle transition constraints](https://docs.aws.amazon.com/AmazonS3/latest/userguide/lifecycle-transition-general-considerations.html) (accessed 2026-12-08) excludes objects smaller than 128 KB from transitions by default. A prefix match alone is not enough. An explicit size filter can override that default, but transition charges can exceed the savings on small logs. Checkpoints you must keep for years but almost never read could go to a Glacier class, if you accept retrieval fees and delays.

**Python check.** Item `s3-protect-and-share` in section 5.3 sets exactly this lifecycle rule and reads it back. This checks stored configuration, not actual transitions or their timing.

**Common mistake.** Moving small, short-lived files to an IA or Glacier class to "save money". The minimum duration charge, and (for Standard-IA, One Zone-IA and Glacier Instant Retrieval) the minimum billable object size of 128 KB on the same page, can make that cost more than Standard.

**Check yourself.** You put a file into Standard-IA and delete it after 10 days. For how many days of storage are you charged?

<details><summary>Worked solution</summary>

30 days. Standard-IA has a 30-day minimum storage duration, so an early delete is charged as if the object stayed 30 days.

</details>

### 5.3 Protecting a bucket, and sharing one object with a presigned URL

**Plain words.** Four controls protect a bucket.

1. **Encryption at rest.** **[from docs]** [Default encryption FAQ](https://docs.aws.amazon.com/AmazonS3/latest/userguide/default-encryption-faq.html) (accessed 2026-12-08) says S3 applies server-side encryption with S3-managed keys (SSE-S3) as the base level of encryption for every new object, since January 5, 2023. You can choose other key types.
2. **Block Public Access.** Four switches that stop public access through ACLs and bucket policies. **[from docs]** [Creating a general purpose bucket](https://docs.aws.amazon.com/AmazonS3/latest/userguide/create-bucket-overview.html#create-bucket) (accessed 2026-12-08) says: "By default, all four Block Public Access settings are enabled" for a new bucket. Leave them on.
3. **A bucket policy.** A resource-based policy (section 3.3), for example one that denies requests without TLS.
4. **Least-privilege identity policies** for the people and roles that use the bucket (section 3.5).

A **presigned URL** shares one object for a limited time without changing any policy. **[from docs]** [Sharing objects with presigned URLs](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-presigned-url.html) (accessed 2026-12-08) says "The credentials used by the presigned URL are those of the AWS Identity and Access Management (IAM) principal who generated the URL", that a URL signed by an IAM user is "Valid up to 7 days when you're using AWS Signature Version 4", and that "If you created a presigned URL using a temporary credential, the URL expires when the credential expires."

**Say it aloud.** "Block Public Access is on, the default encryption is SSE-S3, the bucket policy denies non-TLS requests, and I share one report with a SigV4 presigned URL that expires in one hour."

**How to think.** (1) Should anyone outside my account ever read this bucket? Almost always no: keep Block Public Access on. (2) Must one person read one object for a short time? Use a presigned URL, not a policy change. (3) Who can see the URL? Anyone holding it can use it until it expires.

**Worked example.** You want a colleague to download `share/report.pdf` this afternoon. You generate a presigned GET URL valid for 3,600 seconds and send it. The URL contains the bucket, the key, your access key ID, the time it was signed, the lifetime and a signature. It does not contain your secret key. After an hour it stops working.

**Python check.** Item `s3-protect-and-share` turns on all four Block Public Access switches, sets SSE-S3 explicitly, attaches the TLS-only bucket policy, adds the lifecycle rule from section 5.2, and generates presigned URLs.

File: [`items/s11_s3_protect_and_share.py`](../code/cloud/aws/items/s11_s3_protect_and_share.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import json
from urllib.parse import parse_qs, urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from moto import mock_aws

BUCKET = "lesson-data-123456789012"

with mock_aws():
    s3 = boto3.client("s3")
    s3.create_bucket(Bucket=BUCKET)
    s3.put_object(Bucket=BUCKET, Key="share/report.pdf", Body=b"%PDF-1.4 demo")

    # 1. Block Public Access: four switches, all on.
    s3.put_public_access_block(Bucket=BUCKET, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True,
        "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    print("block public access:",
          s3.get_public_access_block(Bucket=BUCKET)["PublicAccessBlockConfiguration"])

    # 2. Encryption at rest, stated explicitly (real S3 already applies SSE-S3).
    s3.put_bucket_encryption(Bucket=BUCKET, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
    rule = s3.get_bucket_encryption(Bucket=BUCKET)["ServerSideEncryptionConfiguration"]["Rules"][0]
    print("default encryption:", rule["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"])

    # 3. A bucket policy (resource-based) that refuses any request without TLS.
    policy = {"Version": "2012-10-17", "Statement": [{
        "Sid": "DenyInsecureTransport", "Effect": "Deny", "Principal": "*",
        "Action": "s3:*",
        "Resource": [f"arn:aws:s3:::{BUCKET}", f"arn:aws:s3:::{BUCKET}/*"],
        "Condition": {"Bool": {"aws:SecureTransport": "false"}}}]}
    s3.put_bucket_policy(Bucket=BUCKET, Policy=json.dumps(policy))
    stored = json.loads(s3.get_bucket_policy(Bucket=BUCKET)["Policy"])
    print("bucket policy statement:", stored["Statement"][0]["Sid"])
    try:                                  # boto3 uses HTTPS, so real S3 would accept this
        s3.put_object(Bucket=BUCKET, Key="share/second.txt", Body=b"hello")
        print("second put: accepted")
    except ClientError as err:
        print("second put refused by the mock:", err.response["Error"]["Code"])

    # 4. Lifecycle: move logs to Standard-IA after 30 days, delete after 365.
    s3.put_bucket_lifecycle_configuration(Bucket=BUCKET, LifecycleConfiguration={
        "Rules": [{"ID": "age-out-logs", "Status": "Enabled",
                   "Filter": {"Prefix": "logs/"},
                   "Transitions": [{"Days": 30, "StorageClass": "STANDARD_IA"}],
                   "Expiration": {"Days": 365}}]})
    for r in s3.get_bucket_lifecycle_configuration(Bucket=BUCKET)["Rules"]:
        print("lifecycle:", r["ID"], r["Transitions"][0], "expire after",
              r["Expiration"]["Days"], "days")

    # 5. A presigned URL: signed locally with your credentials, no request sent.
    params = {"Bucket": BUCKET, "Key": "share/report.pdf"}
    default_url = s3.generate_presigned_url("get_object", Params=params, ExpiresIn=3600)
    print("default client, query keys:", sorted(parse_qs(urlsplit(default_url).query)))
    signer = boto3.client("s3", config=Config(signature_version="s3v4"))
    url = signer.generate_presigned_url("get_object", Params=params, ExpiresIn=3600)
    parts = urlsplit(url)
    query = parse_qs(parts.query)
    print("host :", parts.netloc)
    print("path :", parts.path)
    print("SigV4 query keys:", sorted(query))
    print("expires in seconds:", query["X-Amz-Expires"][0])
    print("algorithm:", query["X-Amz-Algorithm"][0])

    # Clean up: remove the policy first, then the object, then the bucket.
    s3.delete_bucket_policy(Bucket=BUCKET)
    s3.delete_object(Bucket=BUCKET, Key="share/report.pdf")
    s3.delete_bucket(Bucket=BUCKET)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item s3-protect-and-share
```

**[run here]** Output:

```text
block public access: {'BlockPublicAcls': True, 'IgnorePublicAcls': True, 'BlockPublicPolicy': True, 'RestrictPublicBuckets': True}
default encryption: AES256
bucket policy statement: DenyInsecureTransport
second put refused by the mock: 403
lifecycle: age-out-logs {'Days': 30, 'StorageClass': 'STANDARD_IA'} expire after 365 days
default client, query keys: ['AWSAccessKeyId', 'Expires', 'Signature']
host : lesson-data-123456789012.s3.amazonaws.com
path : /share/report.pdf
SigV4 query keys: ['X-Amz-Algorithm', 'X-Amz-Credential', 'X-Amz-Date', 'X-Amz-Expires', 'X-Amz-Signature', 'X-Amz-SignedHeaders']
expires in seconds: 3600
algorithm: AWS4-HMAC-SHA256
```

Read it carefully, because two lines teach mock and SDK lessons.

First, `second put refused by the mock: 403`. boto3 sends requests over HTTPS, so real S3 would accept this put: the condition `aws:SecureTransport = false` does not match. moto 5.2.7 refused it: the script put its first object *before* the policy, and moto refused the put *after* it. The author tried three different conditions on the same Deny statement, and moto refused all three, so this mock version appears to ignore conditions on bucket-policy denies (observed behaviour; the cause is **(unverified)**). That is why the script uploads the object before attaching the policy, and removes the policy before cleaning up.

Second, the presigned URLs. The default client produced a URL whose query keys are `AWSAccessKeyId`, `Expires` and `Signature`: the older signature style, not SigV4. The client created with `Config(signature_version="s3v4")` produced the `X-Amz-*` keys of SigV4, with `X-Amz-Expires=3600` and algorithm `AWS4-HMAC-SHA256`. Both URLs were made locally; no request was sent. Ask for SigV4 explicitly, as the script does, so the documented 7-day rules apply.

The CLI equivalents **[from docs]**, not run:

```bash
aws s3api put-public-access-block --bucket lesson-data-123456789012 --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3 presign s3://lesson-data-123456789012/share/report.pdf --expires-in 3600
```

**[from docs]** [aws s3api put-public-access-block reference](https://docs.aws.amazon.com/cli/latest/reference/s3api/put-public-access-block.html) (accessed 2026-12-08) **[from docs]** [aws s3 presign reference](https://docs.aws.amazon.com/cli/latest/reference/s3/presign.html) (accessed 2026-12-08)

**What it costs / how to undo it.** The protections themselves have no separate charge in this example (SSE-S3 is the default encryption; KMS keys, a different choice, have their own charges per the S3 pricing page). Undo: delete the bucket policy, the lifecycle configuration and the objects, then the bucket. Leave Block Public Access on until the bucket is gone.

**Common mistake.** Turning Block Public Access off to "make a link work". A presigned URL makes one object readable for a time; turning off Block Public Access can make the whole bucket readable by anyone, forever. Use the presigned URL.

**Check yourself.** You sign a presigned URL with credentials from an assumed role that expire in 20 minutes, and you ask for `ExpiresIn=3600`. How long does the URL work?

<details><summary>Worked solution</summary>

About 20 minutes. The S3 page says a URL created with a temporary credential expires when the credential expires, even if you asked for longer.

</details>

### 5.4 What S3 costs

**Plain words.** **[from docs]** [S3 pricing](https://aws.amazon.com/s3/pricing/) (accessed 2026-12-08) groups S3 charges into storage (per GB-month, by storage class), requests and data retrievals (per 1,000 requests, by type), data transfer, and management and other features. The price tables on that page are drawn by JavaScript, and the author could not read the storage price per GB-month on 2026-12-08, so this lesson does not state it. One request price is printed in a worked example on the page, which it says is in US East (N. Virginia): "S3 GET requests from the S3 Standard storage class cost $0.0004 per 1,000 requests."

**Say it aloud.** "Storage per gigabyte-month, plus requests per thousand, plus data out per gigabyte, plus retrieval fees in the colder classes."

**How to think.** (1) How many GB, for how many months, in which class? (2) How many PUT and GET requests per month? (3) How much data leaves AWS? (4) Do versioning or minimum durations keep old bytes billed?

**Worked example.** One million GETs in a month at the dated example price: 1,000,000 / 1,000 = 1,000 blocks of a thousand; 1,000 × USD 0.0004 = USD 0.40. Section 10.3 puts lines like this into the estimator.

**Python check.** Item `cost-estimator` (section 10.3) keeps S3 storage as a line with **no price**, and reports it under "not priced yet, look up". That is deliberate: an estimator that guesses prices teaches the wrong habit.

**Common mistake.** Forgetting that versioning keeps every old version billed. A bucket of 10 GB that you overwrite daily with versioning on and no lifecycle rule for noncurrent versions grows every day.

**Check yourself.** List the four groups of S3 charges, and say which one versioning makes larger.

<details><summary>Worked solution</summary>

Storage, requests and retrievals, data transfer, management features. Versioning increases storage, because old versions remain stored until they expire or are deleted.

</details>

## 6 Compute: EC2, Lambda and containers

### 6.1 EC2: a virtual machine, piece by piece

**Plain words.** **Amazon EC2** (Elastic Compute Cloud) rents **instances**: virtual machines running on AWS hardware. **[from docs]** [Amazon EC2 features](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html#ec2-features) (accessed 2026-12-08) names the pieces you choose when you launch one:

| Piece | What it is | The question it answers |
|---|---|---|
| **AMI** (Amazon Machine Image) | A disk image with an operating system | What software does it boot? |
| **Instance type** | A size: vCPUs, memory, network, maybe GPUs (`t3.micro`, `g6.xlarge`) | How big, and what hardware? |
| **Key pair** | An SSH key for logging in | How do I get a shell? (Prefer Session Manager, below.) |
| **Security group** | A virtual firewall attached to the instance | Which traffic may reach it? |
| **EBS volume** | A network disk attached to the instance | Where do its files live? |
| **User data** | A script run at first boot | What setup runs automatically? |
| **Instance profile** | The container that passes an IAM role to the instance | Which AWS permissions does code on it get? |

**[from docs]** [User data](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/user-data.html#user-data-shell-scripts) (accessed 2026-12-08) says "User data is limited to 16 KB, in raw form, before it is base64-encoded", that scripts run "only during the boot cycle when you first launch an instance" by default, and that they "are run as the root user". **[from docs]** [IAM roles for Amazon EC2](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/iam-roles-for-amazon-ec2.html#ec2-instance-profile) (accessed 2026-12-08) explains the instance profile: code on the instance gets the role's temporary credentials from the instance metadata service, so no key is stored on disk.

**Session Manager** is a way to get a shell without SSH. **[from docs]** [AWS Systems Manager Session Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager.html) (accessed 2026-12-08): it "provides secure node management without the need to open inbound ports, maintain bastion hosts, or manage SSH keys." The instance needs the SSM Agent and a role that allows it; the AWS managed policy `AmazonSSMManagedInstanceCore` is the usual choice.

**Say it aloud.** "Launch one t3.micro from this AMI, in a security group with no inbound rules, with the instance profile lesson-ec2-profile, this user-data script, IMDSv2 required, tagged Project equals aws-from-zero."

**How to think.** (1) Do I need a whole machine? If the job is a short function, Lambda (6.2) may fit better. (2) Which instance type: the smallest that fits, and which family (GPU families need quota, section 13)? (3) How will I get in? Session Manager, so no inbound port. (4) Which role does code on it need? (5) How and when do I terminate it?

**Worked example.** A security group with **no inbound rules** blocks every incoming connection. The default outbound rule permits connections; it does not supply an address or a route. Direct IPv4 internet access needs a public IPv4 address on the instance and a subnet route through an attached internet gateway. A private instance instead needs an outbound path such as NAT, or interface endpoints for the Systems Manager services. The S3 gateway endpoint in section 7.2 does not reach Session Manager. DNS and network rules must allow the chosen path. **[from docs]** [Internet gateway requirements](https://docs.aws.amazon.com/vpc/latest/userguide/VPC_Internet_Gateway.html) (accessed 2026-12-08) and **[from docs]** [Systems Manager VPC endpoints](https://docs.aws.amazon.com/systems-manager/latest/userguide/setup-create-vpc.html) (accessed 2026-12-08) explain these alternatives. You get a shell through Session Manager without opening port 22. `MetadataOptions={"HttpTokens": "required"}` makes the instance metadata service accept only session-token requests (IMDSv2), a protection against a class of server-side request forgery attacks.

**Python check.** Item `ec2-launch` builds each piece, launches, waits, reads the instance back and terminates it. The mock needs one extra setting to know AWS managed policies such as `AmazonSSMManagedInstanceCore`; without it `attach_role_policy` failed **[run here]** with `NoSuchEntity … Policy arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore does not exist or is not attachable.`

File: [`items/s12_ec2_launch.py`](../code/cloud/aws/items/s12_ec2_launch.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import json

import boto3
from moto import mock_aws

USER_DATA = """#!/bin/bash
echo "hello from user data" > /var/tmp/hello.txt
"""

# The mock leaves out AWS managed policies unless you ask for them:
with mock_aws(config={"iam": {"load_aws_managed_policies": True}}):
    ec2 = boto3.client("ec2")
    iam = boto3.client("iam")

    # 1. Pick an AMI (the disk image). The mock ships a small fake catalogue.
    image = ec2.describe_images(Owners=["amazon"])["Images"][0]
    print("AMI architecture:", image["Architecture"], "| root device:", image["RootDeviceType"])

    # 2. A security group with NO inbound rules: nothing can connect in.
    vpc_id = ec2.describe_vpcs()["Vpcs"][0]["VpcId"]          # the default VPC
    sg_id = ec2.create_security_group(GroupName="lesson-no-inbound",
                                      Description="no inbound rules",
                                      VpcId=vpc_id)["GroupId"]
    sg = ec2.describe_security_groups(GroupIds=[sg_id])["SecurityGroups"][0]
    print("inbound rules:", sg["IpPermissions"])
    print("outbound rules:", [(r["IpProtocol"], r["IpRanges"][0]["CidrIp"])
                              for r in sg["IpPermissionsEgress"]])

    # 3. An instance profile carries a role onto the machine (no keys on disk).
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}
    iam.create_role(RoleName="lesson-ec2-role",
                    AssumeRolePolicyDocument=json.dumps(trust))
    iam.attach_role_policy(RoleName="lesson-ec2-role",
                           PolicyArn="arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore")
    iam.create_instance_profile(InstanceProfileName="lesson-ec2-profile")
    iam.add_role_to_instance_profile(InstanceProfileName="lesson-ec2-profile",
                                     RoleName="lesson-ec2-role")

    # 4. Launch one instance: image, type, network rule, role, startup script, tags.
    reservation = ec2.run_instances(
        ImageId=image["ImageId"], InstanceType="t3.micro", MinCount=1, MaxCount=1,
        SecurityGroupIds=[sg_id],
        IamInstanceProfile={"Name": "lesson-ec2-profile"},
        UserData=USER_DATA,
        MetadataOptions={"HttpTokens": "required"},          # IMDSv2 only
        TagSpecifications=[{"ResourceType": "instance",
                            "Tags": [{"Key": "Project", "Value": "aws-from-zero"}]}])
    instance_id = reservation["Instances"][0]["InstanceId"]
    ec2.get_waiter("instance_running").wait(InstanceIds=[instance_id])

    described = ec2.describe_instances(InstanceIds=[instance_id])
    inst = described["Reservations"][0]["Instances"][0]
    print("id starts with:", instance_id[:2], "| type:", inst["InstanceType"])
    print("state:", inst["State"]["Name"], "| zone:", inst["Placement"]["AvailabilityZone"])
    print("profile:", inst["IamInstanceProfile"]["Arn"].split(":")[-1])
    print("IMDS tokens:", inst["MetadataOptions"]["HttpTokens"])
    print("tags:", inst["Tags"])

    # 5. Stop paying: terminate, then wait until it is gone.
    ec2.terminate_instances(InstanceIds=[instance_id])
    ec2.get_waiter("instance_terminated").wait(InstanceIds=[instance_id])
    final = ec2.describe_instances(InstanceIds=[instance_id])
    print("after terminate:", final["Reservations"][0]["Instances"][0]["State"]["Name"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item ec2-launch
```

**[run here]** Output:

```text
AMI architecture: x86_64 | root device: ebs
inbound rules: []
outbound rules: [('-1', '0.0.0.0/0')]
id starts with: i- | type: t3.micro
state: running | zone: us-east-1a
profile: instance-profile/lesson-ec2-profile
IMDS tokens: required
tags: [{'Key': 'Project', 'Value': 'aws-from-zero'}]
after terminate: terminated
```

Read the output. The AMI comes from the mock's small fake catalogue. The security group has no inbound rules and one outbound rule: all protocols (`-1`) to anywhere (`0.0.0.0/0`). The instance reaches `running`, carries the instance profile, requires IMDSv2 tokens and has its tag. After `terminate_instances` and the waiter, its state is `terminated`.

The CLI equivalent **[from docs]**, not run (replace the example IDs):

```bash
aws ec2 run-instances --image-id ami-EXAMPLE --instance-type t3.micro --security-group-ids sg-EXAMPLE --iam-instance-profile Name=lesson-ec2-profile --user-data file://user-data.sh --metadata-options HttpTokens=required --tag-specifications 'ResourceType=instance,Tags=[{Key=Project,Value=aws-from-zero}]'
aws ec2 terminate-instances --instance-ids i-EXAMPLE
aws ec2 wait instance-terminated --instance-ids i-EXAMPLE
```

**[from docs]** [aws ec2 run-instances reference](https://docs.aws.amazon.com/cli/latest/reference/ec2/run-instances.html) (accessed 2026-12-08) **[from docs]** [aws ec2 terminate-instances reference](https://docs.aws.amazon.com/cli/latest/reference/ec2/terminate-instances.html) (accessed 2026-12-08) **[from docs]** [aws ec2 wait instance-terminated](https://docs.aws.amazon.com/cli/latest/reference/ec2/wait/instance-terminated.html) (accessed 2026-12-08)

**What it costs / how to undo it.** **[from docs]** [EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/) (accessed 2026-12-08) bills On-Demand Linux instances per second, with a 60-second minimum; the hourly price depends on type and Region and was not readable on the static page on 2026-12-08, so none is quoted here. The EBS volume, any public IPv4 address (section 7.3) and data out are billed separately. Undo with `terminate_instances`. **Stop** is not undo: a stopped instance keeps its EBS volume, and the volume is billed.

**Common mistake.** Opening SSH to the world: an inbound rule for port 22 from `0.0.0.0/0`. Every address on the internet can then try to log in. Use Session Manager and no inbound rule. If you must use SSH, allow only your own address with a `/32`.

**Check yourself.** Your script runs on an EC2 instance and calls S3. Where should its credentials come from, and what must you never put on the instance?

<details><summary>Worked solution</summary>

From the instance profile's role, which boto3 finds through the instance metadata service (step 12 of the resolution order). Never put access keys in files, environment variables or user data on the instance.

</details>

### 6.2 Lambda: a function AWS runs for you

**Plain words.** **AWS Lambda** runs your function when an **event** arrives (a file lands in S3, a message arrives in a queue, an HTTP request comes in) and you pay per request and per unit of run time. You do not manage a machine. Four words to know:

- The **handler** is the Python function Lambda calls. **[from docs]** [Define Lambda function handler in Python](https://docs.aws.amazon.com/lambda/latest/dg/python-handler.html#python-handler-signature) (accessed 2026-12-08) shows the signature `def lambda_handler(event, context):`; any name works if the configuration names it.
- The **event** is a dictionary describing what happened. Its shape depends on the source.
- The **context** is an object with information about this invocation, such as its request ID and the time left.
- The **execution role** is the IAM role the function runs as. **[from docs]** [Lambda execution role](https://docs.aws.amazon.com/lambda/latest/dg/lambda-intro-execution-role.html#permissions-executionrole-api) (accessed 2026-12-08) describes it; its trust policy names `lambda.amazonaws.com`.

A **cold start** is the setup Lambda does before the first invocation in a new execution environment. **[from docs]** [Lambda execution environment lifecycle](https://docs.aws.amazon.com/lambda/latest/dg/lambda-runtime-environment.html#runtimes-lifecycle-ib) (accessed 2026-12-08) says the `Init` phase "is limited to 10 seconds" (for ordinary on-demand functions; the page excepts provisioned concurrency, SnapStart and Managed Instances), that downloading code and setting up the environment "are frequently referred to as a 'cold start'. You are charged for this time", and that "Objects declared outside of the function's handler method remain initialized" for later invocations in the same environment.

Limits come from **[from docs]** [Lambda quotas](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html#function-configuration-deployment-and-execution) (accessed 2026-12-08), read on 2026-12-08: function timeout up to "1,800 seconds (30 minutes)"; memory from 128 MB to 10,240 MB; a synchronous payload of 6 MB each for the request and the response (and only 1 MB for an asynchronous invocation, the kind S3 uses when it sends an event); a deployment package of 50 MB zipped for direct upload and 250 MB unzipped. Older material says 15 minutes; the page now says 30. Look limits up; do not remember them.

**Say it aloud.** "When an object is created in the bucket, Lambda calls handler with the S3 event and a context; the function returns a report of each new object's key and size."

**How to think.** (1) What event triggers it, and what is that event's exact shape? Get a sample from the documentation. (2) Is the work short and stateless? Long jobs, GPUs or a process that must stay up belong on EC2 or containers. (3) What does the execution role need, exactly (section 3.5)? (4) Can I test the handler as a plain function before deploying it? Yes, always.

**Worked example.** **[from docs]** [S3 event message structure](https://docs.aws.amazon.com/AmazonS3/latest/userguide/notification-content-structure.html) (accessed 2026-12-08) shows the event S3 sends: a `Records` list, each record with `s3.bucket.name`, `s3.object.key` and `s3.object.size`. The same page warns: "The object key name value is URL encoded. For example, `red flower.jpg` becomes `red+flower.jpg`." So a handler that uses the key directly looks for `loss+curve%281%29.csv` instead of `loss curve(1).csv` and fails to find it. Decoding with `urllib.parse.unquote_plus` turns `+` back into a space and `%28`/`%29` back into parentheses.

**Python check.** Item `lambda-handler-local` writes a real handler and calls it as a plain function with a sample event and a small fake context. No AWS and no mock are involved: a handler is just a function.

File: [`items/s13_lambda_handler_local.py`](../code/cloud/aws/items/s13_lambda_handler_local.py)

```python
import json
from urllib.parse import unquote_plus


def handler(event, context):
    """Lambda entry point: called once per event, returns a JSON-able value.

    This one receives an S3 "object created" notification and reports
    each new object's bucket, key and size.
    """
    report = []
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = unquote_plus(record["s3"]["object"]["key"])   # keys arrive URL-encoded
        size = record["s3"]["object"].get("size", 0)
        report.append({"bucket": bucket, "key": key, "bytes": size})
    return {"request_id": context.aws_request_id, "objects": report}


class FakeContext:
    """The two context attributes this handler uses, with made-up values."""
    aws_request_id = "local-test-0001"

    def get_remaining_time_in_millis(self):
        return 30_000


sample_event = {"Records": [{
    "eventSource": "aws:s3",
    "eventName": "ObjectCreated:Put",
    "s3": {"bucket": {"name": "lesson-data-123456789012"},
           "object": {"key": "runs/2026-12-08/loss+curve%281%29.csv", "size": 2048}}}]}

result = handler(sample_event, FakeContext())     # a plain Python call: no AWS at all
print(json.dumps(result, indent=2))
print("empty event ->", handler({}, FakeContext()))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item lambda-handler-local
```

**[run here]** Output:

```text
{
  "request_id": "local-test-0001",
  "objects": [
    {
      "bucket": "lesson-data-123456789012",
      "key": "runs/2026-12-08/loss curve(1).csv",
      "bytes": 2048
    }
  ]
}
empty event -> {'request_id': 'local-test-0001', 'objects': []}
```

The key comes back decoded, `runs/2026-12-08/loss curve(1).csv`, and an empty event returns an empty list instead of crashing. The test file calls the same handler with several records, with a missing size, and with a key containing `%2B` (an encoded plus sign).

**Common mistake.** Testing only by deploying. Each change then costs a deploy and a log search. Call the handler locally with saved sample events first, as above; deploy when the local tests pass.

**Check yourself.** An S3 event carries the key `reports/q3+summary.pdf`. What key does the object really have?

<details><summary>Worked solution</summary>

`reports/q3 summary.pdf`. In the URL-encoded form, `+` stands for a space. A literal plus sign in a key would arrive as `%2B`.

</details>

### 6.3 Deploying a Lambda function

**Plain words.** To deploy, you upload a **deployment package** (a `.zip` file with your code, or a container image), name the **runtime** (`python3.13`), name the handler as `file.function` (`app.handler`), and give the execution role's ARN. **[from docs]** [Lambda runtimes](https://docs.aws.amazon.com/lambda/latest/dg/lambda-runtimes.html) (accessed 2026-12-08) lists `python3.13` as a supported runtime on Amazon Linux 2023, with a deprecation date of Jun 30, 2029, as of 2026-12-08.

**Say it aloud.** "Create the function lesson-report-new-objects, runtime Python 3.13, handler app dot handler, role lesson-lambda-role, timeout thirty seconds, memory two hundred fifty-six megabytes."

**How to think.** (1) Does the role exist, and does its trust policy name `lambda.amazonaws.com`? (2) Is the timeout long enough for one event but short enough to stop a runaway? (3) What memory? Lambda bills duration in GB-seconds, so memory multiplies the duration cost (section 10.3). (4) Where do its logs go? CloudWatch Logs (section 9.1).

**Worked example.** The zip below holds one file, `app.py`, with one function, `handler`. So the handler setting is `app.handler`. If you named the file `main.py`, the setting would be `main.handler`, and `app.handler` would fail at invocation with an import error.

**Python check.** Item `lambda-deploy-mock` builds the zip in memory, creates the execution role, creates the function in the mock, reads its configuration and deletes it.

File: [`items/s14_lambda_deploy_mock.py`](../code/cloud/aws/items/s14_lambda_deploy_mock.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import io
import json
import zipfile

import boto3
from moto import mock_aws

HANDLER_SOURCE = '''
def handler(event, context):
    return {"ok": True, "records": len(event.get("Records", []))}
'''

# A deployment package is a .zip file holding your code.
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w") as archive:
    archive.writestr("app.py", HANDLER_SOURCE)
package = buffer.getvalue()

# Test the exact source stored in the zip; section 6.2 tests a different handler.
with zipfile.ZipFile(io.BytesIO(package)) as archive:
    namespace = {}
    exec(archive.read("app.py"), namespace)
sample_event = {"Records": [{}]}
assert namespace["handler"](sample_event, None) == {"ok": True, "records": 1}
assert namespace["handler"]({}, None) == {"ok": True, "records": 0}
print("packaged handler:", namespace["handler"](sample_event, None))

with mock_aws():
    iam = boto3.client("iam")
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}
    role_arn = iam.create_role(RoleName="lesson-lambda-role",
                               AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]

    lam = boto3.client("lambda")
    fn = lam.create_function(
        FunctionName="lesson-report-new-objects",
        Runtime="python3.13",
        Role=role_arn,                   # the execution role the function runs as
        Handler="app.handler",           # file app.py, function handler
        Code={"ZipFile": package},
        Timeout=30, MemorySize=256,
        Tags={"Project": "aws-from-zero"})
    print("function ARN:", fn["FunctionArn"])
    config = lam.get_function_configuration(FunctionName="lesson-report-new-objects")
    for field in ("Runtime", "Handler", "Timeout", "MemorySize", "CodeSize"):
        print(f"{field:>10}: {config[field]}")
    print("role:", config["Role"].split(":")[-1])

    lam.delete_function(FunctionName="lesson-report-new-objects")
    print("functions left:", lam.list_functions()["Functions"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item lambda-deploy-mock
```

**[run here]** Output:

```text
packaged handler: {'ok': True, 'records': 1}
function ARN: arn:aws:lambda:us-east-1:123456789012:function:lesson-report-new-objects
   Runtime: python3.13
   Handler: app.handler
   Timeout: 30
MemorySize: 256
  CodeSize: 206
role: role/lesson-lambda-role
functions left: []
```

The configuration echoes what you asked for. `CodeSize` is the size of the zip in bytes. The mock does not run the code here; invoking would need extra tooling. Section 6.2 tests the reporting handler. This item packages a different, minimal handler that counts records. It reads `app.py` back from the zip and tests that exact source locally with a populated and an empty event before registering the function in moto.

To prepare the two local input files for the CLI, run this from the repository root. It repeats the mock deployment, then writes its exact package and sample event into your lesson folder. The zip contains the minimal counting handler tested above. This file preparation makes no real AWS call.

**[run here]** The same preparation was checked in an isolated temporary folder; the reader path below is for your own files.

```bash
OMP_NUM_THREADS=4 .venv/bin/python - <<'PY'
import json
import runpy
from pathlib import Path

example = runpy.run_path("code/cloud/aws/items/s14_lambda_deploy_mock.py")
out = Path("work/day0/aws")
out.mkdir(parents=True, exist_ok=True)
with (out / "function.zip").open("xb") as stream:
    stream.write(example["package"])
with (out / "event.json").open("x") as stream:
    json.dump(example["sample_event"], stream)
PY
```

Run the following CLI commands **from `work/day0/aws/`**, only after configuring a real account and an execution role. Their relative filenames refer to the files just created. These CLI calls are **[from docs]**, not run:

```bash
aws lambda create-function --function-name lesson-report-new-objects --runtime python3.13 --role arn:aws:iam::123456789012:role/lesson-lambda-role --handler app.handler --zip-file fileb://function.zip --timeout 30 --memory-size 256
aws lambda invoke --function-name lesson-report-new-objects --payload fileb://event.json response.json
```

**[from docs]** [aws lambda create-function reference](https://docs.aws.amazon.com/cli/latest/reference/lambda/create-function.html) (accessed 2026-12-08) **[from docs]** [aws lambda invoke reference](https://docs.aws.amazon.com/cli/latest/reference/lambda/invoke.html) (accessed 2026-12-08)

**What it costs / how to undo it.** **[from docs]** [Lambda pricing](https://aws.amazon.com/lambda/pricing/) (accessed 2026-12-08) charges per request and per GB-second of duration. Its worked examples, which the page says use US East (N. Virginia) prices on x86, state "$0.20 per one million requests" and "$0.0000166667 per GB-s", and say "The free tier includes one million requests and 400,000 GB-seconds per month." These are dated examples from 2026-12-08, not guaranteed current prices. Undo with `delete_function`, then delete the role and its log group.

**Common mistake.** Pointing the function at a role that does not exist or that Lambda cannot assume. The error gallery shows the reply **[run here]**:

```text
An error occurred (InvalidParameterValueException) when calling the CreateFunction operation: The role defined for the function cannot be assumed by Lambda.
```

Check that the role exists and that its trust policy's principal is `lambda.amazonaws.com`. A role created a second ago can also take a short time to become usable; retry after a pause.

**Check yourself.** A function has 512 MB of memory and each invocation runs 0.3 seconds. How many GB-seconds do 2,000,000 invocations use?

<details><summary>Worked solution</summary>

512 MB is 0.5 GB. One invocation uses 0.5 × 0.3 = 0.15 GB-s. Two million use 2,000,000 × 0.15 = 300,000 GB-s. Item `cost-estimator` computes the same number.

</details>

### 6.4 Containers: ECS with Fargate, and EKS

**Plain words.** A **container** packages a program with everything it needs into an image that runs the same way anywhere (the [Docker primer](00_primer_docker_compose.md) teaches containers). AWS offers two ways to run many containers:

- **Amazon ECS** (Elastic Container Service). **[from docs]** [What is Amazon ECS](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/Welcome.html) (accessed 2026-12-08): "a fully managed container orchestration service". You describe a **task** (one or more containers) and a **service** (keep N copies of the task running). The page lists capacity options: AWS Fargate, EC2 instances, ECS Managed Instances, and on-premises.
- **AWS Fargate** is the option where you never see a server. **[from docs]** [AWS Fargate for Amazon ECS](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/AWS_Fargate.html) (accessed 2026-12-08): with Fargate "you no longer have to provision, configure, or scale clusters of virtual machines to run containers."
- **Amazon EKS** (Elastic Kubernetes Service) runs **Kubernetes**, the open-source container orchestrator, with AWS managing its control plane. **[from docs]** [What is Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/what-is-eks.html) (accessed 2026-12-08): "a fully managed Kubernetes service". **[from docs]** [EKS pricing](https://aws.amazon.com/eks/pricing/) (accessed 2026-12-08) lists a charge of "$0.10 per cluster per hour" for a cluster on standard support (read 2026-12-08), before any worker compute.

**Say it aloud.** "Run two copies of this task on Fargate behind a load balancer." "Create an EKS cluster and deploy this Kubernetes manifest to it."

**How to think.** When to choose which: (1) Is it one short function per event? Lambda. (2) Is it one long-running service or batch job in a container, and does nobody on the team know Kubernetes? ECS on Fargate. (3) Does the team already run Kubernetes, need its tools and portability, or run many services with complex scheduling? EKS. (4) Does it need a GPU or a specific machine? EC2 directly, or ECS/EKS on EC2 capacity. (my estimate: for a single learner, ECS on Fargate is the smallest step from "a container on my laptop" to "a container on AWS".)

**Worked example.** A small inference API in a container. On ECS/Fargate you write a task definition (image, CPU, memory, port, role) and a service with a desired count of 1. On EKS you first pay for and run a cluster, then write Kubernetes manifests. For one container the EKS cluster's own hourly charge can exceed the container's compute. For forty services on a team that already knows Kubernetes, that charge is small and the shared tooling is worth it.

**Python check.** No item: a container walkthrough would need a container registry, images and a load balancer, which would turn this unit into its own course. The enterprise lesson deploys a container. The decision above is the content of this unit.

**Common mistake.** Choosing EKS "because it is the industry standard" for one container. You take on Kubernetes upgrades, add-ons and a per-cluster charge for no benefit. Start with the simplest option that runs your workload.

**Check yourself.** For each case pick Lambda, ECS/Fargate or EKS, and give one reason: (a) resize each uploaded image; (b) a web API that must be up all day; (c) a platform team running 30 services already on Kubernetes.

<details><summary>Worked solution</summary>

(a) Lambda: short, event-driven, stateless. (b) ECS on Fargate: a long-running container without managing servers or Kubernetes. (c) EKS: the team already uses Kubernetes, so its tools and skills carry over, and the per-cluster charge is spread over 30 services.

</details>

## 7 Networking: VPC from the address up

### 7.1 CIDR arithmetic, by hand and with `ipaddress`

**Plain words.** An **IPv4 address** is 32 bits, written as four numbers from 0 to 255: `10.0.1.37`. A **CIDR block** names a range of addresses as `address/prefix`. The **prefix length** says how many leading bits are fixed. The rest are free. So a `/n` block contains 2^(32−n) addresses: each free bit doubles the count, and there are 32 − n free bits. We say "two to the power thirty-two minus n" for 2^(32−n), and we say "ten dot zero dot zero dot zero slash sixteen" for `10.0.0.0/16`.

By hand:

| Block | Free bits | Addresses |
|---|---|---|
| `/16` | 32 − 16 = 16 | 2^16 = 65,536 |
| `/20` | 12 | 2^12 = 4,096 |
| `/24` | 8 | 2^8 = 256 |
| `/28` | 4 | 2^4 = 16 |

Cutting a `/16` into `/24`s fixes 8 more bits, so there are 2^8 = 256 subnets of 256 addresses each.

AWS rules: **[from docs]** [VPC CIDR blocks](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-cidr-blocks.html#vpc-sizing-ipv4) (accessed 2026-12-08) allows an IPv4 VPC block between `/16` and `/28`. **[from docs]** [Subnet sizing](https://docs.aws.amazon.com/vpc/latest/userguide/subnet-sizing.html#subnet-sizing-ipv4) (accessed 2026-12-08) says AWS reserves the first four addresses and the last address of every subnet: the network address, the VPC router, an address reserved by AWS, one for future use, and the network broadcast address. The resolver uses the primary VPC CIDR base plus two; AWS also reserves the subnet base plus two in every subnet, without putting a separate resolver there. So a `/24` subnet has 256 − 5 = 251 usable addresses.

**Say it aloud.** "A slash twenty-four has eight free bits, two to the eight is two hundred fifty-six addresses, minus the five AWS reserves leaves two hundred fifty-one."

**How to think.** (1) How many addresses will I need, including growth? (2) Does this block overlap another network I may connect to later (another VPC, an office network)? Overlaps cannot be routed. (3) How many subnets, in how many AZs?

**Worked example.** In `10.0.1.0/24` the reserved addresses are `10.0.1.0` (network), `10.0.1.1` (router), `10.0.1.2` (reserved by AWS), `10.0.1.3` (future use) and `10.0.1.255` (broadcast). In the lesson's `10.0.0.0/16` VPC, the resolver address is `10.0.0.2`, not `10.0.1.2`. Does `10.0.1.0/24` overlap `10.0.0.0/23`? A `/23` has 9 free bits, 512 addresses, from `10.0.0.0` to `10.0.1.255`. That contains all of `10.0.1.0/24`, so yes.

**Python check.** Item `cidr-arithmetic` repeats the table, carves the `/16`, lists the reserved addresses and checks membership and overlap with Python's standard `ipaddress` module.

File: [`items/s15_cidr_arithmetic.py`](../code/cloud/aws/items/s15_cidr_arithmetic.py)

```python
import ipaddress

# By hand: a /n block has 2 ** (32 - n) addresses (32 bits in IPv4).
for prefix in (16, 20, 24, 28):
    print(f"/{prefix}: 2 ** {32 - prefix:>2} = {2 ** (32 - prefix):>6} addresses")

vpc = ipaddress.ip_network("10.0.0.0/16")
print("VPC", vpc, "has", vpc.num_addresses, "addresses,",
      vpc.network_address, "to", vpc.broadcast_address)

# Carve the /16 into /24 subnets.
subnets = list(vpc.subnets(new_prefix=24))
print("number of /24 subnets:", len(subnets))
print("first three:", [str(s) for s in subnets[:3]])

# AWS keeps 5 addresses in every subnet: the first four and the last one.
public = subnets[1]                       # 10.0.1.0/24
reserved = list(public)[:4] + [public.broadcast_address]
print("reserved in", public, ":", [str(a) for a in reserved])
print("usable by your machines:", public.num_addresses - 5)

# Is an address inside a block?  Do two blocks overlap?
print(ipaddress.ip_address("10.0.1.37") in public)
print(ipaddress.ip_network("10.0.1.0/24").overlaps(ipaddress.ip_network("10.0.0.0/23")))
print(ipaddress.ip_network("10.0.2.0/24").overlaps(ipaddress.ip_network("10.0.1.0/24")))

# A mistake: host bits set in a network address.
try:
    ipaddress.ip_network("10.0.1.5/24")
except ValueError as err:
    print("ValueError:", err)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item cidr-arithmetic
```

**[run here]** Output:

```text
/16: 2 ** 16 =  65536 addresses
/20: 2 ** 12 =   4096 addresses
/24: 2 **  8 =    256 addresses
/28: 2 **  4 =     16 addresses
VPC 10.0.0.0/16 has 65536 addresses, 10.0.0.0 to 10.0.255.255
number of /24 subnets: 256
first three: ['10.0.0.0/24', '10.0.1.0/24', '10.0.2.0/24']
reserved in 10.0.1.0/24 : ['10.0.1.0', '10.0.1.1', '10.0.1.2', '10.0.1.3', '10.0.1.255']
usable by your machines: 251
True
True
False
ValueError: 10.0.1.5/24 has host bits set
```

Every number matches the hand calculation. The last line is a common mistake made visible: `10.0.1.5/24` is not a network address, because its last eight bits (the host bits) are not zero.

**Common mistake.** Asking for a VPC larger than AWS allows. The error gallery shows the reply **[run here]**:

```text
An error occurred (InvalidVpc.Range) when calling the CreateVpc operation: The CIDR '10.0.0.0/8' is invalid.
```

Read `InvalidVpc.Range` as "the size is outside the allowed range": `/8` is larger than `/16`.

**Check yourself.** How many usable addresses does an AWS subnet `10.0.2.0/28` have? Does `10.0.2.0/28` overlap `10.0.2.16/28`?

<details><summary>Worked solution</summary>

A `/28` has 2^4 = 16 addresses; minus 5 reserved leaves 11 usable. `10.0.2.0/28` covers `10.0.2.0`–`10.0.2.15`; `10.0.2.16/28` starts at `.16`. They do not overlap.

</details>

### 7.2 A VPC: subnets, route tables, gateways and firewalls

**Plain words.** A **VPC** (virtual private cloud) is your own private network inside AWS, with an address range you choose (**[from docs]** [What is Amazon VPC](https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html) (accessed 2026-12-08)). Inside it:

- A **subnet** is a slice of the VPC's range in one AZ.
- A **route table** says where traffic for each destination goes. Every route table has a `local` route for the VPC's own range.
- An **internet gateway** connects the VPC to the internet (**[from docs]** [Internet gateways](https://docs.aws.amazon.com/vpc/latest/userguide/VPC_Internet_Gateway.html) (accessed 2026-12-08)).
- **[from docs]** [Subnet types](https://docs.aws.amazon.com/vpc/latest/userguide/configure-subnets.html#subnet-types) (accessed 2026-12-08) defines a **public subnet** as one with a direct route to an internet gateway, and a **private subnet** as one without.
- A **NAT gateway** lets machines in a private subnet start outbound connections to the internet while staying unreachable from it (**[from docs]** [NAT gateways](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-nat-gateway.html) (accessed 2026-12-08)).
- A **security group** filters traffic at the instance; a **network ACL** filters at the subnet. **[from docs]** [Compare security groups and network ACLs](https://docs.aws.amazon.com/vpc/latest/userguide/infrastructure-security.html#VPC_Security_Comparison) (accessed 2026-12-08): security groups have "Allow rules only" and return traffic is "Automatically allowed (stateful)"; network ACLs have "Allow and deny rules", evaluate "rules in ascending order until a match", and return traffic "Must be explicitly allowed (stateless)".
- A **VPC endpoint** reaches an AWS service without the internet. **[from docs]** [Gateway endpoints](https://docs.aws.amazon.com/vpc/latest/privatelink/gateway-endpoints.html) (accessed 2026-12-08) exist for S3 and DynamoDB, and the page says "There is no additional charge for using gateway endpoints."

**Say it aloud.** "The VPC is ten dot zero slash sixteen. The public subnet's route table sends zero dot zero dot zero dot zero slash zero to the internet gateway. The private subnet has only the local route plus a gateway endpoint for S3."

**How to think.** (1) Which machines must be reachable from the internet? Usually only a load balancer, so only it sits in a public subnet. (2) Which machines need to reach out? Give private subnets a NAT gateway only if they need the general internet, and an endpoint if they need only S3 or DynamoDB. (3) Which ports, from where? Security groups first; NACLs for coarse subnet-wide rules.

**Worked example.** A route table is read by the most specific match. "Most specific" means: among the routes whose destination block contains the packet's address, the one with the longest prefix wins, because a longer prefix names a smaller block. So `10.0.0.0/16` (65,536 addresses) beats `0.0.0.0/0` (every address) whenever both contain the destination. Private subnet, destination `10.0.2.9`: matches `10.0.0.0/16` → `local`. Public subnet, destination `52.0.0.1`: does not match `10.0.0.0/16`; matches `0.0.0.0/0` → the internet gateway. Private subnet, destination an S3 address: matches the S3 prefix list route → the gateway endpoint. Private subnet, destination `52.0.0.1` with no NAT: no route matches, so the packet is dropped. That is what "private" means.

**Python check.** Item `vpc-build` creates the VPC, two subnets, an internet gateway, two route tables, an S3 gateway endpoint and a security group, then reads everything back and prints it as a tree.

File: [`items/s16_vpc_build.py`](../code/cloud/aws/items/s16_vpc_build.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import boto3
from moto import mock_aws

TAGS = [{"Key": "Project", "Value": "aws-from-zero"}]


def tagged(resource_type):
    return [{"ResourceType": resource_type, "Tags": TAGS}]


with mock_aws():
    ec2 = boto3.client("ec2")

    # 1. The VPC: your private address space, 10.0.0.0/16.
    vpc_id = ec2.create_vpc(CidrBlock="10.0.0.0/16",
                            TagSpecifications=tagged("vpc"))["Vpc"]["VpcId"]

    # 2. Two subnets in one Availability Zone.
    public_id = ec2.create_subnet(VpcId=vpc_id, CidrBlock="10.0.1.0/24",
                                  AvailabilityZone="us-east-1a",
                                  TagSpecifications=tagged("subnet"))["Subnet"]["SubnetId"]
    private_id = ec2.create_subnet(VpcId=vpc_id, CidrBlock="10.0.2.0/24",
                                   AvailabilityZone="us-east-1a",
                                   TagSpecifications=tagged("subnet"))["Subnet"]["SubnetId"]

    # 3. An internet gateway, attached to the VPC.
    igw_id = ec2.create_internet_gateway(
        TagSpecifications=tagged("internet-gateway"))["InternetGateway"]["InternetGatewayId"]
    ec2.attach_internet_gateway(InternetGatewayId=igw_id, VpcId=vpc_id)

    # 4. The public route table sends 0.0.0.0/0 to the gateway. That route
    #    is what makes the subnet "public".
    public_rt = ec2.create_route_table(
        VpcId=vpc_id, TagSpecifications=tagged("route-table"))["RouteTable"]["RouteTableId"]
    ec2.create_route(RouteTableId=public_rt, DestinationCidrBlock="0.0.0.0/0",
                     GatewayId=igw_id)
    ec2.associate_route_table(RouteTableId=public_rt, SubnetId=public_id)

    # 5. The private route table has only the local route. A gateway
    #    endpoint lets the private subnet reach S3 without the internet.
    private_rt = ec2.create_route_table(
        VpcId=vpc_id, TagSpecifications=tagged("route-table"))["RouteTable"]["RouteTableId"]
    ec2.associate_route_table(RouteTableId=private_rt, SubnetId=private_id)
    endpoint = ec2.create_vpc_endpoint(VpcId=vpc_id, VpcEndpointType="Gateway",
                                       ServiceName="com.amazonaws.us-east-1.s3",
                                       TagSpecifications=tagged("vpc-endpoint"),
                                       RouteTableIds=[private_rt])["VpcEndpoint"]

    # 6. A security group that admits HTTPS only from inside the VPC.
    sg_id = ec2.create_security_group(GroupName="lesson-https-internal",
                                      Description="HTTPS from inside the VPC",
                                      TagSpecifications=tagged("security-group"),
                                      VpcId=vpc_id)["GroupId"]
    ec2.authorize_security_group_ingress(GroupId=sg_id, IpPermissions=[{
        "IpProtocol": "tcp", "FromPort": 443, "ToPort": 443,
        "IpRanges": [{"CidrIp": "10.0.0.0/16", "Description": "inside the VPC"}]}])

    # Print the network as a tree, reading everything back from the API.
    vpc = ec2.describe_vpcs(VpcIds=[vpc_id])["Vpcs"][0]
    print(f"VPC {vpc['CidrBlock']}")
    for subnet in sorted(ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc_id]}])
                         ["Subnets"], key=lambda s: s["CidrBlock"]):
        table = ec2.describe_route_tables(Filters=[
            {"Name": "association.subnet-id", "Values": [subnet["SubnetId"]]}])["RouteTables"][0]
        kind = "public " if subnet["SubnetId"] == public_id else "private"
        print(f"  {kind} subnet {subnet['CidrBlock']} in {subnet['AvailabilityZone']}"
              f" ({subnet['AvailableIpAddressCount']} free addresses)")
        for route in table["Routes"]:
            destination = route.get("DestinationCidrBlock") or "S3 prefix list"
            gateway = route.get("GatewayId", "")
            target = ("local" if gateway == "local" else
                      "internet gateway" if gateway.startswith("igw-") else
                      "S3 gateway endpoint" if gateway.startswith("vpce-") else gateway)
            print(f"      route {destination:<15} -> {target}")
    print("  S3 gateway endpoint:", endpoint["VpcEndpointType"], endpoint["ServiceName"])
    rule = ec2.describe_security_groups(GroupIds=[sg_id])["SecurityGroups"][0]["IpPermissions"][0]
    print(f"  security group: allow tcp {rule['FromPort']} from {rule['IpRanges'][0]['CidrIp']}")
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item vpc-build
```

**[run here]** Output:

```text
VPC 10.0.0.0/16
  public  subnet 10.0.1.0/24 in us-east-1a (251 free addresses)
      route 10.0.0.0/16     -> local
      route 0.0.0.0/0       -> internet gateway
  private subnet 10.0.2.0/24 in us-east-1a (251 free addresses)
      route 10.0.0.0/16     -> local
      route S3 prefix list  -> S3 gateway endpoint
  S3 gateway endpoint: Gateway com.amazonaws.us-east-1.s3
  security group: allow tcp 443 from 10.0.0.0/16
```

Read the tree. Both subnets show 251 free addresses: the five reserved addresses from section 7.1, as the mock models them. The public subnet has the `0.0.0.0/0` route to the internet gateway; the private one has the local route and the S3 endpoint route, and nothing else. The security group admits TCP port 443 only from inside the VPC.

The CLI equivalents **[from docs]**, not run:

```bash
aws ec2 create-vpc --cidr-block 10.0.0.0/16
aws ec2 create-subnet --vpc-id vpc-EXAMPLE --cidr-block 10.0.1.0/24 --availability-zone us-east-1a
aws ec2 create-route --route-table-id rtb-EXAMPLE --destination-cidr-block 0.0.0.0/0 --gateway-id igw-EXAMPLE
```

**[from docs]** [aws ec2 create-vpc reference](https://docs.aws.amazon.com/cli/latest/reference/ec2/create-vpc.html) (accessed 2026-12-08) **[from docs]** [aws ec2 create-subnet reference](https://docs.aws.amazon.com/cli/latest/reference/ec2/create-subnet.html) (accessed 2026-12-08) **[from docs]** [aws ec2 create-route reference](https://docs.aws.amazon.com/cli/latest/reference/ec2/create-route.html) (accessed 2026-12-08)

**What it costs / how to undo it.** **[from docs]** [What is Amazon VPC, pricing](https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html#pricing) (accessed 2026-12-08) says "There's no additional charge for using a VPC", while "some VPC components, such as NAT gateways" are charged. The internet gateway page says "There is no charge for an internet gateway, but there are data transfer charges for EC2 instances that use internet gateways." The gateway endpoint has no additional charge (above). Public IPv4 addresses and NAT gateways are charged (section 7.3). Undo children first: terminate instances, delete endpoints, detach and delete the internet gateway, delete subnets and non-main route tables and security groups, then the VPC.

**Common mistake.** Deleting the VPC first. The error gallery shows the reply **[run here]** (the ID varies):

```text
An error occurred (DependencyViolation) when calling the DeleteVpc operation: The vpc 'vpc-8db636c30538ff0ab' has dependencies and cannot be deleted.
```

`DependencyViolation` means "something still uses this". List what is inside the VPC and delete those first. Item `inventory-teardown` handles only its reduced fixture: it refuses the extra dependencies in `vpc-build`. For this full network, first verify the project tag on each child. Delete the S3 gateway endpoint, disassociate the custom route tables from their subnets, remove the custom route tables and security group, detach and delete the internet gateway, delete the subnets, then delete the VPC. Stop if any dependency is unowned. **[from docs]** [Delete your VPC](https://docs.aws.amazon.com/vpc/latest/userguide/delete-vpc.html#delete-vpc-cli) (accessed 2026-12-08) distinguishes this API cleanup from the console's automatic cleanup.

**Check yourself.** An instance in a private subnet with no NAT gateway runs `pip install`. What happens, and name two fixes with their trade-offs.

<details><summary>Worked solution</summary>

The download times out: no route matches internet addresses, so packets are dropped. Fix 1: add a NAT gateway in a public subnet and a `0.0.0.0/0` route to it (works for any site; costs per hour and per GB). Fix 2: bring packages from S3 through the gateway endpoint (no endpoint charge; you must put the packages there first).

</details>

### 7.3 The NAT gateway and the public IPv4 address: two quiet hourly charges

**Plain words.** Two network resources are billed per hour of existence even when no traffic flows. **[from docs]** [Amazon VPC pricing](https://aws.amazon.com/vpc/pricing/) (accessed 2026-12-08), read on 2026-12-08:

- A **NAT gateway** is charged for each hour it exists and for each GB it processes. The page's worked example, for US East (Ohio), says: "For this region, the rate is $0.045 per hour", and 1 GB processed "will result in a charge of $0.045". The N. Virginia rate was not readable on the static page.
- A **public IPv4 address** shows "Hourly charge for In-use Public IPv4 Address $0.005" and the same for an idle one; the page says this applies across commercial, GovCloud and China Regions.

**Say it aloud.** "This NAT gateway costs per hour while it exists, plus per gigabyte through it, whether or not anybody uses it."

**How to think.** (1) Does the private subnet need the general internet, or only S3 and DynamoDB? If only those, a gateway endpoint may replace the NAT gateway. (2) Does each instance need a public IPv4 address? Usually not. (3) How many NAT gateways? One per AZ is a common availability design (my estimate), and each one is billed.

**Worked example.** At the dated Ohio example rate, one NAT gateway that exists all month costs 730 × 0.045 = USD 32.85 before any data. Three of them, one per AZ, cost three times that. This is the line the 🧠 Think question is about; item `cost-estimator` puts it next to the others.

**Python check.** Item `cost-estimator` (section 10.3) contains both rates as dated, sourced parameters.

**Common mistake.** Creating a NAT gateway for a five-minute experiment and forgetting it. There is no error. The fix is the inventory in section 14 and a budget alert in section 10.2.

**Check yourself.** Using the dated example rates, which costs more in a 730-hour month: one NAT gateway with no traffic, or six public IPv4 addresses?

<details><summary>Worked solution</summary>

NAT gateway: 730 × 0.045 = USD 32.85. Six addresses: 6 × 730 × 0.005 = USD 21.90. The NAT gateway costs more. Recheck both rates on the live page before relying on them.

</details>

## 8 Databases and messaging, in brief

### 8.1 DynamoDB: a key-value table

**Plain words.** **Amazon DynamoDB** stores **items** (like rows) in **tables**. Each item has **attributes** (like columns), and items in one table can have different attributes. **[from docs]** [DynamoDB core components](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/HowItWorks.CoreComponents.html#HowItWorks.CoreComponents.PrimaryKey) (accessed 2026-12-08) defines the **primary key**: a **partition key** alone, or a partition key plus a **sort key**. You read efficiently by key. A **Query** reads the items of one partition key, optionally a range of sort keys (**[from docs]** [Query](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Query.html) (accessed 2026-12-08)). A complete **Scan** reads the whole table across all its pages (**[from docs]** [Scan](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Scan.html) (accessed 2026-12-08)). **[from docs]** [DynamoDB pricing](https://aws.amazon.com/dynamodb/pricing/) (accessed 2026-12-08) offers on-demand capacity (pay per request) and provisioned capacity.

**Say it aloud.** "The table lesson-runs has partition key experiment and sort key run_id. Query experiment equals tiny-gpt where run_id begins with 2026-12-08."

**How to think.** (1) What questions will I ask of this data? Design the key so each question is a Query, not a Scan. (2) On-demand or provisioned? On-demand for unknown or spiky traffic. (3) What values go in? Numbers go in as `Decimal` from Python.

**Worked example.** Runs keyed by `experiment` and `run_id` (an ISO timestamp). "All tiny-gpt runs on 8 December" is a Query: partition key `tiny-gpt`, sort key `begins_with("2026-12-08")`. "All runs with loss below 2" is not a key question, so it needs a Scan with a filter, which reads every item and pays for every read.

**Python check.** Item `dynamodb` uses the boto3 resource interface, which converts Python values to DynamoDB's types for you.

File: [`items/s17_dynamodb.py`](../code/cloud/aws/items/s17_dynamodb.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

from decimal import Decimal

import boto3
from boto3.dynamodb.conditions import Key
from moto import mock_aws

with mock_aws():
    dynamodb = boto3.resource("dynamodb")        # the resource interface: plain Python values
    table = dynamodb.create_table(
        TableName="lesson-runs",
        KeySchema=[{"AttributeName": "experiment", "KeyType": "HASH"},   # partition key
                   {"AttributeName": "run_id", "KeyType": "RANGE"}],     # sort key
        AttributeDefinitions=[{"AttributeName": "experiment", "AttributeType": "S"},
                              {"AttributeName": "run_id", "AttributeType": "S"}],
        BillingMode="PAY_PER_REQUEST")           # on-demand: pay per read and write
    table.wait_until_exists()
    print("table status:", table.table_status, "| billing:",
          table.billing_mode_summary["BillingMode"])

    runs = [("tiny-gpt", "2026-12-08T10:00", "2.31"), ("tiny-gpt", "2026-12-08T11:00", "2.05"),
            ("tiny-gpt", "2026-12-09T09:30", "1.98"), ("bpe", "2026-12-08T12:00", "0.00")]
    for experiment, run_id, loss in runs:
        table.put_item(Item={"experiment": experiment, "run_id": run_id,
                             "loss": Decimal(loss)})       # numbers go in as Decimal

    item = table.get_item(Key={"experiment": "tiny-gpt",
                               "run_id": "2026-12-08T11:00"})["Item"]
    print("get_item:", item)

    # Query: one page from one partition, with sort keys in a range.
    december_8 = table.query(KeyConditionExpression=Key("experiment").eq("tiny-gpt")
                             & Key("run_id").begins_with("2026-12-08"))
    print("query returned", december_8["Count"], "items:",
          [i["run_id"] for i in december_8["Items"]])

    # Scan: one page (up to 1 MB). All four items fit here; larger tables need pagination.
    everything = table.scan()
    print("scan read", everything["ScannedCount"], "items")

    try:
        table.put_item(Item={"experiment": "bpe", "run_id": "x", "loss": 0.5})
    except TypeError as err:
        print("TypeError:", err)

    table.delete()
    print("tables left:", list(dynamodb.tables.all()))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item dynamodb
```

**[run here]** Output:

```text
table status: ACTIVE | billing: PAY_PER_REQUEST
get_item: {'experiment': 'tiny-gpt', 'run_id': '2026-12-08T11:00', 'loss': Decimal('2.05')}
query returned 2 items: ['2026-12-08T10:00', '2026-12-08T11:00']
scan read 4 items
TypeError: Float types are not supported. Use Decimal types instead.
tables left: []
```

The Query returned 2 items; the Scan read all 4 because they fit in one page. Both operations return at most 1 MB per request. **[from docs]** [Query pagination](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Query.Pagination.html) (accessed 2026-12-08) explains the continuation rule. If a response contains `LastEvaluatedKey`, pass it as `ExclusiveStartKey` on the next request and continue until the key is absent. Sum `Count` and `ScannedCount` across pages; neither is a whole-result count while another page remains. A boto3 client paginator performs that continuation for you (section 4.4). The `TypeError` is the most common first DynamoDB bug in Python: boto3 refuses a `float` and asks for `Decimal`.

The CLI equivalents **[from docs]**, not run:

```bash
aws dynamodb create-table --table-name lesson-runs --attribute-definitions AttributeName=experiment,AttributeType=S AttributeName=run_id,AttributeType=S --key-schema AttributeName=experiment,KeyType=HASH AttributeName=run_id,KeyType=RANGE --billing-mode PAY_PER_REQUEST
aws dynamodb query --table-name lesson-runs --key-condition-expression "experiment = :e AND begins_with(run_id, :d)" --expression-attribute-values '{":e":{"S":"tiny-gpt"},":d":{"S":"2026-12-08"}}'
```

**[from docs]** [aws dynamodb create-table reference](https://docs.aws.amazon.com/cli/latest/reference/dynamodb/create-table.html) (accessed 2026-12-08) **[from docs]** [aws dynamodb query reference](https://docs.aws.amazon.com/cli/latest/reference/dynamodb/query.html) (accessed 2026-12-08)

**What it costs / how to undo it.** On-demand tables are billed per request and per GB stored (see the pricing page for the current rates; none is quoted here). Undo with `delete_table` (`table.delete()` in the script).

**Common mistake.** Reading a table that does not exist, or exists in another Region. The error gallery shows the reply **[run here]**: `An error occurred (ResourceNotFoundException) when calling the GetItem operation: Requested resource not found`. Check the table name and the client's Region.

**Check yourself.** Why does `begins_with` work on `run_id` but not on `experiment` in a Query?

<details><summary>Worked solution</summary>

A Query must name exactly one partition key value with equality. Conditions such as `begins_with` are allowed only on the sort key, which orders items within that partition.

</details>

### 8.2 RDS and Aurora: relational databases, managed

**Plain words.** **Amazon RDS** runs relational databases (tables with fixed columns, joined with SQL) for you: AWS handles installation, patching, backups and failover options (**[from docs]** [What is Amazon RDS](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/Welcome.html) (accessed 2026-12-08)). **Amazon Aurora** is an AWS-built engine within RDS that is compatible with MySQL and PostgreSQL (**[from docs]** [What is Amazon Aurora](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/CHAP_AuroraOverview.html) (accessed 2026-12-08)).

**Say it aloud.** "A PostgreSQL database on RDS, in two private subnets, reachable only from the application's security group."

**How to think.** (1) Do I need SQL joins and transactions across tables? Then a relational database; otherwise DynamoDB may be simpler. (2) Instance-based billing means it costs money every hour it runs. (3) It belongs in private subnets, never public.

**Worked example.** Experiment metadata with many relationships (runs, configs, datasets, people) fits SQL. A simple "latest status of run X" lookup fits DynamoDB.

**Python check.** No item: an RDS walkthrough in moto would show API calls but no SQL, and the SQL is the point of a relational database. Use a local PostgreSQL or SQLite to learn SQL; the [data tools primer](00_primer_data_tools.md) is a starting point.

**Common mistake.** Making a database publicly accessible "to connect from my laptop". Connect through Session Manager port forwarding or a VPN instead, and keep the database in private subnets.

**Check yourself.** Name one reason to pick DynamoDB and one to pick RDS.

<details><summary>Worked solution</summary>

DynamoDB: key-value access at any scale with pay-per-request billing and no server to size. RDS: SQL queries with joins and transactions across related tables.

</details>

### 8.3 SQS, SNS and EventBridge: passing messages

**Plain words.** Three services move messages between parts of a system so that the parts do not call each other directly.

- **Amazon SQS** is a queue. **[from docs]** [What is Amazon SQS](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/welcome.html) (accessed 2026-12-08): a hosted queue to "integrate and decouple distributed software systems and components". A consumer receives a message, which is normally hidden from other consumers for the **visibility timeout**, and deletes it when done. **[from docs]** [SQS visibility timeout](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html#configuring-visibility-timeout) (accessed 2026-12-08): "The default visibility timeout for a message is 30 seconds." **[from docs]** [SQS message quotas](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/quotas-messages.html) (accessed 2026-12-08): "By default, a message is retained for 4 days", with a maximum of 14 days. **[from docs]** [SQS queue types](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-queue-types.html) (accessed 2026-12-08): standard queues give at-least-once delivery and best-effort ordering; FIFO queues keep order within each message group.
- **Amazon SNS** is a topic: one message published, a copy delivered to every subscriber, such as several queues (**[from docs]** [What is Amazon SNS](https://docs.aws.amazon.com/sns/latest/dg/welcome.html#SNSFanoutScenario) (accessed 2026-12-08)). This is **fan-out**.
- **Amazon EventBridge** routes events by matching their content against **event patterns** in **rules**, and sends matches to **targets** (**[from docs]** [What is EventBridge](https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-what-is.html) (accessed 2026-12-08), **[from docs]** [Event patterns](https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-event-patterns.html) (accessed 2026-12-08)). The overview page now describes two kinds of custom event bus, and recommends the newer one for new applications; this unit uses the rule-and-target model that both pages document.

**Say it aloud.** "Send a job to the queue; a worker receives it, does it, and deletes it." "Publish run-finished to the topic; every subscribed queue gets a copy." "A rule matches events from lesson.trainer whose detail status is FAILED and sends them to the queue."

**How to think.** (1) One consumer per message? SQS. (2) Many consumers per message? SNS fan-out to queues. (3) Route by content, from many sources? EventBridge. (4) What happens if the consumer crashes mid-job? With SQS, the message reappears after the visibility timeout, so the job must be safe to run twice.

**Worked example.** A trainer sends a job to SQS. A worker receives it; the queue normally hides it for 30 seconds. A standard queue can still deliver a duplicate during that interval: the visibility timeout is not an exclusive lock. Processing must tolerate duplicates even before the timeout expires. If the worker finishes and deletes it, it is gone. If the worker crashes, the message becomes visible again and another worker retries it.

**Python check.** Item `messaging` shows all three. EventBridge rules are created in the mock, but moto 5.2.7 could not deliver events here (its event delivery needs the `jsonpath_ng` package, which this environment does not have, and its `TestEventPattern` is not implemented). So the item checks the rule's pattern with a small local function that implements the simplest pattern rule, labelled as a teaching model.

File: [`items/s18_messaging.py`](../code/cloud/aws/items/s18_messaging.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import json

import boto3
from moto import mock_aws

def matches(pattern, event):
    """Teaching model of the simplest event patterns: every key in the
    pattern must be present, and its value must be one of the listed values."""
    for key, wanted in pattern.items():
        if key not in event:
            return False
        if isinstance(wanted, dict):
            if not isinstance(event[key], dict) or not matches(wanted, event[key]):
                return False
        elif event[key] not in wanted:
            return False
    return True


with mock_aws():
    sqs = boto3.client("sqs")
    sns = boto3.client("sns")
    events = boto3.client("events")

    # 1. SQS: a queue holds messages until a consumer deletes them.
    queue_url = sqs.create_queue(QueueName="lesson-jobs")["QueueUrl"]
    queue_arn = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=["QueueArn"])[
        "Attributes"]["QueueArn"]
    attrs = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=[
        "VisibilityTimeout", "MessageRetentionPeriod"])["Attributes"]
    print("queue defaults:", attrs)

    sqs.send_message(QueueUrl=queue_url, MessageBody=json.dumps({"job": "train", "seed": 1}))
    got = sqs.receive_message(QueueUrl=queue_url, MaxNumberOfMessages=1)["Messages"]
    print("received:", got[0]["Body"])
    again = sqs.receive_message(QueueUrl=queue_url).get("Messages", [])
    print("received again while invisible:", len(again))
    sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=got[0]["ReceiptHandle"])

    # 2. SNS: a topic copies each published message to every subscriber.
    topic_arn = sns.create_topic(Name="lesson-run-finished")["TopicArn"]
    sns.subscribe(TopicArn=topic_arn, Protocol="sqs", Endpoint=queue_arn)
    sns.publish(TopicArn=topic_arn, Message="run 42 finished", Subject="done")
    envelope = json.loads(sqs.receive_message(QueueUrl=queue_url)["Messages"][0]["Body"])
    print("from SNS via SQS:", envelope["Type"], "|", envelope["Message"])
    sqs.purge_queue(QueueUrl=queue_url)

    # 3. EventBridge: a rule matches events by pattern and sends them to targets.
    events.put_rule(Name="lesson-failed-runs", EventPattern=json.dumps({
        "source": ["lesson.trainer"], "detail": {"status": ["FAILED"]}}))
    events.put_targets(Rule="lesson-failed-runs",
                       Targets=[{"Id": "to-queue", "Arn": queue_arn}])
    pattern = json.loads(events.describe_rule(Name="lesson-failed-runs")["EventPattern"])
    for status in ("FAILED", "SUCCEEDED"):
        event = {"source": "lesson.trainer", "detail-type": "run",
                 "detail": {"run": 7, "status": status}}
        print(f"status {status:<9} matches the rule: {matches(pattern, event)}")
    print("rule targets:", [t["Id"] for t in
                            events.list_targets_by_rule(Rule="lesson-failed-runs")["Targets"]])

    # Clean up.
    events.remove_targets(Rule="lesson-failed-runs", Ids=["to-queue"])
    events.delete_rule(Name="lesson-failed-runs")
    sns.delete_topic(TopicArn=topic_arn)
    sqs.delete_queue(QueueUrl=queue_url)
    print("queues left:", sqs.list_queues().get("QueueUrls", []))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item messaging
```

**[run here]** Output:

```text
queue defaults: {'VisibilityTimeout': '30', 'MessageRetentionPeriod': '345600'}
received: {"job": "train", "seed": 1}
received again while invisible: 0
from SNS via SQS: Notification | run 42 finished
status FAILED    matches the rule: True
status SUCCEEDED matches the rule: False
rule targets: ['to-queue']
queues left: []
```

Read it. The queue defaults are a 30-second visibility timeout and a retention of 345,600 seconds, which is 4 × 24 × 3,600: four days, matching the documentation. In this mock run, a second receive gets nothing during the visibility timeout. That observation does not prove that real SQS cannot deliver a duplicate. The SNS message arrives in the queue wrapped in an envelope whose `Type` is `Notification`. The FAILED event matches the rule and the SUCCEEDED one does not.

Mock gap: real SNS and EventBridge can deliver to a queue only if the queue's policy allows them to send; moto delivered the SNS message without one.

The CLI equivalents **[from docs]**, not run:

```bash
aws sqs send-message --queue-url QUEUE_URL --message-body '{"job": "train", "seed": 1}'
aws sns publish --topic-arn TOPIC_ARN --message 'run 42 finished'
aws events put-rule --name lesson-failed-runs --event-pattern file://pattern.json
```

**[from docs]** [aws sqs send-message reference](https://docs.aws.amazon.com/cli/latest/reference/sqs/send-message.html) (accessed 2026-12-08) **[from docs]** [aws sns publish reference](https://docs.aws.amazon.com/cli/latest/reference/sns/publish.html) (accessed 2026-12-08) **[from docs]** [aws events put-rule reference](https://docs.aws.amazon.com/cli/latest/reference/events/put-rule.html) (accessed 2026-12-08)

**What it costs / how to undo it.** All three are billed per request or per event (see each service's pricing page; no rates are quoted here). Undo: remove rule targets, delete the rule, delete the topic (its subscriptions go with it), delete the queue.

**Common mistake.** Forgetting to delete a message after processing it. It reappears after the visibility timeout and is processed again and again. The other classic error is a wrong queue name; the error gallery shows **[run here]** `An error occurred (AWS.SimpleQueueService.NonExistentQueue) when calling the GetQueueUrl operation: The specified queue does not exist.`

**Check yourself.** A job takes 2 minutes and the visibility timeout is 30 seconds. What goes wrong, and what do you change?

<details><summary>Worked solution</summary>

After 30 seconds the message becomes visible again, so a second worker can start the same job while the first is still working. A standard queue can also deliver a duplicate before then. Raise the visibility timeout above the job's longest run time (or extend it while working), and make the job safe to run twice.

</details>

## 9 Observability and audit

### 9.1 CloudWatch: metrics, alarms and logs

**Plain words.** **Amazon CloudWatch** collects numbers and text about your resources (**[from docs]** [What is CloudWatch](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/WhatIsCloudWatch.html#cloudwatch-monitoring-overview) (accessed 2026-12-08)).

- A **metric** is a time series of numbers, such as CPU use or your training loss. **[from docs]** [CloudWatch concepts](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/cloudwatch_concepts.html#Namespace) (accessed 2026-12-08) defines a **namespace** (a container for metrics, such as `Lesson/Training`) and **dimensions** (name–value pairs, such as `Run=42`, that identify one series).
- An **alarm** watches one metric and changes state when it crosses a threshold. **[from docs]** [Alarm states](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/alarm-evaluation.html#alarm-states) (accessed 2026-12-08): `OK`, `ALARM`, and `INSUFFICIENT_DATA`, which means "The alarm has just started, the metric is not available, or not enough data is available".
- **CloudWatch Logs** stores text. **[from docs]** [CloudWatch Logs concepts](https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/CloudWatchLogsConcepts.html) (accessed 2026-12-08): a **log event** is one record; a **log stream** is "a sequence of log events that share the same source"; a **log group** holds streams that "share the same retention, monitoring, and access control settings". **[from docs]** [Working with log groups, retention](https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/Working-with-log-groups-and-streams.html#SttingLogRetention) (accessed 2026-12-08): "By default, log data is stored in CloudWatch Logs indefinitely."

**Say it aloud.** "Put the metric TrainLoss in namespace Lesson/Training with dimension Run equals 42. Alarm if its minimum stays above 2.5 for three five-minute periods. Keep the trainer's logs for fourteen days."

**How to think.** (1) Which number tells me the system is unhealthy? Make that a metric. (2) Who must hear about it, and how fast? Make that an alarm with an action. (3) How long must I keep logs? Set a retention; "forever" is the default and is billed. (4) Which log lines will I search for? Make them easy to filter (`ERROR …`).

**Worked example.** Three loss values, 2.4, 2.1 and 1.9, arrive in one 10-minute window. Asked for the minimum, maximum and sample count over that window, CloudWatch answers 1.9, 2.4 and 3. An alarm on the minimum with threshold 2.5 stays out of `ALARM`, because 1.9 is not greater than 2.5.

**Python check.** Item `cloudwatch` writes three data points, reads the statistics, creates an alarm and tests its alarm path manually, then writes three log lines and filters for `ERROR`.

File: [`items/s19_cloudwatch.py`](../code/cloud/aws/items/s19_cloudwatch.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import time
from datetime import datetime, timedelta, timezone

import boto3
from moto import mock_aws

with mock_aws():
    cw = boto3.client("cloudwatch")
    logs = boto3.client("logs")

    # 1. A custom metric: namespace + name + dimensions identify it.
    now = datetime.now(timezone.utc)
    for minutes_ago, loss in [(3, 2.4), (2, 2.1), (1, 1.9)]:
        cw.put_metric_data(Namespace="Lesson/Training", MetricData=[{
            "MetricName": "TrainLoss", "Dimensions": [{"Name": "Run", "Value": "42"}],
            "Timestamp": now - timedelta(minutes=minutes_ago), "Value": loss}])
    stats = cw.get_metric_statistics(
        Namespace="Lesson/Training", MetricName="TrainLoss",
        Dimensions=[{"Name": "Run", "Value": "42"}],
        StartTime=now - timedelta(minutes=10), EndTime=now,
        Period=600, Statistics=["Minimum", "Maximum", "SampleCount"])
    point = stats["Datapoints"][0]
    print("metric over 10 minutes: min", point["Minimum"], "max", point["Maximum"],
          "samples", point["SampleCount"])

    # 2. An alarm watches one metric and changes state when a threshold is crossed.
    cw.put_metric_alarm(
        AlarmName="lesson-loss-not-falling", Namespace="Lesson/Training",
        MetricName="TrainLoss", Dimensions=[{"Name": "Run", "Value": "42"}],
        Statistic="Minimum", Period=300, EvaluationPeriods=3,
        Threshold=2.5, ComparisonOperator="GreaterThanThreshold",
        TreatMissingData="missing")
    alarm = cw.describe_alarms(AlarmNames=["lesson-loss-not-falling"])["MetricAlarms"][0]
    print("new alarm state:", alarm["StateValue"])
    cw.set_alarm_state(AlarmName="lesson-loss-not-falling", StateValue="ALARM",
                       StateReason="manual test of the alarm path")
    alarm = cw.describe_alarms(AlarmNames=["lesson-loss-not-falling"])["MetricAlarms"][0]
    print("after a manual test:", alarm["StateValue"])

    # 3. Logs: a log group holds streams; a stream holds timestamped events.
    logs.create_log_group(logGroupName="/lesson/trainer")
    logs.put_retention_policy(logGroupName="/lesson/trainer", retentionInDays=14)
    logs.create_log_stream(logGroupName="/lesson/trainer", logStreamName="run-42")
    millis = int(time.time() * 1000)
    logs.put_log_events(logGroupName="/lesson/trainer", logStreamName="run-42", logEvents=[
        {"timestamp": millis, "message": "step 100 loss 2.10"},
        {"timestamp": millis + 1, "message": "ERROR out of memory at step 150"},
        {"timestamp": millis + 2, "message": "step 200 loss 1.90"}])
    group = logs.describe_log_groups(logGroupNamePrefix="/lesson")["logGroups"][0]
    print("log group:", group["logGroupName"], "| retention days:", group["retentionInDays"])
    found = logs.filter_log_events(logGroupName="/lesson/trainer", filterPattern="ERROR")
    print("lines matching ERROR:", [e["message"] for e in found["events"]])

    # Clean up.
    cw.delete_alarms(AlarmNames=["lesson-loss-not-falling"])
    logs.delete_log_group(logGroupName="/lesson/trainer")
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item cloudwatch
```

**[run here]** Output:

```text
metric over 10 minutes: min 1.9 max 2.4 samples 3.0
new alarm state: OK
after a manual test: ALARM
log group: /lesson/trainer | retention days: 14
lines matching ERROR: ['ERROR out of memory at step 150']
```

The statistics match the worked example. Mock gap: the mock reported the new alarm as `OK`. The documentation says a new alarm starts in `INSUFFICIENT_DATA` ("The alarm has just started"). `set_alarm_state` is a real API for testing what happens when an alarm fires. The retention is 14 days, and the filter found the one `ERROR` line.

The CLI equivalents **[from docs]**, not run:

```bash
aws cloudwatch put-metric-data --namespace Lesson/Training --metric-name TrainLoss --dimensions Run=42 --value 1.9
aws logs filter-log-events --log-group-name /lesson/trainer --filter-pattern ERROR
```

**[from docs]** [aws cloudwatch put-metric-data reference](https://docs.aws.amazon.com/cli/latest/reference/cloudwatch/put-metric-data.html) (accessed 2026-12-08) **[from docs]** [aws logs filter-log-events reference](https://docs.aws.amazon.com/cli/latest/reference/logs/filter-log-events.html) (accessed 2026-12-08)

**What it costs / how to undo it.** Custom metrics, alarms, log ingestion and log storage are billed (see the CloudWatch pricing page; no rates are quoted here). Undo: delete the alarms and the log group. Set a retention on every log group you create.

**Common mistake.** Setting retention on a log group that does not exist yet. The error gallery shows **[run here]** `An error occurred (ResourceNotFoundException) when calling the PutRetentionPolicy operation: The specified log group does not exist.` Create the group first. Log groups created for you by other services start with the default retention of "indefinitely" unless you set one (how and when each service creates its group is **(unverified)** here); check every group you own.

**Check yourself.** An alarm uses `TreatMissingData="missing"` and the metric stops arriving. Which state do you expect it to move towards, and why does that matter for a crashed training job?

<details><summary>Worked solution</summary>

Towards `INSUFFICIENT_DATA`, because there is not enough data to evaluate. A crashed job stops sending its loss metric, so an alarm that only fires on high loss never fires. Alert on missing data too, or on a heartbeat metric.

</details>

### 9.2 CloudTrail: the record of every API call

**Scope of this heading.** CloudTrail does not automatically record every API call. **Management events** describe supported control operations, such as creating or deleting a bucket. **Data events** describe operations on its contents, such as `GetObject` and `DeleteObject`, or execution such as Lambda `Invoke`. Event history covers management events. This example's trail also records management events by default; data events require explicit selectors and have additional charges. **[from docs]** [Logging data events](https://docs.aws.amazon.com/awscloudtrail/latest/userguide/logging-data-events-with-cloudtrail.html) (accessed 2026-12-08).

**Plain words.** **AWS CloudTrail** records API calls. **[from docs]** [What is CloudTrail](https://docs.aws.amazon.com/awscloudtrail/latest/userguide/cloudtrail-user-guide.html) (accessed 2026-12-08): "Actions taken by a user, role, or an AWS service are recorded as events in CloudTrail. Events include actions taken in the AWS Management Console, AWS Command Line Interface, and AWS SDKs and APIs." **[from docs]** [CloudTrail Event history](https://docs.aws.amazon.com/awscloudtrail/latest/userguide/view-cloudtrail-events.html#event-history-limitations) (accessed 2026-12-08): "The Event history provides a viewable, searchable, downloadable, and immutable record of the past 90 days of management events in an AWS Region", and "There are no CloudTrail charges for viewing the Event history." A **trail** keeps events longer by "delivering and storing these events in an Amazon S3 bucket".

This is why the shared responsibility model is enforceable: supported management operations leave records with the caller's identity, including the session name from section 3.6.

**Say it aloud.** "Who called DeleteBucket on this bucket, from which identity, at what time? Look it up in CloudTrail."

**How to think.** (1) Is a multi-Region trail delivering to a protected bucket, so the record outlives 90 days and covers every Region? (2) Is log file validation on, so tampering is detectable? (3) Who can delete the trail or the bucket? Very few principals.

**Worked example.** Your bucket vanished. Event history, filtered by event name `DeleteBucket` in the bucket's Region, shows the time, the ARN of the caller (say `assumed-role/deploy/ci-run-118`) and the source address. The session name points at CI run 118. Without CloudTrail you would be guessing.

**Python check.** Item `cloudtrail` creates the S3 bucket and bucket policy a trail needs, reads the stored policy back and prints the `aws:SourceArn` condition of each statement, creates a multi-Region trail with log file validation, starts it, tries to look up events, and cleans up.

File: [`items/s20_cloudtrail.py`](../code/cloud/aws/items/s20_cloudtrail.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import json

import boto3
from moto import mock_aws

ACCOUNT = "123456789012"
BUCKET = f"lesson-trail-{ACCOUNT}"
TRAIL_ARN = f"arn:aws:cloudtrail:us-east-1:{ACCOUNT}:trail/lesson-trail"

with mock_aws():
    s3 = boto3.client("s3")
    trail = boto3.client("cloudtrail")

    # CloudTrail writes log files into a bucket whose policy lets it do so.
    # aws:SourceArn on both statements: the CloudTrail service may use this
    # bucket only on behalf of this one trail (the confused-deputy guard).
    s3.create_bucket(Bucket=BUCKET)
    policy = {
        "Version": "2012-10-17", "Statement": [
            {"Sid": "AWSCloudTrailAclCheck", "Effect": "Allow",
             "Principal": {"Service": "cloudtrail.amazonaws.com"},
             "Action": "s3:GetBucketAcl", "Resource": f"arn:aws:s3:::{BUCKET}",
             "Condition": {"StringEquals": {"aws:SourceArn": TRAIL_ARN}}},
            {"Sid": "AWSCloudTrailWrite", "Effect": "Allow",
             "Principal": {"Service": "cloudtrail.amazonaws.com"},
             "Action": "s3:PutObject",
             "Resource": f"arn:aws:s3:::{BUCKET}/AWSLogs/{ACCOUNT}/*",
             "Condition": {"StringEquals": {"s3:x-amz-acl": "bucket-owner-full-control",
                                            "aws:SourceArn": TRAIL_ARN}}}]}
    s3.put_bucket_policy(Bucket=BUCKET, Policy=json.dumps(policy))
    stored = json.loads(s3.get_bucket_policy(Bucket=BUCKET)["Policy"])
    for statement in stored["Statement"]:
        print(statement["Sid"], "aws:SourceArn =",
              statement["Condition"]["StringEquals"]["aws:SourceArn"])

    created = trail.create_trail(Name="lesson-trail", S3BucketName=BUCKET,
                                 IsMultiRegionTrail=True,
                                 EnableLogFileValidation=True)
    trail.start_logging(Name="lesson-trail")
    print("trail ARN:", created["TrailARN"])
    print("policy names this trail:", created["TrailARN"] == TRAIL_ARN)
    print("multi-Region:", created["IsMultiRegionTrail"],
          "| log file validation:", created["LogFileValidationEnabled"])
    print("logging now:", trail.get_trail_status(Name="lesson-trail")["IsLogging"])

    # Event history: the API you would use to ask "who did what, when?"
    try:
        page = trail.lookup_events(LookupAttributes=[
            {"AttributeKey": "EventName", "AttributeValue": "DeleteBucket"}], MaxResults=5)
        print("DeleteBucket events:", len(page["Events"]))
    except NotImplementedError as err:   # raised by the mock, never by real AWS
        print("mock limitation:", err)

    trail.stop_logging(Name="lesson-trail")
    trail.delete_trail(Name="lesson-trail")
    s3.delete_bucket_policy(Bucket=BUCKET)
    s3.delete_bucket(Bucket=BUCKET)
    print("trails left:", trail.describe_trails()["trailList"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item cloudtrail
```

**[run here]** Output:

```text
AWSCloudTrailAclCheck aws:SourceArn = arn:aws:cloudtrail:us-east-1:123456789012:trail/lesson-trail
AWSCloudTrailWrite aws:SourceArn = arn:aws:cloudtrail:us-east-1:123456789012:trail/lesson-trail
trail ARN: arn:aws:cloudtrail:us-east-1:123456789012:trail/lesson-trail
policy names this trail: True
multi-Region: True | log file validation: True
logging now: True
mock limitation: The lookup_events action has not been implemented
trails left: []
```

Read the output from the top. The first two lines come from the policy that S3 stored: both statements carry `aws:SourceArn`, and its value is the ARN of one trail. The fourth line, `policy names this trail: True`, compares that value with the ARN that `create_trail` returned. They are equal, so the policy names the trail that uses the bucket. The **Common mistake** paragraph below explains why the condition is there. moto 5.2.7 does not read the bucket policy when it creates a trail: a separate run on 2026-12-08 created the trail with an `aws:SourceArn` that named another trail, and with no bucket policy at all. So this item shows that the condition is present and correct. It does not show real CloudTrail being refused when the condition does not match **(unverified)**.

The trail is created, multi-Region, with validation on, and logging. Then the honest line: `mock limitation: The lookup_events action has not been implemented`. moto 5.2.7 does not implement `LookupEvents`, so this course cannot show you real event records. The `NotImplementedError` comes from the mock, never from AWS. Against a real account you would run the command below.

```bash
aws cloudtrail lookup-events --lookup-attributes AttributeKey=EventName,AttributeValue=DeleteBucket --max-items 5
```

**[from docs]** [aws cloudtrail lookup-events reference](https://docs.aws.amazon.com/cli/latest/reference/cloudtrail/lookup-events.html) (accessed 2026-12-08)

**What it costs / how to undo it.** Event history is free to view. The CloudTrail user guide says one copy of management events to your S3 bucket has no CloudTrail charge, but the bucket's storage is billed. Undo: stop logging, delete the trail, empty and delete the bucket.

**Common mistake.** Creating a trail whose bucket policy does not let CloudTrail write. Real CloudTrail checks the bucket policy when you create the trail (the exact error text is **(unverified)** here). The bucket policy in the item has two statements, an ACL check and a write under `AWSLogs/<account>/`. It follows the official policy. **[from docs]** [Amazon S3 bucket policy for CloudTrail](https://docs.aws.amazon.com/awscloudtrail/latest/userguide/create-s3-bucket-policy-for-cloudtrail.html) (accessed 2026-12-08): the two statements, their actions, the service principal, the `s3:x-amz-acl` condition and the `aws:SourceArn` condition on *both* statements match the policy on that page. The item's `Sid` values are shorter than the page's (`AWSCloudTrailAclCheck20150319`, `AWSCloudTrailWrite20150319`); a `Sid` is only a label.

A second mistake is to leave out `aws:SourceArn`. The policy still works without it, so nothing warns you. The page says: "As a security best practice, add an `aws:SourceArn` condition key to the Amazon S3 bucket policy. The IAM global condition key `aws:SourceArn` helps ensure that CloudTrail writes to the S3 bucket only for a specific trail or trails." The value is "always the ARN of the trail (or array of trail ARNs) that is using the bucket to store logs". The item writes it as `arn:aws:cloudtrail:us-east-1:123456789012:trail/lesson-trail`: partition, service, the trail's home Region, the account, then `trail/` and the trail name (section 2.3 reads ARNs field by field). Here is the reasoning. The principal `cloudtrail.amazonaws.com` is the CloudTrail *service*, which works for every AWS customer. Without the condition, the policy says "CloudTrail may write here", whichever customer's trail asked it to. With the condition, it says "CloudTrail may write here only on behalf of my trail". A service being tricked into using its own access for someone else is called the **confused deputy** problem. The service is the deputy: it holds the permission, and it acts for many customers. `aws:SourceArn` (or `aws:SourceAccount`) on a service principal is the standard guard. Say it aloud: "Allow the CloudTrail service to put objects under AWSLogs slash my account, only when the source ARN is my trail." The condition uses `StringEquals`, so by the missing-key rule of section 3.4 a request that carries no `aws:SourceArn` does not match either. The same page also notes that CloudTrail keeps retrying delivery to an unreachable bucket for 30 days and charges for those attempts, so delete a misconfigured trail.

**Check yourself.** Why should the bucket that holds your trail be in a different account from your workloads in a larger organisation?

<details><summary>Worked solution</summary>

An attacker or a mistake with administrator rights in the workload account could delete the trail's bucket and erase the evidence. A separate log-archive account, with tight access, keeps the record intact. The enterprise lesson sets this up.

</details>

## 10 Cost

### 10.1 The pricing dimensions of each service in this course

**Plain words.** Every service charges for a few counted quantities. Before you create a resource, list its dimensions. This table collects the ones this course has met, with the page to read for current prices. It states dimensions, not prices.

| Service | Main pricing dimensions | Billed while idle? | Official page |
|---|---|---|---|
| EC2 | Instance seconds (by type), EBS GB-month, data out | Yes, while running; EBS while it exists | [EC2 On-Demand](https://aws.amazon.com/ec2/pricing/on-demand/) |
| Lambda | Requests, GB-seconds of duration | No | [Lambda](https://aws.amazon.com/lambda/pricing/) |
| S3 | GB-month by class, requests, retrievals, data out | Storage, yes | [S3](https://aws.amazon.com/s3/pricing/) |
| VPC | NAT gateway hours and GB, public IPv4 hours, interface endpoints | Yes for NAT and IPv4 | [VPC](https://aws.amazon.com/vpc/pricing/) |
| DynamoDB | On-demand requests or provisioned capacity, GB-month | Storage, yes | [DynamoDB](https://aws.amazon.com/dynamodb/pricing/) |
| EKS | Cluster hours, plus worker compute | Yes | [EKS](https://aws.amazon.com/eks/pricing/) |
| CloudWatch | Custom metrics, alarms, log ingestion and storage | Storage, yes | CloudWatch pricing page |
| Budgets | Free for monitoring; action-enabled budgets beyond two | No | [Budgets](https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/) |
| Cost Explorer | Console free; each paginated API request | No | [Cost Explorer](https://aws.amazon.com/aws-cost-management/aws-cost-explorer/pricing/) |

**Say it aloud.** "This workload pays per hour for the NAT gateway and the address, per gigabyte through the NAT gateway, and per request and GB-second for Lambda."

**How to think.** (1) Which dimensions run while idle? (2) Which grow with traffic? (3) What is the price per unit today, from the official page, in my Region? (4) What is my usage per month, with a range?

**Worked example.** For the Lambda function in section 6.3: two dimensions, requests (2,000,000 per month) and GB-seconds (300,000 per month, from the section 6.3 check). Both have free allowances on the pricing page. Neither runs while idle.

**Python check.** Item `cost-estimator` (section 10.3) turns this table into code.

**Common mistake.** Copying a price from a blog post or from memory. Prices differ by Region and change over time. Use the official page, write down the date and the Region, and keep that note next to the number.

**Check yourself.** Which two rows of the table keep charging after every program has stopped, if you forget to delete them?

<details><summary>Worked solution</summary>

The VPC row (NAT gateway hours and public IPv4 hours) and storage rows (S3 GB-month, EBS GB-month, DynamoDB storage, CloudWatch log storage). EKS also charges per cluster hour while the cluster exists.

</details>

### 10.2 Free Tier, Budgets, Cost Explorer, tags and the Pricing Calculator

**Plain words.** These tools help you control cost.

- **Free Tier.** **[from docs]** [AWS Free Tier](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier.html) (accessed 2026-12-08): at sign-up you choose a "Free account plan or Paid account plan"; new customers "receive USD $100 in credits after you create an account" and "can also earn up to an additional USD $100 in credits by completing activities", plus "over 30 always free AWS services that offer monthly free usage limits". "Your free account plan ends after six months or when your credits are fully used - whichever occurs first." **[from docs]** [Free Tier plans](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html#freeplan-upgrade) (accessed 2026-12-08): after the free plan ends "your account closes automatically", and AWS "retains your content for 90 days". Accounts created before July 15, 2025 are on the Legacy Free Tier (**[from docs]** [Legacy Free Tier FAQ](https://aws.amazon.com/free/legacy/free-tier-faqs/) (accessed 2026-12-08)). Offers change; read the live pages before relying on them.
- **AWS Budgets.** **[from docs]** [Managing your costs with AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html) (accessed 2026-12-08): notifications "warn you if you exceed, or are forecasted to exceed, your budgeted amount", by email or SNS, and the data is "updated up to three times a day". A budget is an alarm, not a spending cap. **[from docs]** [Budgets pricing](https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/) (accessed 2026-12-08): "You can monitor and receive notifications on your budgets free of charge."
- **Cost Explorer.** **[from docs]** [What is Cost Explorer](https://docs.aws.amazon.com/cost-management/latest/userguide/ce-what-is.html) (accessed 2026-12-08): view costs "for up to the last 13 months" and forecast the next 18; the console is free, but "Each paginated API request incurs a charge of $0.01."
- **Cost allocation tags.** A **tag** is a key–value label on a resource, such as `Project=aws-from-zero`. **[from docs]** [Cost allocation tags](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/cost-alloc-tags.html) (accessed 2026-12-08): "You must activate both types of tags separately before they can appear in Cost Explorer or on a cost allocation report", and tags "can take up to 24 hours to appear".
- **AWS Pricing Calculator.** **[from docs]** [What is AWS Pricing Calculator](https://docs.aws.amazon.com/pricing-calculator/latest/userguide/what-is-pricing-calculator.html#apc-pricing) (accessed 2026-12-08) estimates the cost of a planned architecture; the public calculator is at <https://calculator.aws/>.
- **Cost Anomaly Detection** looks for unusual spending patterns and alerts you (**[from docs]** [AWS Cost Anomaly Detection](https://docs.aws.amazon.com/cost-management/latest/userguide/manage-ad.html) (accessed 2026-12-08)).

**Say it aloud.** "A monthly cost budget of twenty dollars; email me when actual spend passes fifty percent, and when the forecast passes one hundred percent."

**How to think.** (1) Set the budget *before* the first resource. (2) Set an actual-spend alert. Add a forecast alert, but do not rely on it until the account has enough billing history. (3) Tag every resource with a project tag from the start, and activate the tag for cost allocation. (4) Estimate first in the calculator or with item `cost-estimator`, then compare with Cost Explorer after a few days.

**Worked example.** A USD 20 monthly budget with two notifications: ACTUAL above 50 percent (USD 10 already spent) and FORECASTED above 100 percent (the month is on track to exceed USD 20). In an account with enough history, a forecast alert may warn before the actual-spend alert. **[from docs]** [AWS Budgets best practices](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-best-practices.html#budgets-best-practices-alerts) (accessed 2026-12-08) requires approximately five weeks of usage for forecasts. A new account must not depend on a forecast alert in its first week; actual-spend alerts also follow delayed billing updates.

**Python check.** Item `budget-alerts` creates that budget in the mock, reads back its notifications and deletes it. The email address is the reserved example domain.

File: [`items/s22_budget_alerts.py`](../code/cloud/aws/items/s22_budget_alerts.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import boto3
from moto import mock_aws

ACCOUNT = "123456789012"

with mock_aws():
    budgets = boto3.client("budgets", region_name="us-east-1")
    budgets.create_budget(
        AccountId=ACCOUNT,
        Budget={"BudgetName": "lesson-monthly-20-usd",
                "BudgetLimit": {"Amount": "20", "Unit": "USD"},
                "TimeUnit": "MONTHLY", "BudgetType": "COST"},
        NotificationsWithSubscribers=[
            {"Notification": {"NotificationType": "ACTUAL",       # money already spent
                              "ComparisonOperator": "GREATER_THAN",
                              "Threshold": 50, "ThresholdType": "PERCENTAGE"},
             "Subscribers": [{"SubscriptionType": "EMAIL", "Address": "me@example.com"}]},
            {"Notification": {"NotificationType": "FORECASTED",   # predicted month end
                              "ComparisonOperator": "GREATER_THAN",
                              "Threshold": 100, "ThresholdType": "PERCENTAGE"},
             "Subscribers": [{"SubscriptionType": "EMAIL", "Address": "me@example.com"}]}])

    budget = budgets.describe_budgets(AccountId=ACCOUNT)["Budgets"][0]
    print("budget:", budget["BudgetName"], budget["BudgetLimit"], budget["TimeUnit"])
    for n in budgets.describe_notifications_for_budget(
            AccountId=ACCOUNT, BudgetName="lesson-monthly-20-usd")["Notifications"]:
        print(f"  alert when {n['NotificationType']} spend > {n['Threshold']:.0f}% of the limit")

    budgets.delete_budget(AccountId=ACCOUNT, BudgetName="lesson-monthly-20-usd")
    print("budgets left:", budgets.describe_budgets(AccountId=ACCOUNT).get("Budgets", []))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item budget-alerts
```

**[run here]** Output:

```text
budget: lesson-monthly-20-usd {'Amount': '20', 'Unit': 'USD'} MONTHLY
  alert when ACTUAL spend > 50% of the limit
  alert when FORECASTED spend > 100% of the limit
budgets left: []
```

The CLI equivalents **[from docs]**, not run (`budget.json` and `notifications.json` hold the same structures as the script):

```bash
aws budgets create-budget --account-id 123456789012 --budget file://budget.json --notifications-with-subscribers file://notifications.json
aws ce get-cost-and-usage --time-period Start=2026-11-01,End=2026-12-01 --granularity MONTHLY --metrics UnblendedCost --group-by Type=DIMENSION,Key=SERVICE
```

**[from docs]** [aws budgets create-budget reference](https://docs.aws.amazon.com/cli/latest/reference/budgets/create-budget.html) (accessed 2026-12-08) **[from docs]** [aws ce get-cost-and-usage reference](https://docs.aws.amazon.com/cli/latest/reference/ce/get-cost-and-usage.html) (accessed 2026-12-08)

The Cost Explorer reference says the start date is inclusive and the end date exclusive, so that command covers all of November. Each page of its answer costs USD 0.01 under the pricing above.

**What it costs / how to undo it.** Budgets with notifications are free per the pricing page. Undo with `delete_budget`.

**Common mistake.** Treating a budget as a cap. When the alert arrives, resources keep running and charging. The response is yours: find the resource (Cost Explorer, then the inventory in section 14) and delete it.

**Check yourself.** Why set a FORECASTED notification as well as an ACTUAL one?

<details><summary>Worked solution</summary>

ACTUAL fires only after the money is spent. FORECASTED fires when the month is projected to exceed the limit, which can be days earlier, while there is still time to act.

</details>

### 10.3 A cost estimator whose prices are parameters

**Plain words.** A cost estimate is a sum: for each dimension, (usage − free allowance, but not below zero) × unit price. The unit prices are **inputs you look up**, with their source and date, never constants you remember.

**Say it aloud.** "Billable equals usage minus the free allowance, floored at zero; cost equals billable times the dated unit price; the total is the sum; unpriced lines are listed, not guessed."

**How to think.** (1) List the dimensions (section 10.1). (2) Estimate usage per month, and decide the range you believe. (3) Look up each unit price on the official page, in your Region, today; record URL and date. (4) Compute, sort by cost, and look at the largest line first. (5) Rerun with usage at half and one and a half times to see whether the ranking changes.

**Worked example.** By hand, with the dated example prices:

- NAT gateway hours: 730 × 0.045 = 32.85
- Public IPv4 hours: 730 × 0.005 = 3.65
- NAT gateway data: 50 × 0.045 = 2.25
- Lambda requests: (2,000,000 − 1,000,000) × 0.20 / 1,000,000 = 1,000,000 × 0.0000002 = 0.20
- Lambda GB-seconds: 2,000,000 × 0.3 × 0.5 = 300,000, which is below the 400,000 free allowance, so 0.00
- Total: 32.85 + 3.65 + 2.25 + 0.20 + 0.00 = 38.95

S3 storage is not priced, because its price was not readable on 2026-12-08.

**Python check.** Item `cost-estimator` stores each price with its source URL, the date it was read and a note (Region, and where on the page it appeared). The NAT gateway rates are the page's US East (Ohio) example; the Lambda rates are its US East (N. Virginia) x86 examples.

File: [`items/s21_cost_estimator.py`](../code/cloud/aws/items/s21_cost_estimator.py)

```python
# A monthly cost estimator. Every unit price is a PARAMETER with its source
# and the date it was read. Prices change: look each one up again yourself.
LAMBDA_PAGE = "https://aws.amazon.com/lambda/pricing/"
VPC_PAGE = "https://aws.amazon.com/vpc/pricing/"
PRICES = {   # dated examples read on 2026-12-08 from the official pages above
    "lambda_requests": {"usd_per_unit": 0.20 / 1_000_000, "free_units": 1_000_000,
                        "source": LAMBDA_PAGE, "read": "2026-12-08",
                        "note": "US East (N. Virginia), x86, worked example on the page"},
    "lambda_gb_seconds": {"usd_per_unit": 0.0000166667, "free_units": 400_000,
                          "source": LAMBDA_PAGE, "read": "2026-12-08",
                          "note": "US East (N. Virginia), x86, worked example on the page"},
    "nat_gateway_hours": {"usd_per_unit": 0.045, "source": VPC_PAGE, "read": "2026-12-08",
                          "note": "US East (Ohio) example on the page"},
    "nat_gateway_gb": {"usd_per_unit": 0.045, "source": VPC_PAGE, "read": "2026-12-08",
                       "note": "US East (Ohio) example on the page"},
    "public_ipv4_hours": {"usd_per_unit": 0.005, "source": VPC_PAGE, "read": "2026-12-08",
                          "note": "in-use public IPv4 address"},
    "s3_standard_gb_months": {"usd_per_unit": None,      # not read: look it up
                              "source": "https://aws.amazon.com/s3/pricing/"},
}


def lambda_gb_seconds(requests, avg_seconds, memory_mb):
    """Duration is billed in GB-seconds: requests x seconds x memory in GB."""
    return requests * avg_seconds * (memory_mb / 1024)


def estimate(usage, prices):
    """Return (lines, missing): one priced line per usage item, plus the
    names of usage items whose price you have not filled in yet."""
    lines, missing = [], []
    for name, quantity in usage.items():
        price = prices.get(name, {}).get("usd_per_unit")
        if price is None:
            missing.append(name)
            continue
        billable = max(0.0, quantity - prices[name].get("free_units", 0))
        lines.append((name, quantity, billable, billable * price))
    return lines, missing


HOURS = 730                               # 24 * 365 / 12, rounded
usage = {
    "lambda_requests": 2_000_000,
    "lambda_gb_seconds": lambda_gb_seconds(2_000_000, avg_seconds=0.3, memory_mb=512),
    "nat_gateway_hours": HOURS,
    "nat_gateway_gb": 50,
    "public_ipv4_hours": HOURS,
    "s3_standard_gb_months": 20,
}
lines, missing = estimate(usage, PRICES)
total = sum(cost for *_, cost in lines)
print(f"{'item':<20} {'usage':>12} {'billable':>12} {'USD':>8}")
for name, quantity, billable, cost in sorted(lines, key=lambda line: -line[3]):
    print(f"{name:<20} {quantity:>12,.0f} {billable:>12,.0f} {cost:>8.2f}")
print(f"{'total (priced items)':<46} {total:>8.2f}")
print("not priced yet, look up:", missing)
largest = max(lines, key=lambda line: line[3])
print(f"largest line: {largest[0]} = {100 * largest[3] / total:.0f}% of the priced total")
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item cost-estimator
```

**[run here]** Output:

```text
item                        usage     billable      USD
nat_gateway_hours             730          730    32.85
public_ipv4_hours             730          730     3.65
nat_gateway_gb                 50           50     2.25
lambda_requests         2,000,000    1,000,000     0.20
lambda_gb_seconds         300,000            0     0.00
total (priced items)                              38.95
not priced yet, look up: ['s3_standard_gb_months']
largest line: nat_gateway_hours = 84% of the priced total
```

The code matches the hand calculation line for line, and it refuses to guess the S3 price. Treat the total as the cost of the *priced* lines on the date shown, not as a bill.

**Common mistake.** Ignoring free allowances, or applying them twice. The estimator applies each allowance once, to its own line, and never lets billable usage go below zero. A second mistake is mixing Regions: here the Lambda and NAT examples come from different Regions, and the note field says so. For a real decision, look up every price in the Region you will use.

**Check yourself.** Double the Lambda traffic to 4,000,000 requests at the same duration and memory. Compute the two Lambda lines by hand.

<details><summary>Worked solution</summary>

Requests: (4,000,000 − 1,000,000) × 0.0000002 = 0.60. GB-seconds: 4,000,000 × 0.3 × 0.5 = 600,000; billable 600,000 − 400,000 = 200,000; 200,000 × 0.0000166667 = 3.33334 ≈ 3.33 (rounded to the cent). Lambda becomes visible, but at this usage it is still well below the NAT gateway line.

</details>

## 11 A security baseline for a new account

**Plain words.** A **security baseline** is the short list of controls every account should have before real work starts. The AWS Startup Security Baseline (SSB) is AWS's own list for small, single-account setups (**[from docs]** [AWS Startup Security Baseline](https://docs.aws.amazon.com/prescriptive-guidance/latest/aws-startup-security-baseline/introduction.html) (accessed 2026-12-08)); its account controls run from ACCT.01 to ACCT.17 (**[from docs]** [SSB account controls](https://docs.aws.amazon.com/prescriptive-guidance/latest/aws-startup-security-baseline/securing-your-account.html) (accessed 2026-12-08)). The checklist below follows those controls, with the reason for each.

| Control (SSB title) | Reason |
|---|---|
| ACCT.01 Set account-level contacts to valid email distribution lists | Security and billing notices must reach someone even if one person leaves. |
| ACCT.02 Restrict use of the root user | Root cannot receive an identity policy or permissions boundary; other policy restrictions can apply. See section 2.1. |
| ACCT.03 Configure console access for each user | Every action should trace to one person; no shared logins. |
| ACCT.04 Assign permissions | Least privilege, through groups, roles or permission sets; section 3.5. |
| ACCT.05 Require multi-factor authentication to log in | A stolen password alone should not be enough; section 3.7. |
| ACCT.06 Enforce a password policy | Weak passwords are the cheapest attack. |
| ACCT.07 Deliver CloudTrail logs to a protected Amazon S3 bucket | Preserve management events beyond Event history; select needed data events separately and protect both from deletion. See section 9.2. |
| ACCT.08 Prevent public access to private Amazon S3 buckets | Public buckets are a leading cause of data exposure; keep Block Public Access on; section 5.3. |
| ACCT.09 Delete unused VPCs, subnets, and security groups | Unused network paths are attack surface you are not watching. |
| ACCT.10 Configure AWS Budgets to monitor your spending | A runaway resource or a stolen key shows up first on the bill; section 10.2. |
| ACCT.11 Enable IAM Access Analyzer | It finds resources shared outside your account (**[from docs]** [IAM Access Analyzer](https://docs.aws.amazon.com/IAM/latest/UserGuide/what-is-access-analyzer.html) (accessed 2026-12-08)). |
| ACCT.12 Monitor for and resolve AWS Trusted Advisor high-risk items | A standing list of known risky settings. |
| ACCT.13 Use short-lived credentials for access to your AWS resources | Temporary credentials expire on their own; section 3.7. |
| ACCT.14 Enable Amazon GuardDuty | Threat detection on account activity (**[from docs]** [What is GuardDuty](https://docs.aws.amazon.com/guardduty/latest/ug/what-is-guardduty.html) (accessed 2026-12-08)). |
| ACCT.15 Enable AWS Security Hub | One place to see security findings and posture checks (**[from docs]** [AWS Security Hub](https://docs.aws.amazon.com/securityhub/latest/userguide/what-is-securityhub-v2.html) (accessed 2026-12-08)). |
| ACCT.16 Enable AWS Cost Anomaly Detection | Unusual spend is often the first sign of abuse; section 10.2. |
| ACCT.17 Restrict AWS API calls to used Regions only | Resources started in a Region you never look at go unnoticed. |

The SSB documentation history says ACCT.14 to ACCT.17 were added on June 19, 2026. GuardDuty, Security Hub and Access Analyzer have their own charges; read their pricing pages before enabling them. **AWS Config** records how resources are configured over time, which several of these services use (**[from docs]** [What is AWS Config](https://docs.aws.amazon.com/config/latest/developerguide/WhatIsConfig.html) (accessed 2026-12-08)).

**Say it aloud.** "Root locked with MFA and no keys; people through Identity Center with MFA; CloudTrail to a protected bucket; Block Public Access on; a budget and anomaly alerts; Access Analyzer, GuardDuty and Security Hub on."

**How to think.** (1) Which controls stop the worst single mistake (a stolen root password, a public bucket, a leaked key)? Do those first. (2) Which controls tell me something went wrong (CloudTrail, budgets, GuardDuty)? Do those second. (3) Which cost money? Read the pricing page, then decide.

**Worked example.** A 30-minute first session, in order (my estimate of time): root MFA (ACCT.02, .05); account contacts (ACCT.01); a budget with an actual-spend alert and a forecast alert for later use (ACCT.10); Identity Center with your own administrative user and MFA (ACCT.03–.05, .13); sign out of root; a multi-Region trail to a dedicated bucket (ACCT.07); confirm Block Public Access at the account level (ACCT.08); turn on Access Analyzer (ACCT.11). The remaining controls follow once you know which Regions and services you use.

**Python check.** None as a separate item. The parts you can practise offline are already items: bucket protection (`s3-protect-and-share`), a trail (`cloudtrail`), a budget (`budget-alerts`), roles with no keys (`iam-users-groups-roles`), temporary credentials (`sts-assume-role`).

**Common mistake.** Doing the baseline "later". Later, there are resources nobody remembers creating, and keys in places nobody remembers pasting. The baseline is cheapest on day one.

**Check yourself.** Pick the three controls you would do in the first ten minutes, and give the risk each one removes.

<details><summary>Worked solution</summary>

One good answer: root MFA and no root keys (removes account takeover by a stolen password or key); a budget with an actual-spend alert (helps detect a growing bill after billing data updates); Block Public Access (removes accidental public data). Other orders can be defended if the reasons are stated.

</details>

## 12 The Well-Architected pillars, in one page

**Plain words.** The **AWS Well-Architected Framework** is AWS's vocabulary for judging a design. It has six **pillars**. On November 16, 2026 AWS reorganised the framework into "Cloud Foundations" and "Cloud Workloads" and merged the six pillar whitepapers into one document (**[from docs]** [Well-Architected release notes](https://docs.aws.amazon.com/wellarchitected/latest/framework/release-notes.html#fw-11-16-2026-update) (accessed 2026-12-08)). The pillars and their one-line descriptions, quoted from **[from docs]** [Well-Architected Cloud Workloads](https://docs.aws.amazon.com/wellarchitected/latest/framework/workloads.html) (accessed 2026-12-08):

| Pillar | AWS's one-line description | Where this course touched it |
|---|---|---|
| Operational excellence | "Run and evolve workloads, gain insight into how they behave, and continuously improve the processes and procedures that support them." | CloudWatch, logs, alarms (9.1) |
| Security | "Protect data, systems, and assets, control who can access which resources under what conditions, and detect and respond to security events." | IAM (3), S3 protection (5.3), CloudTrail (9.2), baseline (11) |
| Reliability | "Make a workload perform its intended function correctly and consistently, and recover from failures with minimal impact." | AZs (2.2), queues and retries (4.5, 8.3) |
| Performance efficiency | "Use computing resources efficiently to meet requirements, and sustain that efficiency as demand changes and technologies evolve." | Choosing EC2, Lambda or containers (6) |
| Cost optimization | "Deliver business value at the lowest price point, and avoid or remove cost that no longer earns its place." | Pricing dimensions, budgets, estimator, teardown (10, 14) |
| Sustainability | "Reduce the energy and resources a workload consumes, and the downstream impact of running it." | Deleting idle resources (14), right-sizing (6.1) |

AWS also publishes **lenses** for specific workloads, including a **[from docs]** [Machine Learning Lens](https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/machine-learning-lens.html) (accessed 2026-12-08) and a **[from docs]** [Generative AI Lens](https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/generative-ai-lens.html) (accessed 2026-12-08).

**Say it aloud.** "Against the reliability pillar: one NAT gateway is a single point of failure for outbound traffic. Against the cost pillar: three NAT gateways triple a charge that dominates this workload."

**How to think.** For any design, ask one question per pillar: How will I know it is healthy? Who can access what? What happens when one AZ fails? Is it the right size? What does it cost when idle? What can I turn off? The answers often conflict; naming the pillar makes the trade-off explicit.

**Worked example.** The section 10 workload: one NAT gateway (cost pillar: the largest line), in one AZ (reliability pillar: an AZ failure stops outbound traffic from private subnets). Option A, one NAT per AZ: more reliable, about three times the NAT cost. Option B, replace NAT with gateway endpoints if the functions only need S3 and DynamoDB: cheaper and with no NAT to fail, but no general internet access. The pillars do not choose for you; they make you state which trade-off you chose.

**Python check.** None: this is a vocabulary unit. The enterprise lesson uses these words to review a whole platform.

**Common mistake.** Treating the pillars as a checklist to "pass". They are lenses for trade-offs; a design that maximises every pillar at once usually does not exist.

**Check yourself.** Name the pillar most concerned with each: (a) a log retention policy; (b) Session Manager instead of SSH; (c) deleting a forgotten NAT gateway.

<details><summary>Worked solution</summary>

(a) Operational excellence (and cost, because logs are billed). (b) Security. (c) Cost optimization (and sustainability).

</details>

## 13 For ML readers: where the GPUs live

**Plain words.** AWS offers three levels of help for machine learning.

1. **EC2 accelerated computing instances.** Virtual machines with GPUs or AWS's own ML chips. **[from docs]** [Accelerated computing instances](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html#ac-sizes) (accessed 2026-12-08) lists the families, including P and G (NVIDIA GPUs) and Trn and Inf (AWS Trainium and Inferentia). You manage everything on the machine, as in section 6.1.
2. **Amazon SageMaker AI.** **[from docs]** [What is Amazon SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/whatis.html#whatis-rename) (accessed 2026-12-08): "a fully managed machine learning (ML) service" to "build, train, and deploy ML models". The page notes: "On December 03, 2024, Amazon SageMaker was renamed to Amazon SageMaker AI", and "Amazon SageMaker" now names a broader platform for data, analytics and AI.
3. **Amazon Bedrock.** **[from docs]** [What is Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html) (accessed 2026-12-08): "a fully managed service that provides secure, enterprise-grade access to high-performing foundation models from leading AI companies". You call a model through an API and never see a GPU.

New accounts cannot launch GPU instances until they ask. **[from docs]** [EC2 instance quotas](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html#on-demand-instance-quotas) (accessed 2026-12-08) lists default On-Demand quotas, measured in vCPUs: "Running On-Demand G and VT instances | 0", "Running On-Demand P instances | 0", and 5 for the standard families. The page also says "Amazon EC2 automatically increases your On-Demand Instance quotas based on your usage. You can also request a quota increase." Your own account's values may differ; check them in Service Quotas.

```bash
aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA
```

**[from docs]** [aws service-quotas get-service-quota reference](https://docs.aws.amazon.com/cli/latest/reference/service-quotas/get-service-quota.html) (accessed 2026-12-08) (`L-DB2E81BA` is the quota code for running On-Demand G and VT instances, as listed on the EC2 quotas page.)

**Say it aloud.** "To fine-tune on my own data with full control: an accelerated EC2 instance, after a quota increase. To let AWS manage the training jobs and endpoints: SageMaker AI. To call a hosted foundation model: Bedrock."

**How to think.** (1) Do I need to train or modify weights, or only call a model? Calling: Bedrock. (2) If training: do I want to manage machines (EC2) or jobs (SageMaker AI)? (3) Is my GPU quota above zero in my Region? (4) What does an idle GPU cost per hour? [Chapter 34](34_brev_cloud_gpus.md) measured real GPU sessions on NVIDIA Brev; the same discipline applies here.

**Worked example.** Your capstone fine-tunes a small model. Option 1: a G-family instance in a private subnet, data in S3 through a gateway endpoint, an instance profile with read access to one bucket, Session Manager for a shell, a budget alert, and termination at the end. Every piece is a section of this course. Option 2: a SageMaker AI training job that runs the same container and stops itself. Option 3, for an application that only needs a model's answers: Bedrock, which the [enterprise lesson](00_aws_terraform_git_enterprise.md) builds with Terraform and Git.

**Python check.** None here. A Bedrock call cannot be mocked meaningfully: the interesting part is the model's answer. The enterprise lesson handles Bedrock with its own safety rules.

**Common mistake.** Requesting a GPU instance on day one and reading the resulting limit error (its exact text is **(unverified)** here) as a bug in your code. It is the default quota of zero for GPU families. Request an increase, and expect it to take time.

**Check yourself.** Your team wants a chatbot over internal documents and has no ML engineers. Which of the three levels do you start with, and why?

<details><summary>Worked solution</summary>

Bedrock: the team needs answers from a foundation model, not training, and Bedrock provides models through an API without managing GPUs. The enterprise lesson covers the surrounding pieces.

</details>

## 14 Clean-up discipline: find everything, then delete it in order

**Plain words.** Every resource you create should have a planned end. **Clean-up discipline** has three parts: **tag** everything you create with a project tag; **inventory** by that tag, in every Region and service you used; **tear down** in dependency order, children before parents, with a dry run first.

AWS has tools that help. **[from docs]** [AWS Resource Explorer](https://docs.aws.amazon.com/resource-explorer/latest/userguide/welcome.html#pricing-resource-explorer) (accessed 2026-12-08) searches resources across Regions. **[from docs]** [Tag Editor](https://docs.aws.amazon.com/tag-editor/latest/userguide/find-resources-to-tag.html) (accessed 2026-12-08) finds resources by tag. The Resource Groups Tagging API's **[from docs]** [GetResources](https://docs.aws.amazon.com/resourcegroupstagging/latest/APIReference/API_GetResources.html) (accessed 2026-12-08) lists "tagged or previously tagged" resources in one Region; it "does not return untagged resources". That limit is why the tag must go on at creation time.

**Say it aloud.** "Inventory everything tagged Project equals aws-from-zero; print the plan; then terminate instances, delete the VPC's children and the VPC, empty and delete buckets, delete functions, tables and queues, and finally the roles."

**How to think.** (1) Which Regions did I use? Check each one. (2) Which services? Check each one; IAM is global. (3) What depends on what? Instances before subnets; subnets and gateways before the VPC; object versions before the bucket; users of a role before the role. (4) Dry run first: read the plan before anything is deleted. (5) Afterwards, inventory again and expect zero. (6) Leave untagged resources alone: they may belong to someone else. A tagged VPC does not establish ownership of its children. This fixture treats bucket contents and role policies as belonging to their tagged parent, and prints each removal. VPC defaults disappear with the VPC. Recheck the plan if anything changes; this is not an atomic snapshot.

**Worked example.** Delete order for this reduced fixture: EC2 instances (they hold network interfaces in subnets) → internet gateway (detach, delete) → subnets → VPC → every object version and delete marker → bucket → Lambda function → DynamoDB table → SQS queue → IAM role (inline policies, attached policies, then the role). Doing the VPC first gives the `DependencyViolation` from section 7.2.

**Python check.** Item `inventory-teardown` creates one resource of each type in its reduced fixture with the lesson tag, plus one *untagged* bucket that belongs to "someone else". It inventories by tag, prints a dry-run plan, deletes in order, inventories again, and shows the untagged bucket untouched.

File: [`items/s23_inventory_teardown.py`](../code/cloud/aws/items/s23_inventory_teardown.py)

```python
# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import io
import json
import zipfile

import boto3
from botocore.exceptions import ClientError
from botocore.paginate import Paginator
from moto import mock_aws

TAG_KEY, TAG_VALUE = "Project", "aws-from-zero"
TAGS = [{"Key": TAG_KEY, "Value": TAG_VALUE}]


def create_lesson_resources():
    """Make a reduced fixture; this is not the full vpc-build network."""
    s3, ec2, iam = boto3.client("s3"), boto3.client("ec2"), boto3.client("iam")
    s3.create_bucket(Bucket="lesson-data-123456789012")
    s3.put_bucket_tagging(Bucket="lesson-data-123456789012", Tagging={"TagSet": TAGS})
    s3.put_bucket_versioning(Bucket="lesson-data-123456789012",
                             VersioningConfiguration={"Status": "Enabled"})
    for body in (b"v1", b"v2"):
        s3.put_object(Bucket="lesson-data-123456789012", Key="notes.txt", Body=body)
    s3.create_bucket(Bucket="someone-elses-bucket-123456789012")      # NOT tagged

    vpc = ec2.create_vpc(CidrBlock="10.0.0.0/16", TagSpecifications=[
        {"ResourceType": "vpc", "Tags": TAGS}])["Vpc"]["VpcId"]
    subnet = ec2.create_subnet(VpcId=vpc, CidrBlock="10.0.1.0/24", TagSpecifications=[
        {"ResourceType": "subnet", "Tags": TAGS}])["Subnet"]["SubnetId"]
    igw = ec2.create_internet_gateway(TagSpecifications=[
        {"ResourceType": "internet-gateway", "Tags": TAGS}])["InternetGateway"]["InternetGatewayId"]
    ec2.attach_internet_gateway(InternetGatewayId=igw, VpcId=vpc)
    image = ec2.describe_images(Owners=["amazon"])["Images"][0]["ImageId"]
    ec2.run_instances(ImageId=image, InstanceType="t3.micro", MinCount=1, MaxCount=1,
                      SubnetId=subnet, TagSpecifications=[
                          {"ResourceType": "instance", "Tags": TAGS}])

    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
             "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    role_arn = iam.create_role(RoleName="lesson-lambda-role", Tags=TAGS,
                               AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
    iam.put_role_policy(RoleName="lesson-lambda-role", PolicyName="inline",
                        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{
                            "Effect": "Allow", "Action": "s3:GetObject",
                            "Resource": "arn:aws:s3:::lesson-data-123456789012/*"}]}))
    package = io.BytesIO()
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("app.py", "def handler(event, context):\n    return 1\n")
    boto3.client("lambda").create_function(
        FunctionName="lesson-fn", Runtime="python3.13", Role=role_arn,
        Handler="app.handler", Code={"ZipFile": package.getvalue()},
        Tags={TAG_KEY: TAG_VALUE})
    boto3.client("dynamodb").create_table(
        TableName="lesson-runs", BillingMode="PAY_PER_REQUEST", Tags=TAGS,
        KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}])
    boto3.client("sqs").create_queue(QueueName="lesson-jobs", tags={TAG_KEY: TAG_VALUE})


def has_tag(tags):
    return {"Key": TAG_KEY, "Value": TAG_VALUE} in tags


def all_items(client, operation, result_key, **kwargs):
    """Collect every page before a caller makes any deletion."""
    paginator = client.get_paginator(operation)
    return [item for page in paginator.paginate(**kwargs) for item in page.get(result_key, [])]


def table_tags(client, arn):
    # boto3 has no generated paginator for this operation. Its documented
    # NextToken contract still fits botocore's Paginator.
    paginator = Paginator(client.list_tags_of_resource,
                          {"input_token": "NextToken", "output_token": "NextToken",
                           "result_key": "Tags"},
                          client.meta.service_model.operation_model("ListTagsOfResource"))
    return [tag for page in paginator.paginate(ResourceArn=arn) for tag in page.get("Tags", [])]


def inventory():
    """Find tagged roots of the supported types; regional clients use one Region."""
    s3, ec2, iam = boto3.client("s3"), boto3.client("ec2"), boto3.client("iam")
    found = {"ec2_instances": [], "vpcs": [], "s3": [], "lambda": [],   # deletion order
             "dynamodb": [], "sqs": [], "iam_roles": []}
    for bucket in all_items(s3, "list_buckets", "Buckets"):
        try:
            if has_tag(s3.get_bucket_tagging(Bucket=bucket["Name"])["TagSet"]):
                found["s3"].append(bucket["Name"])
        except ClientError as err:       # S3 has no modeled NoSuchTagSet exception class
            if err.response["Error"]["Code"] != "NoSuchTagSet":
                raise                   # unreadable tags are not evidence of no tag
    tag_filter = [{"Name": f"tag:{TAG_KEY}", "Values": [TAG_VALUE]}]
    for page in ec2.get_paginator("describe_instances").paginate(Filters=tag_filter + [
            {"Name": "instance-state-name", "Values": ["pending", "running", "stopping",
                                                       "stopped", "shutting-down"]}]):
        found["ec2_instances"] += [i["InstanceId"] for r in page["Reservations"]
                                   for i in r["Instances"]]
    found["vpcs"] = [v["VpcId"] for v in all_items(ec2, "describe_vpcs", "Vpcs", Filters=tag_filter)]
    lam = boto3.client("lambda")
    for fn in all_items(lam, "list_functions", "Functions"):
        if lam.list_tags(Resource=fn["FunctionArn"])["Tags"].get(TAG_KEY) == TAG_VALUE:
            found["lambda"].append(fn["FunctionName"])
    ddb = boto3.client("dynamodb")
    for name in all_items(ddb, "list_tables", "TableNames"):
        arn = ddb.describe_table(TableName=name)["Table"]["TableArn"]
        if has_tag(table_tags(ddb, arn)):
            found["dynamodb"].append(name)
    sqs = boto3.client("sqs")
    for url in all_items(sqs, "list_queues", "QueueUrls", MaxResults=1000):
        if sqs.list_queue_tags(QueueUrl=url).get("Tags", {}).get(TAG_KEY) == TAG_VALUE:
            found["sqs"].append(url)
    for role in all_items(iam, "list_roles", "Roles"):
        if has_tag(all_items(iam, "list_role_tags", "Tags", RoleName=role["RoleName"])):
            found["iam_roles"].append(role["RoleName"])
    return found


def deletion_plan(found):
    """Validate ownership and collect all operations without changing resources.

    Only the reduced fixture is supported. Custom VPC dependencies are refused,
    even if tagged. Defaults disappear with their VPC. Bucket contents and role
    policies belong to the tagged parent and are listed individually below.
    """
    if found != inventory():
        raise ValueError("inventory changed; inspect it again before teardown")
    s3, ec2, iam = boto3.client("s3"), boto3.client("ec2"), boto3.client("iam")
    plan = []

    def add(service, operation, **params):
        plan.append((service, operation, params))

    if found["ec2_instances"]:
        add("ec2", "terminate_instances", InstanceIds=found["ec2_instances"])
    for vpc in found["vpcs"]:
        only = [{"Name": "vpc-id", "Values": [vpc]}]
        checks = [
            ("describe_vpc_endpoints", "VpcEndpoints", lambda r: True),
            ("describe_route_tables", "RouteTables",
             lambda r: not any(a.get("Main") for a in r.get("Associations", []))),
            ("describe_security_groups", "SecurityGroups", lambda r: r["GroupName"] != "default"),
            ("describe_network_acls", "NetworkAcls", lambda r: not r["IsDefault"]),
            ("describe_nat_gateways", "NatGateways", lambda r: r["State"] != "deleted"),
            ("describe_network_interfaces", "NetworkInterfaces",
             lambda r: r.get("Attachment", {}).get("InstanceId") not in found["ec2_instances"]),
        ]
        for operation, key, unsupported in checks:
            # DescribeNatGateways calls its filter argument Filter (singular).
            args = {"Filter" if key == "NatGateways" else "Filters": only}
            if any(unsupported(r) for r in all_items(ec2, operation, key, **args)):
                raise ValueError(f"{vpc}: unsupported dependency in {key}; no deletion performed")
        for igw in all_items(ec2, "describe_internet_gateways", "InternetGateways", Filters=[
                {"Name": "attachment.vpc-id", "Values": [vpc]}]):
            if not has_tag(igw.get("Tags", [])):
                raise ValueError(f"unowned internet gateway: {igw['InternetGatewayId']}")
            add("ec2", "detach_internet_gateway", InternetGatewayId=igw["InternetGatewayId"], VpcId=vpc)
            add("ec2", "delete_internet_gateway", InternetGatewayId=igw["InternetGatewayId"])
        for subnet in all_items(ec2, "describe_subnets", "Subnets", Filters=only):
            if not has_tag(subnet.get("Tags", [])):
                raise ValueError(f"unowned subnet: {subnet['SubnetId']}")
            add("ec2", "delete_subnet", SubnetId=subnet["SubnetId"])
        add("ec2", "delete_vpc", VpcId=vpc)
    for bucket in found["s3"]:
        # Materialise pages before deleting: mutating during pagination can skip entries.
        pages = list(s3.get_paginator("list_object_versions").paginate(Bucket=bucket))
        for page in pages:
            for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
                add("s3", "delete_object", Bucket=bucket, Key=item["Key"], VersionId=item["VersionId"])
        add("s3", "delete_bucket", Bucket=bucket)
    for name in found["lambda"]:
        add("lambda", "delete_function", FunctionName=name)
    for name in found["dynamodb"]:
        add("dynamodb", "delete_table", TableName=name)
    for url in found["sqs"]:
        add("sqs", "delete_queue", QueueUrl=url)
    for role in found["iam_roles"]:                     # roles last: others used them
        for policy in all_items(iam, "list_role_policies", "PolicyNames", RoleName=role):
            add("iam", "delete_role_policy", RoleName=role, PolicyName=policy)
        for attached in all_items(iam, "list_attached_role_policies", "AttachedPolicies", RoleName=role):
            add("iam", "detach_role_policy", RoleName=role, PolicyArn=attached["PolicyArn"])
        add("iam", "delete_role", RoleName=role)
    return plan


def teardown(found, dry_run=True):
    """Validate the entire plan before any mutation; dry run is the default."""
    plan = deletion_plan(found)
    for service, operation, params in plan:
        print("would call" if dry_run else "plan to call", f"{service}.{operation}",
              json.dumps(params, sort_keys=True))
    if dry_run:
        return plan
    clients = {service: boto3.client(service) for service, _, _ in plan}
    for service, operation, params in plan:
        getattr(clients[service], operation)(**params)
        if operation == "terminate_instances":
            clients[service].get_waiter("instance_terminated").wait(**params)
    return plan


with mock_aws():
    create_lesson_resources()
    found = inventory()
    print("inventory:", {kind: len(names) for kind, names in found.items()})
    teardown(found)                                     # dry run: a plan, no deletes
    teardown(found, dry_run=False)
    print("inventory after:", {kind: len(names) for kind, names in inventory().items()})
    print("untagged bucket untouched:",
          [b["Name"] for b in boto3.client("s3").list_buckets()["Buckets"]])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item inventory-teardown
```

**[run here]** Output:

```text
inventory: {'ec2_instances': 1, 'vpcs': 1, 's3': 1, 'lambda': 1, 'dynamodb': 1, 'sqs': 1, 'iam_roles': 1}
would call ec2.terminate_instances {"InstanceIds": ["i-114183b3cac8f2ca7"]}
would call ec2.detach_internet_gateway {"InternetGatewayId": "igw-2c7ec509c5a944821", "VpcId": "vpc-e74b75c0532f8dc6c"}
would call ec2.delete_internet_gateway {"InternetGatewayId": "igw-2c7ec509c5a944821"}
would call ec2.delete_subnet {"SubnetId": "subnet-e30d2401f59eb2dc9"}
would call ec2.delete_vpc {"VpcId": "vpc-e74b75c0532f8dc6c"}
would call s3.delete_object {"Bucket": "lesson-data-123456789012", "Key": "notes.txt", "VersionId": "7e32f21c-8345-453d-a557-d93c4428a080"}
would call s3.delete_object {"Bucket": "lesson-data-123456789012", "Key": "notes.txt", "VersionId": "ca2f9872-8692-436c-b44d-c6e6b786fce6"}
would call s3.delete_bucket {"Bucket": "lesson-data-123456789012"}
would call lambda.delete_function {"FunctionName": "lesson-fn"}
would call dynamodb.delete_table {"TableName": "lesson-runs"}
would call sqs.delete_queue {"QueueUrl": "https://sqs.us-east-1.amazonaws.com/123456789012/lesson-jobs"}
would call iam.delete_role_policy {"PolicyName": "inline", "RoleName": "lesson-lambda-role"}
would call iam.delete_role {"RoleName": "lesson-lambda-role"}
plan to call ec2.terminate_instances {"InstanceIds": ["i-114183b3cac8f2ca7"]}
plan to call ec2.detach_internet_gateway {"InternetGatewayId": "igw-2c7ec509c5a944821", "VpcId": "vpc-e74b75c0532f8dc6c"}
plan to call ec2.delete_internet_gateway {"InternetGatewayId": "igw-2c7ec509c5a944821"}
plan to call ec2.delete_subnet {"SubnetId": "subnet-e30d2401f59eb2dc9"}
plan to call ec2.delete_vpc {"VpcId": "vpc-e74b75c0532f8dc6c"}
plan to call s3.delete_object {"Bucket": "lesson-data-123456789012", "Key": "notes.txt", "VersionId": "7e32f21c-8345-453d-a557-d93c4428a080"}
plan to call s3.delete_object {"Bucket": "lesson-data-123456789012", "Key": "notes.txt", "VersionId": "ca2f9872-8692-436c-b44d-c6e6b786fce6"}
plan to call s3.delete_bucket {"Bucket": "lesson-data-123456789012"}
plan to call lambda.delete_function {"FunctionName": "lesson-fn"}
plan to call dynamodb.delete_table {"TableName": "lesson-runs"}
plan to call sqs.delete_queue {"QueueUrl": "https://sqs.us-east-1.amazonaws.com/123456789012/lesson-jobs"}
plan to call iam.delete_role_policy {"PolicyName": "inline", "RoleName": "lesson-lambda-role"}
plan to call iam.delete_role {"RoleName": "lesson-lambda-role"}
inventory after: {'ec2_instances': 0, 'vpcs': 0, 's3': 0, 'lambda': 0, 'dynamodb': 0, 'sqs': 0, 'iam_roles': 0}
untagged bucket untouched: ['someone-elses-bucket-123456789012']
```

The inventory finds one root of each supported type in this fixture. The dry run prints every planned API mutation, including child deletions, object version IDs and role policies. The execution path builds and validates the whole plan again before running it, then waits for instance termination. The second inventory finds no tagged roots of these types, and the untagged bucket remains. That proves cleanup of this fixture only. The regional clients check one Region; S3 bucket and IAM role listings are account-wide. Every resource and tag listing follows all pages. Only `NoSuchTagSet` means an S3 bucket has no tags; permission failures stop the inventory.

The planner refuses untagged subnets or internet gateways and unsupported dependencies, including the custom route tables, security group and endpoint in `vpc-build`. It is not a general account cleanup tool. For a real account, cover every Region, service and dependency you used, verify ownership, and keep dry run as the default. Concurrent changes and eventual consistency mean a listing alone cannot prove account-wide cleanup.

The CLI equivalent for the first step **[from docs]**, not run:

```bash
aws resourcegroupstaggingapi get-resources --tag-filters Key=Project,Values=aws-from-zero
```

**[from docs]** [aws resourcegroupstaggingapi get-resources reference](https://docs.aws.amazon.com/cli/latest/reference/resourcegroupstaggingapi/get-resources.html) (accessed 2026-12-08)

**What it costs / how to undo it.** The inventory itself is free API calls in this example. The teardown *is* the undo.

**Common mistake.** `aws s3 rb s3://BUCKET --force` on a versioned bucket. **[from docs]** [aws s3 rb](https://docs.aws.amazon.com/cli/latest/reference/s3/rb.html) (accessed 2026-12-08) warns: "versioned objects will not be deleted in this process which would cause the bucket deletion to fail because the bucket would not be empty." Delete each version by ID, as the script does. A second mistake is closing the account instead of cleaning up; **[from docs]** [Closing an account](https://docs.aws.amazon.com/accounts/latest/reference/manage-acct-closing.html#post-closure-period) (accessed 2026-12-08) describes a post-closure period, and closing is not a substitute for knowing what you created.

**Check yourself.** Your inventory finds a tagged instance and a tagged VPC, but the VPC deletion fails with `DependencyViolation` even after the instance is terminated. Name two things to look for.

<details><summary>Worked solution</summary>

An attached internet gateway, subnets, non-default security groups, route tables, VPC endpoints, NAT gateways or leftover network interfaces. Any of them keeps the VPC "in use". List each type with its VPC filter and verify ownership before deleting it. Stop for unowned resources; the reduced planner refuses unsupported dependencies.

</details>

## 15 The experiment, the artefact, and how to talk about it

### 🔬 Do: an experiment, end to end

**Question.** For the section 10 workload, which line dominates the monthly bill, and does the answer survive changes in usage and in the prices *you* look up?

**Hypothesis and prediction.** Write your 🧠 Think prediction again here, unchanged. The author's hypothesis, stated so it can fail: *the NAT gateway's hourly charge is the largest priced line, and it stays the largest when every usage figure is halved or increased by half.*

**Design.**

- **Variable:** usage, scaled by 0.5, 1.0 and 1.5 (the estimator does this for you), and the price source: your own prices, read today from the official pages in a Region you choose.
- **Control:** the same usage file and the same estimator code for every run.
- **Baseline:** the author's dated example prices in `runs/aws_from_zero_20261208/example_prices.json` (read on 2026-12-08, mixed Regions, labelled in each entry). Use it only to compare against after your own run; do not copy it.
- **Metric:** the largest line's share of the priced total, and the name of that line.
- **Variance source:** there are no random seeds here. The spread comes from two places: the usage range across the three scale factors (0.5, 1.0, 1.5), and the price range across Regions. Report the range of the share across the three factors, and repeat with a second Region if you can.
- **Falsifier, what would change your mind:** if at any scale factor the largest line is *not* the NAT gateway hours, or if its share falls below one half, the hypothesis is wrong for this workload. If your Region's prices reorder the lines, the claim is Region-specific and must say so.

**Steps.** First, write `work/day0/aws/prices.json` yourself. Open each official pricing page, choose one Region, and record each unit price with its URL and the date you read it. Use this shape (the numbers are left for you):

```text
{
  "nat_gateway_hours":  {"usd_per_unit": ____, "source": "https://aws.amazon.com/vpc/pricing/", "read": "YYYY-MM-DD", "note": "Region ..."},
  "nat_gateway_gb":     {"usd_per_unit": ____, "source": "https://aws.amazon.com/vpc/pricing/", "read": "YYYY-MM-DD", "note": "Region ..."},
  "public_ipv4_hours":  {"usd_per_unit": ____, "source": "https://aws.amazon.com/vpc/pricing/", "read": "YYYY-MM-DD"},
  "lambda_requests":    {"usd_per_unit": ____, "free_units": ____, "source": "https://aws.amazon.com/lambda/pricing/", "read": "YYYY-MM-DD"},
  "lambda_gb_seconds":  {"usd_per_unit": ____, "free_units": ____, "source": "https://aws.amazon.com/lambda/pricing/", "read": "YYYY-MM-DD"},
  "s3_standard_gb_months": {"usd_per_unit": ____, "source": "https://aws.amazon.com/s3/pricing/", "read": "YYYY-MM-DD"}
}
```

If a page will not show you a price, set `usd_per_unit` to `null`; the estimator lists it as not priced instead of guessing. The [AWS Pricing Calculator](https://calculator.aws/) is a second official source for the same numbers. Then copy the usage file (usage is an assumption, not evidence, so you may start from the author's and change it) and run the estimator:

**[run here]** (the author's run used the example prices and wrote to a scratch directory, not to `work/`)

```bash
mkdir -p work/day0/aws
cp runs/aws_from_zero_20261208/example_usage.json work/day0/aws/usage.json
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --estimate work/day0/aws/prices.json work/day0/aws/usage.json --out work/day0/aws
```

The command writes `work/day0/aws/estimate.json` and `work/day0/aws/estimate.md`, and refuses to overwrite an earlier result. The author's reference result, from the dated example prices, is saved as estimate.md (local/historical artifact omitted) **[run here]**:

```text
| item | usage | billable | USD |
|---|---:|---:|---:|
| nat_gateway_hours | 730 | 730 | 32.85 |
| public_ipv4_hours | 730 | 730 | 3.65 |
| nat_gateway_gb | 50 | 50 | 2.25 |
| lambda_requests | 2,000,000 | 1,000,000 | 0.20 |
| lambda_gb_seconds | 300,000 | 0 | 0.00 |
| **total (priced)** | | | **38.95** |

Not priced: s3_standard_gb_months

Sensitivity (all usage scaled):

- usage x0.5: total 19.38 USD, largest nat_gateway_hours (85%)
- usage x1.0: total 38.95 USD, largest nat_gateway_hours (84%)
- usage x1.5: total 59.36 USD, largest nat_gateway_hours (83%)
```

**Results table.** Copy into your log and fill in:

| Price source (Region, date) | Scale | Total priced USD | Largest line | Its share |
|---|---|---|---|---|
| mine: ____ | 0.5 | | | |
| mine: ____ | 1.0 | | | |
| mine: ____ | 1.5 | | | |
| author example, 2026-12-08 | 1.0 | 38.95 | nat_gateway_hours | 84% |

**Analysis questions.** (1) Did the largest line change across the three scales? (2) Why does the NAT share *fall* slightly as usage grows? (Hint: which lines scale with usage, and which free allowances stop absorbing it?) (3) Which line would you remove first, and what would replace it (section 7.2)? (4) Which priced line is the least certain, and why?

**What this does not show.** It does not show a bill: tax, support plans, data transfer you did not list, and services you forgot are absent. It does not show the same answer for a different workload. Scaling NAT *hours* with usage is a simplification: a NAT gateway that exists all month bills 730 hours whatever the traffic. And the author's example mixes Regions, which a real estimate must not do.

### 🛠 Build: the artefact

**The artefact.** A sourced, dated cost estimate for the section 10 workload, made from prices you looked up yourself, kept in `work/day0/aws/`: `prices.json`, `usage.json`, `estimate.json` and `estimate.md`. Add a short `work/day0/aws/README.md` that says which Region and date the prices come from, and what you would change in the design after seeing the result. Over the program, this becomes the first cost note in your portfolio.

**Done when** the course's own check passes on your folder:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --check-work work/day0/aws && test -f work/day0/aws/README.md && echo DONE
```

The check fails on a fresh clone (the folder does not exist). It requires at least three priced lines, an official AWS pricing URL and a `read` date for each, and an `estimate.json` whose lines, missing-price list, total and sensitivity results all recompute from your two input files. It also compares `estimate.md` with the generated table and sensitivity summary. Put your own commentary in `README.md` so the generated files stay reproducible. It refuses a byte copy of the author's example prices: do not copy the reference; use your own lookups. The author's own run of the check against the example files printed `NOT DONE: prices.json is a byte copy of the author's example: look the prices up yourself` **[run here]**, which is the intended refusal.

### 🗣 Speak: explain it out loud

**2-minute explanation.** Record yourself (phone audio is enough) using this skeleton, then listen once and fix the weakest sentence.

- **Claim:** "For a small always-on workload like this one, the largest line was ____, at ____ percent of the priced total."
- **Why:** "It is billed per hour of existence, and the other lines are either small per-unit charges or absorbed by free allowances."
- **Evidence:** "I priced five lines from the official pages for ____ on ____; across usage scaled by one half to one and a half, the share ranged from ____ to ____."
- **Caveat:** "Not a bill: tax, data transfer and unlisted services are missing, and prices change by Region and date."

**Whiteboard task.** From memory, draw: (1) the VPC from item `vpc-build`, with both route tables and where a NAT gateway would go; (2) the three-step IAM decision (explicit deny, allow, implicit deny) as a flowchart; (3) one ARN with each field labelled. Then check your drawing against sections 7.2, 3.4 and 2.3.

**Abstract (150 words, paper voice).** Write your own. A model of the register, about the author's measured result:

> We estimated the monthly cost of a small serverless workload on AWS (a Lambda function at two million requests, a VPC with one NAT gateway, one public IPv4 address) from unit prices read on 2026-12-08 from AWS's official pricing pages. The NAT gateway's hourly charge was the largest priced line, at 84% of a USD 38.95 priced total; Lambda contributed USD 0.20 after its free allowance. Scaling all usage by 0.5 and 1.5 left the ranking unchanged, with the NAT share between 83% and 85%. The estimate excludes S3 storage, whose price could not be read, and mixes two Regions' example prices; it is not a bill. The result suggests that for small always-on designs, network resources billed per hour of existence matter more than compute billed per request.

**Senior follow-up questions** (answer aloud before reading the model answers).

1. *"Why not just remove the NAT gateway?"* — *Only if nothing in the private subnets needs the general internet. If the functions need only S3 and DynamoDB, gateway endpoints replace it at no additional charge; if they call external APIs, you need NAT or another egress path, and the cost moves rather than disappears.*
2. *"What breaks your conclusion?"* — *A workload with heavy traffic: per-GB and per-request lines grow while the NAT hours stay at 730, so at some traffic level another line overtakes it. The sensitivity range only covered 0.5 to 1.5 times the usage.*
3. *"How would you check the estimate against reality?"* — *Tag every resource, activate the tag for cost allocation, run the workload for a few days, and compare Cost Explorer's per-service costs with the estimate's lines, investigating any line that differs by more than a stated threshold.*

### 📓 Act: the researcher's log

Add an entry to `work/day0/aws/log.md` using the program's [log template](../code/research/research_log_template.md):

```text
Date (include timezone):
Question: which line dominates the section 10 workload's monthly bill?
Prediction (from the Think block, unchanged): line ____, share ____
Setup: prices read from ____ (Region ____, date ____); usage file ____; command: aws_steps.py --estimate ...
Result: largest line ____, share ____ (range ____ to ____ across scale 0.5-1.5)
Surprise:
Prediction score (hit / near / miss, with criterion):
Decision:
Next:
```

**Score the prediction.** Hit: you named the largest line and its share within 10 percentage points. Near: right line, share off by more. Miss: wrong line. A miss is useful: write which pricing dimension you did not know existed.

**Open questions this lesson leaves.**

1. How do these costs change when the workload spans several accounts with central networking? The [enterprise lesson](00_aws_terraform_git_enterprise.md) builds that.
2. How do you make the teardown in section 14 impossible to forget? [Terraform from zero](00_terraform_from_zero.md) records every resource it creates and can destroy them as a set.
3. How do the per-hour economics here compare with renting a whole GPU for a training run? [Chapter 34](34_brev_cloud_gpus.md) measured that on NVIDIA Brev.
4. How do you keep keys and state out of a repository while a team works on the same infrastructure? [Git for teams and enterprises](00_git_for_teams_and_enterprises.md).

**Submit for critique.** Paste your log entry, your abstract and your results table into Claude or Codex with [critique_prompt.md](../code/research/critique_prompt.md) and score against [rubric.md](../code/research/rubric.md). Record the critique and your response in `work/day0/aws/log.md`.

## ✅ Check yourself

These mix sections. Answer on paper first.

1. Read aloud and parse `arn:aws:s3:::lesson-data-123456789012/runs/a.json`. Which two fields are empty and why?
2. A request matches an Allow in an identity policy and a Deny in a bucket policy. What is the decision, and which step of the evaluation decides it?
3. Your script prints credential provider `shared-credentials-file` when you expected `sso`. What does that tell you, and what do you check next?
4. A subnet's route table has only the local route. Is it public or private? What would make it public?
5. Why does deleting the visible objects in a versioned bucket not let you delete the bucket?
6. How many usable addresses does an AWS `/26` subnet have?
7. Name the three pieces of a Lambda deployment besides the code itself.
8. Your monthly budget alert fires on day 3. List, in order, the three things you do.

<details><summary>Worked solutions</summary>

1. "ARN, aws, S3, no Region, no account, bucket lesson-data-123456789012, key runs slash a dot json." Region and account are empty because S3 bucket and object ARNs omit them; bucket names are unique within the partition (section 2.3).
2. Explicit deny, at step 1: any matching Deny wins over every Allow (section 3.4).
3. The profile boto3 used is not your SSO profile. Most often `AWS_PROFILE` is unset, so boto3 used the `default` profile, and that profile has static keys in `~/.aws/credentials` (step 7). Check `AWS_PROFILE` or pass `profile_name=`, run `get_caller_identity()`, and remove stray long-lived keys from the credentials file (section 4.2).
4. Private. A route to an internet gateway (usually `0.0.0.0/0` → igw) would make it public (section 7.2).
5. Old versions and delete markers remain and still count as objects; delete each by version ID first (section 5.1).
6. 2^(32−26) = 64 addresses, minus 5 reserved = 59 (section 7.1).
7. The runtime (`python3.13`), the handler (`file.function`), and the execution role's ARN; timeout and memory are settings too (section 6.3).
8. Find what is spending (Cost Explorer by service, then the tag inventory); stop or delete it; then find why it was not caught earlier and fix that (a tag, a teardown step, a lifecycle rule) (sections 10 and 14).

</details>

## What changes when you move to a real account

Everything you ran here ran against moto. When you have an account of your own, the order of your first session is in section 11. The commands in this lesson marked **[from docs]** are the ones to type then, starting with `aws sts get-caller-identity`. Three things will feel different. Real calls may create billable resources or incur request charges; many management APIs have no separate request fee. Check each service's pricing dimensions. Real authorization also applies, so "access denied" becomes common and informative. Real resources take time to become ready, so the waiters matter. And real teardown is the step people skip, so build and inspect a complete cleanup plan for every Region and service you used before you close the laptop. The reduced `inventory-teardown` fixture is only a starting example.

Next: [Terraform from zero](00_terraform_from_zero.md), which writes the same resources as text, plans them, applies them and destroys them as a set.

## Sources

Every page below was opened on 2026-12-08. The supporting text is recorded in sources_checked.md (local/historical artifact omitted) and its additional source checks (local/historical artifact omitted). Updated item transcripts are in the new evidence folder (local/historical artifact omitted); the runner uses these where they supersede an original transcript. AWS documentation changes; when a page disagrees with this lesson, the page wins, and the lesson should be corrected.

### Primary sources

Official documentation, API and CLI references, pricing pages, and the original paper. Numbered in the order the lesson first cites them.

1. *Above the Clouds: A Berkeley View of Cloud Computing, M. Armbrust, A. Fox, R. Griffith, A. D. Learner, R. Katz, A. Konwinski, G. Lee, D. Patterson, A. Rabkin, I. Stoica, M. Zaharia, technical report UCB/EECS-2009-28, 10 February 2009*. UC Berkeley EECS. <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2009/EECS-2009-28.html>. Accessed 2026-12-08. Used in: 🧠 Think.
2. *moto getting started*. moto project (open-source AWS mock). <https://docs.getmoto.org/en/latest/docs/getting_started.html>. Accessed 2026-12-08. Used in: How to work through the course, §4.
3. *What is cloud computing*. Amazon Web Services. <https://aws.amazon.com/what-is-cloud-computing/>. Accessed 2026-12-08. Used in: §1.
4. *Shared Responsibility Model*. Amazon Web Services. <https://aws.amazon.com/compliance/shared-responsibility-model/>. Accessed 2026-12-08. Used in: §1.
5. *EC2 On-Demand pricing, data transfer*. Amazon Web Services. <https://aws.amazon.com/ec2/pricing/on-demand/>. Accessed 2026-12-08. Used in: §1, §6.
6. *AWS Global Network FAQ*. Amazon Web Services. <https://aws.amazon.com/about-aws/global-infrastructure/global-network/faqs>. Accessed 2026-12-08. Used in: §1.
7. *AWS account root user*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/id_root-user.html>. Accessed 2026-12-08. Used in: §2.
8. *Tasks that require root user credentials*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/id_root-user.html#root-user-tasks>. Accessed 2026-12-08. Used in: §2.
9. *Root user best practices*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/root-user-best-practices.html>. Accessed 2026-12-08. Used in: §2.
10. *AWS Availability Zones*. Amazon Web Services. <https://docs.aws.amazon.com/global-infrastructure/latest/regions/aws-availability-zones.html>. Accessed 2026-12-08. Used in: §2.
11. *AWS Fault Isolation Boundaries, global services*. Amazon Web Services. <https://docs.aws.amazon.com/whitepapers/latest/aws-fault-isolation-boundaries/global-services.html>. Accessed 2026-12-08. Used in: §2.
12. *aws ec2 describe-availability-zones reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ec2/describe-availability-zones.html>. Accessed 2026-12-08. Used in: §2.
13. *IAM identifiers, ARN format*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference-arns.html#arns-syntax>. Accessed 2026-12-08. Used in: §2.
14. *IAM identifiers*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_identifiers.html#identifiers-arns>. Accessed 2026-12-08. Used in: §2.
15. *How Amazon S3 works with IAM*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/security_iam_service-with-iam.html#using-with-s3-actions-related-to-buckets>. Accessed 2026-12-08. Used in: §2.
16. *IAM user groups*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/id_groups.html>. Accessed 2026-12-08. Used in: §3.
17. *IAM roles*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles.html>. Accessed 2026-12-08. Used in: §3.
18. *aws iam create-role reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/iam/create-role.html>. Accessed 2026-12-08. Used in: §3.
19. *aws iam put-role-policy reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/iam/put-role-policy.html>. Accessed 2026-12-08. Used in: §3.
20. *IAM JSON policy elements*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements.html>. Accessed 2026-12-08. Used in: §3.
21. *Version element*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_version.html>. Accessed 2026-12-08. Used in: §3.
22. *Action element*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_action.html>. Accessed 2026-12-08. Used in: §3.
23. *Principal element*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_principal.html>. Accessed 2026-12-08. Used in: §3.
24. *Identity-based and resource-based policies*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies_identity-vs-resource.html>. Accessed 2026-12-08. Used in: §3.
25. *Policy evaluation basics*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic_policy-eval-basics.html>. Accessed 2026-12-08. Used in: §3.
26. *Policy evaluation, deny and allow*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic_policy-eval-denyallow.html>. Accessed 2026-12-08. Used in: §3.
27. *Policy evaluation logic*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic.html>. Accessed 2026-12-08. Used in: §3.
28. *Conditions with multiple keys or values*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-logic-multiple-context-keys-or-values.html>. Accessed 2026-12-08. Used in: §3.
29. *IAM security best practices*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html>. Accessed 2026-12-08. Used in: §3.
30. *Grant a user permissions to pass a role*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_use_passrole.html>. Accessed 2026-12-08. Used in: §3.
31. *AssumeRole API reference*. Amazon Web Services. <https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRole.html>. Accessed 2026-12-08. Used in: §3.
32. *IAM unique ID prefixes*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_identifiers.html#identifiers-prefixes>. Accessed 2026-12-08. Used in: §3.
33. *aws sts assume-role reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/sts/assume-role.html>. Accessed 2026-12-08. Used in: §3.
34. *CLI configuration files*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html#cli-configure-files-format-profile>. Accessed 2026-12-08. Used in: §3, §4.
35. *What is IAM Identity Center*. Amazon Web Services. <https://docs.aws.amazon.com/singlesignon/latest/userguide/what-is.html>. Accessed 2026-12-08. Used in: §3.
36. *Configuring IAM Identity Center authentication with the AWS CLI*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html>. Accessed 2026-12-08. Used in: §3.
37. *AWS MFA in IAM*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_mfa.html#id_credentials_mfa-types>. Accessed 2026-12-08. Used in: §3.
38. *aws sso login reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/sso/login.html>. Accessed 2026-12-08. Used in: §3.
39. *AWS Signature Version 4 for API requests*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv.html>. Accessed 2026-12-08. Used in: §4.
40. *boto3 credentials guide*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/guide/credentials.html#configuring-credentials>. Accessed 2026-12-08. Used in: §4.
41. *CLI configuration precedence*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/userguide/cli-chap-configure.html#configure-precedence>. Accessed 2026-12-08. Used in: §4.
42. *CLI environment variables*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-envvars.html#envvars-list>. Accessed 2026-12-08. Used in: §4.
43. *GetCallerIdentity API reference*. Amazon Web Services. <https://docs.aws.amazon.com/STS/latest/APIReference/API_GetCallerIdentity.html>. Accessed 2026-12-08. Used in: §4.
44. *aws sts get-caller-identity reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/sts/get-caller-identity.html>. Accessed 2026-12-08. Used in: §4.
45. *aws configure list*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/configure/list.html>. Accessed 2026-12-08. Used in: §4.
46. *boto3 resources guide*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/guide/resources.html>. Accessed 2026-12-08. Used in: §4.
47. *boto3 paginators*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/guide/paginators.html#creating-paginators>. Accessed 2026-12-08. Used in: §4.
48. *boto3 clients, waiters*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/guide/clients.html#waiters>. Accessed 2026-12-08. Used in: §4.
49. *boto3 error handling*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/guide/error-handling.html#parsing-error-responses-and-catching-exceptions-from-aws-services>. Accessed 2026-12-08. Used in: §4.
50. *S3 get_object reference*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html>. Accessed 2026-12-08. Used in: §4.
51. *boto3 retries guide*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/guide/retries.html#available-configuration-options>. Accessed 2026-12-08. Used in: §4.
52. *Organizing objects using prefixes*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-folders.html>. Accessed 2026-12-08. Used in: §5.
53. *General purpose bucket naming rules*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucketnamingrules.html#general-purpose-bucket-names>. Accessed 2026-12-08. Used in: §5.
54. *Working with delete markers*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/DeleteMarker.html>. Accessed 2026-12-08. Used in: §5.
55. *aws s3api create-bucket reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/s3api/create-bucket.html>. Accessed 2026-12-08. Used in: §5.
56. *aws s3api put-object reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/s3api/put-object.html>. Accessed 2026-12-08. Used in: §5.
57. *aws s3api list-objects-v2 reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/s3api/list-objects-v2.html>. Accessed 2026-12-08. Used in: §5.
58. *aws s3api put-bucket-versioning reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/s3api/put-bucket-versioning.html>. Accessed 2026-12-08. Used in: §5.
59. *S3 pricing*. Amazon Web Services. <https://aws.amazon.com/s3/pricing/>. Accessed 2026-12-08. Used in: §5.
60. *Deleting a bucket*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/delete-bucket.html>. Accessed 2026-12-08. Used in: §5.
61. *Understanding S3 storage classes*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/storage-class-intro.html#sc-compare>. Accessed 2026-12-08. Used in: §5.
62. *Managing the lifecycle of objects*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lifecycle-mgmt.html>. Accessed 2026-12-08. Used in: §5.
63. *Default encryption FAQ*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/default-encryption-faq.html>. Accessed 2026-12-08. Used in: §5.
64. *Creating a general purpose bucket*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/create-bucket-overview.html#create-bucket>. Accessed 2026-12-08. Used in: §5.
65. *Sharing objects with presigned URLs*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-presigned-url.html>. Accessed 2026-12-08. Used in: §5.
66. *aws s3api put-public-access-block reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/s3api/put-public-access-block.html>. Accessed 2026-12-08. Used in: §5.
67. *aws s3 presign reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/s3/presign.html>. Accessed 2026-12-08. Used in: §5.
68. *Amazon EC2 features*. Amazon Web Services. <https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html#ec2-features>. Accessed 2026-12-08. Used in: §6.
69. *User data*. Amazon Web Services. <https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/user-data.html#user-data-shell-scripts>. Accessed 2026-12-08. Used in: §6.
70. *IAM roles for Amazon EC2*. Amazon Web Services. <https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/iam-roles-for-amazon-ec2.html#ec2-instance-profile>. Accessed 2026-12-08. Used in: §6.
71. *AWS Systems Manager Session Manager*. Amazon Web Services. <https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager.html>. Accessed 2026-12-08. Used in: §6.
72. *aws ec2 wait instance-terminated*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ec2/wait/instance-terminated.html>. Accessed 2026-12-08. Used in: §6.
73. *aws ec2 run-instances reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ec2/run-instances.html>. Accessed 2026-12-08. Used in: §6.
74. *aws ec2 terminate-instances reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ec2/terminate-instances.html>. Accessed 2026-12-08. Used in: §6.
75. *Define Lambda function handler in Python*. Amazon Web Services. <https://docs.aws.amazon.com/lambda/latest/dg/python-handler.html#python-handler-signature>. Accessed 2026-12-08. Used in: §6.
76. *Lambda execution role*. Amazon Web Services. <https://docs.aws.amazon.com/lambda/latest/dg/lambda-intro-execution-role.html#permissions-executionrole-api>. Accessed 2026-12-08. Used in: §6.
77. *Lambda execution environment lifecycle*. Amazon Web Services. <https://docs.aws.amazon.com/lambda/latest/dg/lambda-runtime-environment.html#runtimes-lifecycle-ib>. Accessed 2026-12-08. Used in: §6.
78. *Lambda quotas*. Amazon Web Services. <https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html#function-configuration-deployment-and-execution>. Accessed 2026-12-08. Used in: §6.
79. *S3 event message structure*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/notification-content-structure.html>. Accessed 2026-12-08. Used in: §6.
80. *Lambda runtimes*. Amazon Web Services. <https://docs.aws.amazon.com/lambda/latest/dg/lambda-runtimes.html>. Accessed 2026-12-08. Used in: §6.
81. *aws lambda create-function reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/lambda/create-function.html>. Accessed 2026-12-08. Used in: §6.
82. *aws lambda invoke reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/lambda/invoke.html>. Accessed 2026-12-08. Used in: §6.
83. *Lambda pricing*. Amazon Web Services. <https://aws.amazon.com/lambda/pricing/>. Accessed 2026-12-08. Used in: §6.
84. *What is Amazon ECS*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonECS/latest/developerguide/Welcome.html>. Accessed 2026-12-08. Used in: §6.
85. *AWS Fargate for Amazon ECS*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonECS/latest/developerguide/AWS_Fargate.html>. Accessed 2026-12-08. Used in: §6.
86. *What is Amazon EKS*. Amazon Web Services. <https://docs.aws.amazon.com/eks/latest/userguide/what-is-eks.html>. Accessed 2026-12-08. Used in: §6.
87. *EKS pricing*. Amazon Web Services. <https://aws.amazon.com/eks/pricing/>. Accessed 2026-12-08. Used in: §6.
88. *VPC CIDR blocks*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/vpc-cidr-blocks.html#vpc-sizing-ipv4>. Accessed 2026-12-08. Used in: §7.
89. *Subnet sizing*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/subnet-sizing.html#subnet-sizing-ipv4>. Accessed 2026-12-08. Used in: §7.
90. *What is Amazon VPC*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html>. Accessed 2026-12-08. Used in: §7.
91. *Internet gateways*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/VPC_Internet_Gateway.html>. Accessed 2026-12-08. Used in: §7.
92. *Subnet types*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/configure-subnets.html#subnet-types>. Accessed 2026-12-08. Used in: §7.
93. *NAT gateways*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/vpc-nat-gateway.html>. Accessed 2026-12-08. Used in: §7.
94. *Compare security groups and network ACLs*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/infrastructure-security.html#VPC_Security_Comparison>. Accessed 2026-12-08. Used in: §7.
95. *Gateway endpoints*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/privatelink/gateway-endpoints.html>. Accessed 2026-12-08. Used in: §7.
96. *aws ec2 create-vpc reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ec2/create-vpc.html>. Accessed 2026-12-08. Used in: §7.
97. *aws ec2 create-subnet reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ec2/create-subnet.html>. Accessed 2026-12-08. Used in: §7.
98. *aws ec2 create-route reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ec2/create-route.html>. Accessed 2026-12-08. Used in: §7.
99. *What is Amazon VPC, pricing*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html#pricing>. Accessed 2026-12-08. Used in: §7.
100. *Amazon VPC pricing*. Amazon Web Services. <https://aws.amazon.com/vpc/pricing/>. Accessed 2026-12-08. Used in: §7.
101. *DynamoDB core components*. Amazon Web Services. <https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/HowItWorks.CoreComponents.html#HowItWorks.CoreComponents.PrimaryKey>. Accessed 2026-12-08. Used in: §8.
102. *Query*. Amazon Web Services. <https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Query.html>. Accessed 2026-12-08. Used in: §8.
103. *Scan*. Amazon Web Services. <https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Scan.html>. Accessed 2026-12-08. Used in: §8.
104. *DynamoDB pricing*. Amazon Web Services. <https://aws.amazon.com/dynamodb/pricing/>. Accessed 2026-12-08. Used in: §8.
105. *aws dynamodb create-table reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/dynamodb/create-table.html>. Accessed 2026-12-08. Used in: §8.
106. *aws dynamodb query reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/dynamodb/query.html>. Accessed 2026-12-08. Used in: §8.
107. *What is Amazon RDS*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/Welcome.html>. Accessed 2026-12-08. Used in: §8.
108. *What is Amazon Aurora*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/CHAP_AuroraOverview.html>. Accessed 2026-12-08. Used in: §8.
109. *What is Amazon SQS*. Amazon Web Services. <https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/welcome.html>. Accessed 2026-12-08. Used in: §8.
110. *SQS visibility timeout*. Amazon Web Services. <https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html#configuring-visibility-timeout>. Accessed 2026-12-08. Used in: §8.
111. *SQS message quotas*. Amazon Web Services. <https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/quotas-messages.html>. Accessed 2026-12-08. Used in: §8.
112. *SQS queue types*. Amazon Web Services. <https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-queue-types.html>. Accessed 2026-12-08. Used in: §8.
113. *What is Amazon SNS*. Amazon Web Services. <https://docs.aws.amazon.com/sns/latest/dg/welcome.html#SNSFanoutScenario>. Accessed 2026-12-08. Used in: §8.
114. *What is EventBridge*. Amazon Web Services. <https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-what-is.html>. Accessed 2026-12-08. Used in: §8.
115. *Event patterns*. Amazon Web Services. <https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-event-patterns.html>. Accessed 2026-12-08. Used in: §8.
116. *aws sqs send-message reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/sqs/send-message.html>. Accessed 2026-12-08. Used in: §8.
117. *aws sns publish reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/sns/publish.html>. Accessed 2026-12-08. Used in: §8.
118. *aws events put-rule reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/events/put-rule.html>. Accessed 2026-12-08. Used in: §8.
119. *What is CloudWatch*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/WhatIsCloudWatch.html#cloudwatch-monitoring-overview>. Accessed 2026-12-08. Used in: §9.
120. *CloudWatch concepts*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/cloudwatch_concepts.html#Namespace>. Accessed 2026-12-08. Used in: §9.
121. *Alarm states*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/alarm-evaluation.html#alarm-states>. Accessed 2026-12-08. Used in: §9.
122. *CloudWatch Logs concepts*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/CloudWatchLogsConcepts.html>. Accessed 2026-12-08. Used in: §9.
123. *Working with log groups, retention*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/Working-with-log-groups-and-streams.html#SttingLogRetention>. Accessed 2026-12-08. Used in: §9.
124. *aws cloudwatch put-metric-data reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/cloudwatch/put-metric-data.html>. Accessed 2026-12-08. Used in: §9.
125. *aws logs filter-log-events reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/logs/filter-log-events.html>. Accessed 2026-12-08. Used in: §9.
126. *What is CloudTrail*. Amazon Web Services. <https://docs.aws.amazon.com/awscloudtrail/latest/userguide/cloudtrail-user-guide.html>. Accessed 2026-12-08. Used in: §9.
127. *CloudTrail Event history*. Amazon Web Services. <https://docs.aws.amazon.com/awscloudtrail/latest/userguide/view-cloudtrail-events.html#event-history-limitations>. Accessed 2026-12-08. Used in: §9.
128. *aws cloudtrail lookup-events reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/cloudtrail/lookup-events.html>. Accessed 2026-12-08. Used in: §9.
129. *AWS Free Tier*. Amazon Web Services. <https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier.html>. Accessed 2026-12-08. Used in: §10.
130. *Free Tier plans*. Amazon Web Services. <https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html#freeplan-upgrade>. Accessed 2026-12-08. Used in: §10.
131. *Legacy Free Tier FAQ*. Amazon Web Services. <https://aws.amazon.com/free/legacy/free-tier-faqs/>. Accessed 2026-12-08. Used in: §10.
132. *Managing your costs with AWS Budgets*. Amazon Web Services. <https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html>. Accessed 2026-12-08. Used in: §10.
133. *Budgets pricing*. Amazon Web Services. <https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/>. Accessed 2026-12-08. Used in: §10.
134. *What is Cost Explorer*. Amazon Web Services. <https://docs.aws.amazon.com/cost-management/latest/userguide/ce-what-is.html>. Accessed 2026-12-08. Used in: §10.
135. *Cost allocation tags*. Amazon Web Services. <https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/cost-alloc-tags.html>. Accessed 2026-12-08. Used in: §10.
136. *What is AWS Pricing Calculator*. Amazon Web Services. <https://docs.aws.amazon.com/pricing-calculator/latest/userguide/what-is-pricing-calculator.html#apc-pricing>. Accessed 2026-12-08. Used in: §10.
137. *AWS Cost Anomaly Detection*. Amazon Web Services. <https://docs.aws.amazon.com/cost-management/latest/userguide/manage-ad.html>. Accessed 2026-12-08. Used in: §10.
138. *aws budgets create-budget reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/budgets/create-budget.html>. Accessed 2026-12-08. Used in: §10.
139. *aws ce get-cost-and-usage reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/ce/get-cost-and-usage.html>. Accessed 2026-12-08. Used in: §10.
140. *AWS Startup Security Baseline*. Amazon Web Services. <https://docs.aws.amazon.com/prescriptive-guidance/latest/aws-startup-security-baseline/introduction.html>. Accessed 2026-12-08. Used in: §11.
141. *SSB account controls*. Amazon Web Services. <https://docs.aws.amazon.com/prescriptive-guidance/latest/aws-startup-security-baseline/securing-your-account.html>. Accessed 2026-12-08. Used in: §11.
142. *IAM Access Analyzer*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/what-is-access-analyzer.html>. Accessed 2026-12-08. Used in: §11.
143. *What is GuardDuty*. Amazon Web Services. <https://docs.aws.amazon.com/guardduty/latest/ug/what-is-guardduty.html>. Accessed 2026-12-08. Used in: §11.
144. *AWS Security Hub*. Amazon Web Services. <https://docs.aws.amazon.com/securityhub/latest/userguide/what-is-securityhub-v2.html>. Accessed 2026-12-08. Used in: §11.
145. *What is AWS Config*. Amazon Web Services. <https://docs.aws.amazon.com/config/latest/developerguide/WhatIsConfig.html>. Accessed 2026-12-08. Used in: §11.
146. *Well-Architected release notes*. Amazon Web Services. <https://docs.aws.amazon.com/wellarchitected/latest/framework/release-notes.html#fw-11-16-2026-update>. Accessed 2026-12-08. Used in: §12.
147. *Well-Architected Cloud Workloads*. Amazon Web Services. <https://docs.aws.amazon.com/wellarchitected/latest/framework/workloads.html>. Accessed 2026-12-08. Used in: §12.
148. *Machine Learning Lens*. Amazon Web Services. <https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/machine-learning-lens.html>. Accessed 2026-12-08. Used in: §12.
149. *Generative AI Lens*. Amazon Web Services. <https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/generative-ai-lens.html>. Accessed 2026-12-08. Used in: §12.
150. *Accelerated computing instances*. Amazon Web Services. <https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html#ac-sizes>. Accessed 2026-12-08. Used in: §13.
151. *What is Amazon SageMaker AI*. Amazon Web Services. <https://docs.aws.amazon.com/sagemaker/latest/dg/whatis.html#whatis-rename>. Accessed 2026-12-08. Used in: §13.
152. *What is Amazon Bedrock*. Amazon Web Services. <https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html>. Accessed 2026-12-08. Used in: §13.
153. *EC2 instance quotas*. Amazon Web Services. <https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html#on-demand-instance-quotas>. Accessed 2026-12-08. Used in: §13.
154. *aws service-quotas get-service-quota reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/service-quotas/get-service-quota.html>. Accessed 2026-12-08. Used in: §13.
155. *AWS Resource Explorer*. Amazon Web Services. <https://docs.aws.amazon.com/resource-explorer/latest/userguide/welcome.html#pricing-resource-explorer>. Accessed 2026-12-08. Used in: §14.
156. *Tag Editor*. Amazon Web Services. <https://docs.aws.amazon.com/tag-editor/latest/userguide/find-resources-to-tag.html>. Accessed 2026-12-08. Used in: §14.
157. *GetResources*. Amazon Web Services. <https://docs.aws.amazon.com/resourcegroupstagging/latest/APIReference/API_GetResources.html>. Accessed 2026-12-08. Used in: §14.
158. *aws resourcegroupstaggingapi get-resources reference*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/resourcegroupstaggingapi/get-resources.html>. Accessed 2026-12-08. Used in: §14.
159. *aws s3 rb*. Amazon Web Services. <https://docs.aws.amazon.com/cli/latest/reference/s3/rb.html>. Accessed 2026-12-08. Used in: §14.
160. *Closing an account*. Amazon Web Services. <https://docs.aws.amazon.com/accounts/latest/reference/manage-acct-closing.html#post-closure-period>. Accessed 2026-12-08. Used in: §14.
161. *Amazon S3 bucket policy for CloudTrail*. Amazon Web Services. <https://docs.aws.amazon.com/awscloudtrail/latest/userguide/create-s3-bucket-policy-for-cloudtrail.html>. Accessed 2026-12-08 (added in review). Used in: §9.

- *Policies and the root user*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies.html#access_policies-root>. Accessed 2026-12-08. Added for the outside-review repair.
- *S3 policy recovery*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/API/API_DeleteBucketPolicy.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *IAM condition names*. Amazon Web Services. <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_condition.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *CloudTrail event history*. Amazon Web Services. <https://docs.aws.amazon.com/awscloudtrail/latest/userguide/view-cloudtrail-events.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *CloudTrail data events*. Amazon Web Services. <https://docs.aws.amazon.com/awscloudtrail/latest/userguide/logging-data-events-with-cloudtrail.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *Budget forecast history*. Amazon Web Services. <https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-best-practices.html#budgets-best-practices-alerts>. Accessed 2026-12-08. Added for the outside-review repair.
- *SQS visibility*. Amazon Web Services. <https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *DynamoDB query pagination*. Amazon Web Services. <https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Query.Pagination.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *S3 lifecycle constraints*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/lifecycle-transition-general-considerations.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *VPC API cleanup*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/delete-vpc.html#delete-vpc-cli>. Accessed 2026-12-08. Added for the outside-review repair.
- *Lambda listing*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/reference/services/lambda/client/list_functions.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *S3 bucket tags*. Amazon Web Services. <https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetBucketTagging.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *Subnet reservations*. Amazon Web Services. <https://docs.aws.amazon.com/vpc/latest/userguide/subnet-sizing.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *Enable Identity Center*. Amazon Web Services. <https://docs.aws.amazon.com/singlesignon/latest/userguide/enable-identity-center.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *Create and assign the user*. Amazon Web Services. <https://docs.aws.amazon.com/singlesignon/latest/userguide/quick-start-default-idc.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *Systems Manager endpoints*. Amazon Web Services. <https://docs.aws.amazon.com/systems-manager/latest/userguide/setup-create-vpc.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *DynamoDB tag pages*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/reference/services/dynamodb/client/list_tags_of_resource.html>. Accessed 2026-12-08. Added for the outside-review repair.
- *S3 bucket pages*. Amazon Web Services. <https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/list_buckets.html>. Accessed 2026-12-08. Added for the outside-review repair.

### Secondary sources to expand with

These are not cited for facts in this lesson. Each adds depth or another explanation.

- *AWS Well-Architected Framework* (AWS, full document, restructured 16 November 2026), <https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html>. The design-review vocabulary of section 12 in full, with questions and best practices per pillar; the enterprise lesson uses it.
- *AWS Startup Security Baseline* (AWS Prescriptive Guidance), <https://docs.aws.amazon.com/prescriptive-guidance/latest/aws-startup-security-baseline/introduction.html>. Each ACCT and WKLD control of section 11 with step-by-step implementation and cost notes.
- *Machine Learning Lens* and *Generative AI Lens* (AWS Well-Architected). The pillars applied to ML training and to applications built on foundation models; read before the enterprise lesson's Bedrock section.
- *Amazon Web Services in Action* by Andreas Wittig and Michael Wittig (Manning, third edition). A book-length, hands-on tour of the same services with more infrastructure detail than this lesson.
- *Designing Data-Intensive Applications* by Martin Kleppmann (O'Reilly, 2017). Why queues, logs and key-value stores (sections 8 and 9) behave as they do, independent of any provider.
- *Site Reliability Engineering*, edited by Betsy Beyer, Chris Jones, Jennifer Petoff and Niall Richard Murphy (O'Reilly, 2016). Monitoring, alerting and incident practice that gives section 9 its purpose.
- The moto documentation, <https://docs.getmoto.org/en/latest/>. Which AWS operations the mock implements; check it before relying on a mock for a new service.

### Unverified claims

Listed here rather than presented as fact. Items 1 to 5 are also marked **(unverified)** where they appear; item 6 explains why some prices are absent.

1. The exact error text real IAM returns for a `Principal` element in an identity-based policy (section 3.3). The rule itself is documented; the message was not observed.
2. Why moto 5.2.7 refused requests under a bucket-policy Deny regardless of its condition (section 5.3). The refusal was observed in three trials; the cause was not established.
3. How and when each AWS service creates its own CloudWatch log group (section 9.1).
4. The exact error text when CloudTrail cannot write to a bucket (section 9.2). The bucket policy in item `cloudtrail` was compared with the CloudTrail documentation on 2026-12-08: it matches, including the `aws:SourceArn` condition on both statements. moto 5.2.7 creates the trail whatever the bucket policy says, so a refusal caused by a non-matching `aws:SourceArn` was not observed.
5. The exact error text for launching a GPU instance with a vCPU quota of zero (section 13).
6. Prices not readable on the static pricing pages on 2026-12-08: S3 Standard storage per GB-month, EC2 hourly prices, and NAT gateway prices for US East (N. Virginia). The lesson gives none of them.

Items marked **(my estimate)** are judgments, not claims of fact: the course's time budget, ECS on Fargate as the smallest step for a single learner (section 6.4), one NAT gateway per AZ as a common design (section 7.3), and the 30-minute first session (section 11).
