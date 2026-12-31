"""notesqa -- a small "question answering over my notes" service for AWS Lambda.

Built one piece at a time by tutorial/00_aws_applications_from_zero.md:

    httpapi    the API Gateway HTTP API event (payload format 2.0) and responses
    store      DynamoDB single-table access and S3 document keys
    retrieve   retrieval over the stored notes, in pure Python
    model      the Amazon Bedrock Converse call: timeouts, retries, fallback
    handlers   the two Lambda entry points (the API and the queue worker)
    policy     least-privilege execution roles and a small policy evaluator
    auth       the checks a JWT authorizer makes on a token's claims
    obs        structured logs, embedded metrics, and reading them
    cost       a cost model per thousand requests from dated example prices
    capacity   concurrency arithmetic and a token-bucket load model
    teardown   inventory and deletion, with proof that nothing is left
    review     the security and Well-Architected checklist with worked answers

Importing any module has no side effects: no client is created, nothing is read
from the environment, and nothing is printed.
"""
