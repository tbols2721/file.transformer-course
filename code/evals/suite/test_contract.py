"""Reuse Chapter 60's real handler tests with isolated local sockets."""
import pytest
from evals.tests_examples.test_api_contract import endpoint, request, payload
from evals.tests_examples import test_api_contract as existing

pytestmark=pytest.mark.contract


def test_http_schema(endpoint): existing.test_schema_usage_and_model_listing(endpoint)
def test_http_stream(endpoint): existing.test_sse_reconstructs_content_and_final_usage(endpoint)


@pytest.mark.parametrize('path,body,status',[('/missing',None,404),('/missing',b'{}',404),
    ('/v1/chat/completions',b'{',400),('/v1/chat/completions',b'{"messages":[]}',400)])
def test_http_errors(endpoint,path,body,status): existing.test_documented_error_codes(endpoint,path,body,status)


def test_client_tool_schema(): existing.test_client_tool_parser_accepts_schema_rejects_text()
