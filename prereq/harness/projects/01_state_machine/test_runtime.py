import unittest
from runtime import ScriptedModel, demo, run


def call(identifier="one", name="add", arguments=None):
    return {"type": "tool_call", "id": identifier, "name": name,
            "arguments": {"a": 17, "b": 25} if arguments is None else arguments}


class RuntimeTests(unittest.TestCase):
    def test_exact_trace_and_arithmetic(self):
        r = demo()
        self.assertEqual((r.state, r.model_steps, r.tool_calls), ("finished", 2, 1))
        self.assertEqual(r.events, [
            {"type": "user", "text": "Add 17 and 25 with the arithmetic tool."},
            call("sum_1"),
            {"type": "tool_result", "id": "sum_1", "ok": True, "value": {"sum": 42}},
            {"type": "final", "text": "The tool returned 42."},
        ])

    def test_duplicate_id_rejected_before_second_tool(self):
        r = run(ScriptedModel([call(), call()]), "u")
        self.assertEqual((r.state, r.tool_calls, r.model_steps), ("protocol_error", 1, 2))
        self.assertEqual(sum(e["type"] == "tool_result" for e in r.events), 1)

    def test_unknown_tool_and_invalid_tool_arguments_are_observable(self):
        for message, error in ((call(name="shell"), "unknown tool"),
                               (call(arguments={"a": "17", "b": 25}), "add requires exactly integer a and b")):
            r = run(ScriptedModel([message, {"type": "final", "text": "cannot complete"}]), "u")
            self.assertEqual(r.events[2], {"type": "tool_result", "id": "one", "ok": False, "error": error})
            self.assertEqual(r.tool_calls, 1)

    def test_protocol_failures_never_dispatch(self):
        cases = [None, {"type": "final", "text": "x", "extra": 1}, call(identifier=""),
                 call(arguments={"a": True, "b": 1}), call(arguments={"a": 10**10, "b": 1}),
                 call(arguments={"a": [1], "b": 1}), call(name="$(whoami)")]
        for message in cases:
            with self.subTest(message=message):
                r = run(ScriptedModel([message]), "u")
                self.assertEqual((r.state, r.tool_calls), ("protocol_error", 0))

    def test_budgets_count_attempts_and_stop_before_work(self):
        r = run(ScriptedModel([call()]), "u", max_steps=0)
        self.assertEqual((r.state, r.model_steps, r.tool_calls), ("budget_exhausted", 0, 0))
        r = run(ScriptedModel([call()]), "u", max_tool_calls=0)
        self.assertEqual((r.state, r.model_steps, r.tool_calls), ("budget_exhausted", 1, 0))
        r = run(ScriptedModel([call(name="unknown")]), "u", max_steps=1)
        self.assertEqual((r.state, r.tool_calls), ("budget_exhausted", 1))

    def test_model_cannot_mutate_saved_transcript(self):
        def model(events):
            events[0]["text"] = "changed"
            events.clear()
            return {"type": "final", "text": "done"}
        r = run(model, "original")
        self.assertEqual(r.events[0], {"type": "user", "text": "original"})

    def test_cancellation_boundaries(self):
        r = run(lambda _: self.fail("must not invoke"), "u", cancelled=lambda: True)
        self.assertEqual((r.state, r.model_steps), ("cancelled", 0))
        decisions = iter([False, True])
        r = run(ScriptedModel([call()]), "u", cancelled=lambda: next(decisions))
        self.assertEqual((r.state, r.model_steps, r.tool_calls), ("cancelled", 1, 0))

    def test_model_failure_is_not_a_tool_result(self):
        r = run(ScriptedModel([]), "u")
        self.assertEqual((r.state, r.tool_calls), ("model_error", 0))
        self.assertFalse(any(e["type"] == "tool_result" for e in r.events))

    def test_final_claim_does_not_prove_task_success(self):
        r = run(ScriptedModel([call(), {"type": "final", "text": "17 + 25 = 99"}]), "add")
        self.assertEqual(r.state, "finished")
        self.assertEqual(r.events[2]["value"]["sum"], 42)
        self.assertEqual(r.answer, "17 + 25 = 99")

    def test_invalid_user_and_budget_contracts(self):
        for kwargs in ({"max_steps": True}, {"max_steps": -1}, {"max_tool_calls": 101}):
            with self.assertRaises(ValueError):
                run(ScriptedModel([]), "u", **kwargs)
        with self.assertRaises(ValueError):
            run(ScriptedModel([]), "x" * 4097)


if __name__ == "__main__":
    unittest.main(verbosity=2)
