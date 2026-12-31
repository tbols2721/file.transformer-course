import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("phd_calendar_check", HERE / "calendar_check.py")
calendar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calendar)


def test_calendar_rejects_missing_and_unfilled_but_accepts_same_day_verification(tmp_path):
    path = tmp_path / "calendar.md"
    assert calendar.check(path)
    text = (HERE / "templates/conference_calendar.md").read_text()
    path.write_text(text)
    assert calendar.check(path)
    text = text.replace("| ___ | ___ | ___ | ___ | ___ |",
                        "| Practice note | Local reading group; no submission | 2026-11-01 |"
                        " No submission planned | Revise at the next monthly meeting |")
    # Checking on the author's date is legitimate; the old grep rejected it.
    text += ("\nVerification: 2026-10-06 — In this constructed test I checked the listed sources; "
             "unresolved dates remain labelled and require follow-up before submission.\n")
    path.write_text(text)
    assert calendar.check(path) == []
    path.write_text(text.replace("Verification: 2026-10-06", "Verification: 2026-02-30"))
    assert calendar.check(path)
