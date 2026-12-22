"""Compiler, heuristic layer, and CLI."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hpu import HPU, CompileError, StoreError
from hpu.api import Rejected
from hpu.cli import main
from hpu.compiler import compile_json, compile_nl, parse_number
from hpu.heuristics import LLMClient, LLMCompiler, LLMError, LLMProposer


@pytest.mark.parametrize("text,current,value", [
    ("2x", 4, 8), ("+10%", 100, 110), ("-5%", 100, 95), ("$1.5M", None, 1_500_000), ("200k", 1, 200_000),
    ("4,000,000", 1, 4_000_000), ("99.95%", 1, 99.95)])
def test_numbers(text, current, value):
    assert parse_number(text, current) == value


@pytest.mark.parametrize("text", ["", "lots", "2y", "1.2.3"])
def test_bad_numbers(text):
    with pytest.raises(CompileError):
        parse_number(text, 1)


@pytest.mark.parametrize("text,node,values", [
    ("Double the Q3 enterprise revenue target and move it up to June", "O3",
     {"target_value": 8_000_000, "deadline": "2027-06-30"}),
    ("Raise the O4 target to 4,000", "O4", {"target_value": 4000}),
    ("Increase self-serve signups by 20%", "O4", {"target_value": 3600}),
    ("Move the SOC 2 deadline to 2027-07-15", "O1", {"deadline": "2027-07-15"}),
    ("Push O7 back to end of Q4", "O7", {"deadline": "2027-12-31"}),
    ("Cut the churn target to 8%", "O6", {"target_value": 8})])
def test_natural_language(hpu, text, node, values):
    op = compile_nl(hpu.store, text).ops[0]
    assert (op.op, op.id, op.values) == ("set", node, values)


@pytest.mark.parametrize("text", [
    "Double the enterprise target",                         # several objectives match
    "Double O3 and make everyone happier",                  # second clause not understood
    "Move O3 up to December",                               # contradicts itself
    "Double O3 and triple O4", "Double O3 and halve it", "Hello", "Move O3 to February 30"])
def test_unclear_language_is_rejected(hpu, text):
    with pytest.raises(CompileError):
        compile_nl(hpu.store, text)


def test_partial_match_is_not_guessed(hpu):
    """Once O3 is no longer due in Q3, 'Q3 enterprise revenue' must not fall through to O7."""
    text = "Double the Q3 enterprise revenue target and move it up to June"
    hpu.tell(text)
    with pytest.raises(CompileError, match="does not match revenue"):
        hpu.tell(text)


def test_nl_removal(hpu):
    assert hpu.tell("Remove action A12").uncovered


@pytest.mark.parametrize("raw", [
    "nonsense", "[]", "{}", {"ops": []}, {"ops": ["x"]}, {"ops": [{"op": "eval", "id": "A1"}]},
    {"ops": [{"op": "set"}]}, {"ops": [{"op": "set", "id": "A1", "sudo": 1}]},
    {"ops": [{"op": "add_edge", "id": "A1", "type": "likes", "dst": "A2"}]}])
def test_typed_json_is_strict(raw):
    with pytest.raises(CompileError):
        compile_json(raw)


def test_target_metric_rewires_the_edge(hpu):
    hpu.edit_objective("O3", target_metric="arr")
    assert [m for m, _ in hpu.store.out("O3", "measured_by")] == ["M1"]


# ---- proposals ----
def test_proposals_never_apply_themselves(hpu):
    hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    before = hpu.store.to_document(), dict(hpu.store.hashes), len(hpu.history())
    derived = json.dumps(hpu.store.derived, sort_keys=True)
    assert hpu.propose()
    assert before == (hpu.store.to_document(), dict(hpu.store.hashes), len(hpu.history()))
    assert derived == json.dumps(hpu.store.derived, sort_keys=True) and hpu.verify()


def test_accepted_proposal_repairs_the_plan(hpu):
    hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    items = hpu.propose()
    k = next(i for i, p in enumerate(items, 1) if "and set its target" in p.title)
    assert not hpu.apply_proposal(k).uncovered
    with pytest.raises(StoreError, match="run propose first"):
        hpu.apply_proposal(1)  # the list belongs to the previous state


def test_verifier_rejects_a_harmful_proposal(hpu):
    bad = {"summary": "drop onboarding", "ops": [{"op": "retire", "id": "A12"}]}
    client = Scripted(json.dumps([{"title": "drop it", "rationale": "", "change": bad}]))
    hpu.propose(LLMProposer(client, rounds=1))
    before = hpu.store.to_document()
    with pytest.raises(Rejected) as err:
        hpu.apply_proposal(1)
    assert "O4:uncovered" in err.value.verdict.introduces and err.value.verdict.reasons
    assert hpu.store.to_document() == before


@pytest.mark.parametrize("breakage", [
    lambda h: h.remove_action("A1"), lambda h: h.set_resource("R2", capacity=5),
    lambda h: h.edit("C1", expression="usage(R1) <= 900000"), lambda h: h.edit("A12", due_date="2027-06-10"),
    lambda h: h.edit("H1", holds=False), lambda h: h.edit_objective("O4", status="paused"),
    lambda h: h.edit_objective("O6", target_value=5),
    lambda h: h.add_objective("Launch in EU", "arr", "1.5M", "2027-12-31"), lambda h: h.remove("P4")])
def test_every_accepted_template_proposal_applies(doc, breakage):
    hpu = HPU.from_document(doc)
    broken = breakage(hpu)
    for k, p in enumerate(hpu.propose(), 1):
        assert not any("not a valid edit" in r for r in p.verdict["reasons"]), p.title
        if p.verdict["ok"]:
            r = hpu.apply_proposal(k)
            assert set(p.verdict["resolves"]) <= set(r.resolved)
            hpu.rollback(r.change_id)
            hpu.propose()
    assert hpu.status().findings == broken.findings


class Scripted:
    """Stands in for a model: returns canned replies and keeps the prompts."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


def fix_o3(**values):
    return {"summary": "fix", "ops": [{"op": "set", "id": "O3", "values": values}]}


def test_llm_proposer_feeds_verifier_errors_back(hpu):
    hpu.edit_objective("O3", target_value="2x")
    client = Scripted("I think you should try harder.",
                      json.dumps([{"title": "bad", "change": fix_o3(deadline="soon")}]),
                      "Sure:\n```json\n" + json.dumps([{"title": "good", "change": fix_o3(target_value=4_000_000)}]) + "\n```")
    items = hpu.propose(LLMProposer(client))
    assert [p.title for p in items] == ["good"] and items[0].source == "llm"
    assert "no JSON" in client.prompts[1] and "must be a date" in client.prompts[2]
    assert not hpu.apply_proposal(1).findings


def test_llm_compiler_retries_then_commits_or_gives_up(hpu):
    ok = LLMCompiler(Scripted(json.dumps(fix_o3(target_value="lots")), json.dumps(fix_o3(target_value=9_000_000))))
    assert "O3" in {f["subject"] for f in hpu.tell("way more enterprise", ok).uncovered}
    n = len(hpu.history())
    with pytest.raises(CompileError, match="after 2 tries"):
        hpu.tell("x", LLMCompiler(Scripted("no", "no"), rounds=2))
    assert len(hpu.history()) == n


def test_llm_client_speaks_the_openai_protocol(monkeypatch):
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "[]"}}]}).encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = LLMClient(f"http://127.0.0.1:{server.server_port}/v1", "test-model")
        assert client.complete("sys", "hi") == "[]"
    finally:
        server.shutdown()
        server.server_close()
    assert seen["path"] == "/v1/chat/completions" and seen["body"]["model"] == "test-model"
    with pytest.raises(LLMError):
        client.complete("sys", "hi")  # server is gone
    monkeypatch.delenv("HPU_LLM_MODEL", raising=False)
    with pytest.raises(LLMError, match="HPU_LLM_MODEL"):
        LLMClient()


# ---- CLI ----
@pytest.fixture
def cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HPU_DB", str(tmp_path / "plan.db"))

    def run(*args, code=0):
        assert main(list(args)) == code
        out = capsys.readouterr()
        return out.out if code == 0 else out.err
    run("init")
    return run


def test_cli_workflow(cli):
    r = json.loads(cli("change", "--objective", "O3", "--set", "target_value=2x", "--set", "deadline=2027-06-30", "--json"))
    assert r["uncovered"][0]["subject"] == "O3" and r["locality"]["chunks_rewritten"] == 1
    assert "O8" in cli("add-objective", "--statement", "Launch in EU", "--metric", "arr", "--target", "1.5M",
                       "--deadline", "2027-12-31")
    assert "A13" in cli("remove-action", "A12")
    assert "match" in cli("verify")
    for c in ("CH0003", "CH0002"):
        cli("rollback", c)
    assert "1. " in cli("propose")
    assert "Impact report CH0006" in cli("propose", "--apply-proposal", "1")
    assert len(cli("history").splitlines()) == 6
    assert "A-UPSTREAM" in cli("rules")


def test_cli_errors(cli):
    assert "unknown Objective" in cli("change", "--objective", "O99", "--set", "priority=1", code=2)
    assert "no field" in cli("change", "--objective", "O3", "--set", "colour=red", code=2)
    assert "already exists" in cli("init", code=2)
    assert json.loads(cli("rollback", "CH9", "--json", code=2))["error"]


def test_cli_natural_language(cli):
    assert "read as O3" in cli("change", "--nl", "Double the Q3 enterprise revenue target and move it up to June")
