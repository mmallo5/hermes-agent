"""The desktop rig's fake model: the replay grammar rides on top of the rig's own grammar, and the
replayed answer's ``done_t`` marks its last visible chunk, not the stop chunk that follows it."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from tests.waiting import wait_until

PROVIDER = Path(__file__).resolve().parents[2] / "scripts" / "desktop_rig" / "fake_provider.py"
TOOLS = [{"type": "function", "function": {"name": "terminal"}}]


@pytest.fixture
def provider(tmp_path: Path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "requests.jsonl"
    env = dict(os.environ, RIG_CHILD_SECONDS="0.6")
    proc = subprocess.Popen([sys.executable, str(PROVIDER), str(port), str(log)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)

    def up() -> bool:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1).close()
            return True
        except OSError:
            return False

    try:
        wait_until(up, timeout=10)
        yield f"http://127.0.0.1:{port}/v1/chat/completions", log
    finally:
        proc.terminate()
        proc.wait(5)


def _stream(url: str, messages: list[dict], tools: list[dict] = TOOLS) -> list[tuple[float, dict | None]]:
    """Each SSE event's arrival time and payload (``None`` for ``[DONE]``)."""
    body = json.dumps({"model": "fake-model", "stream": True, "tools": tools, "messages": messages}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    events = []
    with urllib.request.urlopen(req, timeout=30) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                events.append((time.time(), None if payload == "[DONE]" else json.loads(payload)))
    return events


def _delta(event: dict | None) -> dict:
    return (event or {}).get("choices", [{}])[0].get("delta", {})


def test_replay_answer_done_t_marks_the_last_text_chunk_not_the_delayed_stop(provider):
    url, log = provider
    user = {"role": "user", "content": "[turn:t1] time it [replay:tool-first]"}
    first = _stream(url, [user])
    call = next(c for _, e in first for c in _delta(e).get("tool_calls", []))
    assert json.loads(call["function"]["arguments"]) == {"command": "sleep 2"}

    sent = time.time()
    answer = _stream(url, [user, {"role": "assistant", "tool_calls": [call]},
                           {"role": "tool", "tool_call_id": call["id"], "content": "ok"}])
    text = [t for t, e in answer if _delta(e).get("content")]
    stop = next(t for t, e in answer if e and e["choices"][0]["finish_reason"] == "stop")
    entry = [json.loads(line) for line in log.read_text().splitlines()][-1]
    assert (entry["replay"], entry["turn"]) == ("answer", "t1")
    assert "".join(_delta(e).get("content", "") for _, e in answer).startswith("REPLAY-ANSWER")
    # The provider sleeps 50 ms before every chunk, the stop chunk too. The answer was complete when
    # its last text chunk was written, so done_t lies after the request and before the stop chunk
    # arrives by at least half that pause; stamping after [DONE] lands ~50 ms late instead.
    assert sent < entry["done_t"] < stop - 0.025, (entry["done_t"] - text[-1], stop - entry["done_t"])


def test_rig_grammar_still_answers_beside_the_replay_markers(provider):
    url, log = provider
    lines = _stream(url, [{"role": "user", "content": "scroll [[stream: 2]]"}])
    assert "".join(_delta(e).get("content", "") for _, e in lines).count("of the long reply") == 2
    calls = _stream(url, [{"role": "user", "content": 'go rig-tool-call: {"name": "terminal", '
                                                      '"arguments": {"command": "pwd"}} [replay:tool-first]'}])
    call = next(c for _, e in calls for c in _delta(e).get("tool_calls", []))
    assert json.loads(call["function"]["arguments"]) == {"command": "pwd"}
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e.get("replay") for e in entries] == [None, None] and entries[-1]["tool_calls"] == 1


def test_a_same_session_review_request_is_not_the_replay_turn(provider):
    # A background review forks with the whole conversation, the [turn:id] and [replay:tool-first]
    # user message included, then asks its own question last. It is not the replayed turn: it must
    # get a plain answer and log no replay/turn, so generationDoneAt never takes its completion.
    url, log = provider
    user = {"role": "user", "content": "[turn:t7] time it [replay:tool-first]"}
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "sleep 2"}'}}
    history = [user, {"role": "assistant", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"},
               {"role": "assistant", "content": "REPLAY-ANSWER the tool-first replay finished and the result is ready."}]
    events = _stream(url, history + [{"role": "user", "content": "Review the conversation above and consider saving to memory."}])
    assert not any(_delta(e).get("tool_calls") for _, e in events)
    assert "REPLAY-ANSWER" not in "".join(_delta(e).get("content", "") for _, e in events)
    entry = [json.loads(line) for line in log.read_text().splitlines()][-1]
    assert (entry.get("replay"), entry.get("turn"), entry.get("done_t")) == (None, None, None), entry


# ---- main's scripted [[steps]] and RIGFANOUT protocols ride beside the replay grammar ----
DELEGATE = TOOLS + [{"type": "function", "function": {"name": "delegate_task"}}]


def _post(url: str, messages: list[dict], tools: list[dict] = TOOLS) -> dict:
    body = json.dumps({"model": "fake-model", "tools": tools, "messages": messages}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _calls(events) -> list[dict]:
    return [c for _, e in events for c in _delta(e).get("tool_calls") or []]


def _finish(events) -> str | None:
    return next((e["choices"][0]["finish_reason"] for _, e in events if e and e["choices"][0]["finish_reason"]), None)


def test_scripted_steps_play_one_reply_per_step_streamed_and_not(provider):
    url, log = provider
    user = {"role": "user", "content": "[[steps: {Thinking it over} Checking. > sleep 1 ; echo hi | All green.]]"}
    first = _stream(url, [user])
    calls = _calls(first)
    assert [json.loads(c["function"]["arguments"])["command"] for c in calls] == ["sleep 1", "echo hi"]
    assert "".join(_delta(e).get("content") or "" for _, e in first) == "Checking."
    assert "".join(_delta(e).get("reasoning_content") or "" for _, e in first) == "Thinking it over"
    assert _finish(first) == "tool_calls"
    after = [user, {"role": "assistant", "tool_calls": [{k: v for k, v in c.items() if k != "index"} for c in calls]},
             *({"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in calls)]
    last = _stream(url, after)
    assert not _calls(last) and _finish(last) == "stop"
    assert "".join(_delta(e).get("content") or "" for _, e in last) == "All green."
    plain = _post(url, [user])["choices"][0]
    assert plain["finish_reason"] == "tool_calls" and plain["message"]["reasoning_content"] == "Thinking it over"
    assert all(json.loads(line).get("replay") is None for line in log.read_text().splitlines())


def test_rigfanout_delegates_n_tasks_and_each_child_answers_after_its_delay(provider):
    url, _ = provider
    user = {"role": "user", "content": "split it RIGFANOUT 3"}
    events = _stream(url, [user], DELEGATE)
    (call,) = _calls(events)
    assert call["function"]["name"] == "delegate_task" and _finish(events) == "tool_calls"
    goals = [t["goal"] for t in json.loads(call["function"]["arguments"])["tasks"]]
    assert [g.split(":")[0] for g in goals] == ["Rig task 0", "Rig task 1", "Rig task 2"]
    plain = _post(url, [user], DELEGATE)["choices"][0]
    assert plain["finish_reason"] == "tool_calls" and plain["message"]["tool_calls"][0]["function"]["name"] == "delegate_task"
    # without delegate_task on offer the trigger is inert
    assert _post(url, [user])["choices"][0]["message"] == {"role": "assistant", "content": "done"}
    # once the delegate result is back the parent answers
    back = _stream(url, [user, {"role": "assistant", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"], "content": "3 done"}], DELEGATE)
    assert not _calls(back) and "".join(_delta(e).get("content") or "" for _, e in back) == "done"
    started = time.time()
    child = _stream(url, [{"role": "user", "content": goals[1]}])
    assert time.time() - started >= 0.55 and "".join(_delta(e).get("content") or "" for _, e in child) == "done"


@pytest.mark.parametrize("other", ["[[steps: Checking. > echo nope | fine]]", "RIGFANOUT 2", "[[stream: 2]]", "[[slow: 2]]"])
def test_a_replay_marker_takes_precedence_over_the_other_grammars(provider, other):
    # Merged dispatch: rig-tool-call > replay > [[slow]] > [[steps]] > tool loops > [[stream]] > RIGFANOUT.
    url, log = provider
    started = time.time()
    events = _stream(url, [{"role": "user", "content": f"[turn:tp] time it [replay:tool-first] {other}"}], DELEGATE)
    assert [json.loads(c["function"]["arguments"]) for c in _calls(events)] == [{"command": "sleep 2"}]
    assert time.time() - started < 1.5  # the replay is never held by [[slow]] or the step pause
    entry = [json.loads(line) for line in log.read_text().splitlines()][-1]
    assert (entry["replay"], entry["turn"]) == ("tool", "tp")


def test_steps_take_precedence_over_the_stream_and_fanout_grammars(provider):
    url, _ = provider
    events = _stream(url, [{"role": "user", "content": "[[steps: Checking. > echo hi | fine]] [[stream: 2]] RIGFANOUT 2"}], DELEGATE)
    assert [json.loads(c["function"]["arguments"]) for c in _calls(events)] == [{"command": "echo hi"}]
