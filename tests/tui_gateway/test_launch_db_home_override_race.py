"""Regression for #102526.

The launch backend's lazy ``_get_db()`` handle must bind to the import-time
launch home, not whatever ``get_hermes_home()`` resolves to at first-touch
time. The desktop multiplex cron ticker installs per-profile override windows
at startup; if the first ``session.*`` RPC races into a foreign window, the
backend permanently serves the wrong profile's state.db.
"""

from __future__ import annotations

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import close_all_stores, live_stores, open_persistence, profile_scope, store_location
from tui_gateway import server


def _store_file(handle):
    """The file holding the store ``handle`` is bound to."""
    return store_location(handle.scope).resolve()


def _open_store_count() -> int:
    """How many stores this process holds open."""
    with live_stores() as handles:
        return len(handles)


def _close_launch_handle():
    """Release the launch handle a test opened through ``_get_db``."""
    if server._db is not None:
        server._db.close()


@pytest.fixture()
def launch_db_env(monkeypatch, tmp_path):
    launch_home = tmp_path / "launch"
    foreign_home = tmp_path / "foreign"
    launch_home.mkdir()
    foreign_home.mkdir()

    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    monkeypatch.setattr(server, "_hermes_home", str(launch_home))
    monkeypatch.setattr(server, "_db", None)
    monkeypatch.setattr(server, "_db_error", None)
    try:
        yield launch_home, foreign_home
    finally:
        _close_launch_handle()
        close_all_stores()


def test_get_db_first_touch_under_foreign_override_uses_launch_path(launch_db_env):
    launch_home, foreign_home = launch_db_env
    token = set_hermes_home_override(str(foreign_home))
    try:
        db = server._get_db()
        assert db is not None
        assert _store_file(db) == (launch_home / "state.db").resolve()
        assert not (foreign_home / "state.db").exists()
        assert server._get_db() is db
    finally:
        reset_hermes_home_override(token)


def test_get_db_follows_a_process_home_redirected_after_import(monkeypatch, tmp_path):
    """The launch handle resolves ``HERMES_HOME`` at first use, not at import (#112692): a harness
    that redirects the env after ``tui_gateway.server`` is imported must not open the import-time
    home's state.db. Only the context-local override is ignored (#102526), never the process env."""
    redirected = tmp_path / "redirected"
    redirected.mkdir()
    monkeypatch.setattr(server, "_db", None)
    monkeypatch.setattr(server, "_db_error", None)
    monkeypatch.setenv("HERMES_HOME", str(redirected))
    try:
        db = server._get_db()
        assert db is not None
        assert _store_file(db) == (redirected / "state.db").resolve()
    finally:
        _close_launch_handle()
        close_all_stores()


def test_insights_get_reads_the_requested_profile_store_not_the_launch_handle(launch_db_env, monkeypatch, tmp_path):
    """``insights.get {profile}`` was ``scoped=True`` then ``_get_db()``: a scoped first touch pinned
    the launch handle to the foreign store. It must count the requested profile's sessions through
    ``_profile_db`` and leave the launch handle on the launch home."""
    launch_home, _foreign = launch_db_env
    profiles_root = tmp_path / "profiles"
    work = profiles_root / "work"
    work.mkdir(parents=True)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: profiles_root / name)
    monkeypatch.setattr(server, "_canonical_profile_request", lambda name: name or None)

    with open_persistence(profile_scope(home=work)) as seeded:
        seeded.sessions.create(NewSession(session_id="work-only", source="tui", model="m"))

    result = server._methods["insights.get"]("rid", {"profile": "work", "days": 30})

    assert result["result"]["sessions"] == 1
    assert _store_file(server._get_db()) == (launch_home / "state.db").resolve()
    assert server._get_db().sessions.get("work-only") is None


def test_background_side_agent_holds_its_own_store_reference(launch_db_env, tmp_path):
    """The parent releases its store reference from ``AIAgent.close()``; a side agent sharing
    that object without its own reference had its store closed under a live background turn.
    ``prompt.background`` must open (and release) a separate reference on the same store."""
    profile_home = tmp_path / "profiles" / "work"
    profile_home.mkdir(parents=True)
    parent_db = open_persistence(profile_scope(home=profile_home), eager=True)

    with server._side_agent_session_db(parent_db) as side_db:
        assert side_db is not parent_db
        assert _store_file(side_db) == _store_file(parent_db)
        parent_db.close()  # parent closes mid-turn
        assert _open_store_count() == 1
        side_db.sessions.create(NewSession(session_id="bg_1", source="tui", model="m"))
    assert _open_store_count() == 0  # side agent's reference released on exit


def test_prompt_background_turn_survives_parent_close(launch_db_env, tmp_path, monkeypatch):
    """End to end through the RPC: the side agent's ``run_conversation`` keeps a live store after
    the parent agent released its own reference."""
    from unittest.mock import patch

    profile_home = tmp_path / "profiles" / "work"
    profile_home.mkdir(parents=True)
    parent_db = open_persistence(profile_scope(home=profile_home), eager=True)
    parent = type("Parent", (), {"model": "m", "provider": "p", "_fallback_chain": [], "_session_db": parent_db})()
    session = {"agent": parent, "session_key": "k", "profile_home": None}
    seen = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            seen["db"] = kwargs["session_db"]

        def run_conversation(self, **_kw):
            parent_db.close()  # parent closes / resets mid-turn
            # Still the one shared store, and open: the side agent's own reference kept it alive
            # (no #94736 emergency reopen of a closed store).
            seen["still_shared"] = seen["db"] is not parent_db and _open_store_count() == 1
            seen["db"].sessions.create(NewSession(session_id="bg_1", source="tui", model="m"))
            return {"final_response": "ok"}

    class InlineThread:
        def __init__(self, target=None, **_kw):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(server, "_load_cfg", lambda: {"max_turns": 25})
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda *_a, **_kw: ["file"])
    monkeypatch.setattr(server, "_load_reasoning_config", lambda *_a, **_kw: None)
    with patch("tui_gateway.server.threading.Thread", InlineThread), \
            patch("run_agent.AIAgent", FakeAgent), \
            patch("tui_gateway.server._sess", return_value=(session, None)), \
            patch("tui_gateway.server._set_session_context", return_value=None), \
            patch("tui_gateway.server._clear_session_context"), \
            patch("tui_gateway.server._session_cwd", return_value=str(tmp_path)), \
            patch("tui_gateway.server._emit"):
        server._methods["prompt.background"]("rid", {"text": "hi", "session_id": "ui1"})

    # Every handle on one profile shares ONE store; the side agent's own reference is what kept it open.
    assert _store_file(seen["db"]) == _store_file(parent_db)
    assert seen["still_shared"] is True
    assert _open_store_count() == 0


def test_notification_owner_gate_resolves_rotated_key_in_the_session_profile_store(launch_db_env, tmp_path):
    """A compression-rotated NAMED-PROFILE session must still claim events keyed by its compressed
    parent: the lineage lives in ``profiles/<x>/state.db``, which the launch handle cannot see, so
    the fail-closed owner gate silently dropped every post-compression notification."""
    profile_home = tmp_path / "profiles" / "work"
    profile_home.mkdir(parents=True)
    with open_persistence(profile_scope(home=profile_home)) as db:
        db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
        db.messages.append("parent", NewMessage(role="user", content="hello"))
        db.sessions.end("parent", "compression")
        db.sessions.create(NewSession(session_id="child", source="tui", model="m", parent_session_id="parent"))
        db.messages.append("child", NewMessage(role="user", content="later"))

    session = {"profile_home": str(profile_home), "session_key": "child", "agent": None}
    evt = {"type": "async_delegation", "session_key": "parent"}

    assert server._session_owns_notification_event("ui1", session, evt) is True
    assert server._get_db().sessions.get("parent") is None  # never looked up through the launch store


def test_restored_delegation_requires_a_live_notification_consumer():
    """Regression for #138343: a persisted completion cannot wake a detached runtime."""
    session = {"session_key": "chat", "transport": None}
    event = {"type": "async_delegation", "session_key": "chat", "restored": True, "startup_replay": True}

    assert server._session_owns_notification_event("ui1", session, event) is False

    session["transport"] = object()
    assert server._session_owns_notification_event("ui1", session, event) is True


def test_foreign_profile_poller_requeues_event_owned_through_another_profiles_lineage(launch_db_env, tmp_path):
    """Two profiles share one completion queue. Profile B's poller dequeues an event keyed on profile
    A's compressed parent: B cannot resolve A's lineage in its own store, so both of B's ownership
    checks were false and ``_notif_handle_event`` dropped the event. B must recognise A's live
    continuation as the owner and hand the event back."""
    import threading
    from terminal_backends.process_registry import process_registry

    a_home, b_home = tmp_path / "profiles" / "a", tmp_path / "profiles" / "b"
    a_home.mkdir(parents=True)
    b_home.mkdir(parents=True)
    with open_persistence(profile_scope(home=a_home)) as db:
        db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
        db.sessions.end("parent", "compression")
        db.sessions.create(NewSession(session_id="child", source="tui", model="m", parent_session_id="parent"))

    def _sess(home, key):
        return {"profile_home": str(home), "session_key": key, "agent": None,
                "history_lock": threading.RLock(), "running": False}
    sess_a, sess_b = _sess(a_home, "child"), _sess(b_home, "other")
    evt = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d1", "results": []}
    queue = process_registry.completion_queue
    while not queue.empty():
        queue.get_nowait()
    with server._sessions_lock:
        saved = dict(server._sessions)
        server._sessions.clear()
        server._sessions.update({"uiA": sess_a, "uiB": sess_b})
    try:
        assert server._notif_handle_event("uiB", sess_b, dict(evt), set(), process_registry, lambda e: "t", None) is True
        assert queue.qsize() == 1  # requeued for A, not dropped
        assert server._notification_event_belongs_elsewhere("uiA", sess_a, queue.get_nowait()) is False
    finally:
        with server._sessions_lock:
            server._sessions.clear()
            server._sessions.update(saved)


class _FlakyLineageStore:
    """Fails the real lineage SQL read (``database is locked``) while ``failing``; counts the failures it raised.
    ``only_home`` limits the failure to that profile's store (the other stores keep reading)."""

    def __init__(self, monkeypatch, only_home=None):
        import sqlite3
        from persistence.sqlite.conversation import lineage

        real = lineage.resolve_resume_session_id
        self.failing, self.failures = False, 0

        def _resolve(holder, session_id, *, strict=False):
            if self.failing and (only_home is None or holder.db_path.parent.resolve() == only_home.resolve()):
                self.failures += 1
                raise sqlite3.OperationalError("database is locked")
            return real(holder, session_id, strict=strict)
        monkeypatch.setattr(lineage, "resolve_resume_session_id", _resolve)


def _compressed_profile(tmp_path):
    """A named profile whose ``parent`` session was compressed into the live tip ``child``."""
    home = tmp_path / "profiles" / "work"
    home.mkdir(parents=True)
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
        db.messages.append("parent", NewMessage(role="user", content="hello"))
        db.sessions.end("parent", "compression")
        db.sessions.create(NewSession(session_id="child", source="tui", model="m", parent_session_id="parent"))
    return home


def _live_tab(home, key):
    import threading
    return {"profile_home": str(home), "session_key": key, "agent": None,
            "history_lock": threading.RLock(), "running": False}


@pytest.fixture()
def notif_poller_env(launch_db_env, monkeypatch):
    """Isolated tab registry, drained completion queue and recorded status rows for ``_notif_handle_event``."""
    from terminal_backends.process_registry import process_registry
    queue = process_registry.completion_queue
    while not queue.empty():
        queue.get_nowait()
    status_rows = []
    monkeypatch.setattr(server, "_emit", lambda event, sid, payload=None: status_rows.append((event, sid)))
    with server._sessions_lock:
        saved = dict(server._sessions)
        server._sessions.clear()
    try:
        yield process_registry, status_rows
    finally:
        while not queue.empty():
            queue.get_nowait()
        with server._sessions_lock:
            server._sessions.clear()
            server._sessions.update(saved)


def _route(registry, sid, session, evt):
    """One poller dequeue of ``evt`` by tab ``sid``; returns the results it accepted for this tab's turn."""
    accepted = []
    assert server._notif_handle_event(sid, session, evt, set(), registry, lambda e: "result", None, accepted) is True
    return accepted


def test_unreadable_lineage_never_hands_the_tips_result_to_the_stale_parent_tab(
        notif_poller_env, tmp_path, monkeypatch):
    """A stale parent tab and its live compression tip share a profile. While the profile store cannot be
    read, an event keyed on the parent must go back to the queue, not to the parent tab (main read the
    failure as "no continuation" and the parent tab claimed it for good); once the store reads again the
    tip takes it, once."""
    registry, status_rows = notif_poller_env
    home = _compressed_profile(tmp_path)
    stale_parent, tip = _live_tab(home, "parent"), _live_tab(home, "child")
    with server._sessions_lock:
        server._sessions.update({"uiParent": stale_parent, "uiTip": tip})
    store = _FlakyLineageStore(monkeypatch)
    evt = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d1", "results": []}

    store.failing = True
    assert _route(registry, "uiParent", stale_parent, dict(evt)) == []
    assert server._session_owns_notification_event("uiParent", stale_parent, evt) is False
    assert store.failures >= 1  # the lineage read really failed
    assert registry.completion_queue.qsize() == 1  # handed back, not consumed
    assert status_rows == []

    store.failing = False
    requeued = registry.completion_queue.get_nowait()
    assert server._notification_event_belongs_elsewhere("uiParent", stale_parent, requeued) is True
    assert [e["delegation_id"] for e, _text in _route(registry, "uiTip", tip, requeued)] == ["d1"]
    assert status_rows == [("status.update", "uiTip")]
    assert registry.completion_queue.empty()


def test_sole_live_tab_still_claims_its_own_key_while_lineage_is_unreadable(notif_poller_env, tmp_path, monkeypatch):
    """With no other live tab on its profile, a tab whose key is the event's key keeps delivering while the
    store is unreadable: failing closed must not stall single-tab users. A tab on another profile is not a
    sibling (lineage never crosses stores)."""
    registry, status_rows = notif_poller_env
    home = _compressed_profile(tmp_path)
    other_home = tmp_path / "profiles" / "other"
    other_home.mkdir()
    sole = _live_tab(home, "parent")
    with server._sessions_lock:
        server._sessions.update({"uiSole": sole, "uiOther": _live_tab(other_home, "unrelated")})
    store = _FlakyLineageStore(monkeypatch)
    store.failing = True
    evt = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d2", "results": []}

    assert server._session_owns_notification_event("uiSole", sole, evt) is True
    assert [e["delegation_id"] for e, _text in _route(registry, "uiSole", sole, dict(evt))] == ["d2"]
    assert status_rows == [("status.update", "uiSole")]
    assert registry.completion_queue.empty()


def test_profile_db_open_failure_never_hands_the_tips_result_to_the_stale_parent_tab(
        notif_poller_env, tmp_path, monkeypatch):
    """A real profile-DB OPEN failure (``_WORKDIR_DB_OPEN_FAILED``) must fail closed just like a resolve-time
    SQLite error: ``_session_db`` turns open failures into ``None``, which previously made ``_notif_resolve_event_key``
    treat an unreadable profile store as 'no continuation' and hand the tip's event to the stale parent tab."""
    import sqlite3
    import persistence_assembly

    registry, status_rows = notif_poller_env
    home = _compressed_profile(tmp_path)
    stale_parent, tip = _live_tab(home, "parent"), _live_tab(home, "child")
    with server._sessions_lock:
        server._sessions.update({"uiParent": stale_parent, "uiTip": tip})
    evt = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d_open_fail", "results": []}

    real_open = persistence_assembly.open_persistence
    open_fails = [0]
    failing = [True]

    def _flaky_open(*args, **kwargs):
        if failing[0]:
            open_fails[0] += 1
            raise sqlite3.OperationalError("unable to open database file")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(persistence_assembly, "open_persistence", _flaky_open)

    assert _route(registry, "uiParent", stale_parent, dict(evt)) == []
    assert server._session_owns_notification_event("uiParent", stale_parent, evt) is False
    assert open_fails[0] >= 1  # the profile DB open really failed
    assert registry.completion_queue.qsize() == 1
    assert status_rows == []

    # Recovery: once the profile DB opens again, the live tip claims and delivers once.
    failing[0] = False
    requeued = registry.completion_queue.get_nowait()
    assert server._notification_event_belongs_elsewhere("uiParent", stale_parent, requeued) is True
    assert [e["delegation_id"] for e, _text in _route(registry, "uiTip", tip, requeued)] == ["d_open_fail"]
    assert status_rows == [("status.update", "uiTip")]
    assert registry.completion_queue.empty()


def test_intentional_no_store_delivers_and_registry_error_fails_closed(notif_poller_env, tmp_path, monkeypatch):
    """Intentional no-store contexts (``_db_error is None``) still deliver without stalling; a registry read
    error in ``_notif_live_profile_sibling`` fails closed so a stale tab cannot skip the store check."""
    import sqlite3
    import persistence_assembly

    registry, _status_rows = notif_poller_env
    t1 = {"session_key": "parent", "agent": None, "history_lock": _live_tab(tmp_path, "parent")["history_lock"], "running": False}
    t2 = {"session_key": "other", "agent": None, "history_lock": _live_tab(tmp_path, "other")["history_lock"], "running": False}
    with server._sessions_lock:
        server._sessions.update({"ui1": t1, "ui2": t2})
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_db_error", None)
    evt = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d_nostore", "results": []}
    assert server._session_owns_notification_event("ui1", t1, evt) is True
    assert [e["delegation_id"] for e, _text in _route(registry, "ui1", t1, dict(evt))] == ["d_nostore"]

    # 2. Registry error in _notif_live_profile_sibling while profile DB open fails -> fail closed:
    home = _compressed_profile(tmp_path)
    stale_parent = _live_tab(home, "parent")
    monkeypatch.setattr(server, "_notif_locked_sessions", lambda _fn, default: default)
    monkeypatch.setattr(persistence_assembly, "open_persistence",
                        lambda *a, **k: (_ for _ in ()).throw(sqlite3.OperationalError("unable to open")))
    evt_reg = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d_regerr", "results": []}
    assert server._notif_live_profile_sibling(stale_parent) is True
    assert server._session_owns_notification_event("uiParent", stale_parent, evt_reg) is False


def test_real_sqlite_exclusive_lock_and_symlinked_sibling_and_single_read(notif_poller_env, tmp_path, monkeypatch):
    """Covers three real boundaries:
    1. A real SQLite ``BEGIN EXCLUSIVE`` lock on a DELETE-mode store fails below ``resolve_resume_session_id``
       (``strict=True`` propagates it instead of returning the raw parent key).
    2. A symlinked profile home resolves to the same store in ``_notif_live_profile_sibling``.
    3. ``_notif_handle_event`` resolves lineage once per routing attempt so a transient failure between the
       belongs-elsewhere check and the ownership check cannot park or drop the rightful owner's event."""
    import sqlite3
    from persistence.sqlite.conversation import lineage as sqlite_lineage

    registry, status_rows = notif_poller_env
    home = _compressed_profile(tmp_path)
    alias = tmp_path / "profiles" / "work-alias"
    alias.symlink_to(home)

    stale_parent, tip = _live_tab(home, "parent"), _live_tab(alias, "child")
    with server._sessions_lock:
        server._sessions.update({"uiParent": stale_parent, "uiTip": tip})
    assert server._notif_live_profile_sibling(stale_parent) is True

    # 1. Real DELETE-mode SQLite exclusive lock (no mocking of resolve_resume_session_id):
    db_path = home / "state.db"
    locker = sqlite3.connect(str(db_path), timeout=0.05, isolation_level=None)
    try:
        locker.execute("PRAGMA journal_mode=DELETE")
        locker.execute("BEGIN EXCLUSIVE")
        evt = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d_sqllock", "results": []}
        assert _route(registry, "uiParent", stale_parent, dict(evt)) == []
        assert server._session_owns_notification_event("uiParent", stale_parent, evt) is False
        assert registry.completion_queue.qsize() == 1
        assert status_rows == []
    finally:
        locker.execute("ROLLBACK")
        locker.close()

    requeued = registry.completion_queue.get_nowait()
    assert [e["delegation_id"] for e, _text in _route(registry, "uiTip", tip, requeued)] == ["d_sqllock"]
    assert status_rows == [("status.update", "uiTip")]

    # 3. Single lineage read per routing attempt: fail on any 2nd call to resolve_resume_session_id:
    real_resolve = sqlite_lineage.resolve_resume_session_id
    calls = [0]

    def _fail_second(holder, session_id, *, strict=False):
        calls[0] += 1
        if calls[0] >= 2:
            raise sqlite3.OperationalError("database is locked")
        return real_resolve(holder, session_id, strict=strict)

    monkeypatch.setattr(sqlite_lineage, "resolve_resume_session_id", _fail_second)
    evt2 = {"type": "async_delegation", "session_key": "parent", "delegation_id": "d_once", "results": []}
    assert [e["delegation_id"] for e, _text in _route(registry, "uiTip", tip, evt2)] == ["d_once"]
    assert calls[0] == 1


def _delegation(delegation_id, key):
    return {"type": "async_delegation", "session_key": key, "delegation_id": delegation_id, "results": []}


@pytest.fixture()
def poller_pass(notif_poller_env, monkeypatch):
    """Drive the REAL ``_notification_poller_scoped_loop`` for one pass (then its shutdown drain) on a fake
    completion queue, isolating the park; returns ``(run, queue, turns, offers)``. ``turns`` records each agent
    turn the pass dispatched as ``(sid, [delegation ids])``; ``offers`` the offers handed back to the ledger."""
    import collections
    import queue as queue_mod
    import threading
    from types import SimpleNamespace
    from agent.completion_notices import awaiting
    from tui_gateway import notification_park

    registry = SimpleNamespace(completion_queue=queue_mod.Queue(), is_completion_consumed=lambda _sid: False,
                               restore_completions=lambda: 0)
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
    monkeypatch.setattr(notification_park, "_parked", [])
    monkeypatch.setattr("agent.subagents.background._held_copies", collections.Counter())
    monkeypatch.setattr("agent.subagents.background.maybe_sweep_orphaned_completions", lambda q: 0)
    for name in ("_maybe_fire_tui_loop_tick", "_maybe_fire_tui_heartbeat_tick", "_notif_poll_kanban"):
        monkeypatch.setattr(server, name, lambda *a, **k: None)
    offers, turns = [], []
    monkeypatch.setattr("agent.subagents.background.return_completion_offer", offers.append)
    monkeypatch.setattr(server, "_notif_dispatch_completions", lambda sid, _s, notes, _r, _d: notes and turns.append(
        (sid, [evt["delegation_id"] for evt, _text in notes])))

    def run(sid, session, fmt=lambda _evt: "result"):
        stop = threading.Event()
        real_release = awaiting.release

        def _release_then_stop(events):
            real_release(events)
            stop.set()
        monkeypatch.setattr(awaiting, "release", _release_then_stop)
        monkeypatch.setattr("agent.completion_notices.rendering.format_process_notification", fmt)
        server._notification_poller_scoped_loop(stop, sid, session)
    return run, registry.completion_queue, turns, offers


def test_parked_result_on_a_healthy_store_never_reaches_the_stale_parent_tab(poller_pass, tmp_path):
    """Blocker 1: a result parked while no owner was live, keyed on a compressed parent. With the store readable
    and the live tip open, the stale parent tab's raw key must not claim it (the park claim and the post-turn /
    queued-prompt drains share ``_session_owns_notification_event``), nor its poller deliver it; the tip's does,
    once."""
    from tui_gateway import notification_park

    run, queue, turns, _offers = poller_pass
    home = _compressed_profile(tmp_path)
    stale_parent, tip = _live_tab(home, "parent"), _live_tab(home, "child")
    evt = _delegation("d_parked", "parent")
    assert notification_park.park(evt) is True
    with server._sessions_lock:
        server._sessions.update({"uiParent": stale_parent, "uiTip": tip})

    assert server._session_owns_notification_event("uiParent", stale_parent, evt) is False
    run("uiParent", stale_parent)
    assert turns == [] and notification_park.parked() == [evt] and queue.empty()

    run("uiTip", tip)
    assert turns == [("uiTip", ["d_parked"])]
    assert notification_park.parked() == [] and queue.empty()


def test_parked_routing_error_hands_back_the_ready_results(poller_pass, tmp_path):
    """Blocker 2(a): the parked claim and the ready snapshot are one routing pass. Routing the parked event raises:
    the already-dequeued ready result goes back to the queue (and is delivered by the drain), it is not lost; the
    raiser's offer returns to the ledger."""
    from tui_gateway import notification_park

    run, queue, turns, offers = poller_pass
    owner = _live_tab(tmp_path, "owner")
    with server._sessions_lock:
        server._sessions.update({"uiOwner": owner})
    bad, ready = _delegation("p_bad", "owner"), _delegation("r_ready", "owner")
    assert notification_park.park(bad) is True
    queue.put(ready)

    def _fmt(evt):
        if evt["delegation_id"] == "p_bad":
            raise RuntimeError("unformattable")
        return "result"
    run("uiOwner", owner, fmt=_fmt)
    assert [o["delegation_id"] for o in offers] == ["p_bad"]
    assert turns == [("uiOwner", ["r_ready"])]  # handed back, then delivered by the shutdown drain
    assert queue.empty()


def test_parked_and_ready_results_for_one_owner_share_one_turn(poller_pass, tmp_path):
    """Blocker 2(b): healthy parked + ready results for one owner are ONE agent turn, not two."""
    from tui_gateway import notification_park

    run, queue, turns, _offers = poller_pass
    owner = _live_tab(tmp_path, "owner")
    with server._sessions_lock:
        server._sessions.update({"uiOwner": owner})
    assert notification_park.park(_delegation("p_ok", "owner")) is True
    queue.put(_delegation("r_ok", "owner"))
    run("uiOwner", owner)
    assert turns == [("uiOwner", ["p_ok", "r_ok"])]


@pytest.mark.parametrize("dequeuer", ["tip", "foreign_profile"])
def test_failed_lineage_read_requeues_the_tips_result_instead_of_parking_or_dropping_it(
        notif_poller_env, tmp_path, monkeypatch, dequeuer):
    """Blocker 3: the stale parent tab is closed; the live tip (or a tab on another profile, whose own store reads
    fine) dequeues the parent-keyed result while the tip's store cannot be read, with the park full. Unknown
    lineage is not "unowned": the result goes back to the queue (not parked, not dropped, offer untouched) and the
    tip delivers it once the store reads again."""
    from tui_gateway import notification_park

    registry, status_rows = notif_poller_env
    home = _compressed_profile(tmp_path)
    other_home = tmp_path / "profiles" / "other"
    other_home.mkdir()
    with open_persistence(profile_scope(home=other_home)) as db:
        db.sessions.create(NewSession(session_id="foreign", source="tui", model="m"))
    tip, foreign = _live_tab(home, "child"), _live_tab(other_home, "foreign")
    tabs = {"uiTip": tip} if dequeuer == "tip" else {"uiTip": tip, "uiForeign": foreign}
    with server._sessions_lock:
        server._sessions.update(tabs)
    monkeypatch.setattr(notification_park, "_parked", [])
    monkeypatch.setattr(notification_park, "MAX_PARKED", 0)  # full: an unowned result would be dropped
    offers = []
    monkeypatch.setattr("agent.subagents.background.return_completion_offer", offers.append)
    store = _FlakyLineageStore(monkeypatch, only_home=home)
    evt = _delegation("d_tip", "parent")
    sid, session = ("uiTip", tip) if dequeuer == "tip" else ("uiForeign", foreign)

    store.failing = True
    assert _route(registry, sid, session, dict(evt)) == []
    assert store.failures >= 1
    assert registry.completion_queue.qsize() == 1 and offers == [] and notification_park.parked() == []
    assert server._session_owns_notification_event("uiTip", tip, evt) is False  # unknown lineage is not ownership

    store.failing = False
    requeued = registry.completion_queue.get_nowait()
    assert [e["delegation_id"] for e, _text in _route(registry, "uiTip", tip, requeued)] == ["d_tip"]
    assert status_rows == [("status.update", "uiTip")]
    assert registry.completion_queue.empty()


def test_unrelated_chats_keep_delivering_during_a_read_failure_only_on_verified_distinct_roots(
        notif_poller_env, tmp_path, monkeypatch):
    """Blocker 4: two unrelated chats share a profile. Once a healthy read verified both roots, the exact-key
    owner keeps delivering while the store cannot be read. A live sibling with an unverified root (a new tab), or
    one sharing the root (the stale parent of a live tip), still defers."""
    registry, status_rows = notif_poller_env
    home = _compressed_profile(tmp_path)
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.create(NewSession(session_id="other", source="tui", model="m"))
    unrelated, tip = _live_tab(home, "other"), _live_tab(home, "child")
    with server._sessions_lock:
        server._sessions.update({"uiOther": unrelated, "uiTip": tip})
    store = _FlakyLineageStore(monkeypatch, only_home=home)
    # A healthy routing pass reads the store (two tabs: no sole-tab shortcut) and verifies both roots.
    assert [e["delegation_id"] for e, _t in _route(registry, "uiOther", unrelated, _delegation("d0", "other"))] \
        == ["d0"]

    store.failing = True
    assert [e["delegation_id"] for e, _t in _route(registry, "uiOther", unrelated, _delegation("d1", "other"))] \
        == ["d1"]
    assert store.failures >= 1 and registry.completion_queue.empty()

    fresh = _live_tab(home, "fresh")  # opened during the outage: its root was never read
    with server._sessions_lock:
        server._sessions["uiFresh"] = fresh
    assert _route(registry, "uiOther", unrelated, _delegation("d2", "other")) == []
    assert registry.completion_queue.qsize() == 1
    with server._sessions_lock:
        del server._sessions["uiFresh"]
    registry.completion_queue.get_nowait()

    store.failing = False
    stale_parent = _live_tab(home, "parent")  # the tip's compressed parent: one root
    with server._sessions_lock:
        server._sessions["uiParent"] = stale_parent
    assert [e["delegation_id"] for e, _t in _route(registry, "uiOther", unrelated, _delegation("d3", "other"))] \
        == ["d3"]  # healthy read: verifies the new tab's root too
    store.failing = True
    assert _route(registry, "uiParent", stale_parent, _delegation("d4", "parent")) == []
    assert registry.completion_queue.qsize() == 1
    assert [e["delegation_id"] for e, _t in _route(registry, "uiOther", unrelated, _delegation("d5", "other"))] \
        == ["d5"]
    assert status_rows == [("status.update", "uiOther")] * 4


def test_long_chain_tip_and_stale_parent_never_pass_as_unrelated_during_a_read_failure(
        notif_poller_env, tmp_path, monkeypatch):
    """A 101-session compression chain ``s0 -> ... -> s100``: ``conversation_root`` climbs at most 100 parent rows,
    so the live tip ``s100`` stops at ``s1`` while its stale parent ``s99`` reaches ``s0``. Two different walk ends
    are not two conversations: after a healthy read, a lineage failure (patched read or a real SQLite exclusive
    lock) must requeue ``s99``'s results rather than hand them to the stale ``s99`` tab, and the tip delivers each
    once when the store reads again."""
    import sqlite3
    from persistence.core.identity import SessionId

    registry, status_rows = notif_poller_env
    home = tmp_path / "profiles" / "work"
    home.mkdir(parents=True)
    ids = [SessionId(f"s{i}") for i in range(101)]
    with open_persistence(profile_scope(home=home)) as db:
        for parent, sid in zip([None, *ids], ids):
            db.sessions.create(NewSession(session_id=sid, source="tui", model="m", parent_session_id=parent))
            db.messages.append(sid, NewMessage(role="user", content=sid))
            if sid != "s100":
                db.sessions.end(sid, "compression")
    stale_parent, tip = _live_tab(home, "s99"), _live_tab(home, "s100")
    with server._sessions_lock:
        server._sessions.update({"uiParent": stale_parent, "uiTip": tip})
    store = _FlakyLineageStore(monkeypatch, only_home=home)
    assert [e["delegation_id"] for e, _t in _route(registry, "uiTip", tip, _delegation("d0", "s99"))] == ["d0"]

    store.failing = True
    assert _route(registry, "uiParent", stale_parent, _delegation("d1", "s99")) == []
    assert store.failures >= 1
    store.failing = False
    locker = sqlite3.connect(str(home / "state.db"), timeout=0.05, isolation_level=None)
    try:
        locker.execute("PRAGMA journal_mode=DELETE")
        locker.execute("BEGIN EXCLUSIVE")
        assert _route(registry, "uiParent", stale_parent, _delegation("d2", "s99")) == []
    finally:
        locker.execute("ROLLBACK")
        locker.close()
    assert registry.completion_queue.qsize() == 2

    delivered = []
    for _ in range(2):
        requeued = registry.completion_queue.get_nowait()
        assert server._notification_event_belongs_elsewhere("uiParent", stale_parent, requeued) is True
        delivered += [e["delegation_id"] for e, _t in _route(registry, "uiTip", tip, requeued)]
    assert sorted(delivered) == ["d1", "d2"] and registry.completion_queue.empty()
    assert status_rows == [("status.update", "uiTip")] * 3
