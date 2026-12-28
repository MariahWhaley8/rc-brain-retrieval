import threading
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

import api

AUTH = {"X-API-Key": "test-retrieval-key"}
PASSAGE_KEYS = {
    "document_id",
    "title",
    "category",
    "topic",
    "source",
    "source_url",
    "source_date",
    "is_authoritative",
    "chunk_text",
    "relevance_score",
}


@pytest.fixture(autouse=True)
def reset_state():
    def clear():
        with api._state_lock:
            api._reindex_state.update(
                {
                    "state": "idle",
                    "force": False,
                    "trigger": None,
                    "started_at": None,
                    "finished_at": None,
                    "stats": None,
                    "error": None,
                }
            )

    clear()
    api._search_ready = True
    yield
    clear()
    api._search_ready = True


@pytest.fixture
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def test_weekly_trigger_is_monday_1900_chicago():
    now = datetime(2026, 10, 23, 20, 0, tzinfo=ZoneInfo("America/Chicago"))
    nxt = api.weekly_reindex_trigger().get_next_fire_time(None, now)
    local = nxt.astimezone(ZoneInfo("America/Chicago"))
    assert local.weekday() == 0
    assert local.hour == 19
    assert local.minute == 0
    assert local.date().isoformat() == "2026-10-26"


def test_reindex_requires_the_same_api_key(client):
    assert client.post("/reindex", json={"force": False}).status_code == 401
    assert client.get("/reindex/status").status_code == 401
    denied = client.post("/reindex", headers={"X-API-Key": "wrong"})
    assert denied.status_code == 401


def test_manual_reindex_runs_and_reports_status(client, monkeypatch):
    calls = []

    def fake_index(force_reindex=False):
        calls.append(force_reindex)
        return {"ok": True, "errors": 0, "indexed": 3, "skipped": 9, "deleted": 1, "fetched": 12}

    monkeypatch.setattr(api, "index_documents", fake_index)
    started = client.post("/reindex", headers=AUTH, json={"force": False})
    assert started.status_code == 202
    body = started.json()
    assert body["status"] == "succeeded"
    assert body["force"] is False
    assert body["stats"]["indexed"] == 3
    assert "Monday" in body["schedule"]
    assert calls == [False]

    forced = client.post("/reindex", headers=AUTH, json={"force": True})
    assert forced.status_code == 202
    assert forced.json()["force"] is True
    assert calls == [False, True]


def test_reindex_accepts_an_empty_body(client, monkeypatch):
    monkeypatch.setattr(
        api,
        "index_documents",
        lambda force_reindex=False: {"ok": True, "errors": 0},
    )
    response = client.post("/reindex", headers=AUTH)
    assert response.status_code == 202
    assert response.json()["force"] is False


def test_reindex_reports_partial_and_fatal_failures(client, monkeypatch):
    monkeypatch.setattr(
        api,
        "index_documents",
        lambda force_reindex=False: {
            "ok": True,
            "errors": 2,
            "error_details": [{"document_id": "x", "title": "X", "error": "voyage 429"}],
        },
    )
    partial = client.post("/reindex", headers=AUTH).json()
    assert partial["status"] == "completed_with_errors"
    assert partial["stats"]["errors"] == 2

    def explode(force_reindex=False):
        raise RuntimeError("catalog walk dropped")

    monkeypatch.setattr(api, "index_documents", explode)
    failed = client.post("/reindex", headers=AUTH)
    assert failed.status_code == 202
    assert failed.json()["status"] == "failed"
    assert "catalog walk dropped" in failed.json()["error"]


def test_reindex_conflict_while_running(client):
    with api._state_lock:
        api._reindex_state["state"] = "running"
    response = client.post("/reindex", headers=AUTH, json={"force": False})
    assert response.status_code == 409
    assert response.json()["status"] == "already_running"


def test_background_reindex_returns_before_the_job_finishes(client, monkeypatch):
    monkeypatch.setenv("REINDEX_INLINE", "false")
    started = threading.Event()
    release = threading.Event()

    def fake_index(force_reindex=False):
        started.set()
        assert release.wait(2)
        return {"ok": True, "errors": 0, "indexed": 1}

    monkeypatch.setattr(api, "index_documents", fake_index)
    response = client.post("/reindex", headers=AUTH, json={})
    assert response.status_code == 202
    assert response.json()["status"] == "started"
    assert started.wait(2)
    release.set()
    for _ in range(50):
        status = client.get("/reindex/status", headers=AUTH).json()
        if status["state"] == "succeeded":
            break
    else:
        raise AssertionError(status)
    assert status["stats"]["indexed"] == 1


def test_status_when_idle_includes_the_schedule(client, monkeypatch):
    monkeypatch.setattr(api, "read_reindex_state", lambda connect=None: (None, None))
    response = client.get("/reindex/status", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "idle"
    assert body["schedule"] == "Mondays at 19:00 America/Chicago"
    assert body["last_status"] is None


def _row(doc_id, title, text, chunk_index=0, category="hr", topic="benefits", score=0.2):
    return (
        doc_id,
        title,
        category,
        topic,
        "Drive",
        "https://example.com/handbook",
        "2026-06-01",
        True,
        text,
        chunk_index,
        score,
    )


class RecordingDB:
    """Fake connection. Keyword and vector queries can return different rows."""

    def __init__(self, rows_for):
        self.rows_for = rows_for
        self.statements = []
        self.params = []
        self.rerank_inputs = []

    def install(self, monkeypatch):
        db = self

        class Embed:
            embeddings = [[0.1, 0.2, 0.3]]

        class Cur:
            def execute(self, sql, params=None):
                db.statements.append(sql)
                db.params.append(params)

            def fetchall(self):
                sql = db.statements[-1]
                params = db.params[-1]
                if "dominant_document_chunks" in sql:
                    explicit = db.rows_for("dominant")
                    if explicit:
                        return explicit
                    doc_id = params[0] if params else None
                    found = []
                    seen = set()
                    kinds = ["vector", "keyword"]
                    if any("neighbor_chunks" in statement for statement in db.statements):
                        kinds.append("neighbor")
                    for kind in kinds:
                        for row in db.rows_for(kind) or []:
                            key = (row[0], row[9], row[8])
                            if row[0] == doc_id and key not in seen:
                                seen.add(key)
                                found.append(row)
                    found.sort(
                        key=lambda row: (
                            row[9] is None,
                            row[9] if row[9] is not None else 0,
                        )
                    )
                    return found
                if "neighbor_chunks" in sql:
                    return db.rows_for("neighbor")
                if "search_tsv" in sql:
                    return db.rows_for("keyword")
                return db.rows_for("vector")

        class Conn:
            def cursor(self):
                return Cur()

            def close(self):
                return None

            def commit(self):
                return None

            def rollback(self):
                return None

        @contextmanager
        def fake_db():
            yield Conn()

        def fake_rerank(query, docs, model, top_k):
            db.rerank_inputs = list(docs)

            class Result:
                pass

            result = Result()
            items = []
            for index in range(min(top_k, len(docs))):
                item = Result()
                item.index = index
                item.relevance_score = 1 - (index * 0.01)
                items.append(item)
            result.results = items
            return result

        monkeypatch.setattr(api.vo, "embed", lambda *args, **kwargs: Embed())
        monkeypatch.setattr(api.vo, "rerank", fake_rerank)
        monkeypatch.setattr(api, "get_db", fake_db)
        return db


def test_retrieve_response_shape_is_unchanged(client, monkeypatch):
    handbook = _row("doc-1", "Employee handbook", "PTO accrues each pay period.", score=0.2)
    db = RecordingDB(lambda kind: [handbook]).install(monkeypatch)

    denied = client.post("/retrieve", json={"question": "How does PTO work?"})
    assert denied.status_code == 401

    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "How does PTO work?", "category": "hr"},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"question", "passages"}
    assert body["question"] == "How does PTO work?"
    assert len(body["passages"]) == 1
    passage = body["passages"][0]
    assert set(passage) == PASSAGE_KEYS
    assert passage["document_id"] == "doc-1"
    assert passage["title"] == "Employee handbook"
    assert passage["category"] == "hr"
    assert passage["topic"] == "benefits"
    assert passage["source"] == "Drive"
    assert passage["source_url"] == "https://example.com/handbook"
    assert passage["source_date"] == "2026-06-01"
    assert passage["is_authoritative"] is True
    assert passage["chunk_text"] == "PTO accrues each pay period."
    assert passage["relevance_score"] == 1
    sqls = [" ".join(sql.split()) for sql in db.statements]
    vector_sql = next(sql for sql in sqls if "embedding <=>" in sql)
    assert "document_id, title, category, topic, source, source_url, source_date, is_authoritative, chunk_text" in vector_sql
    assert "category = %s" in vector_sql
    assert "NOT ILIKE ALL" in vector_sql
    assert "enable_indexscan = off" in " ".join(sqls)
    assert any("RC Brain Agent Evaluation Q&A" in str(params) for params in db.params)
    assert db.rerank_inputs == ["Title: Employee handbook\n\nPTO accrues each pay period."]
    vector_params = next(
        params
        for sql, params in zip(db.statements, db.params)
        if params and "embedding <=>" in sql
    )
    assert vector_params[-1] >= 80


def test_default_passage_count_is_eight(client, monkeypatch):
    rows = [
        _row(f"doc-{i}", f"Doc {i}", f"Passage {i}.", chunk_index=0)
        for i in range(12)
    ]
    RecordingDB(lambda kind: rows if kind == "vector" else []).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "How does PTO work?"},
    )
    assert response.status_code == 200
    assert [item["document_id"] for item in response.json()["passages"]] == [
        f"doc-{i}" for i in range(8)
    ]


def test_keyword_hits_survive_an_empty_vector_search(client, monkeypatch):
    hans = _row(
        "kickstarter-3",
        "EMS Kickstarter Part 3 of 9",
        "Hans walked through revenue examples for the model years.",
        topic="ems",
        category="transcripts",
    )

    def rows_for(kind):
        if kind == "keyword":
            return [hans]
        return []

    RecordingDB(rows_for).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "Hans revenue examples and model years"},
    )
    assert response.status_code == 200
    passages = response.json()["passages"]
    assert len(passages) == 1
    assert passages[0]["document_id"] == "kickstarter-3"
    assert passages[0]["chunk_text"].startswith("Hans walked")
    assert "Title:" not in passages[0]["chunk_text"]


def test_per_document_cap_keeps_other_sources(client, monkeypatch):
    # Thirteen chunks is past the short-document expansion limit, so the cap
    # still decides how many transcript passages share the list.
    rows = [
        _row(
            "transcript",
            f"Staffing Part {index + 1} of 13",
            f"Transcript passage {index} about staffing.",
            chunk_index=index,
        )
        for index in range(13)
    ]
    rows.extend(
        [
            _row("official", "EMS Top 10 Questions", "Minimum of two trucks.", chunk_index=0),
            _row("portal", "Waste lines of business", "Industrial, commercial, residential.", chunk_index=0),
        ]
    )
    RecordingDB(lambda kind: rows if kind == "vector" else []).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "minimum ambulances on a shift", "top_k": 4},
    )
    ids = [item["document_id"] for item in response.json()["passages"]]
    assert ids == ["transcript", "transcript", "official", "portal"]
    assert ids.count("transcript") == 2


def test_eval_answer_keys_are_excluded_even_if_the_database_returns_them(client, monkeypatch):
    rows = [
        _row(
            "eval-key",
            "RC Brain Agent Evaluation Q&A — question 10",
            "The answer key says $75k.",
            chunk_index=0,
        ),
        _row(
            "bread",
            "Bread Acquisition Strategy",
            "Working capital of seventy five thousand.",
            chunk_index=0,
        ),
    ]
    db = RecordingDB(lambda kind: rows if kind == "vector" else []).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={
            "question": "bread working capital",
            "exclude_titles": "draft notes",
            "exclude_categories": ["Archive"],
        },
    )
    ids = [item["document_id"] for item in response.json()["passages"]]
    assert ids == ["bread"]
    vector_sql = " ".join(next(sql for sql in db.statements if "embedding <=>" in sql).split())
    assert "NOT ILIKE ALL" in vector_sql
    assert "category <> ALL" in vector_sql
    flat = repr(db.params)
    assert "RC Brain Agent Evaluation Q&A" in flat
    assert "draft notes" in flat
    assert "Archive" in flat


def test_single_document_corpus_still_fills_the_requested_count(client, monkeypatch):
    rows = [
        _row("only", "Hans notes", f"Chunk {i} mentions Hans.", chunk_index=i)
        for i in range(6)
    ]
    RecordingDB(lambda kind: rows if kind == "vector" else []).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "Hans revenue examples", "top_k": 4},
    )
    passages = response.json()["passages"]
    # A short document that is the whole corpus is returned in full, in order.
    assert [item["chunk_text"] for item in passages] == [
        f"Chunk {i} mentions Hans." for i in range(6)
    ]
    assert {item["document_id"] for item in passages} == {"only"}


CHECKLIST = (
    "1. Inspect the vehicle before the shift starts. "
    "2. Check the tires, lights, and fuel. "
    "3. Confirm the route sheet matches the scanner. "
    "4. Record the odometer. "
    "5. Repeat this opening checklist every morning before the first stop."
)


def test_retrieve_collapses_drive_copies_and_backfills_unique_passages(client, monkeypatch):
    rows = []
    for index in range(1, 9):
        suffix = f" ({index})" if index < 8 else ""
        doc_id = "original" if suffix == "" else f"copy-{index}"
        title = f"Opening Checklist{suffix}"
        rows.append(_row(doc_id, title, CHECKLIST, chunk_index=4))
        rows.append(
            _row(
                doc_id,
                title,
                "After the checklist, fuel every truck before noon.",
                chunk_index=5,
            )
        )
    for index in range(10):
        rows.append(
            _row(
                f"memo-{index}",
                f"Memo {index}",
                f"Distinct memo {index} about a different topic.",
                chunk_index=0,
            )
        )

    def rows_for(kind):
        if kind == "vector":
            return rows
        return []

    RecordingDB(rows_for).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "opening checklist before the first stop", "top_k": 12},
    )
    assert response.status_code == 200
    passages = response.json()["passages"]
    texts = [item["chunk_text"] for item in passages]
    assert len(passages) == 12
    assert len(set(texts)) == 12
    assert texts.count(CHECKLIST) == 1
    checklist = [item for item in passages if item["title"].startswith("Opening Checklist")]
    assert len(checklist) == 2
    assert {item["document_id"] for item in checklist} == {"original"}


def test_expand_neighbors_includes_the_rest_of_a_split_list(client, monkeypatch):
    monkeypatch.setenv("EXPAND_DOMINANT_DOCUMENT", "false")
    middle = _row(
        "checklist",
        "Opening Checklist",
        "4. Delta 5. Echo 6. Foxtrot",
        chunk_index=2,
    )
    memos = [
        _row(f"memo-{index}", f"Memo {index}", f"Memo body {index}.", chunk_index=0)
        for index in range(10)
    ]
    neighbors = [
        _row("checklist", "Opening Checklist", "1. Alpha 2. Bravo 3. Charlie", chunk_index=1),
        _row("checklist", "Opening Checklist", "7. Golf 8. Hotel 9. India", chunk_index=3),
    ]

    def rows_for(kind):
        if kind == "vector":
            return [middle, *memos]
        if kind == "neighbor":
            return neighbors
        return []

    db = RecordingDB(rows_for).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "opening checklist numbered steps", "top_k": 8},
    )
    texts = [item["chunk_text"] for item in response.json()["passages"]]
    assert texts[:3] == [
        "1. Alpha 2. Bravo 3. Charlie",
        "4. Delta 5. Echo 6. Foxtrot",
        "7. Golf 8. Hotel 9. India",
    ]
    assert len(texts) == 8
    assert len(set(texts)) == 8
    assert any("neighbor_chunks" in sql for sql in db.statements)

    db = RecordingDB(rows_for).install(monkeypatch)
    off = client.post(
        "/retrieve",
        headers=AUTH,
        json={
            "question": "opening checklist numbered steps",
            "top_k": 8,
            "expand_neighbors": False,
        },
    )
    off_texts = [item["chunk_text"] for item in off.json()["passages"]]
    assert off_texts[0] == "4. Delta 5. Echo 6. Foxtrot"
    assert "1. Alpha 2. Bravo 3. Charlie" not in off_texts
    assert not any("neighbor_chunks" in sql for sql in db.statements)


def _passport_rows():
    phases = [
        "Phase 1. Ride along and learn the route.",
        "Phase 2. Drive with a trainer in the jump seat.",
        "Phase 3. Run the route with a check ride.",
        "Phase 4. Solo the route with a mentor on call.",
        "Phase 5. Graduate the new hire training passport.",
        "Appendix. Uniform, scanner, and truck checkout.",
        "Sign-off. Trainer and supervisor signatures.",
        "Notes. Weather delays do not skip a phase.",
        "Contacts. Dispatch and the training lead.",
    ]
    rows = [
        _row(
            "passport",
            "2025-05-06 P&D Masterclass GRADUAL TRAINING PASSPORT.pdf",
            text,
            chunk_index=index,
        )
        for index, text in enumerate(phases)
    ]
    rows.append(
        _row(
            "concept",
            "Seven phase onboarding graphic",
            "The concept graphic lists seven phases of onboarding.",
            chunk_index=0,
        )
    )
    for index in range(8):
        rows.append(
            _row(
                f"memo-{index}",
                f"Memo {index}",
                f"Unrelated memo {index} about a different topic.",
                chunk_index=0,
            )
        )
    return rows, phases


def test_dominant_short_document_returns_every_chunk_in_order(client, monkeypatch):
    rows, phases = _passport_rows()

    def rows_for(kind):
        if kind == "vector":
            return rows
        return []

    db = RecordingDB(rows_for).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={
            "question": "How many phases are in Slicker Trucking's New Hire Training Passport?",
            "top_k": 8,
        },
    )
    assert response.status_code == 200
    passages = response.json()["passages"]
    passport = [item for item in passages if item["document_id"] == "passport"]
    assert [item["chunk_text"] for item in passport] == phases
    assert "Phase 5. Graduate the new hire training passport." in [
        item["chunk_text"] for item in passages
    ]
    others = [item["document_id"] for item in passages if item["document_id"] != "passport"]
    assert others
    assert "concept" in others
    assert set(passages[0]) == PASSAGE_KEYS
    assert any("dominant_document_chunks" in sql for sql in db.statements)


def test_dominant_document_expansion_can_be_turned_off(client, monkeypatch):
    rows, phases = _passport_rows()

    def rows_for(kind):
        if kind == "vector":
            return rows
        return []

    monkeypatch.setenv("EXPAND_DOMINANT_DOCUMENT", "false")
    db = RecordingDB(rows_for).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={
            "question": "How many phases are in Slicker Trucking's New Hire Training Passport?",
            "top_k": 8,
            "expand_neighbors": False,
        },
    )
    passport = [
        item["chunk_text"]
        for item in response.json()["passages"]
        if item["document_id"] == "passport"
    ]
    assert passport == phases[:2]
    assert "Phase 5. Graduate the new hire training passport." not in passport
    assert not any("dominant_document_chunks" in sql for sql in db.statements)


def test_peak_planning_note_keeps_the_later_chunks(client, monkeypatch):
    chunks = [
        "Amy Byers said peak planning starts in early summer.",
        "The team locks the volume forecast before July.",
        "Staffing plans follow the forecast.",
        "Scanner counts are confirmed next.",
        "Early rental reservations are placed after the scanner count.",
    ]
    rows = [
        _row(
            "amy",
            "Amy Byers Peak Planning Timeline Key Facts",
            text,
            chunk_index=index,
        )
        for index, text in enumerate(chunks)
    ]
    rows.extend(
        _row(f"other-{index}", f"Other {index}", f"Other passage {index}.", chunk_index=0)
        for index in range(8)
    )

    def rows_for(kind):
        if kind == "vector":
            return rows
        return []

    RecordingDB(rows_for).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={
            "question": (
                "According to Amy Byers on the Peak Season 2026 webinar, "
                "when does her team typically start planning for peak?"
            ),
            "top_k": 8,
        },
    )
    amy = [
        item["chunk_text"]
        for item in response.json()["passages"]
        if item["document_id"] == "amy"
    ]
    assert amy == chunks
    assert "Early rental reservations are placed after the scanner count." in amy


def test_long_dominant_document_does_not_flood_the_list(client, monkeypatch):
    rows = [
        _row(
            "webinar",
            "Peak Season 2026 webinar transcript",
            f"Webinar paragraph {index} about peak season staffing.",
            chunk_index=index,
        )
        for index in range(20)
    ]
    rows.extend(
        _row(f"note-{index}", f"Note {index}", f"Note passage {index}.", chunk_index=0)
        for index in range(8)
    )

    def rows_for(kind):
        if kind == "vector":
            return rows
        return []

    RecordingDB(rows_for).install(monkeypatch)
    response = client.post(
        "/retrieve",
        headers=AUTH,
        json={"question": "peak season staffing", "top_k": 8, "expand_neighbors": False},
    )
    ids = [item["document_id"] for item in response.json()["passages"]]
    assert ids.count("webinar") == 2
    assert len(ids) == 8
    assert any(doc_id.startswith("note-") for doc_id in ids)


def test_duplicate_chunk_endpoint_is_report_only_until_apply(client, monkeypatch):
    class Cur:
        def __init__(self):
            self.statements = []
            self.rowcount = 2

        def execute(self, sql, params=None):
            self.statements.append(sql)

        def fetchall(self):
            sql = self.statements[-1]
            if "duplicate_identical" in sql:
                return [("doc-1", "Notes (1)", 0, 3, "alpha passage")]
            if "duplicate_cross_doc" in sql:
                return [(8, 8, "alpha passage", ["Notes", "Notes (1)"])]
            return []

    class Conn:
        def __init__(self):
            self.cur = Cur()
            self.committed = False
            self.rolled_back = False

        def cursor(self):
            return self.cur

        def commit(self):
            self.committed = True

        def rollback(self):
            self.rolled_back = True

        def close(self):
            return None

    holder = {}

    @contextmanager
    def fake_db():
        conn = Conn()
        holder["conn"] = conn
        yield conn

    monkeypatch.setattr(api, "get_db", fake_db)
    denied = client.get("/maintenance/duplicate-chunks")
    assert denied.status_code == 401

    report = client.get("/maintenance/duplicate-chunks", headers=AUTH)
    assert report.status_code == 200
    body = report.json()
    assert body["mode"] == "report"
    assert body["deleted"] == 0
    assert body["extra_identical_rows"] == 2
    assert body["cross_document_text_groups"] == 1
    assert holder["conn"].rolled_back is True
    assert holder["conn"].committed is False
    assert not any("duplicate_delete" in sql for sql in holder["conn"].cur.statements)

    empty = client.post("/maintenance/duplicate-chunks", headers=AUTH)
    assert empty.status_code == 200
    assert empty.json()["mode"] == "report"
    assert holder["conn"].committed is False

    applied = client.post(
        "/maintenance/duplicate-chunks",
        headers=AUTH,
        json={"apply": True},
    )
    assert applied.status_code == 200
    assert applied.json()["deleted"] == 2
    assert applied.json()["mode"] == "deleted"
    assert holder["conn"].committed is True
    assert any("duplicate_delete" in sql for sql in holder["conn"].cur.statements)


def test_health_shape(client, monkeypatch):
    class Cur:
        def execute(self, sql, params=None):
            self.sql = sql

        def fetchone(self):
            if "knowledge_chunks" in self.sql:
                return (8284,)
            return (1267,)

    class Conn:
        def cursor(self):
            return Cur()

        def close(self):
            return None

    @contextmanager
    def fake_db():
        yield Conn()

    monkeypatch.setattr(api, "get_db", fake_db)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "chunk_count": 8284,
        "doc_count": 1267,
        "embed_model": api.VOYAGE_EMBED_MODEL,
    }
