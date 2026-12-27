import hmac
import json
from contextlib import closing
import pytest
from fastapi.testclient import TestClient
from whatsapp import app, database

path = "/webhooks/whatsapp"
client = TestClient(app)


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("BIZ_DB", str(tmp_path / "events.db"))
    monkeypatch.setenv("META_APP_SECRET", "fixture")
    monkeypatch.setenv("META_VERIFY_TOKEN", "verify")
    with closing(database()) as db, db:
        db.executemany("INSERT INTO bindings VALUES(?,?,?,?)", [
            ("1","a","shopA",1), ("2","b","shopB",1), ("3","c","paused",0)])


def test_verify():
    r = client.get(path, params={"hub.mode":"subscribe", "hub.verify_token":"verify", "hub.challenge":"292"})
    assert r.text == "292"
    assert client.get(path).status_code == 403


def send(pairs):
    entries = []
    for phone, waba in pairs:
        value = {"metadata":{"phone_number_id":phone},
                 "messages":[{"id":"msg", "type":"text", "from":"fixture", "text":{"body":"order "+phone}}],
                 "statuses":[{"id":"reply","status":"delivered"}]}
        entries.append({"id":waba,"changes":[{"field":"messages","value":value}]})
    raw = json.dumps({"object":"whatsapp_business_account","entry":entries}).encode()
    sig = hmac.digest(b"fixture",raw,"sha256").hex()
    return client.post(path, content=raw, headers={"X-Hub-Signature-256":"sha256="+sig})


def test_routing_and_retries():
    for _ in range(2):
        assert send([("1","a"),("2","b")]).status_code == 200
    with closing(database()) as db:
        assert db.execute("SELECT count(*) FROM inbox").fetchone() == (4,)
        rows = db.execute("SELECT merchant,payload FROM inbox WHERE kind='text' ORDER BY merchant")
        assert [(m,json.loads(p)["text"]) for m,p in rows] == [("shopA","order 1"),("shopB","order 2")]


def test_unauthorized_and_inactive():
    assert client.post(path, content=b"{}").status_code == 403
    assert send([("1","b"),("3","c"),("4","d")]).status_code == 200
    with closing(database()) as db:
        assert db.execute("SELECT count(*) FROM inbox").fetchone() == (0,)


def test_unconfigured(monkeypatch):
    monkeypatch.delenv("META_APP_SECRET")
    assert send([("1","a")]).status_code == 503


def test_readiness_rejects_incomplete_inbox_schema():
    with closing(database()) as db, db:
        db.execute("ALTER TABLE inbox RENAME COLUMN payload TO old_payload")
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 503


def test_event_insert_uses_named_columns():
    with closing(database()) as db, db:
        db.execute("ALTER TABLE inbox ADD COLUMN review_state TEXT NOT NULL DEFAULT 'new'")
    assert client.get("/readyz").json() == {"storage":"ready", "intake":"configured"}
    assert send([("1","a")]).status_code == 200
    with closing(database()) as db:
        assert db.execute("SELECT COUNT(*) FROM inbox WHERE review_state='new'").fetchone() == (2,)
