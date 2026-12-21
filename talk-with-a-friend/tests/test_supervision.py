from collections import defaultdict, deque
import pytest
from fastapi.testclient import TestClient
import app as talk
import safety


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("TALK_PUBLIC_MATCHING_ENABLED", "1")
    monkeypatch.setenv("REPORT_DATABASE_URL", "postgresql://localhost/testing")
    monkeypatch.setenv("TALK_MODERATOR_SECRET", "x"*40)
    monkeypatch.setattr(safety, "storage_healthy", lambda: True)
    monkeypatch.setattr(talk, "storage_healthy", lambda: True)
    monkeypatch.setattr(safety, "_staff_until", 0)
    monkeypatch.setattr(safety, "_checks", {})
    monkeypatch.setattr(talk, "strangers", {})
    monkeypatch.setattr(talk, "session_rate", defaultdict(deque))
    with TestClient(talk.app) as client:
        yield client


headers = {"X-Talk-Moderator-Secret":"x"*40}
join = {"adult_confirmed":True, "rules_accepted":True}
start = "/api/moderation/duty/start"
check = "/api/moderation/adult-check"


def test_pilot_requires_staff(pilot):
    assert pilot.post(start).status_code == 403
    assert pilot.post("/api/adult-check").status_code == 503
    assert pilot.post("/api/sessions",json=join).status_code == 503
    assert pilot.post(start, headers=headers).json()["active"]
    assert pilot.post("/api/sessions",json=join).status_code == 403


def test_supervised_join(pilot):
    pilot.post(start, headers=headers)
    data = pilot.post("/api/adult-check").json()
    request = dict(join, adult_proof=data["proof"])
    approval = {"code":data["code"], "checked_in_person":True}
    assert pilot.post(check,json=approval).status_code == 403
    assert pilot.post(check,json={"code":data["code"]},headers=headers).status_code == 400
    assert pilot.post("/api/sessions",json=request).status_code == 403
    assert pilot.post(check,json=approval,headers=headers).status_code == 200
    assert pilot.post("/api/sessions",json=request).status_code == 200
    assert pilot.post("/api/sessions",json=request).status_code == 403


def test_expiry_and_stop(pilot):
    pilot.post(start,headers=headers)
    data = pilot.post("/api/adult-check").json()
    safety._checks[data["proof"]] = (data["code"], 0, True)
    assert not safety.redeem(data["proof"])
    pilot.post("/api/moderation/duty/stop",headers=headers)
    assert not safety._checks
    assert not pilot.get("/api/safety/status").json()["matching_open"]


def test_no_release_or_unhealthy_storage(pilot,monkeypatch):
    monkeypatch.setenv("TALK_PUBLIC_MATCHING_ENABLED", "0")
    assert not pilot.post(start,headers=headers).json()["admission"]
    monkeypatch.setattr(safety, "storage_healthy", lambda: False)
    assert pilot.post(start,headers=headers).status_code == 503
