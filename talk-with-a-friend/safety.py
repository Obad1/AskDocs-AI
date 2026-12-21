"""Durable, minimal anonymous-abuse queue with authenticated human triage.

No chat messages, names, IPs, emails or session identifiers are written to Postgres.
Hosting this module does not imply reports are continuously staffed or legally certified.
"""
from __future__ import annotations

import hmac
import secrets
import time
from threading import Lock
from fastapi.responses import JSONResponse
import os
import re
import logging
from datetime import datetime
from fastapi import HTTPException, Request
import psycopg
from psycopg.rows import dict_row

log = logging.getLogger("talk.friend.safety")
STATUSES = {"new", "reviewing", "resolved", "dismissed"}
RECEIPT = re.compile(r"R-[0-9A-F]{10}\Z")
REASONS = {"harassment", "sexual", "hate", "threats", "spam", "other"}


def database_ready() -> bool:
    """Configured connection, not a claim of active moderation."""
    return os.environ.get("REPORT_DATABASE_URL", "").startswith(("postgresql://", "postgres://"))


def moderator_configured() -> bool:
    return len(os.environ.get("TALK_MODERATOR_SECRET", "")) >= 32


def public_matching_enabled() -> bool:
    # Local tests historically run without RENDER and TALK_PUBLIC_URL.
    production = bool(os.environ.get("RENDER") or os.environ.get("TALK_PUBLIC_URL"))
    default = "0" if production else "1"
    return (os.environ.get("TALK_PUBLIC_MATCHING_ENABLED", default) == "1"
            and (not production or (database_ready() and moderator_configured())))


def connect():
    if not database_ready():
        raise RuntimeError("Report storage not provisioned")
    return psycopg.connect(os.environ["REPORT_DATABASE_URL"], row_factory=dict_row, connect_timeout=5)


def storage_healthy() -> bool:
    if not database_ready():
        return False
    try:
        with connect() as db:
            db.execute("SELECT receipt,reason,status FROM talk_friend_reports LIMIT 1").fetchone()
            db.execute("SELECT receipt,action FROM talk_friend_moderation_events LIMIT 1").fetchone()
            rights = db.execute(
                "SELECT has_table_privilege('talk_friend_reports','INSERT') AND "
                "has_table_privilege('talk_friend_reports','UPDATE') AND "
                "has_table_privilege('talk_friend_moderation_events','INSERT') AS ready"
            ).fetchone()
            return bool(rights and rights["ready"])
    except (psycopg.Error, OSError) as exc:
        log.error("report_storage_health_failure type=%s", type(exc).__name__)
        return False


def persist_report(receipt: str, reason: str) -> bool:
    """Returns True only after committed durable storage; no raw chat data."""
    if not RECEIPT.fullmatch(receipt) or reason not in REASONS:
        raise ValueError("Invalid report")
    if not database_ready():
        return False
    try:
        with connect() as db:
            db.execute(
                "INSERT INTO talk_friend_reports (receipt,reason) VALUES (%s,%s)",
                (receipt, reason),
            )
            db.execute(
                "INSERT INTO talk_friend_moderation_events (receipt,action) VALUES (%s,'created')",
                (receipt,),
            )
            db.commit()
        return True
    except (psycopg.Error, OSError) as exc:
        log.error("report_persistence_failure type=%s", type(exc).__name__)
        return False


def authorize(request: Request):
    secret = os.environ.get("TALK_MODERATOR_SECRET", "")
    supplied = request.headers.get("X-Talk-Moderator-Secret", "")
    if len(secret) < 32 or not hmac.compare_digest(supplied.encode(), secret.encode()):
        raise HTTPException(403, "Moderator authorization required")


# Single-process supervised sessions. A restart invalidates every approval.
_check_lock = Lock()
_checks = {}
_staff_until = 0.0


def supervised():
    return bool(os.getenv("RENDER") or os.getenv("TALK_PUBLIC_URL"))


def on_duty():
    return time.monotonic() < _staff_until


def admission_open():
    return public_matching_enabled() and (not supervised() or on_duty())


def redeem(proof):
    if not isinstance(proof, str) or len(proof) != 43:
        return False
    with _check_lock:
        entry = _checks.get(proof)
        if not on_duty() or not entry or not entry[2] or time.monotonic() >= entry[1]:
            return False
        del _checks[proof]
        return True


def private(data):
    return JSONResponse(data, headers={"Cache-Control":"no-store"})


def install(app):
    @app.post("/api/moderation/duty/{action}")
    def duty(action: str, request: Request):
        global _staff_until
        authorize(request)
        if action not in ("start", "stop"):
            raise HTTPException(400, "Choose start or stop")
        if action == "start" and not storage_healthy():
            raise HTTPException(503, "Report storage unavailable")
        with _check_lock:
            if action == "stop" or not on_duty():
                _checks.clear()
            _staff_until = time.monotonic()+300 if action == "start" else 0
        return private({"active":on_duty(), "admission":admission_open()})

    @app.post("/api/adult-check")
    def challenge():
        with _check_lock:
            if not admission_open() or not on_duty():
                raise HTTPException(503, "Adult checks are closed")
            now = time.monotonic()
            for key in list(_checks):
                if _checks[key][1] <= now:
                    del _checks[key]
            if len(_checks) >= 150:
                raise HTTPException(429, "Please wait before requesting a check")
            code = secrets.token_hex(5).upper()
            if any(c[0] == code for c in _checks.values()):
                raise HTTPException(409, "Request another code")
            proof = secrets.token_urlsafe(32)
            _checks[proof] = (code, now + 180, False)
            return private({"code":code, "proof":proof})

    @app.post("/api/moderation/adult-check")
    async def approve(request: Request):
        authorize(request)
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "Invalid check")
        if not isinstance(body,dict) or body.get("checked_in_person") is not True:
            raise HTTPException(400, "Confirm the in-person check")
        with _check_lock:
            if not admission_open() or not on_duty():
                raise HTTPException(503, "Adult checks are closed")
            for key,(code,deadline,verified) in _checks.items():
                if code == body.get("code") and deadline > time.monotonic() and not verified:
                    _checks[key] = (code,deadline,True)
                    return private({"approved":True})
        raise HTTPException(404, "Code unavailable. Ask for a fresh check.")


    @app.get("/api/safety/status")
    def safety_status():
        return {"matching_open": admission_open() and storage_healthy(),
                "reports_persistent_configured": database_ready(),
                "moderation_access_configured": moderator_configured(),
                "age_verification": "in_person_required" if supervised() and moderator_configured() else "self_attested_only",
                "moderation": "manual_on_duty" if on_duty() else "manual_unstaffed",
                "stranger_admission": "in_person_adult_check" if supervised() else "local_test",
                "therapy_available": False}

    @app.get("/api/moderation/reports")
    def queue(request: Request, status: str = "new"):
        authorize(request)
        if status not in STATUSES and status != "all":
            raise HTTPException(400, "Unknown status")
        if not database_ready():
            raise HTTPException(503, "Report database unavailable")
        try:
            with connect() as db:
                if status == "all":
                    rows = db.execute(
                        "SELECT receipt,reason,status,created_at,reviewed_at,review_note "
                        "FROM talk_friend_reports ORDER BY created_at DESC LIMIT 100"
                    ).fetchall()
                else:
                    rows = db.execute(
                        "SELECT receipt,reason,status,created_at,reviewed_at,review_note "
                        "FROM talk_friend_reports WHERE status=%s ORDER BY CASE reason WHEN 'threats' THEN 0 WHEN 'sexual' THEN 1 ELSE 2 END, created_at LIMIT 100",
                        (status,),
                    ).fetchall()
        except (psycopg.Error, OSError) as exc:
            log.error("moderation_read_failure type=%s", type(exc).__name__)
            raise HTTPException(503, "Report queue unavailable")
        return {"reports": [{k:(v.isoformat() if isinstance(v,datetime) else v) for k,v in row.items()}
                            for row in rows], "continuous_monitoring": False}

    @app.post("/api/moderation/reports/{receipt}/review")
    async def update_report(receipt: str, request: Request):
        authorize(request)
        if not RECEIPT.fullmatch(receipt):
            raise HTTPException(404, "No such receipt")
        try:
            body = await request.json()
        except (TypeError, ValueError):
            raise HTTPException(400, "Invalid review")
        if not isinstance(body,dict) or body.get("status") not in (STATUSES - {"new"}):
            raise HTTPException(400, "Choose reviewing, resolved or dismissed")
        note = body.get("note", "")
        if not isinstance(note,str) or len(note) > 500:
            raise HTTPException(400, "Note exceeds limit")
        if not database_ready():
            raise HTTPException(503, "Report database unavailable")
        try:
            with connect() as db:
                result = db.execute(
                    "UPDATE talk_friend_reports SET status=%s, review_note=%s, reviewed_at=NOW() "
                    "WHERE receipt=%s RETURNING receipt",
                    (body["status"],note.strip(),receipt),
                ).fetchone()
                if not result:
                    raise HTTPException(404, "Report not found")
                db.execute("INSERT INTO talk_friend_moderation_events(receipt,action) VALUES(%s,%s)",
                           (receipt,body["status"]))
                db.commit()
        except HTTPException:
            raise
        except (psycopg.Error, OSError) as exc:
            log.error("moderation_write_failure type=%s", type(exc).__name__)
            raise HTTPException(503, "Could not update report")
        return {"receipt": receipt, "status": body["status"], "updated": True}
