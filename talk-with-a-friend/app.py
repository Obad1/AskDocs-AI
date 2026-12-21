"""Talk with a Friend: 18+ anonymous, randomly paired, text-only strangers.

No email, phone, contact upload, payments, image upload or chat message storage.
Sessions use process memory. Production reports require durable storage. This is not a substitute for an audited moderation service.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent
app = FastAPI(title="Talk with a Friend", docs_url=None, redoc_url=None)
app.mount("/assets", StaticFiles(directory=str(BASE / "static")), name="assets")
from feedback import install as install_feedback
install_feedback(app)
from games import router as games_router
app.include_router(games_router)
from safety import supervised, admission_open, redeem
from safety import install as install_safety, database_ready, persist_report, public_matching_enabled, storage_healthy
install_safety(app)
logger = logging.getLogger('talk.friend.safety')

SESSION_TTL = 2 * 60 * 60
RECONNECT_GRACE_SECONDS = 12  # resume after a brief mobile network drop
MAX_USERS = 150
MAX_MESSAGE = 1000
ALLOWED_REPORTS = {"harassment", "sexual", "hate", "threats", "spam", "other"}
state_lock = asyncio.Lock()


@dataclass
class Stranger:
    id: str
    token_hash: str
    created: float = field(default_factory=time.monotonic)
    socket: WebSocket | None = None
    partner: str | None = None
    waiting: bool = False
    blocked: set[str] = field(default_factory=set)
    reported: set[str] = field(default_factory=set)
    switch_times: deque[float] = field(default_factory=deque)
    grace_task: asyncio.Task | None = None


strangers: dict[str, Stranger] = {}
waitlist: deque[str] = deque()
session_rate: dict[str, deque[float]] = defaultdict(deque)
# Short-lived metadata only (NOT a durable abuse-report queue or moderation).
reports: deque[dict] = deque(maxlen=200)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _origin_allowed(socket: WebSocket) -> bool:
    configured = os.getenv("TALK_PUBLIC_URL", "").strip().rstrip("/")
    if configured:
        return configured.startswith("https://") and socket.headers.get("origin") == configured
    if os.getenv("RENDER"):
        return False
    origin = socket.headers.get("origin", "")
    if not origin:
        return True  # local test client; session token still mandatory
    return origin.rstrip("/") == (
        ("https" if socket.url.scheme == "wss" else "http")
        + "://" + socket.headers.get("host", "")
    )


def _purge_expired() -> None:
    now = time.monotonic()
    for identifier, person in list(strangers.items()):
        if not person.socket and now - person.created > SESSION_TTL:
            person.waiting = False
            if person.grace_task:
                person.grace_task.cancel()
                person.grace_task = None
            strangers.pop(identifier, None)
    # Bound disconnected/stale queue entries so capacity and FIFO remain fair.
    if len(waitlist) > MAX_USERS * 2:
        waitlist.clear()
        waitlist.extend(p.id for p in strangers.values() if p.waiting and p.socket and not p.partner)


def _client_key(request: Request) -> str:
    # Best-effort per-node protection only: Render may share reverse-proxy IPs.
    # Never trust raw client-supplied X-Forwarded-For.
    return request.client.host if request.client else "unknown"


def _connected(person: Stranger) -> bool:
    return strangers.get(person.id) is person and person.socket is not None


async def _send(socket: WebSocket | None, payload: dict) -> bool:
    if socket is None:
        return False
    try:
        await asyncio.wait_for(socket.send_json(payload), timeout=3)
        return True
    except (WebSocketDisconnect, RuntimeError, OSError, asyncio.TimeoutError):
        return False


async def _queue_or_match(person: Stranger) -> None:
    """Only pair unrelated, connected, waiting sessions on this single node."""
    outbound = []
    async with state_lock:
        if not _connected(person) or person.partner or person.waiting:
            return
        peer = None
        deferred = []
        for _ in range(len(waitlist)):
            identifier = waitlist.popleft()
            other = strangers.get(identifier)
            if not other or not other.waiting or other.partner or not _connected(other):
                continue
            if other.id == person.id or other.id in person.blocked or person.id in other.blocked:
                deferred.append(identifier)
                continue
            peer = other
            other.waiting = False
            break
        waitlist.extendleft(reversed(deferred))
        if peer:
            person.partner = peer.id
            peer.partner = person.id
            outbound.append((person.socket, {"type": "matched"}))
            outbound.append((peer.socket, {"type": "matched"}))
        else:
            person.waiting = True
            waitlist.append(person.id)
            outbound.append((person.socket, {"type": "searching"}))
    for socket, message in outbound:
        await _send(socket, message)


async def _unpair(person: Stranger, *, requeue: bool, reason: str | None = None) -> None:
    """Atomic unpair and no-repeat matching for both strangers."""
    peer = None
    async with state_lock:
        person.waiting = False
        if person.partner:
            peer = strangers.get(person.partner)
            person.partner = None
            if peer and peer.partner == person.id:
                peer.partner = None
                peer.waiting = False
                person.blocked.add(peer.id)
                peer.blocked.add(person.id)
                if reason and peer.id not in person.reported:
                    person.reported.add(peer.id)
                    receipt = 'R-' + secrets.token_hex(5).upper()
                    report = {"at": int(time.time()), "reason": reason,
                              "reporter_session": person.id, "reported_session": peer.id,
                              "receipt": receipt}
                    reports.append(report)
                    # Reports are auditable in platform logs, but NOT
                    # continuously staffed or guaranteed to be reviewed.
                    logger.warning("beta_safety_report receipt=%s reason=%s", receipt, reason)
    if peer and _connected(peer):
        await _send(peer.socket, {"type": "partner_left"})
    if reason:
        receipt_code = receipt if 'receipt' in locals() else None
        durable = False
        if receipt_code and database_ready():
            durable = await asyncio.to_thread(persist_report, receipt_code, reason)
        elif receipt_code and not (os.getenv("RENDER") or os.getenv("TALK_PUBLIC_URL")):
            # Local regression suite uses nonpersistent test-only reports.
            durable = True
        message = ("Report recorded for manual review. This person is blocked for this "
                   "session. Reports are not actively monitored around the clock."
                   if durable else
                   "This person was blocked, but we could not securely save the report. "
                   "Do not continue chatting until reporting is available.")
        await _send(person.socket, {"type": "reported",
                                    "receipt": receipt_code if durable else None,
                                    "message": message})
        if not durable:
            # Never silently rematch either participant after a failed report.
            async with state_lock:
                for member in (person, peer):
                    if member:
                        strangers.pop(member.id, None)
            for member in (person, peer):
                if member and member.socket:
                    await _send(member.socket, {"type": "error", "message": "Safety service unavailable. Chat ended."})
                    try:
                        await member.socket.close(code=1011)
                    except (RuntimeError, OSError):
                        pass
            return
    if peer and _connected(peer):
        await _queue_or_match(peer)
    if requeue and _connected(person):
        await _queue_or_match(person)


async def _expire_disconnect(person: Stranger) -> None:
    """Release a lost match only after a short reconnect grace period."""
    peer = None
    try:
        await asyncio.sleep(RECONNECT_GRACE_SECONDS)
        async with state_lock:
            if person.socket is not None or not person.partner:
                return
            peer = strangers.get(person.partner)
            person.partner = None
            if peer and peer.partner == person.id:
                peer.partner = None
                peer.waiting = False
                # A brand-new queue entry must not immediately pair the same two.
                person.blocked.add(peer.id)
                peer.blocked.add(person.id)
    except asyncio.CancelledError:
        return
    finally:
        person.grace_task = None
    # Expired disconnects are no longer joinable and must not fill the
    # limited free-tier session capacity.
    async with state_lock:
        if person.socket is None:
            strangers.pop(person.id, None)
    if peer and _connected(peer):
        await _send(peer.socket, {"type": "partner_left"})
        await _queue_or_match(peer)


async def _disconnect(person: Stranger, socket: WebSocket, *, immediate: bool = False) -> None:
    peer = None
    graceful = False
    async with state_lock:
        if person.socket is not socket:
            return
        person.socket = None
        person.waiting = False
        if person.partner:
            peer = strangers.get(person.partner)
            if (not immediate and RECONNECT_GRACE_SECONDS > 0 and peer
                    and peer.socket is not None and peer.partner == person.id):
                graceful = True
                person.grace_task = asyncio.create_task(_expire_disconnect(person))
    if graceful:
        await _send(peer.socket, {"type": "partner_reconnecting"})
    else:
        # A deliberate exit should release the other person immediately.
        await _unpair(person, requeue=False)
        async with state_lock:
            strangers.pop(person.id, None)


@app.middleware("http")
async def secure_headers(request: Request, call_next):
    result = await call_next(request)
    result.headers["Cache-Control"] = "no-store"
    result.headers["X-Content-Type-Options"] = "nosniff"
    result.headers["Referrer-Policy"] = "no-referrer"
    result.headers["X-Frame-Options"] = "DENY"
    result.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    result.headers["Content-Security-Policy"] = (
        "default-src 'self'; connect-src 'self' ws: wss:; "
        "script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
    )
    return result


@app.get("/")
async def home():
    return FileResponse(BASE / "static/index.html")


@app.get("/host")
async def host_page():
    return FileResponse(BASE / "static/index.html")


@app.get("/privacy")
async def privacy_page():
    return FileResponse(BASE / "static/privacy.html")


@app.get("/community")
async def community_page():
    return FileResponse(BASE / "static/community.html")


@app.get("/safety")
async def safety_page():
    return FileResponse(BASE / "static/safety.html")


@app.get("/terms")
async def terms_page():
    return FileResponse(BASE / "static/terms.html")


@app.get("/moderation")
async def moderation_page():
    return FileResponse(BASE / "static/moderation.html")


@app.get("/healthz")
async def health():
    _purge_expired()
    return {"ok": True, "mode": "anonymous-random-match",
            "online": sum(bool(p.socket) for p in strangers.values()),
            "waiting": sum(bool(p.socket) and p.waiting for p in strangers.values()),
            "persisted": False}


@app.get("/api/match/status")
async def match_status():
    # Aggregate only. Never expose identifiers, IPs or other users' messages.
    _purge_expired()
    count = sum(1 for p in strangers.values() if p.waiting and p.socket)
    connected = sum(1 for p in strangers.values() if p.socket)
    ready = admission_open()
    if ready and (os.getenv("RENDER") or os.getenv("TALK_PUBLIC_URL")):
        ready = await asyncio.to_thread(storage_healthy)
    return {"online": connected, "waiting": count,
            "matches": sum(1 for p in strangers.values() if p.partner and p.socket) // 2,
            "mode": "real_users_only",
            "availability": "best_effort" if ready else "safety_hold"}


@app.post("/api/sessions")
async def start_session(request: Request):
    try:
        payload = await request.json()
    except (TypeError, ValueError):
        raise HTTPException(400, "Confirm the age requirement and chat rules")
    if not isinstance(payload, dict) or payload.get("adult_confirmed") is not True or payload.get("rules_accepted") is not True:
        raise HTTPException(400, "Adults 18+ must agree to the chat rules")
    if not admission_open():
        raise HTTPException(503, "Public stranger matching is closed pending safety review")
    if (os.getenv("RENDER") or os.getenv("TALK_PUBLIC_URL")) and not await asyncio.to_thread(storage_healthy):
        raise HTTPException(503, "Private report storage unavailable; new matches paused")
    address = _client_key(request)
    now = time.monotonic()
    async with state_lock:
        attempts = session_rate[address]
        while attempts and now - attempts[0] > 60:
            attempts.popleft()
        for key in list(session_rate):
            if key != address and (not session_rate[key] or now - session_rate[key][-1] > 90):
                del session_rate[key]
        if len(attempts) >= 4:
            raise HTTPException(429, "Too many sessions; please retry in a minute")
        _purge_expired()
        if len(strangers) >= MAX_USERS:
            raise HTTPException(503, "All chat seats are currently occupied")
        attempts.append(now)
        if supervised() and not redeem(payload.get("adult_proof")):
            raise HTTPException(403, "Complete a fresh in-person adult check with the moderator")
        identifier = secrets.token_hex(12)
        raw_token = secrets.token_urlsafe(32)
        strangers[identifier] = Stranger(id=identifier, token_hash=_hash(raw_token))
    return {"session_id": identifier, "token": raw_token, "expires_minutes": 120,
            "stranger_matching": True, "persisted": False}


@app.websocket("/ws")
async def chat(socket: WebSocket):
    if not admission_open() or not _origin_allowed(socket):
        await socket.close(code=1008)
        return
    await socket.accept()
    person = None
    try:
        try:
            raw = await asyncio.wait_for(socket.receive_text(), timeout=12)
            if len(raw) > 1500:
                await socket.close(code=1009)
                return
            hello = json.loads(raw)
        except (asyncio.TimeoutError, json.JSONDecodeError, TypeError, ValueError):
            await socket.close(code=1008)
            return
        if not isinstance(hello, dict) or hello.get("type") != "join":
            await socket.close(code=1008)
            return
        identifier, token = hello.get("session_id"), hello.get("token")
        if not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{24}", identifier) or not isinstance(token, str) or not 32 <= len(token) <= 128:
            await socket.close(code=1008)
            return
        restored_peer = None
        async with state_lock:
            _purge_expired()
            candidate = strangers.get(identifier)
            if (candidate and candidate.socket is None
                    and hmac.compare_digest(candidate.token_hash, _hash(token))
                    and time.monotonic() - candidate.created < SESSION_TTL):
                person = candidate
                person.socket = socket
                if person.grace_task:
                    person.grace_task.cancel()
                    person.grace_task = None
                if person.partner:
                    possible_peer = strangers.get(person.partner)
                    if possible_peer and possible_peer.partner == person.id and possible_peer.socket:
                        restored_peer = possible_peer
                    else:
                        person.partner = None
            else:
                await _send(socket, {"type": "error", "message": "Session expired or in use. Start again."})
                await socket.close(code=1008)
                return
        await _send(socket, {"type": "ready"})
        if restored_peer:
            await _send(socket, {"type": "resumed"})
            await _send(restored_peer.socket, {"type": "resumed"})
        else:
            await _queue_or_match(person)
        message_times: deque[float] = deque()
        last_typing = 0.0
        immediate_exit = False
        while True:
            # Close old idle sockets at the promised session expiry, not just
            # when the next message happens to arrive.
            remaining = SESSION_TTL - (time.monotonic() - person.created)
            if remaining <= 0:
                await _send(socket, {"type": "error", "message": "Session expired. Start again."})
                immediate_exit = True
                break
            try:
                raw = await asyncio.wait_for(socket.receive_text(), timeout=min(remaining, 10) if supervised() else remaining)
            except asyncio.TimeoutError:
                if supervised() and admission_open():
                    continue
                await _send(socket, {"type": "error", "message": "Session expired. Start again."})
                immediate_exit = True
                break
            if len(raw) > 2300:
                await _send(socket, {"type": "error", "message": "Message too long"})
                continue
            try:
                payload = json.loads(raw)
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            if time.monotonic() - person.created > SESSION_TTL:
                await _send(socket, {"type": "error", "message": "Session expired. Start again."})
                break
            typ = payload.get("type")
            if supervised() and not admission_open() and typ not in {"leave","report"}:
                await _send(socket, {"type":"error","message":"Moderated session ended."})
                immediate_exit = True
                break
            if typ == "message":
                msg = payload.get("text")
                if not isinstance(msg, str):
                    continue
                msg = msg.strip()
                if not 1 <= len(msg) <= MAX_MESSAGE:
                    await _send(socket, {"type": "error", "message": "Message must be 1–1000 characters"})
                    continue
                # Baseline privacy/anti-spam friction, not comprehensive content moderation.
                # Detect common link/email/long phone-number forms; never log message text.
                if (re.search(r"(?<!\\w)@[\\w.]{2,}", msg)
                        or re.search(r"(?i)(https?://|www\.|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})", msg)
                        or re.search(r"(?<![0-9])\+?[0-9][0-9 ()-]{7,}[0-9](?![0-9])", msg)):
                    await _send(socket, {"type": "error",
                                         "message": "Do not share links or contact details with strangers"})
                    continue
                now = time.monotonic()
                while message_times and now - message_times[0] > 10:
                    message_times.popleft()
                if len(message_times) >= 12:
                    await _send(socket, {"type": "error", "message": "Please slow down"})
                    continue
                message_times.append(now)
                peer = strangers.get(person.partner or "")
                if peer is None or peer.partner != person.id or not peer.socket:
                    await _send(socket, {"type": "error", "message": "No stranger connected"})
                    continue
                await _send(peer.socket, {"type": "message", "text": msg, "at": int(time.time())})
                await _send(socket, {"type": "sent", "at": int(time.time())})
            elif typ == "typing":
                now = time.monotonic()
                if now - last_typing < 0.8:
                    continue
                last_typing = now
                peer = strangers.get(person.partner or "")
                if peer and peer.partner == person.id:
                    await _send(peer.socket, {"type": "typing", "active": bool(payload.get("active"))})
            elif typ in {"next", "report"}:
                now = time.monotonic()
                while person.switch_times and now - person.switch_times[0] > 60:
                    person.switch_times.popleft()
                if typ == 'next' and len(person.switch_times) >= 8:
                    await _send(socket, {"type": "error", "message": "Too many switches. Retry shortly."})
                    continue
                reason = payload.get("reason") if typ == "report" else None
                if not person.partner:
                    await _send(socket, {"type": "error", "message": "You need an active match to skip or report."})
                    continue
                if typ == "report" and (not isinstance(reason, str) or reason not in ALLOWED_REPORTS):
                    await _send(socket, {"type": "error", "message": "Choose a valid report reason"})
                    continue
                person.switch_times.append(now)
                await _unpair(person, requeue=admission_open(), reason=reason)
            elif typ == "leave":
                immediate_exit = True
                # Client waits for this receipt before closing WebSocket.
                await _send(socket, {"type": "left"})
                break
    except (WebSocketDisconnect, RuntimeError, OSError, ValueError, TypeError):
        pass
    finally:
        if person:
            await _disconnect(person, socket, immediate=immediate_exit if 'immediate_exit' in locals() else False)
        try:
            await socket.close(code=1000)
        except (RuntimeError, OSError):
            pass


# Optional paid general-advice feature, disabled until the owner configures
# a verified payment account, public price, availability and persistent DB.
from advice import install as install_advice
install_advice(app)
