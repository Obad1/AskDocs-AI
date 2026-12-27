"""Inbound WhatsApp receiver. Run behind HTTPS using uvicorn whatsapp:app --no-access-log.
Use BIZ_DATABASE_URL for Postgres. BIZ_DB is for local tests only. Register bindings only after Meta
authorization in a trusted onboarding service. No public binding or read endpoints.
"""
import hashlib
import hmac
import json
import os
import sqlite3
import psycopg
from contextlib import closing
from time import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response
from starlette.concurrency import run_in_threadpool

app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
LIMIT = 1_048_576


def required(name):
    value = os.environ.get(name)
    if not value or not value.strip():
        raise HTTPException(503, "Configuration pending")
    return value


def database():
    if os.getenv("RENDER") or os.getenv("BIZ_DATABASE_URL"):
        return psycopg.connect(required("BIZ_DATABASE_URL"), connect_timeout=8)
    db = sqlite3.connect(required("BIZ_DB"), timeout=5)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS bindings(
          phone_id TEXT PRIMARY KEY, waba TEXT NOT NULL, merchant TEXT NOT NULL,
          active INTEGER NOT NULL DEFAULT 1);
        CREATE TABLE IF NOT EXISTS inbox(
          merchant TEXT NOT NULL, phone_id TEXT NOT NULL, event_id TEXT NOT NULL,
          kind TEXT NOT NULL, received INTEGER NOT NULL, payload TEXT NOT NULL,
          PRIMARY KEY(merchant,phone_id,event_id,kind));
        CREATE INDEX IF NOT EXISTS expiry ON inbox(received);
    """)
    return db


def ingest(body):
    if not isinstance(body, dict) or body.get('object') != 'whatsapp_business_account':
        raise ValueError()
    with closing(database()) as db, db:
        def query(sql, params):
            if not isinstance(db, sqlite3.Connection):
                sql = sql.replace("?", "%s")
            return db.execute(sql, params)

        now = int(time())
        query("DELETE FROM inbox WHERE received < ?", (now - 86400,))
        for entry in body["entry"]:
            for change in entry["changes"]:
                if change.get("field") != "messages":
                    continue
                value = change["value"]
                phone = value["metadata"]["phone_number_id"]
                owner = query(
                    "SELECT merchant FROM bindings WHERE active=1 AND phone_id=? AND waba=?",
                    (phone, entry["id"])).fetchone()
                if owner is None:
                    continue
                for group in ("messages", "statuses"):
                    for event in value.get(group, []):
                        identity = event["id"]
                        if not isinstance(identity, str) or not identity:
                            raise ValueError()
                        if group == "messages":
                            if event.get("type") != "text":
                                continue
                            kind = "text"
                            payload = {"sender": event["from"], "text": event["text"]["body"]}
                        else:
                            kind = "status." + event["status"]
                            payload = {"timestamp": event.get("timestamp")}
                        query("INSERT INTO inbox (merchant,phone_id,event_id,kind,received,payload) "
                              "VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                                   (owner[0], phone, identity, kind, now, json.dumps(payload)))


@app.get("/healthz")
def health():
    return {"service":"biz-assist-api", "status":"online"}


@app.get("/readyz")
def readiness(response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        with closing(database()) as db, db:
            db.execute("SELECT phone_id, waba, merchant, active FROM bindings LIMIT 0")
            if isinstance(db, psycopg.Connection):
                db.execute("SELECT received FROM inbox LIMIT 0")
                writable = db.execute("""
                    SELECT count(*) = 6
                       AND has_table_privilege('inbox','INSERT')
                       AND has_table_privilege('inbox','DELETE')
                    FROM pg_catalog.pg_attribute
                    WHERE attrelid = 'inbox'::regclass AND NOT attisdropped
                      AND attname IN ('merchant','phone_id','event_id','kind','received','payload')
                """).fetchone()[0]
                if not writable:
                    raise HTTPException(503, "Storage unavailable")
            else:
                db.execute("SELECT merchant, phone_id, event_id, kind, received, payload FROM inbox LIMIT 0")
    except (sqlite3.Error, psycopg.Error):
        raise HTTPException(503, "Storage unavailable")
    return {"storage":"ready","intake":"configured" if all(os.getenv(k,"").strip() for k in
            ("META_VERIFY_TOKEN","META_APP_SECRET")) else "pending_meta"}


@app.get("/webhooks/whatsapp")
def verify(request: Request):
    q = request.query_params
    token = required("META_VERIFY_TOKEN").encode()
    if (q.get("hub.mode") != "subscribe" or not q.get("hub.challenge")
            or not hmac.compare_digest(token, q.get("hub.verify_token", "").encode())):
        raise HTTPException(403)
    return PlainTextResponse(q["hub.challenge"], headers={"Cache-Control": "no-store"})


@app.post("/webhooks/whatsapp")
async def receive(request: Request):
    required("META_VERIFY_TOKEN")
    secret = required("META_APP_SECRET").encode()
    raw = bytearray()
    async for part in request.stream():
        if len(raw) + len(part) > LIMIT:
            raise HTTPException(413)
        raw.extend(part)
    signature = b"sha256=" + hmac.new(secret, raw, hashlib.sha256).hexdigest().encode()
    if not hmac.compare_digest(signature, request.headers.get("x-hub-signature-256", "").encode()):
        raise HTTPException(403)
    try:
        await run_in_threadpool(ingest, json.loads(raw))
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise HTTPException(400, "Invalid event") from None
    except (sqlite3.Error, psycopg.Error):
        raise HTTPException(503, "Retry later") from None
    return Response(status_code=200)
