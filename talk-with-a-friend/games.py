"""Temporary, invite-only conversation games, separate from chat and advice."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(prefix="/api/games")
ROUNDS = (
    ("A free Saturday in Lagos. Where first?", ("Beach at sunrise", "Live music at night"), "What song would you take along?"),
    ("You can learn one skill overnight.", ("Play any instrument", "Speak any language"), "Who would you surprise first?"),
    ("What makes a catch-up better?", ("Walking together", "A long meal"), "Where would you go?"),
    ("Your friend has a tough day. What helps?", ("Just listen", "Make them laugh"), "What helps you on a difficult day?"),
    ("If we started a club tomorrow…", ("Film nights", "Food adventures"), "What would the first event be?"),
)
TTL = 30 * 60
MAX_GAMES = 200
TOKEN = re.compile(r"[a-zA-Z0-9_-]{43}\Z")
lock = asyncio.Lock()


@dataclass
class Game:
    host: str
    invite: str | None
    deadline: float
    expiry: asyncio.TimerHandle
    guest: str | None = None
    round: int = 0
    picks: dict[str, int] = field(default_factory=dict)


games: dict[str, Game] = {}
starts: dict[str, deque[float]] = {}


class Invite(BaseModel):
    code: str = Field(pattern=r"^[a-zA-Z0-9_-]{43}$", min_length=43, max_length=43)


class Choice(BaseModel):
    model_config = ConfigDict(strict=True)
    round: int = Field(ge=0, lt=len(ROUNDS))
    choice: int = Field(ge=0, le=1)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def remove(game_id: str) -> None:
    entry = games.pop(game_id, None)
    if entry:
        entry.expiry.cancel()


def active(game_id: str) -> Game:
    entry = games.get(game_id)
    if not entry or entry.deadline <= time.monotonic():
        remove(game_id)
        raise HTTPException(404, "This game has ended or expired.")
    return entry


def player(request: Request, game: Game) -> str:
    value = request.headers.get("Authorization", "").removeprefix("Bearer ")
    if TOKEN.fullmatch(value):
        hashed = digest(value)
        if hmac.compare_digest(game.host, hashed):
            return "host"
        if game.guest and hmac.compare_digest(game.guest, hashed):
            return "guest"
    raise HTTPException(404, "This game has ended or expired.")


def view(game: Game, role: str) -> dict:
    title, choices, followup = ROUNDS[game.round]
    data = {
        "role": role, "joined": game.guest is not None, "answered": role in game.picks,
        "round": game.round, "roundCount": len(ROUNDS), "question": title, "choices": choices,
    }
    if len(game.picks) == 2:
        data["reveal"] = {
            "host": choices[game.picks["host"]], "guest": choices[game.picks["guest"]],
            "followup": followup,
        }
    return data


@router.post("", status_code=201)
async def create(request: Request):
    async with lock:
        now = time.monotonic()
        for key, times in list(starts.items()):
            if not times or times[-1] <= now - 60:
                starts.pop(key, None)
        key = request.client.host if request.client else "unknown"
        times = starts.setdefault(key, deque(maxlen=12))
        while times and times[0] <= now - 60:
            times.popleft()
        if len(times) >= 12:
            raise HTTPException(429, "Too many new games. Try again shortly.")
        if len(games) >= MAX_GAMES or len(starts) > 5000:
            if not times:
                starts.pop(key, None)
            raise HTTPException(503, "New games are busy. Try again shortly.")
        times.append(now)
        game_id = secrets.token_urlsafe(12)
        token, code = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        expiry = asyncio.get_running_loop().call_later(TTL, remove, game_id)
        game = Game(digest(token), digest(code), now + TTL, expiry)
        games[game_id] = game
        return {"gameId": game_id, "token": token, "code": code, "state": view(game, "host")}


@router.post("/{game_id}/join")
async def join(game_id: str, body: Invite, request: Request):
    async with lock:
        game = active(game_id)
        if not game.invite or not hmac.compare_digest(game.invite, digest(body.code)):
            raise HTTPException(404, "This invite is unavailable or already used.")
        # Reject an accidental host-side click on their own link.
        if request.headers.get("Authorization") and player(request, game) == "host":
            raise HTTPException(409, "Send this link to your friend instead.")
        token = secrets.token_urlsafe(32)
        game.guest, game.invite = digest(token), None
        return {"gameId": game_id, "token": token, "state": view(game, "guest")}


@router.get("/{game_id}")
async def status(game_id: str, request: Request):
    async with lock:
        game = active(game_id)
        return view(game, player(request, game))


@router.post("/{game_id}/answer")
async def answer(game_id: str, choice: Choice, request: Request):
    async with lock:
        game = active(game_id)
        role = player(request, game)
        if not game.guest or game.round != choice.round:
            raise HTTPException(409, "Wait for your friend and use the current round.")
        if role in game.picks and game.picks[role] != choice.choice:
            raise HTTPException(409, "Your answer is already locked.")
        game.picks[role] = choice.choice
        return view(game, role)


@router.post("/{game_id}/next")
async def next_round(game_id: str, body: dict, request: Request):
    async with lock:
        game = active(game_id)
        if player(request, game) != "host":
            raise HTTPException(403, "Only the host can start the next round.")
        if body.get("round") != game.round or len(game.picks) != 2 or game.round + 1 >= len(ROUNDS):
            raise HTTPException(409, "The next round is not ready.")
        game.round += 1
        game.picks.clear()
        return view(game, "host")


@router.delete("/{game_id}")
async def close(game_id: str, request: Request):
    async with lock:
        game = active(game_id)
        player(request, game)
        remove(game_id)
        return {"closed": True}
