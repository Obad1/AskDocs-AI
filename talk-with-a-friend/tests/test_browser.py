"""Browser acceptance tests: real button clicks, two independently created visitors.

Uses a local FastAPI process and Playwright Chromium; no production users,
payments or external APIs. Screenshots are retained by GitHub Actions.
"""
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import pytest
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:18877"
SCREENSHOTS = HERE / "artifacts" / "screenshots"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)


@pytest.fixture(scope="module")
def live_app():
    env = os.environ.copy()
    for variable in ("RENDER", "TALK_PUBLIC_URL", "ADVICE_BOOKINGS_ENABLED",
                     "ADVICE_HOST_AVAILABLE", "PAYSTACK_SECRET_KEY", "DATABASE_URL"):
        env.pop(variable, None)
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
         "--port", "18877", "--log-level", "warning"], cwd=HERE,
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(80):
            try:
                with urlopen(BASE + "/healthz", timeout=1) as response:
                    if response.status == 200:
                        break
            except Exception:
                time.sleep(.15)
        else:
            raise AssertionError("Local service never became available")
        yield BASE
    finally:
        server.terminate()
        try:server.wait(timeout=4)
        except subprocess.TimeoutExpired:server.kill()


@pytest.fixture(scope="module")
def chromium():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"], executable_path=os.environ.get("TALK_TEST_CHROMIUM"))
        try:yield browser
        finally:browser.close()


def enter_queue(page, origin):
    page.goto(origin, wait_until="networkidle")
    page.locator("#adult-confirmed").check()
    page.locator("#rules-accepted").check()
    page.locator("#find-stranger").click()
    page.locator("#chat-screen").wait_for(state="visible")
    page.locator("#presence-text").wait_for(state="visible")


def test_strangers_exchange_text_report_and_leave(chromium, live_app, tmp_path):
    context_a = chromium.new_context(viewport={"width": 390, "height": 844})
    context_b = chromium.new_context(viewport={"width": 390, "height": 844})
    try:
        a = context_a.new_page()
        b = context_b.new_page()
        enter_queue(a, live_app)
        assert a.locator("#report-stranger").is_disabled()
        assert a.locator("#next-stranger").is_disabled()
        enter_queue(b, live_app)
        a.locator("#send").wait_for(state="visible")
        a.locator("#send").evaluate("(el) => { if(el.disabled) throw Error('send still disabled'); }")
        b.locator("#send").evaluate("(el) => { if(el.disabled) throw Error('send still disabled'); }")
        a.locator("#message").fill("Hello from an actual test visitor")
        a.locator("#send").click()
        b.get_by_text("Hello from an actual test visitor").wait_for()
        b.locator("#message").fill("Hello right back")
        b.locator("#send").click()
        a.get_by_text("Hello right back").wait_for()
        a.screenshot(path=str(SCREENSHOTS / "chat-mobile.png"), full_page=True)

        a.locator("#report-stranger").click()
        a.locator("#report-form").wait_for(state="visible")
        a.locator("#report-reason").select_option("spam")
        a.get_by_role("button", name="Report and skip").click()
        a.get_by_text("Reference: R-", exact=False).wait_for()
        b.locator("#send").evaluate("(el) => { if(!el.disabled) throw Error('reported partner still active'); }")

        # The leave button uses the server ACK and returns to the homepage.
        a.locator("#leave-room").click()
        a.wait_for_url(live_app + "/", timeout=10000)
        a.locator("#hero").wait_for(state="visible",timeout=10000)
        b.locator("#leave-room").click()
        b.wait_for_url(live_app + "/", timeout=10000)
    finally:
        context_a.close()
        context_b.close()


def test_review_button_and_clean_no_payment_state(chromium, live_app, tmp_path):
    context = chromium.new_context(viewport={"width": 390, "height": 844})
    try:
        page = context.new_page()
        page.goto(live_app, wait_until="networkidle")
        page.locator("#booking-form").wait_for(state="hidden")
        assert page.locator(".advice-section").is_hidden()
        assert page.locator("#advice-interest").is_hidden()
        assert page.locator("#pay-session").is_disabled()
        assert page.locator("#customer-booking").is_hidden()
        page.locator("#open-review-top").click()
        page.locator("#review-panel").wait_for(state="visible")
        page.locator("#review-rating").select_option("4")
        page.locator("#review-issue").select_option("layout")
        page.locator("#submit-review").click()
        page.get_by_text("Review received", exact=False).wait_for()
        page.screenshot(path=str(SCREENSHOTS / "review-mobile.png"), full_page=True)
        page.locator("#close-review").click()
        page.locator("#review-panel").wait_for(state="hidden")
        page.locator("#open-review-top").click()
        page.locator("#review-panel").wait_for(state="visible")
        page.keyboard.press("Escape")
        page.locator("#review-panel").wait_for(state="hidden")
    finally:
        context.close()


@pytest.mark.parametrize("has_session", [False, True])
def test_booking_return_while_checkout_closed(chromium, live_app, has_session):
    """Existing receipts must work independently of new booking availability."""
    page = chromium.new_page(viewport={"width": 390, "height": 844})
    reference = "ADVICE_" + "A" * 24
    checks = []
    try:
        def verify(route):
            checks.append(route.request.method)
            route.fulfill(json={"paid": len(checks) != 2, "provider_confirmed": len(checks) > 1})

        page.route("**/api/advice/bookings/*/verify", verify)
        if has_session:
            page.add_init_script(
                f"sessionStorage.setItem('talk-friend-paid-{reference}', 'fixture')"
            )
        page.goto(f"{live_app}/?reference={reference}", wait_until="networkidle")
        assert page.locator("#customer-booking").is_visible()
        assert page.locator(".advice-section").is_hidden()
        assert page.locator("#booking-form").is_hidden()
        assert page.locator("#enter-advice-chat").is_hidden()
        if has_session:
            assert checks == ["POST"]
            assert page.locator("#check-booking").is_visible()
            assert "Waiting for the host" in page.locator("#customer-booking-status").inner_text()
            with page.expect_response("**/api/advice/bookings/*/verify"):
                page.locator("#check-booking").click()
            page.get_by_text("Payment not confirmed", exact=False).wait_for()
            assert page.locator("#enter-advice-chat").is_hidden()
            page.locator("#check-booking").click()
            page.locator("#enter-advice-chat").wait_for(state="visible", timeout=5000)
        else:
            assert checks == []
            assert page.locator("#check-booking").is_hidden()
            assert "original booking tab" in page.locator("#customer-booking-status").inner_text()
    finally:
        page.close()


def test_desktop_first_impression(chromium, live_app, tmp_path):
    page = chromium.new_page(viewport={"width": 1360, "height": 900})
    try:
        page.goto(live_app, wait_until="networkidle")
        assert page.get_by_role("button", name="Meet a stranger").is_visible()
        assert page.locator("#home-availability").is_visible()
        page.locator("#open-review").click()
        page.locator("#review-panel").wait_for(state="visible")
        page.keyboard.press("Escape")
        page.locator("#review-panel").wait_for(state="hidden")
        page.screenshot(path=str(SCREENSHOTS / "home-desktop.png"), full_page=True)
    finally:
        page.close()


def test_same_phone_pass_and_reveal(chromium, live_app):
    page = chromium.new_page(viewport={"width":390, "height":844})
    try:
        page.goto(live_app)
        page.get_by_role("button", name="Same phone").click()
        page.get_by_role("button", name="Beach at sunrise").click()
        page.get_by_text("Pass the phone to player 2.").wait_for()
        assert "Beach at sunrise" not in page.locator("#pair-buttons").inner_text()
        page.get_by_role("button", name="I’m player 2").click()
        page.get_by_role("button", name="Live music at night").click()
        assert "Beach at sunrise" not in page.locator("#pair-question").inner_text()
        page.get_by_role("button", name="Reveal together").click()
        page.get_by_text("1. Beach at sunrise · 2. Live music at night").wait_for()
        page.get_by_role("button", name="Next round").click()
        page.get_by_text("You can learn one skill overnight.").wait_for()
    finally:
        page.close()


def test_private_invite_reveals_only_after_both_and_ends_for_both(chromium, live_app):
    host = chromium.new_context(viewport={"width":390, "height":844})
    guest = chromium.new_context(viewport={"width":1360, "height":900})
    third = chromium.new_context()
    try:
        a, b, outsider = host.new_page(), guest.new_page(), third.new_page()
        a.goto(live_app)
        a.get_by_role("button", name="Invite by link").click()
        a.get_by_role("button", name="Create a private game").click()
        link = a.get_by_role("textbox", name="Private game invite link").input_value()
        assert "/#game=" in link
        b.goto(link)
        b.get_by_role("button", name="Live music at night").click()
        b.get_by_text("Your answer is locked").wait_for()
        assert not b.get_by_text("Two different picks").is_visible()
        assert "#game=" not in b.url
        b.reload()
        b.get_by_text("Your answer is locked").wait_for()

        outsider.goto(link)
        outsider.get_by_text("This invite is unavailable or already used.").wait_for()

        a.get_by_role("button", name="Beach at sunrise").click()
        for page in (a, b):
            page.get_by_text("Two different picks").wait_for()
            assert "Beach at sunrise" in page.locator("#game-remote-actions dl").inner_text()
            assert "Live music at night" in page.locator("#game-remote-actions dl").inner_text()
        a.get_by_role("button", name="Next round").click()
        b.get_by_text("You can learn one skill overnight.").wait_for()
        assert not b.get_by_text("Two different picks").is_visible()
        b.get_by_role("button", name="End game for both").click()
        b.get_by_text("Game ended for both players.").wait_for()
        a.get_by_text("This game has ended or expired.", exact=False).wait_for()
    finally:
        host.close(); guest.close(); third.close()


def test_invite_expiry_with_test_clock():
    import games as game_state
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from unittest.mock import patch

    app = FastAPI()
    app.include_router(game_state.router)
    with patch.object(game_state, "TTL", .05), TestClient(app) as client:
        room = client.post("/api/games").json()
        route = "/api/games/" + room["gameId"]
        headers = {"Authorization": "Bearer " + room["token"]}
        assert client.get(route, headers=headers).status_code == 200
        time.sleep(.12)
        assert client.get(route, headers=headers).status_code == 404
        assert client.post(route + "/join", json={"code":room["code"]}).status_code == 404
