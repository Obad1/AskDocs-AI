"""Run with Python and Playwright Chromium. Uses only local synthetic orders.

    python tools/check_biz_drafts.py

Set BIZ_TEST_CHROMIUM to use an existing Chromium executable.
"""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


SITE = Path(__file__).resolve().parents[1] / "product-trials" / "index.html"


def check_orders(page):
    page.set_default_timeout(6000)
    page.goto(SITE.as_uri())
    page.fill("#orderCode", "ORD-A")
    page.fill("#customer", "My delivery is late")
    page.click("#inputStage summary")
    page.fill("#time", "2 pm")
    page.click("#draft")
    page.fill("#reply", "Order A arrives by 2 pm.")
    page.fill("#alias", "Case A")
    page.fill("#due", "2030-06-01T14:00")
    page.click("#saveCase")
    assert "ORD-A" in page.inner_text("#followups")
    page.click("#editDetails")

    # Changing the order alone used to let a merchant save A under B.
    page.fill("#orderCode", "ORD-B")
    assert page.is_disabled("#saveCase")
    assert page.is_disabled("#continueDraft")
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.click("#draft")
    assert page.is_visible("#inputStage")
    assert page.input_value("#alias") == "Case A"

    # Undo should recover the edited reply. Normalizing order codes must
    # match how they are stored in the follow-up list.
    page.fill("#orderCode", "ord-a")
    page.fill("#time", "7 pm")
    assert page.is_disabled("#continueDraft")
    page.fill("#time", "2 pm")
    page.click("#continueDraft")
    assert page.input_value("#reply") == "Order A arrives by 2 pm."
    page.click("#editDetails")

    page.fill("#customer", "The item is damaged")
    assert page.is_disabled("#continueDraft")
    page.fill("#orderCode", "ORD-B")
    page.fill("#time", "7 pm")
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#draft")
    assert page.input_value("#alias") == page.input_value("#due") == ""
    page.click("#goReview")
    assert "ORD-B" in page.inner_text("#reviewSummary")
    assert "7 pm" in page.input_value("#reviewReply")
    assert "Order A" not in page.input_value("#reviewReply")
    assert page.is_disabled("#copy") and page.is_disabled("#wa")
    page.check("#checkOrder")
    assert page.is_disabled("#wa")
    page.check("#checkPromise")
    assert page.is_enabled("#copy") and page.is_enabled("#wa")
    page.click("#saveCase")
    page.reload()
    rows = page.locator("#followups .ticket").all_inner_texts()
    assert len(rows) == 2
    assert any("ORD-A" in row and "Case A" in row and "2 pm" in row for row in rows)
    assert any("ORD-B" in row and "Case A" not in row and "7 pm" in row for row in rows)


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("BIZ_TEST_CHROMIUM"))
        for width in (390, 1366):
            page = browser.new_page(viewport={"width": width, "height": 844},
                                    is_mobile=width < 600, has_touch=width < 600)
            check_orders(page)
            page.close()
            print(f"Order isolation passed at {width}px")
        browser.close()
