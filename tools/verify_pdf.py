"""Run with Playwright Chromium and reportlab. Uses only a disposable local PDF."""
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from reportlab.pdfgen import canvas
from playwright.sync_api import sync_playwright, expect

PAGES = [
    ("Registration closes on 15 March 2027.", "When does registration close?", "15 March 2027"),
    ("The database laboratory venue is Room B214.", "What is the database laboratory venue?", "Room B214"),
    ("The coursework contributes 35 percent of the final grade.",
     "What percentage does coursework contribute to the final grade?", "35 percent"),
]


def verify(browser, width, path):
    page = browser.new_page(viewport={"width": width, "height": 844},
                            is_mobile=width < 600, has_touch=width < 600)
    page.set_default_timeout(60000)
    page.goto("https://avamale-askdocs.onrender.com", wait_until="domcontentloaded")
    page.locator('input[type=file]').first.set_input_files(path)
    expect(page.locator('[data-page]')).to_have_count(3, timeout=120000)
    dock = page.get_by_role("navigation", name="Mobile workspace")
    for n, (_, question, value) in enumerate(PAGES + [
        ("", "Who is the department chair?", "could not find evidence")
    ], 1):
        if width <= 820:
            dock.get_by_text("Ask", exact=True).click()
        page.get_by_role("textbox", name="Ask your documents…").fill(question)
        run = page.get_by_role("button", name="Run", exact=True)
        run.click()
        reply = page.locator(".msg-ai").nth(n - 1)
        expect(reply).to_be_visible(timeout=15000)
        run.wait_for()
        assert value in reply.inner_text().split("Sources")[0]
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        if n > len(PAGES):
            assert "No source evidence" in reply.inner_text()
            continue
        assert f"Page {n}" in reply.inner_text()
        button = reply.get_by_text("View in source", exact=True)
        expect(button).to_have_count(1)
        button.click()
        target = page.locator(f'[data-page="{n}"]')
        expect(target).to_have_class(re.compile(r"\bring-4\b"), timeout=1800)
        assert value in target.inner_text()
    page.close()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        file = Path(tmp) / "course.pdf"
        pdf = canvas.Canvas(str(file))
        for fact, _, _ in PAGES:
            pdf.drawString(55, 700, fact)
            pdf.drawString(55, 650, "Please read the complete instructions carefully and keep this sheet for your records.")
            pdf.showPage()
        pdf.save()
        browser = pw.chromium.launch()
        for size in (390, 1366):
            verify(browser, size, file)
            print(f"Verified at width {size}")
        browser.close()
