"""Record the demo video headlessly with Playwright + system Chrome.
Needs: streamlit replay running on :8599 (see replay_app.py). Output: a .webm in the given directory."""
import sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUTDIR = Path(sys.argv[1])
CASE = (HERE / "case_input.txt").read_text()
WALK = (HERE / "walkthrough.html").as_uri()
W, H = 1280, 800


def glide(page, total, steps=40, pause=0.06):
    for _ in range(steps):
        page.mouse.wheel(0, total / steps)
        time.sleep(pause)


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=str(OUTDIR),
                        record_video_size={"width": W, "height": H}, device_scale_factor=1)
    page = ctx.new_page()
    page.goto(WALK + "#intro"); time.sleep(5)
    page.goto("http://localhost:8599/", wait_until="networkidle")
    page.wait_for_selector("textarea", timeout=60000); time.sleep(2.5)
    page.mouse.move(640, 400)
    page.get_by_text("How this works, and its limits").click(); time.sleep(3.5)
    page.get_by_text("How this works, and its limits").click(); time.sleep(0.8)
    ta = page.locator("textarea").first
    ta.click(); ta.fill(""); time.sleep(0.6)
    for line in CASE.split("\n"):  # paste line by line so the viewer can follow
        ta.press_sequentially(line + "\n", delay=4)
    time.sleep(1.5)
    page.get_by_role("button", name="Build my appeal").click()
    page.get_by_text("Your appeal letter").wait_for(timeout=120000); time.sleep(3)
    page.mouse.move(900, 300); time.sleep(2.5)
    page.mouse.move(640, 500)
    glide(page, 520); time.sleep(2)
    big = page.locator("textarea").nth(1)  # the letter
    big.hover()
    for _ in range(6):
        page.mouse.wheel(0, 260); time.sleep(0.9)
    page.mouse.move(640, 120)
    glide(page, 700); time.sleep(2.5)
    glide(page, 700); time.sleep(2.5)
    glide(page, 800); time.sleep(2)
    page.goto(WALK + "#verify"); time.sleep(4)
    glide(page, 420, steps=30); time.sleep(4.5)
    glide(page, 420, steps=30); time.sleep(5)
    glide(page, 400, steps=30); time.sleep(3)
    page.goto(WALK + "#outro"); time.sleep(5.5)
    page.screenshot(path=str(OUTDIR / "end.png"))
    ctx.close(); b.close()
print("done")
