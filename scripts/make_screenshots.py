"""Take README screenshots of a running app (do this with REAL models, not demo ones).

    pip install playwright && playwright install chromium
    streamlit run app.py &              # in another terminal, with real models trained
    python scripts/make_screenshots.py  # writes docs/app_predict.png, docs/app_map.png, docs/app_compare.png
"""
import sys
import time

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 1700})
    page.goto(URL, wait_until="networkidle")
    page.wait_for_selector("text=Predicted median house value", timeout=60000)
    time.sleep(4)                                   # let charts and map tiles finish loading
    page.screenshot(path="docs/app_predict.png", clip={"x": 0, "y": 0, "width": 1280, "height": 1250})
    page.locator(".js-plotly-plot").nth(1).screenshot(path="docs/app_map.png")
    page.get_by_role("tab", name="Compare models").click()
    time.sleep(2)
    page.screenshot(path="docs/app_compare.png", clip={"x": 0, "y": 0, "width": 1280, "height": 1000})
    browser.close()
print("Saved docs/app_predict.png, docs/app_map.png, docs/app_compare.png")
