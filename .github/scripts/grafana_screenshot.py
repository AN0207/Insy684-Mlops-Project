"""Save a full-page screenshot of the hotel Grafana dashboard (used in CI).

Usage: python .github/scripts/grafana_screenshot.py docs/images/grafana-normal.png
"""

import sys

from playwright.sync_api import sync_playwright

URL = "http://localhost:3000/d/hotel-monitoring/?orgId=1&kiosk&from=now-15m&to=now&refresh=5s"

with sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1700}, device_scale_factor=1)
    page.goto(URL, wait_until="load", timeout=60_000)
    page.wait_for_timeout(25_000)  # Let every panel finish querying and drawing.
    page.screenshot(path=sys.argv[1], full_page=True)
    browser.close()
print(f"Saved {sys.argv[1]}")
