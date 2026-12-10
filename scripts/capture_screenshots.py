"""Capture screenshots of all 4 Streamlit tabs for README docs."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from playwright.async_api import async_playwright

OUT = Path("docs/screenshots")
OUT.mkdir(parents=True, exist_ok=True)

URL = "http://localhost:8501"
TEST_IMAGE_ID = None  # will pick first available


async def wait_for_streamlit(page, timeout: float = 30.0) -> None:
    """Wait until Streamlit finishes initial render."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        # Streamlit renders a header element when ready
        if await page.locator("header").count() > 0:
            # Give React a moment to settle
            await asyncio.sleep(2)
            return
        await asyncio.sleep(1)
    raise TimeoutError("Streamlit did not become ready")


async def click_tab(page, label: str) -> None:
    """Click a Streamlit tab by its visible label."""
    # Streamlit tabs are buttons with role=tab containing the label text
    locator = page.get_by_role("tab", name=label)
    await locator.click()
    await asyncio.sleep(2)  # let content render


async def select_test_image_and_generate(page) -> None:
    """On Caption Studio: pick first test image, generate caption, capture heatmap."""
    # Make sure "Test sample" is selected (not "Upload")
    test_sample_radio = page.get_by_label("Image source").get_by_text("Test sample")
    if await test_sample_radio.count() > 0:
        await test_sample_radio.click()
        await asyncio.sleep(1)

    # Select first test image from dropdown
    dropdown = page.get_by_label("Test image")
    if await dropdown.count() > 0:
        await dropdown.click()
        await asyncio.sleep(1)
        # Click first option
        first_option = page.locator('[role="option"]').first
        if await first_option.count() > 0:
            await first_option.click()
            await asyncio.sleep(1)

    # Click Generate caption
    generate_btn = page.get_by_role("button", name="Generate caption")
    if await generate_btn.count() > 0:
        await generate_btn.click()
        # Wait for caption to appear
        deadline = time.time() + 30
        while time.time() < deadline:
            if await page.get_by_text("Generated caption").count() > 0:
                break
            await asyncio.sleep(1)
        await asyncio.sleep(2)


async def main() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1440, "height": 900})
        page = await context.new_page()

        print(f"Navigating to {URL} ...")
        await page.goto(URL, wait_until="networkidle")
        await wait_for_streamlit(page)
        print("Streamlit ready.")

        # ---- Tab 1: Caption Studio ----
        print("Capturing Caption Studio ...")
        await click_tab(page, "Caption Studio")
        await select_test_image_and_generate(page)
        await page.screenshot(path=OUT / "caption_studio.png", full_page=True)
        print("  saved caption_studio.png")

        # ---- Tab 2: Training & Metrics ----
        print("Capturing Training & Metrics ...")
        await click_tab(page, "Training & Metrics")
        await page.screenshot(path=OUT / "training_metrics.png", full_page=True)
        print("  saved training_metrics.png")

        # ---- Tab 3: Gallery ----
        print("Capturing Gallery ...")
        await click_tab(page, "Gallery")
        await page.screenshot(path=OUT / "gallery.png", full_page=True)
        print("  saved gallery.png")

        # ---- Tab 4: About ----
        print("Capturing About ...")
        await click_tab(page, "About")
        await page.screenshot(path=OUT / "about.png", full_page=True)
        print("  saved about.png")

        await context.close()
        await browser.close()
        print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
