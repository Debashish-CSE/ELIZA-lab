"""Accessibility audit (axe-core) of every tab in light and dark mode, plus node settings, command palette and a saved model.
Not part of CI (needs a browser). Setup once:  pip install playwright axe-playwright-python && python -m playwright install chromium
Run with the backend (python run.py) and the frontend (cd frontend && npm run dev) both running:  python tests/a11y_audit.py [http://localhost:5173]
Exits with 1 if any rule is violated."""
import sys, time
from playwright.sync_api import sync_playwright
from axe_playwright_python.sync_playwright import Axe

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5173"; bad = {}
TABS = ("Projects", "Workflow", "Datasets", "Paper to flow", "RAG", "Experiments", "Models", "Notebooks", "Settings")
def check(page, where):
    for v in Axe().run(page).response["violations"]:
        bad.setdefault((v["id"], v["impact"], v["help"]), set()).add(where)
with sync_playwright() as p:
    b = p.chromium.launch(); g = b.new_page(viewport={"width": 1440, "height": 900}); g.add_init_script("localStorage.tour='1'; localStorage.gs='1'"); g.goto(URL); g.wait_for_selector("nav")
    for theme in ("light", "dark"):
        if theme == "dark": g.locator("nav button", has_text="Dark").click()
        for t in TABS:
            g.locator("nav button", has_text=t).first.click(); time.sleep(.8); check(g, f"{theme}/{t}")
        g.locator("nav button", has_text="Workflow").first.click(); time.sleep(.5)
        for node in ("Dataset", "Model"): g.locator(".react-flow__node", has_text=node).first.click(); time.sleep(.4); check(g, f"{theme}/node {node}")
        g.keyboard.press("Control+k"); time.sleep(.4); check(g, f"{theme}/command palette"); g.keyboard.press("Escape")
    b.close()
for (rule, impact, help_), where in sorted(bad.items()): print(f"{impact:9} {rule}: {help_}  [{', '.join(sorted(where))}]")
print("ACCESSIBILITY AUDIT", "FAILED" if bad else "PASSED"); sys.exit(1 if bad else 0)
