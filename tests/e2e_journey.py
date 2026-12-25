"""End-to-end test of the main user journey in a real browser.
Not part of CI (needs a browser). Setup once:  pip install playwright && python -m playwright install chromium
Run with the backend (python run.py) and the frontend (cd frontend && npm run dev) both running:  python tests/e2e_journey.py [http://localhost:5173]
Journey: demo data -> inspect -> build a workflow by clicking steps -> run -> result in Experiments -> advisor suggestion -> project -> command palette -> theme.
Exits 1 on the first failed step and prints which one."""
import sys, time
from playwright.sync_api import sync_playwright, expect

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5173"
def step(name): print("  ok:", name, flush=True)

with sync_playwright() as p:
    b = p.chromium.launch(); g = b.new_page(viewport={"width": 1440, "height": 900}); errors = []
    g.on("pageerror", lambda e: errors.append(str(e))); g.add_init_script("if(!sessionStorage.seen){localStorage.clear();sessionStorage.seen=1}"); g.goto(URL); g.wait_for_selector("nav")
    nav = lambda label: g.locator("nav button", has_text=label).first.click()
    try:
        expect(g.locator("[role=dialog][aria-labelledby=tour-title]")).to_be_visible(); expect(g.locator("#tour-title")).to_have_text("Welcome to ELIZA Lab"); g.keyboard.press("ArrowRight"); expect(g.locator("#tour-title")).to_have_text("Choose your research area"); step("first run shows the guided tour")
        g.keyboard.press("Escape"); expect(g.locator("[role=dialog][aria-labelledby=tour-title]")).to_have_count(0); expect(g.get_by_label("Getting started checklist")).to_be_visible(); step("tour can be skipped; checklist appears")
        g.get_by_role("button", name="Close checklist").click(); expect(g.get_by_label("Getting started checklist")).to_have_count(0); step("checklist can be closed")
        nav("Datasets"); g.get_by_role("button", name="Use demo data").click(); expect(g.get_by_text("demo-text").first).to_be_visible(); step("demo data registered")
        expect(g.get_by_text("Findings")).to_be_visible(); step("automatic data exploration shown")
        nav("Projects"); g.get_by_placeholder("New project name").fill("E2E project"); g.get_by_placeholder("Research question or goal").fill("Does it work?"); g.get_by_role("button", name="Create project").click()
        expect(g.locator("button", has_text="E2E project").first).to_be_visible(); step("project created and selected")
        nav("Workflow"); g.get_by_role("button", name="Lowercase").click(); g.get_by_role("button", name="TF-IDF word n-grams").click(); expect(g.locator(".react-flow__node", has_text="Lowercase")).to_be_visible(); step("steps added to the flow")
        g.locator(".react-flow__node", has_text="Dataset").first.click(); g.get_by_label("Training set").select_option(index=1); step("training set chosen")
        g.locator(".react-flow__node", has_text="Transformer").first.click(); g.get_by_label("Model", exact=True).select_option("logreg"); expect(g.locator(".react-flow__node", has_text="Logistic")).to_be_visible(); step("model switched to logistic regression")
        g.get_by_role("button", name="Run experiment").click(); expect(g.get_by_text("done").first).to_be_visible(timeout=60000); step("run finished")
        nav("Experiments"); expect(g.locator("tbody tr").first).to_be_visible(); g.locator("tbody tr").first.click(); expect(g.get_by_text("Suggested next experiments")).to_be_visible(); step("result and advisor suggestions shown")
        nav("Projects"); expect(g.get_by_text("1 experiments")).to_be_visible(); step("run recorded in the project")
        nav("Workflow"); nav("Assistant"); g.get_by_role("group", name="Suggested prompts").get_by_role("button", name="Quick baseline").click(); expect(g.get_by_role("button", name="Undo changes")).to_be_visible(); step("assistant suggestion applied to the canvas")
        g.get_by_label("Message to the assistant").fill("run it"); g.keyboard.press("Enter"); expect(g.get_by_role("button", name="Run now")).to_be_visible(); step("assistant asks for approval before running")
        g.get_by_role("button", name="Not now").click(); expect(g.get_by_text("Okay, nothing was started.")).to_be_visible(); step("declining starts nothing")
        g.keyboard.press("Control+k"); g.get_by_role("textbox", name="Command").fill("dark"); g.keyboard.press("Enter"); expect(g.locator("html.dark")).to_have_count(1); step("command palette switched the theme")
        assert not errors, errors; step("no uncaught page errors")
    except Exception as e:
        g.screenshot(path="e2e_failure.png", full_page=True); print("FAILED:", str(e)[:400], "(screenshot: e2e_failure.png)"); b.close(); sys.exit(1)
    b.close()
print("E2E JOURNEY PASSED")
