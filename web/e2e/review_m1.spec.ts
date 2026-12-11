import { expect, test, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** Set E2E_SCREENSHOTS=1 to refresh the README and PR screenshots in docs/img/. */
const SHOTS = process.env.E2E_SCREENSHOTS ? fileURLToPath(new URL("../../docs/img/", import.meta.url)) : null;
const SECTIONS = [
  ["problem", "Problem understanding"], ["paper", "Contributions of the CSAbstruct paper"], ["dataset", "Dataset details"],
  ["model", "Model details"], ["training", "Training details"], ["sota", "Baselines and published state of the art"],
  ["results", "Results and analysis"],
] as const;

async function shot(page: Page, name: string, locator?: string) {
  if (!SHOTS) return;
  mkdirSync(SHOTS, { recursive: true });
  const path = `${SHOTS}${name}.png`;
  if (locator) await page.locator(locator).screenshot({ path });
  else await page.screenshot({ path });
}

test.use({ deviceScaleFactor: SHOTS ? 2 : 1 });

test("M1 review: walk the seven sections and run the live demo on the trained checkpoint", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));

  await page.goto("/");
  await page.getByRole("button", { name: "Model reviews" }).click();
  await page.getByRole("list", { name: "Model review pages" }).getByRole("link", { name: /M1/ }).click();
  await expect(page).toHaveURL(/\/review\/m1$/);
  await expect(page.getByRole("heading", { level: 1, name: "M1 · Role Classifier" })).toBeVisible();
  await expect(page.getByRole("heading", { level: 2, name: "Results and analysis" })).toBeAttached();
  await shot(page, "m1_review_top");

  const nav = page.getByRole("navigation", { name: "Sections" });
  for (const [id, title] of SECTIONS) {
    await nav.locator(`a[href="#${id}"]`).click();
    await expect(page.getByRole("heading", { level: 2, name: title })).toBeInViewport();
    await expect(page).toHaveURL(new RegExp(`#${id}$`));
    await expect(nav.locator(`a[href="#${id}"]`)).toHaveAttribute("aria-current", "true");
  }

  // Results come from results/ via the API, not from the page.
  await expect(page.getByTestId("metric-best")).toContainText("±");
  await expect(page.getByTestId("published-table")).toContainText("not directly comparable");
  await page.getByRole("radio", { name: "Row-normalised" }).click();
  await expect(page.getByTestId("cm-0-0")).toContainText("%");
  await shot(page, "m1_review_results", "#results");

  await nav.locator('a[href="#model"]').click();
  await page.getByRole("button", { name: /Context BiLSTM/ }).click();
  await expect(page.getByTestId("arch-detail")).toContainText("Why it is there");
  await shot(page, "m1_review_model", "#model");

  // Live demo: the real checkpoint labels the sentences (a tiny fixture model on CI).
  await nav.locator('a[href="#problem"]').click();
  const demo = page.getByTestId("live-demo");
  await demo.getByRole("textbox").fill("Prior work studies parsing of documents. In this paper we aim to verify claims. We train a bidirectional LSTM encoder.");
  await demo.getByRole("button", { name: /Label sentences/ }).click();
  const predictions = demo.getByRole("list", { name: "Predicted roles" }).getByRole("listitem");
  await expect(predictions).toHaveCount(3);
  await expect(predictions.first()).toContainText("confidence");
  await expect(demo).toContainText("live prediction of the trained M1 checkpoint");
  await shot(page, "m1_review_demo", '[data-testid="live-demo"]');

  // Presentation mode enlarges type and hides non-essential chrome; the light theme works too.
  const before = Number(await page.evaluate("parseFloat(getComputedStyle(document.documentElement).fontSize)"));
  await page.getByRole("button", { name: "Presentation mode" }).click();
  const after = Number(await page.evaluate("parseFloat(getComputedStyle(document.documentElement).fontSize)"));
  expect(after).toBeGreaterThan(before);
  await expect(page.getByRole("navigation", { name: "Breadcrumb" }).getByText("Model reviews")).toBeHidden();
  await nav.locator('a[href="#dataset"]').click();
  await expect(page.getByRole("heading", { level: 2, name: "Dataset details" })).toBeInViewport();
  await page.waitForTimeout(600);
  await shot(page, "m1_review_presentation");
  await page.getByRole("button", { name: "Presentation mode" }).click();
  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await nav.locator('a[href="#sota"]').click();
  await expect(page.getByRole("heading", { level: 2, name: "Baselines and published state of the art" })).toBeInViewport();
  await page.waitForTimeout(600);
  await shot(page, "m1_review_light");

  expect(errors).toEqual([]);
});
