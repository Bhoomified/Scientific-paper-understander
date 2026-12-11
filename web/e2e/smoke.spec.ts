import { expect, test } from "@playwright/test";
import { fileURLToPath } from "node:url";

const PDF = fileURLToPath(new URL("../../samples/2105.03011.pdf", import.meta.url));

test("upload a PDF, read the quick summary, click a citation and see its paragraph highlighted", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));

  // The extractive baseline is the generator that needs no language model; the app falls back to
  // BM25 and the lexical verifier on its own when the tiny checkpoints are missing (as in CI).
  await page.addInitScript(() => {
    localStorage.setItem("papertrace.choices", JSON.stringify({
      generator: "extractive", ollama_model: null, retriever: "m2", role_prior: true, verifier: "m4",
    }));
  });
  await page.goto("/");
  await page.getByTestId("pdf-input").setInputFiles(PDF);

  await expect(page).toHaveURL(/\/paper\//);
  await expect(page.getByRole("heading", { name: "TLDR" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Key points" })).toBeVisible();
  await expect(page.getByLabel("Generating")).toHaveCount(0);

  const chip = page.getByRole("button", { name: /^Show paragraph P\d+$/ }).first();
  const label = await chip.getAttribute("aria-label");
  const id = label!.replace("Show paragraph ", "");
  await chip.click();

  await expect(page.locator(`[data-testid="pdf-highlight"][data-paragraph="${id}"]`).first()).toBeVisible();
  expect(errors).toEqual([]);
});
