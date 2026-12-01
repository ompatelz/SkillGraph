import { expect, test } from "@playwright/test";

test("replays a prediction, then reveals and resets the outcome", async ({ page, request }) => {
  const response = await request.get("/report.json");
  expect(response.ok()).toBe(true);
  const report = await response.json();
  const unexpected = [];
  page.on("pageerror", (error) => unexpected.push(error.message));

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Knowledge tracing lab" })).toBeVisible();
  const reveal = page.getByRole("button", { name: "Reveal response" });
  const previous = page.getByRole("button", { name: "Previous event" });
  const next = page.getByRole("button", { name: "Next event" });
  await expect(reveal).toBeVisible();
  await expect(previous).toBeDisabled();
  await expect(page.locator("#response-status")).toHaveText(/hidden/i);

  await reveal.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#response-status")).toHaveText(
    report.replay[0].correct ? "Correct" : "Incorrect",
  );
  await expect(page.getByRole("button", { name: "Hide response" })).toBeFocused();

  await next.click();
  await expect(page).toHaveURL(/event=2/);
  await expect(page.locator("#response-status")).toHaveText(/hidden/i);
  await expect(previous).toBeEnabled();
  await expect(page.locator("#item-name")).toContainText(/subtract/i);
  await previous.click();
  await expect(previous).toBeDisabled();

  const metrics = page.getByRole("row", { name: /history logistic/i }).first();
  await expect(metrics).toBeVisible();
  await page.getByText("Log loss by slice", { exact: true }).click();
  await page.locator("#slice-model").selectOption("history");
  await expect(page.locator("#slice-caption")).toContainText("History logistic");
  expect(unexpected).toEqual([]);
});

test("plots measured calibration bins and preserves the selected event on reload", async (
  { page, request },
) => {
  const report = await (await request.get("/report.json")).json();
  await page.goto("/?event=3");
  await expect(page.locator("#item-name")).toContainText(/simplify fractions/i);
  await expect(page.locator("#item-prompt")).toHaveText("Simplify 18/24");
  await expect(page.getByRole("button", { name: "Reveal response" })).toBeVisible();
  await expect(page.locator("#response-status")).toHaveText(/hidden/i);
  const panel = page.getByRole("region", { name: "Probability calibration" });
  await expect(panel).toBeVisible();
  await panel.getByLabel("Calibration model").selectOption("item");
  const bins = report.models.find((model) => model.id === "item").calibration
    .filter((bin) => bin.events > 0);
  await expect(page.locator("#calibration-points .calibration-point")).toHaveCount(bins.length);
  await panel.getByText("Calibration data", { exact: true }).click();
  await expect(panel.getByRole("table", { name: "Item prior calibration bins" })).toBeVisible();
  await expect(page.locator("#calibration-bins tr")).toHaveCount(bins.length);
});

for (const width of [320, 375, 414, 768]) {
  test(`stays within the viewport at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/");
    await expect(page.getByRole("button", { name: "Reveal response" })).toBeVisible();
    const layout = await page.evaluate(() => ({
      root: document.documentElement.scrollWidth,
      body: document.body.scrollWidth,
      viewport: document.documentElement.clientWidth,
    }));
    expect(layout.root).toBeLessThanOrEqual(layout.viewport);
    expect(layout.body).toBeLessThanOrEqual(layout.viewport);
  });
}

test("shows a retry path when loading fails", async ({ page }) => {
  await page.route("**/report.json", (route) => route.abort(), { times: 1 });
  await page.goto("/");
  const retry = page.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible();
  await retry.click();
  await expect(page.getByRole("button", { name: "Reveal response" })).toBeVisible();
  await expect(retry).toBeHidden();
});

test("declines non-synthetic content", async ({ page, request }) => {
  const report = await (await request.get("/report.json")).json();
  await page.route("**/report.json", (route) => route.fulfill({
    json: { ...report, dataset: "local-csv" },
  }));
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Reveal response" })).toBeHidden();
});
