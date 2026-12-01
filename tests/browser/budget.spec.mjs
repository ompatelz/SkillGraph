import { expect, test } from "@playwright/test";

test("keeps the synthetic lab under the transfer budget with no third-party requests", async (
  { page, request },
) => {
  const urls = new Set();
  page.on("request", (request) => urls.add(request.url()));
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Reveal response" })).toBeVisible();

  const origin = new URL(page.url()).origin;
  expect([...urls].every((url) => new URL(url).origin === origin)).toBe(true);
  const responses = await Promise.all(
    ["/", "/styles.css", "/app.js", "/favicon.svg", "/report.json", "/chivo-latin.woff2"]
      .map((path) => request.get(path)),
  );
  expect(responses.every((response) => response.ok())).toBe(true);
  const bodies = await Promise.all(responses.map((response) => response.body()));
  expect(bodies.reduce((size, body) => size + body.length, 0)).toBeLessThan(100 * 1024);
});
