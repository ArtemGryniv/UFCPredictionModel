import { test, expect, type Page } from "@playwright/test";

async function layout(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);

  for (const el of await page.locator("h1,h2,button,input,.chart").all()) {
    const rect = await el.boundingBox();
    if (rect) {
      expect(rect.x).toBeGreaterThanOrEqual(-1);
      expect(rect.x + rect.width).toBeLessThanOrEqual(page.viewportSize()!.width + 1);
    }
  }
}

for (const [width, height] of [
  [320, 568],
  [375, 667],
  [390, 844],
  [430, 932],
  [768, 1024],
  [1280, 720],
  [1366, 768],
  [1440, 900],
  [1920, 1080],
  [2560, 1440],
]) {
  test.describe(String(width), () => {
    test.use({
      viewport: { width, height },
      hasTouch: width <= 768,
      reducedMotion: "reduce",
    });
    test("search, compare, clear and evaluate", async ({ page }, info) => {
      await page.goto("/");
      await expect(page.locator("footer")).toContainText("Data through");

      const capture = async (name: string) => {
        await layout(page);
        await page.screenshot({
          path: info.outputPath(name + ".png"),
          fullPage: true,
          animations: "disabled",
        });
      };

      const predict = page.getByRole("button", { name: "Predict fight" });
      await expect(predict).toBeDisabled();

      for (const [color, name] of [
        ["Red", "Jon Jones"],
        ["Blue", "Daniel Cormier"],
      ]) {
        const box = page.getByRole("combobox", { name: color + " corner" });
        await box.fill(name);
        const option = page.getByRole("option", { name, exact: true });
        await expect(option).toBeVisible();
        if (color === "Red") await capture("search");
        if (width <= 768) await option.tap();
        else await option.click();
        await expect(page.getByRole("heading", { name, exact: true })).toBeVisible();
      }

      const pending = page.waitForResponse((r) => r.url().endsWith("/predictions"));
      await predict.click();

      const data = await (await pending).json();
      const probs = page.locator("em");
      const values = [data.fighter_a_probability, data.fighter_b_probability].map(
        (n) => (100 * n).toFixed(1) + "%",
      );
      await expect(probs).toHaveText(values);
      expect(Object.keys(data.features)).toHaveLength(48);
      expect(data.explanation.contributions).toHaveLength(48);
      const factors = page.getByRole("region", { name: "Prediction factors" });
      await expect(factors).toBeVisible();
      await factors.locator("summary").click();
      await expect(factors).toContainText("log odds");
      await expect(page.locator("main")).not.toContainText("phase7-v1");
      await expect(page.locator(".result a")).toHaveCount(0);
      const lines = await page.locator("main > .note").evaluate((node) =>
        Math.round(node.getBoundingClientRect().height / parseFloat(getComputedStyle(node).lineHeight)),
      );
      if (width >= 1280) expect(lines).toBe(1);
      if (width <= 430) expect(lines).toBeGreaterThan(1);
      await capture("prediction");
      const groups = page.locator(".comparison details");
      await expect(groups).toHaveCount(6);
      for (const group of await groups.all()) {
        await group.locator("summary").click();
        await expect(group.locator("table")).toBeVisible();
      }
      await capture("expanded");

      await expect(page.getByRole("button", { name: "Swap fighters" })).toHaveCount(0);
      await page.getByLabel("Clear Red corner").click();
      await expect(predict).toBeDisabled();
      await expect(probs).toHaveCount(0);
      await expect(factors).toHaveCount(0);

      await page.getByRole("link", { name: "Model Performance" }).click();

      const model = await (await page.request.get("/api/v1/models/current")).json();
      await expect(page.locator(".numbers")).toContainText((100 * model.evaluation.accuracy).toFixed(1) + "%");
      await expect(page.locator(".chart .recharts-line-curve").first()).toBeVisible();
      await expect(page.getByText("Predicted win probability", { exact: true })).toBeVisible();
      await expect(page.getByText("Actual win rate", { exact: true })).toBeVisible();
      await capture("metrics");

      const note = page.getByRole("link", { name: "A Personal Note" });
      await note.click();
      await expect(note).toHaveAttribute("aria-current", "page");
      await expect(page.getByRole("heading", { name: "A Personal Note" })).toBeVisible();
      await expect(page.locator("footer")).toHaveCount(0);
      await capture("note");
    });
  });
}

test("offline error and recovery", async ({ page }) => {
  await page.route("**/api/v1/**", (r) => r.abort());
  await page.goto("/");
  await expect(page.getByRole("alert")).toContainText("API unavailable");

  await page.unrouteAll();

  await page.getByText("Retry").click();
  await expect(page.locator("footer")).toContainText("Data through");

  let predictionRequests = 0;
  page.on("request", (request) => {
    if (request.url().endsWith("/predictions")) predictionRequests++;
  });
  await page.getByText("Try Makhachev vs. Garry").click();
  await expect(page.locator(".comparison")).toContainText("Islam Makhachev");
  await expect(page.locator(".comparison")).toContainText("Ian Machado Garry");
  await expect(page.locator(".result")).toHaveCount(0);
  expect(predictionRequests).toBe(0);
  await page.getByRole("button", { name: "Predict fight" }).click();
  await expect(page.locator(".result h2").first()).toContainText("Islam Makhachev");
  await expect(page.locator(".result h2").last()).toContainText("Ian Machado Garry");
});

test("failed prediction can be retried without losing the fighters", async ({ page }) => {
  await page.goto("/");

  await page.getByText("Try Makhachev vs. Garry").click();
  await expect(page.locator(".comparison")).toContainText("Islam Makhachev");
  await expect(page.locator(".comparison")).toContainText("Ian Machado Garry");
  await expect(page.locator(".result")).toHaveCount(0);

  await page.route("**/predictions", (r) =>
    r.fulfill({
      status: 503,
      json: { detail: { message: "Model unavailable" } },
    }),
  );

  await page.getByText("Predict fight", { exact: true }).click();
  await expect(page.getByRole("alert")).toHaveText("Model unavailable");
  await expect(page.locator("em")).toHaveCount(0);

  await page.unrouteAll();

  await page.getByText("Predict fight", { exact: true }).click();
  await expect(page.locator("em")).toHaveCount(2);
});

for (const width of [375, 1280]) {
  test("weight mismatch and reverse at " + width, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 850 });
    await page.goto("/");
    for (const [corner, name] of [["Red", "Jon Jones"], ["Blue", "Alexander Volkanovski"]]) {
      await page.getByRole("combobox", { name: corner + " corner" }).fill(name);
      await page.getByRole("option", { name, exact: true }).click();
    }

    await expect(page.locator(".division-row")).toContainText("Heavyweight");
    await expect(page.locator(".division-row")).toContainText("Featherweight");
    const notice = page.getByLabel("Manual weight adjustment");
    const probabilities = page.locator(".result em");
    await page.getByRole("button", { name: "Predict fight" }).click();
    await expect(notice).toContainText("5 divisions apart");
    await expect(notice).toContainText("favors Jon Jones");
    await expect(page.locator(".manual-factor")).toContainText("+1.28");
    const original = await page.locator(".original-odds b").allTextContents();
    const adjusted = await probabilities.allTextContents();
    expect(original).toHaveLength(2);
    expect(adjusted).not.toEqual(original);
    await layout(page);
    await page.screenshot({ path: info.outputPath("mismatch.png"), fullPage: true, animations: "disabled" });

    await page.getByRole("button", { name: "Reset" }).click();
    await expect(notice).toHaveCount(0);
    for (const [corner, name] of [["Red", "Alexander Volkanovski"], ["Blue", "Jon Jones"]]) {
      await page.getByRole("combobox", { name: corner + " corner" }).fill(name);
      await page.getByRole("option", { name, exact: true }).click();
    }
    await page.getByRole("button", { name: "Predict fight" }).click();
    await expect(probabilities).toHaveText(adjusted.reverse());
    await expect(page.locator(".original-odds b")).toHaveText(original.reverse());
    await expect(page.locator(".manual-factor")).toContainText("-1.28");
    await layout(page);
  });
}

test("explore confidence, rankings and historical picks", async ({ page }) => {
  await page.goto("/metrics");
  await expect(page.getByText("Benchmark comparison")).toHaveCount(0);
  await expect(page.locator(".band span:first-child")).toHaveText(["50% - 60%", "60% - 70%", "70% - 80%", "80%+"]);
  const features = page.locator(".importance [aria-pressed]");
  await features.nth(1).hover();
  const color = () => features.nth(1).evaluate((node) => getComputedStyle(node).color);
  const hoverColor = await color();
  await features.nth(1).click();
  await expect(features.nth(1)).toHaveAttribute("aria-pressed", "true");
  expect(await color()).not.toBe(hoverColor);
  await expect(page.locator(".importance [aria-live]")).not.toContainText("Control time share");

  const slider = page.getByRole("slider");
  const readout = page.locator(".readout");
  await expect(readout).toContainText("100 / 132");
  await expect(readout).toContainText("75.8%");
  await slider.press("Home");
  await expect(readout).toContainText("333 / 521");
  await slider.press("End");
  await expect(page.locator(".explorer")).toContainText("No test fights");
  await page.getByRole("button", { name: "Set minimum confidence to 70%" }).click();
  await expect(slider).toHaveValue("70");
  await expect(page.locator(".chart .recharts-line-curve")).toHaveCount(3);

  const cardHeights = () => page.locator(".charts > .panel").evaluateAll((cards) =>
    cards.map((card) => card.getBoundingClientRect().height),
  );
  const [importanceHeight, calibrationHeight] = await cardHeights();
  expect(importanceHeight).toBe(calibrationHeight);

  await page.getByText("View all 48 features").click();
  await expect(page.locator(".importance [aria-pressed]")).toHaveCount(48);
  const [expanded, calibration] = await cardHeights();
  expect(expanded).toBeGreaterThan(calibration);
  await features.last().click();
  await page.getByText("Show top five").click();
  await expect(page.locator(".importance [aria-pressed=true]")).toHaveCount(1);
  expect(await cardHeights()).toEqual([importanceHeight, calibrationHeight]);

  const history = page.locator(".history");
  await history.getByText("Next →").click();
  await expect(history).toContainText("9–16 of 521");
  await page.getByLabel("History confidence").selectOption("70");
  await expect(history).toContainText("1–8 of 132");
  await page.getByLabel("Pick result").selectOption("Correct");
  await expect(history).toContainText("1–8 of 100");
  await history.getByText("Clear filters").click();
  await page.getByLabel("Pick result").selectOption("Even");
  await expect(history.locator("tbody tr")).toHaveCount(2);
  await history.getByText("Clear filters").click();
  await history.getByLabel("Event", { exact: true }).selectOption({ index: 1 });
  await history.getByRole("searchbox").fill("Oliveira");
  await expect(history).toContainText("Diego Lopes");
  await history.getByRole("searchbox").fill("nonexistent");
  await expect(history).toContainText("No fights match");
  await page.getByText("Technical evaluation metrics").click();
  await expect(page.getByText(/ROC AUC/)).toBeVisible();
  await page.getByText("Training and testing").click();
  await expect(page.locator(".periods")).toContainText("8,353");
});

test("personal note links are accessible by keyboard and lead to the expected destinations", async ({ page, browserName }) => {
  await page.goto("/personal-note");
  const destinations = [
    "https://siebelschool.illinois.edu/academics/courses/cs361",
    "https://github.com/Greco1899/scrape_ufc_stats",
    "mailto:artem.gryniv17@gmail.com",
    "https://www.linkedin.com/in/artem-gryniv-b13542359/",
    "https://github.com/ArtemGryniv/UFCPredictionModel",
  ];

  await page.getByRole("link", { name: "A Personal Note" }).focus();
  const links = page.getByRole("article").getByRole("link");
  await expect(links).toHaveCount(destinations.length);
  for (const [index, url] of destinations.entries()) {
    // macOS WebKit uses Option+Tab to include links in keyboard traversal by default.
    await page.keyboard.press(browserName === "webkit" && process.platform === "darwin" ? "Alt+Tab" : "Tab");
    const link = links.nth(index);
    await expect(link).toBeFocused();
    await expect(link).toHaveAttribute("href", url);
  }
});
