import { expect, it } from "vitest";
import { fights, summarize } from "../../src/performanceData";
import report from "../../src/performance.json";

it("counts each test bout once and scores even calls at half credit", () => {
  expect(fights.filter((f) => f.result === "Even")).toHaveLength(2);
  expect(summarize(50)).toEqual({ count: 521, credit: 333, accuracy: 333 / 521, coverage: 1 });
  expect(summarize(70)).toMatchObject({ count: 132, credit: 100 });
  expect(summarize(90)).toMatchObject({ count: 0, accuracy: null });
});

it("partitions confidence bands without duplicating fights", () => {
  const bands = [summarize(50, 60), summarize(60, 70), summarize(70, 80), summarize(80)];
  expect(bands.map((b) => b.count)).toEqual([224, 165, 101, 31]);
  expect(bands.map((b) => b.credit)).toEqual([126, 107, 78, 22]);
});

it("keeps model selection separate from the final test", () => {
  expect(report.years.reduce((sum, y) => sum + y.fights, 0)).toBe(3485);
  expect(report.years.every((y) => y.year < 2026)).toBe(true);
  expect(fights.every((f) => f.date.startsWith("2026") && [f.a, f.b].includes(f.winner))).toBe(true);
  expect(new Set(report.features.map((f) => f.label)).size).toBe(48);
});
