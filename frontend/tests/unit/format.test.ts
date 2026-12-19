import { it, expect } from "vitest";
import { height, percent, available, dateLabel } from "../../src/format";

it("formats inches and rounds percentages", () => {
  expect(height(76)).toBe("6′ 4″");
  expect(percent(0.79531)).toBe("79.5%");
});

it("keeps zero distinct from missing", () => {
  expect(available(null)).toBe("—");
  expect(available(0)).toBe("0");
});

it("preserves the calendar date across time zones", () => expect(dateLabel("2026-08-29")).toBe("Aug 29, 2026"));
