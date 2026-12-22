import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import type { Prediction, WeightAdjustment } from "../../src/api";
import { WeightNotice } from "../../src/WeightNotice";
import { winProbability } from "../../src/format";

afterEach(cleanup);

function example(reason: WeightAdjustment["reason"]) {
  return {
    fighter_a: { label: "A", weight_class: "Flyweight" },
    fighter_b: { label: "B", weight_class: "Heavyweight" },
    model_fighter_a_probability: 0.7,
    model_fighter_b_probability: 0.3,
    weight_adjustment: {
      applied: reason === "applied",
      reason,
      division_gap: -7,
      threshold: 2,
      strength: 2,
      log_odds_shift: -1.6,
    },
  } as Prediction;
}

it("shows the original estimate and identifies the heavier fighter", () => {
  render(<WeightNotice result={example("applied")} />);
  expect(screen.getByText("7 divisions apart")).toBeTruthy();
  expect(screen.getByText(/favors B/)).toBeTruthy();
  expect(screen.getByText("70.0%")).toBeTruthy();
  expect(screen.getByText("30.0%")).toBeTruthy();
  expect(screen.getByRole("complementary", { name: "Manual weight adjustment" })).toBeTruthy();
});

it("distinguishes skipped rules without adding warnings to ordinary matchups", () => {
  const { rerender, container } = render(<WeightNotice result={example("unknown")} />);
  expect(screen.getByText(/standard division is unavailable/)).toBeTruthy();
  rerender(<WeightNotice result={example("incompatible")} />);
  expect(screen.getByText(/different division ladders/)).toBeTruthy();
  rerender(<WeightNotice result={example("below_threshold")} />);
  expect(container.textContent).toBe("");
  rerender(<WeightNotice result={{ ...example("applied"), weight_adjustment: undefined }} />);
  expect(container.textContent).toBe("");
});

it("keeps rounded estimates from implying certainty", () => {
  expect(winProbability(0.99994)).toBe(">99.9%");
  expect(winProbability(0.00006)).toBe("<0.1%");
  expect(winProbability(0.612)).toBe("61.2%");
});
