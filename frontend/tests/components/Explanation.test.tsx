import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it } from "vitest";
import { Explanation } from "../../src/Explanation";
import type { Prediction } from "../../src/api";

afterEach(cleanup);

function term(label: string, log_odds: number, imputed = false) {
  return { feature: label.toLowerCase(), label, log_odds, imputed };
}

const result = {
  fighter_a: { id: "A", label: "Ana" },
  fighter_b: { id: "B", label: "Bea" },
  explanation: {
    intercept: 0,
    contributions: [
      term("Height", 0.07),
      term("Age", -0.2),
      term("Defense", 0.1),
      term("Elo", 0.5),
      term("Streak", 0.03),
      term("Reach", 0.6, true),
    ],
  },
} as Prediction;

it("orders the strongest measured factors on a common scale", () => {
  render(<Explanation result={result} />);
  expect(screen.getByText("Favors Ana")).toBeTruthy();
  expect(screen.getByText("Favors Bea")).toBeTruthy();

  const [a, b] = screen.getAllByRole("list");
  const terms = within(a).getAllByRole("listitem");
  expect(terms.map((item) => item.textContent)).toEqual(["Elo+0.500", "Defense+0.100", "Height+0.070"]);
  expect(within(b).getByText("−0.200")).toBeTruthy();
  expect(b.querySelector<HTMLElement>(".factor-meter div")?.style.width).toBe("40%");
  expect(screen.queryByText("Reach")).toBeNull();
});

it("explains signs, log odds and imputation on request", async () => {
  render(<Explanation result={result} />);
  const summary = screen.getByText("How to read these numbers");
  await userEvent.click(summary);
  expect(summary.closest("details")?.open).toBe(true);
  expect(screen.getByText(/log odds/)).toBeTruthy();
  expect(screen.getByText(/training medians/)).toBeTruthy();
});

it("handles a neutral result and hides the section on a legacy response", () => {
  const explanation = { intercept: 0, contributions: [term("Age", 0)] };
  const { rerender } = render(<Explanation result={{ ...result, explanation }} />);
  expect(screen.getAllByText("No sizable factors on this side.")).toHaveLength(2);

  rerender(<Explanation result={{ ...result, explanation: null }} />);
  expect(screen.queryByRole("region")).toBeNull();
});
