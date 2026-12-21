import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it } from "vitest";
import type { Fighter } from "../../src/api";
import { Comparison } from "../../src/Comparison";

afterEach(cleanup);

function fighter(label: string, performance?: Fighter["performance"]): Fighter {
  return {
    id: label,
    label,
    prediction_eligible: true,
    data_quality_flags: [],
    last_fight_date: null,
    stats: {
      age_years: 29.3,
      height_inches: 72,
      reach_inches: null,
      prior_fights: 4,
      prior_wins: 3,
      prior_losses: 1,
      prior_win_rate: 0.75,
      days_since_last_fight: 130,
    },
    performance,
  };
}

it("preserves the physical comparison and record without extended stats", () => {
  const { container } = render(<Comparison a={fighter("A")} b={fighter("B", null)} />);

  expect(screen.getByRole("heading", { name: "Tale of the tape" })).toBeDefined();
  expect(screen.getAllByText("75.0%")).toHaveLength(2);
  expect(screen.getAllByText("—")).toHaveLength(2);
  expect(container.querySelectorAll("details")).toHaveLength(0);
});

it("opens native sections and distinguishes missing values from zeros", async () => {
  const user = userEvent.setup();
  const a = fighter("Alpha", { sig_strikes_landed_per_min: 0, sig_strike_defense: 0.7 });
  const b = fighter("Beta", { sig_strikes_landed_per_min: null, sig_strike_defense: 0.66 });

  render(<Comparison a={a} b={b} />);
  const toggle = screen.getByText("Striking");
  expect(toggle.closest("details")?.open).toBe(false);
  await user.click(toggle);

  const table = within(screen.getByRole("table", { name: "Striking" }));
  expect(table.getByRole("columnheader", { name: "Alpha" })).toBeDefined();
  expect(table.getByText("70.0%")).toBeDefined();
  const row = table.getByText("Significant strikes landed / min").closest("tr")!;
  expect(within(row).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["0.00", "—"]);
  await user.click(toggle);
  expect(toggle.closest("details")?.open).toBe(false);
});

it("displays signed adjustments, duration and Elo and preserves fighter order on swap", async () => {
  const user = userEvent.setup();
  const a = fighter("A", {
    adjusted_takedown_defense: -0.048,
    adjusted_sig_strikes_absorbed_per_min: 0.22,
    avg_fight_seconds: 119.7,
    elo_rating: 1539.8,
  });
  const b = fighter("B", { adjusted_takedown_defense: 0.033, avg_fight_seconds: null });

  const { rerender } = render(<Comparison a={a} b={b} />);
  await user.click(screen.getByText("Opponent-adjusted performance"));
  await user.click(screen.getByText("Finishing"));
  await user.click(screen.getByText("Elo ratings"));
  expect(screen.getByText("2:00")).toBeDefined();
  expect(screen.getByText("1540")).toBeDefined();
  expect(screen.getByText("+0.22")).toBeDefined();

  const row = screen.getByText("Takedown defense gain").closest("tr")!;
  const values = () => within(row).getAllByRole("cell").map((cell) => cell.textContent);
  expect(values()).toEqual(["−4.80 pp", "+3.30 pp"]);
  rerender(<Comparison a={b} b={a} />);
  expect(values()).toEqual(["+3.30 pp", "−4.80 pp"]);
});
