import { Comparison, Result } from "../../src/Predictor";
import { MemoryRouter } from "react-router-dom";
import { afterEach, it, expect, vi } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FighterSearch } from "../../src/FighterSearch";
import { api, type Fighter } from "../../src/api";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const f: Fighter = {
  last_fight_date: null,
  stats: {
    age_years: 33,
    height_inches: 76,
    reach_inches: null,
    prior_fights: 1,
    prior_wins: 1,
    prior_losses: 0,
    prior_win_rate: 1,
    days_since_last_fight: 100,
  },
  id: "1",
  label: "Jones",
  prediction_eligible: true,
  data_quality_flags: [],
};

function setup(other?: string) {
  const onSelect = vi.fn();
  render(<FighterSearch selected={null} color="Red" other={other} onSelect={onSelect} />);
  return {
    box: screen.getByRole("combobox"),
    user: userEvent.setup(),
    onSelect,
  };
}

it("debounces rapid input and supports keyboard selection", async () => {
  const search = vi.spyOn(api, "search").mockResolvedValue({ items: [f] });
  vi.spyOn(api, "fighter").mockResolvedValue(f);

  const { box, user, onSelect } = setup();

  await user.type(box, "Jones");
  await screen.findByRole("option");

  expect(search).toHaveBeenCalledTimes(1);
  await user.keyboard("{ArrowDown}");
  expect(box.getAttribute("aria-activedescendant")).toBe(screen.getByRole("option").id);
  await user.keyboard("{Escape}");
  expect(box.hasAttribute("aria-activedescendant")).toBe(false);
  expect(box.hasAttribute("aria-controls")).toBe(false);
  await user.keyboard("{ArrowDown}{Enter}");

  expect(onSelect).toHaveBeenCalledWith(f);
});

it("blocks duplicates and insufficient history", async () => {
  vi.spyOn(api, "search").mockResolvedValue({
    items: [f, { ...f, id: "2", prediction_eligible: false }],
  });

  const { box, user } = setup("1");

  await user.type(box, "Jones");

  for (const option of await screen.findAllByRole("option"))
    expect((option as HTMLButtonElement).disabled).toBe(true);
});

it("discards an old response after the query changes", async () => {
  let finish!: (data: { items: (typeof f)[] }) => void;
  vi.spyOn(api, "search")
    .mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    )
    .mockResolvedValue({ items: [] });

  const { box, user } = setup();

  await user.type(box, "J");
  await vi.waitFor(() => expect(finish).toBeDefined());
  await user.type(box, "xyz");
  await screen.findByText("No fighters found.");

  finish({ items: [f] });
  await new Promise((resolve) => setTimeout(resolve, 10));

  expect(screen.queryByRole("option")).toBeNull();
});

it("shows a search error", async () => {
  vi.spyOn(api, "search").mockRejectedValue(new Error("Unavailable"));

  const { box, user } = setup();

  await user.type(box, "Jo");
  await screen.findByText("Unavailable");
});

it("renders missing reach as unavailable and keeps both probabilities labeled", () => {
  const b = { ...f, label: "Cormier", id: "2" };
  render(
    <MemoryRouter>
      <Comparison a={f} b={b} />
      <Result
        result={{
          fighter_a: f,
          fighter_b: b,
          fighter_a_probability: 0.675,
          fighter_b_probability: 0.325,
          model_version: "v1",
          data_through: "2026-08-29",
          feature_as_of: "2026-08-30",
        }}
      />
    </MemoryRouter>,
  );

  expect(screen.getAllByText("—")).toHaveLength(2);
  expect(screen.getByText("67.5%").parentElement?.textContent).toContain("Jones");

  expect(screen.getByText("32.5%").parentElement?.textContent).toContain("Cormier");
});
