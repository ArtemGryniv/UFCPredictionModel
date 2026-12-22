import { useEffect, useRef, useState } from "react";
import { Search, X, UserRound } from "lucide-react";
import { api, type Fighter, type Summary } from "./api";
import { available, height, percent } from "./format";

type FighterSearchProps = {
  color: string;
  selected: Fighter | null;
  other?: string;
  onSelect: (f: Fighter | null) => void;
};

export function FighterSearch({ color, selected, other, onSelect }: FighterSearchProps) {
  const [query, setQuery] = useState("");
  const [items, setItems] = useState<Summary[]>([]);
  const [open, setOpen] = useState(false);
  const [index, setIndex] = useState(-1);
  const [status, setStatus] = useState("");

  const pending = useRef<AbortController | null>(null);

  useEffect(() => () => pending.current?.abort(), []);

  useEffect(() => {
    if (!open || !query.trim()) return;

    const controller = new AbortController();

    const timer = setTimeout(async () => {
      try {
        const result = await api.search(query.trim(), controller.signal);
        if (controller.signal.aborted) return;

        setItems(result.items);
        setStatus(result.items.length ? "" : "No fighters found.");
      } catch (e) {
        if (!controller.signal.aborted) setStatus((e as Error).message);
      }
    }, 250);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query, open]);

  async function choose(item: Summary) {
    if (!item.prediction_eligible || other === item.id) return;

    setOpen(false);
    setStatus("Loading profile…");

    const controller = new AbortController();
    pending.current = controller;

    try {
      const fighter = await api.fighter(item.id, controller.signal);
      if (!controller.signal.aborted) {
        setStatus("");
        onSelect(fighter);
      }
    } catch (e) {
      if (!controller.signal.aborted) setStatus((e as Error).message);
    }
  }

  const label = color + " corner";

  return (
    <section className={"corner " + color.toLowerCase()}>
      <div className="eyebrow flex items-center gap-2">
        <i />
        {label}
      </div>

      {selected ? (
        <>
          <div className="flex justify-between items-center gap-2">
            <h2>{selected.label}</h2>
            <button aria-label={"Clear " + label} onClick={() => onSelect(null)}>
              <X />
            </button>
          </div>

          <div className="profile">
            {selected.stats.prior_wins}W · {selected.stats.prior_losses}L <span>/</span>{" "}
            {available(selected.stats.prior_win_rate, percent)} wins <span>/</span>{" "}
            {available(selected.stats.height_inches, height)}
          </div>

          {selected.data_quality_flags.length > 0 && (
            <small>
              Missing data ·{" "}
              {selected.data_quality_flags.map((x) => x.replace("missing_", "").replaceAll("_", " ")).join(", ")}
            </small>
          )}
        </>
      ) : (
        <div
          className="picker"
          onBlur={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false);
          }}
        >
          <div className="input">
            <Search size={19} />
            <input
              role="combobox"
              aria-label={label}
              aria-expanded={open}
              aria-controls={open ? color : undefined}
              aria-autocomplete="list"
              aria-activedescendant={open && items[index] ? color + index : undefined}
              placeholder="Search fighter name"
              value={query}
              maxLength={100}
              onFocus={() => {
                if (query.trim()) setOpen(true);
              }}

              onChange={(e) => {
                pending.current?.abort();
                setQuery(e.target.value);
                setIndex(-1);
                setItems([]);
                setOpen(!!e.target.value.trim());
                setStatus(e.target.value.trim() ? "Searching…" : "");
              }}

              onKeyDown={(e) => {
                if (e.key === "Escape") setOpen(false);

                if (["ArrowDown", "ArrowUp"].includes(e.key) && items.length) {
                  e.preventDefault();
                  setOpen(true);

                  let next = index - 1;
                  if (e.key === "ArrowDown") {
                    next = (index + 1) % items.length;
                  } else if (index <= 0) {
                    next = items.length - 1;
                  }

                  setIndex(next);
                  document.getElementById(color + next)?.scrollIntoView?.({ block: "nearest" });
                }

                if (open && e.key === "Enter" && items[index]) void choose(items[index]);
              }}
            />
          </div>

          {open && (
            <div className="options" role="listbox" id={color} aria-label={label + " matches"}>
              {items.map((f, i) => (
                <button
                  type="button"
                  key={f.id}
                  id={color + i}
                  tabIndex={-1}
                  role="option"
                  aria-selected={index === i}
                  disabled={other === f.id || !f.prediction_eligible}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => choose(f)}
                >
                  <UserRound size={16} />
                  {f.label}
                  {other === f.id
                    ? " · Already selected"
                    : !f.prediction_eligible
                      ? " · Insufficient history"
                      : ""}
                </button>
              ))}
            </div>
          )}

          {status && <small role="status">{status}</small>}
        </div>
      )}
    </section>
  );
}
