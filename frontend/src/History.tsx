import { useState } from "react";
import { dateLabel, percent } from "./format";
import { fights } from "./performanceData";

const events = [...new Set(fights.map((f) => f.event))];
const pageSize = 8;

export default function History() {
  const [query, setQuery] = useState("");
  const [event, setEvent] = useState("");
  const [result, setResult] = useState("");
  const [minimum, setMinimum] = useState(50);
  const [page, setPage] = useState(0);

  const term = query.trim().toLowerCase();
  const filtered = fights.filter((fight) =>
    [fight.a, fight.b].some((name) => name.toLowerCase().includes(term)) &&
    (!event || fight.event === event) &&
    (!result || fight.result === result) &&
    fight.confidence >= minimum / 100,
  );

  const start = page * pageSize;
  const rows = filtered.slice(start, start + pageSize);

  function reset() {
    setQuery("");
    setEvent("");
    setResult("");
    setMinimum(50);
    setPage(0);
  }

  return (
    <section className="panel history">
      <h2>Prediction history</h2>
      <small>Retrospective test results using each fighter’s record before the event.</small>

      <div className="filters" onChange={() => setPage(0)}>
        <input type="search" placeholder="Search fighters" aria-label="Search fighters" value={query}
          onChange={(e) => setQuery(e.target.value)} />
        <select aria-label="Event" value={event} onChange={(e) => setEvent(e.target.value)}>
          <option value="">All events</option>
          {events.map((name) => <option key={name}>{name}</option>)}
        </select>
        <select aria-label="History confidence" value={minimum} onChange={(e) => setMinimum(Number(e.target.value))}>
          {[50, 55, 60, 65, 70, 75, 80, 85, 90].map((n) => (
            <option value={n} key={n}>{n === 50 ? "All confidence" : n + "% or higher"}</option>
          ))}
        </select>
        <select aria-label="Pick result" value={result} onChange={(e) => setResult(e.target.value)}>
          <option value="">All results</option>
          <option>Correct</option>
          <option>Incorrect</option>
          <option>Even</option>
        </select>
      </div>

      <div className="spread">
        <small aria-live="polite">{filtered.length ? start + 1 : 0}–{start + rows.length} of {filtered.length} fights</small>
        <button onClick={reset}>Clear filters</button>
      </div>

      {rows.length ? (
        <table>
          <thead>
            <tr><th>Matchup</th><th>Pick</th><th>Confidence</th><th>Winner</th><th>Result</th></tr>
          </thead>
          <tbody>
            {rows.map((f) => (
              <tr key={f.date + f.a + f.b}>
                <td>{f.a} vs. {f.b}<small>{dateLabel(f.date)} · {f.event}</small></td>
                <td data-label="Pick">{f.pick ?? "No pick"}</td>
                <td data-label="Confidence">{percent(f.confidence)}</td>
                <td data-label="Winner">{f.winner}</td>
                <td data-label="Result" className={f.result}>{f.result}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : <p>No fights match these filters.</p>}

      <div className="spread">
        <button disabled={!page} onClick={() => setPage(page - 1)}>← Previous</button>
        <button disabled={start + pageSize >= filtered.length} onClick={() => setPage(page + 1)}>Next →</button>
      </div>
    </section>
  );
}
