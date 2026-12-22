import report from "./performance.json";

export function scoreFight(fight: (typeof report.fights)[number]) {
  const p = fight.probability;
  const pick = p === 0.5 ? null : p > 0.5 ? fight.a : fight.b;
  const correct = pick === fight.winner;
  const result = !pick ? "Even" : correct ? "Correct" : "Incorrect";

  return {
    ...fight,
    pick,
    result,
    credit: !pick ? 0.5 : Number(correct),
    confidence: Math.max(p, 1 - p),
  };
}

export const fights = report.fights.map(scoreFight);

export function summarize(minimum: number, upper = 101) {
  const matches = fights.filter(({ confidence }) => confidence >= minimum / 100 && confidence < upper / 100);
  const count = matches.length;
  const credit = matches.reduce((sum, fight) => sum + fight.credit, 0);

  return {
    count,
    credit,
    coverage: count / fights.length,
    accuracy: count ? credit / count : null,
  };
}
