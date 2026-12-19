export const percent = (n: number) => (n * 100).toFixed(1) + "%";

export const height = (n: number) => Math.floor(n / 12) + "′ " + (n % 12) + "″";

export const dateLabel = (d: string) =>
  new Date(d + "T00:00:00Z").toLocaleDateString("en-US", {
    month: "short",
    year: "numeric",
    day: "numeric",
    timeZone: "UTC",
  });

export const available = (n: number | null, format: (x: number) => string = String) =>
  n === null ? "—" : format(n);
