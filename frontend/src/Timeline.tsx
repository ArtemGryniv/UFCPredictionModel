import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import report from "./performance.json";
import { percent } from "./format";

export default function Timeline() {
  return (
    <section className="panel">
      <h2>Walk-forward validation</h2>
      <small>Each year uses a model trained on earlier fights. These validation years are separate from the final test.</small>
      <div className="legend"><b>Model</b><b>Higher win rate</b></div>
      <div className="chart">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={report.years} margin={{ top: 10, right: 18, left: -16 }}>
            <CartesianGrid stroke="#30343b" vertical={false} />
            <XAxis stroke="#b4bbca" minTickGap={12} dataKey="year" tickMargin={8} />
            <YAxis stroke="#b4bbca" domain={[0.5, 0.7]} tickFormatter={percent} />
            <Tooltip
              contentStyle={{ background: "#14181e" }}
              labelFormatter={(year, items) => year + " · " + items[0]?.payload.fights + " fights"}
              formatter={(value) => percent(Number(value))}
            />
            <Line name="Model" dataKey="model" stroke="#ff625c" strokeWidth={3} isAnimationActive={false} />
            <Line name="Higher win rate" dataKey="baseline" stroke="#72acff" strokeWidth={2}
              strokeDasharray="5 4" isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
