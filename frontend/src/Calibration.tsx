import {CartesianGrid,LineChart, Line, ResponsiveContainer, XAxis, YAxis, ReferenceLine, Tooltip} from "recharts";
import type { Metrics } from "./api";

const pct = (n: number) => (100 * n).toFixed(2) + "%";

export default function Calibration({ e }: { e: Metrics["evaluation"] }) {
  return (
    <div className="chart calibration-chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={e.calibration} margin={{ top: 12, right: 18, left: 0, bottom: 0 }}>
          <CartesianGrid stroke="#30343b" />

          <XAxis
            height={48}
            label={{ value: "Predicted win probability", position: "insideBottom", fill: "#dce1ea" }}
            type="number"
            dataKey="mean_prediction"
            stroke="#b4bbca"
            domain={[0, 1]}
            tickFormatter={(n) => Math.round(n * 100) + "%"}
          />

          <YAxis
            width={62}
            label={{ value: "Actual win rate", angle: -90, position: "insideLeft", textAnchor: "middle", fill: "#dce1ea" }}
            stroke="#b4bbca"
            domain={[0, 1]}
            tickFormatter={(n) => Math.round(n * 100) + "%"}
          />

          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke="#a6abb8"
            strokeDasharray="4 4"
          />

          <Tooltip
            contentStyle={{ background: "#14181e" }}
            labelFormatter={(n) => "Predicted " + pct(Number(n))}
            formatter={(n) => pct(Number(n))}
          />

          <Line name="Observed" dataKey="observed_win_rate" stroke="#ff645c" strokeWidth={3} isAnimationActive={false}/>
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
