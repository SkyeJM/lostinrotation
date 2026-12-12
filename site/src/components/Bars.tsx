import type { ReactNode } from "react";
import { niceTicks } from "../scale";

export interface Part {
  key: string;
  value: number;
  slot: number;
}

export interface BarRow {
  key: string;
  label: string;
  /** One part for a plain bar, several for a stacked one. A negative part is drawn left of zero. */
  parts: Part[];
  /** The number printed at the bar's end. */
  endLabel: string;
  /** An interval drawn as a line over the bar. */
  whisker?: [number, number];
  /** Read by screen readers in place of the bar. */
  description: string;
  /** Shown on hover and on keyboard focus. */
  tip: ReactNode;
}

function reach(row: BarRow): [number, number] {
  let low = 0;
  let high = 0;
  for (const part of row.parts) {
    if (part.value >= 0) high += part.value;
    else low += part.value;
  }
  if (row.whisker) {
    low = Math.min(low, row.whisker[0]);
    high = Math.max(high, row.whisker[1]);
  }
  return [low, high];
}

/**
 * Horizontal bars on one shared axis, drawn with plain elements so that they resize with the page.
 * Each row takes keyboard focus and shows its numbers on hover and on focus.
 */
export function Bars({ rows, axisLabel, label }: { rows: BarRow[]; axisLabel: string; label: string }) {
  const reaches = rows.map(reach);
  const low = Math.min(0, ...reaches.map((r) => r[0]));
  const high = Math.max(0, ...reaches.map((r) => r[1]));
  const span = high - low || 1;
  const at = (value: number) => `${(((value - low) / span) * 100).toFixed(3)}%`;
  const width = (from: number, to: number) => `${(((to - from) / span) * 100).toFixed(3)}%`;
  const ticks = niceTicks(low, high);
  return (
    <div className="bars">
      <ul className="bars-rows" aria-label={label}>
        {rows.map((row, index) => {
          let right = 0;
          let left = 0;
          const drawn = row.parts.map((part) => {
            const from = part.value >= 0 ? right : left + part.value;
            const to = part.value >= 0 ? right + part.value : left;
            if (part.value >= 0) right += part.value;
            else left += part.value;
            return { part, from, to };
          });
          const lastUp = drawn.filter((d) => d.part.value > 0).at(-1);
          const lastDown = drawn.filter((d) => d.part.value < 0).at(-1);
          const labelAt = Math.max(right, row.whisker ? row.whisker[1] : right);
          return (
            <li key={row.key} className="bars-row" tabIndex={0} aria-label={row.description}>
              <span className="bars-label" aria-hidden="true">{row.label}</span>
              <span className="bars-track" aria-hidden="true">
                {ticks.map((tick) => (
                  <span key={tick} className={tick === 0 ? "bars-grid bars-zero" : "bars-grid"} style={{ left: at(tick) }} />
                ))}
                {drawn.filter(({ part }) => part.value !== 0).map(({ part, from, to }) => (
                  <span
                    key={part.key}
                    className={`bars-part slot-${part.slot}${part.value < 0 ? " is-negative" : ""}${lastUp?.part === part ? " is-end" : ""}${lastDown?.part === part ? " is-start" : ""}`}
                    style={{ left: at(from), width: width(from, to) }}
                  />
                ))}
                {row.whisker && (
                  <span className="bars-whisker" style={{ left: at(row.whisker[0]), width: width(row.whisker[0], row.whisker[1]) }} />
                )}
                <span className="bars-value" style={{ left: at(labelAt) }}>{row.endLabel}</span>
              </span>
              <span className={`bars-tip${rows.length > 3 && index >= rows.length / 2 ? " is-above" : ""}`} aria-hidden="true">{row.tip}</span>
            </li>
          );
        })}
      </ul>
      <div className="bars-axis" aria-hidden="true">
        <span />
        <span className="bars-ticks">
          {ticks.map((tick) => (
            <span key={tick} style={{ left: at(tick) }}>{tick}</span>
          ))}
        </span>
      </div>
      <p className="bars-axis-label" aria-hidden="true">{axisLabel}</p>
    </div>
  );
}

export function Legend({ items }: { items: { slot: number; label: string; note?: string }[] }) {
  return (
    <ul className="legend">
      {items.map((item) => (
        <li key={item.label}>
          <span className={`swatch slot-${item.slot}`} aria-hidden="true" />
          <span>
            <strong>{item.label}</strong>
            {item.note ? `: ${item.note}` : ""}
          </span>
        </li>
      ))}
    </ul>
  );
}
