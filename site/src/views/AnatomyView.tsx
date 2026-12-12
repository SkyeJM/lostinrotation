import { Bars, type BarRow } from "../components/Bars";
import { DataTable } from "../components/DataTable";
import { Segmented } from "../components/Segmented";
import { num, rowsOf, type DirectionInfo, type Summary } from "../data";
import { CONDITION_NOTES, count, interval, nats } from "../format";
import { ClassNotes } from "./LedgerView";

const GROUPS = [
  { feature: "token_class", title: "By token class", unit: "Token class" },
  { feature: "context_band", title: "By context", unit: "Receiver tokens before the token" },
  { feature: "exact", title: "By pairing", unit: "Pairing" },
];

export function AnatomyView({ summary, direction, condition, onCondition }: {
  summary: Summary;
  direction: DirectionInfo;
  condition: string;
  onCondition: (id: string) => void;
}) {
  const all = rowsOf(summary.tables.anatomy).filter((row) => row.direction === direction.id && row.measure === "excess");
  const conditions = summary.conditions.filter((id) => all.some((row) => row.condition === id));
  const shown = conditions.includes(condition) ? condition : (conditions.includes("global") ? "global" : conditions[0]);
  const rows = all.filter((row) => row.condition === shown);
  return (
    <section aria-labelledby="anatomy-title">
      <h2 id="anatomy-title">Where the loss falls</h2>
      <p>
        Excess loss is the receiver's next-token loss with translated states, minus its loss with its own. Every
        class is pooled here. Each number averages within a document first and then across documents, and each
        chart has its own scale.
      </p>
      <div className="filters">
        <Segmented
          label="Condition"
          options={conditions.map((id) => ({ id, label: id, title: CONDITION_NOTES[id] }))}
          value={shown}
          onChange={onCondition}
        />
        <span className="filter-note">
          <code>{shown}</code>: {CONDITION_NOTES[shown]}
        </span>
      </div>
      {GROUPS.map((group) => {
        const part = rows.filter((row) => row.feature === group.feature);
        if (!part.length) return null;
        const bars: BarRow[] = part.map((row) => {
          const value = num(row.value);
          const level = String(row.level);
          return {
            key: level,
            label: level,
            parts: [{ key: level, value, slot: 1 }],
            endLabel: nats(value),
            whisker: [num(row.value_lo), num(row.value_hi)],
            description: `${level}: ${nats(value)} nats per token under ${shown}, 95% interval ${interval(num(row.value_lo), num(row.value_hi))}, ${count(num(row.tokens))} tokens.`,
            tip: (
              <>
                <strong>{level}</strong>
                <span className="tip-total">{nats(value)} nats under {shown}</span>
                <span className="tip-line">95% interval {interval(num(row.value_lo), num(row.value_hi))}</span>
                <span className="tip-line">{count(num(row.tokens))} tokens in {count(num(row.docs))} documents</span>
              </>
            ),
          };
        });
        return (
          <div key={group.feature} className="chart-block">
            <h3>{group.title}</h3>
            {group.feature === "exact" && (
              <p>
                A receiver token is paired with the last source token that ends at or before it. Where the two
                tokenizers do not end together, that source state was computed before the source had read all of
                the receiver's token, and no map can restore what it never held.
              </p>
            )}
            <Bars rows={bars} axisLabel={`excess loss under ${shown}, nats per token. Lines are 95% intervals.`} label={`${group.title}, ${direction.label}`} />
            <DataTable
              caption={`Excess loss under ${shown} ${group.title.toLowerCase()}, ${direction.label}.`}
              columns={[
                { key: "level", label: group.unit },
                { key: "value", label: "Excess loss, nats", numeric: true },
                { key: "range", label: "95% interval", numeric: true },
                { key: "tokens", label: "Tokens", numeric: true },
              ]}
              rows={part.map((row) => ({
                level: <code>{String(row.level)}</code>,
                value: nats(num(row.value), 3),
                range: interval(num(row.value_lo), num(row.value_hi), 3),
                tokens: count(num(row.tokens)),
              }))}
            />
          </div>
        );
      })}
      <ClassNotes summary={summary} />
    </section>
  );
}
