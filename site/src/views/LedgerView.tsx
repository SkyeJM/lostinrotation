import { Bars, Legend, type BarRow } from "../components/Bars";
import { DataTable } from "../components/DataTable";
import { num, rowsOf, type DirectionInfo, type Row, type Summary } from "../data";
import { interval, LEDGER_NOTES, nats, percent } from "../format";

function withInterval(row: Row | undefined): string {
  if (!row) return "n/a";
  return `${nats(num(row.nats), 3)} (${interval(num(row.nats_lo), num(row.nats_hi), 3)})`;
}

export function ClassNotes({ summary }: { summary: Summary }) {
  const notes = summary.classes.filter((c) => c.note);
  if (!notes.length) return null;
  return (
    <ul className="notes">
      {notes.map((c) => (
        <li key={c.id}>
          <code>{c.id}</code>: {c.note}
        </li>
      ))}
    </ul>
  );
}

export function LedgerView({ summary, direction }: { summary: Summary; direction: DirectionInfo }) {
  const lines = summary.ledger_lines;
  const ledger = rowsOf(summary.tables.ledger).filter((row) => row.direction === direction.id);
  const classes = summary.classes.map((c) => c.id).filter((id) => ledger.some((row) => row.class === id));
  const cell = (cls: string, line: string) => ledger.find((row) => row.class === cls && row.line === line);

  const bars: BarRow[] = classes.map((cls) => {
    const total = num(cell(cls, "excess_global")?.nats);
    const parts = lines.map((line, slot) => ({ key: line, value: num(cell(cls, line)?.nats), slot: slot + 1 }));
    return {
      key: cls,
      label: cls,
      parts,
      endLabel: nats(total),
      description: `${cls}: the global map leaves ${nats(total)} nats per token. ${lines
        .map((line) => `${line} ${nats(num(cell(cls, line)?.nats), 3)}, ${percent(num(cell(cls, line)?.share), 1)}`)
        .join("; ")}.`,
      tip: (
        <>
          <strong>{cls}</strong>
          <span className="tip-total">{nats(total)} nats left by global</span>
          {lines.map((line, slot) => (
            <span key={line} className="tip-line">
              <span className={`key slot-${slot + 1}`} />
              <b>{nats(num(cell(cls, line)?.nats), 3)}</b> {line} ({percent(num(cell(cls, line)?.share), 1)})
            </span>
          ))}
        </>
      ),
    };
  });

  const rule = summary.rule;
  const under = direction.one_key_classes.length;
  const over = direction.keyring_classes.length;
  return (
    <section aria-labelledby="ledger-title">
      <h2 id="ledger-title">The loss ledger: what the global map loses, split in order</h2>
      <p>
        One rotation fit on web text is patched into the receiver. What it still loses against the receiver's own
        states is split in this order: coverage, then curvature, then shape, then residual. The four lines sum to
        the number at the end of each bar. A line can be negative, and it is drawn left of zero.
      </p>
      <p className="verdict">
        Read by the rule fixed before the run, {direction.label} is <strong>{direction.verdict}</strong>. Curvature is
        under {percent(rule.one_key_share)} of the loss in {under} of {classes.length} classes (one key
        needs {rule.one_key_classes}), and over {percent(rule.keyring_share)} with an interval that excludes zero
        in {over} (keyring needs {rule.keyring_classes}).
      </p>
      <Legend items={lines.map((line, slot) => ({ slot: slot + 1, label: line, note: LEDGER_NOTES[line] }))} />
      <Bars rows={bars} axisLabel="nats per token above the receiver's own loss" label={`Loss ledger by class, ${direction.label}`} />
      <DataTable
        caption={`Loss ledger, ${direction.label}. Nats per token, with 95% intervals over documents.`}
        columns={[
          { key: "cls", label: "Class" },
          { key: "total", label: "Left by global", numeric: true },
          ...lines.map((line) => ({ key: line, label: line, numeric: true })),
          { key: "share", label: "Curvature share", numeric: true },
        ]}
        rows={classes.map((cls) => ({
          cls: <code>{cls}</code>,
          total: withInterval(cell(cls, "excess_global")),
          ...Object.fromEntries(lines.map((line) => [line, withInterval(cell(cls, line))])),
          share: percent(num(cell(cls, "curvature")?.share), 1),
        }))}
      />
      {rule.text && (
        <details className="rule">
          <summary>The decision rule, as written before the run{rule.date ? ` (${rule.date})` : ""}</summary>
          <pre>{rule.text}</pre>
        </details>
      )}
      <ClassNotes summary={summary} />
    </section>
  );
}
