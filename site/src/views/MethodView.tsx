import { DataTable } from "../components/DataTable";
import { num, rowsOf, type Summary } from "../data";
import { CONDITION_NOTES, count, nats, percent } from "../format";
import { FRAMING_SOURCES, METHOD_SOURCES, type Work } from "../sources";

function Works({ works }: { works: Work[] }) {
  return (
    <ul>
      {works.map((work) => (
        <li key={work.url}>
          <a href={work.url} rel="noreferrer">{work.name}</a>: {work.note}.
        </li>
      ))}
    </ul>
  );
}

export function MethodView({ summary }: { summary: Summary }) {
  const { A, B } = summary.models;
  const classes = rowsOf(summary.tables.classes);
  const first = summary.classes[0]?.id ?? "web";
  const cell = (direction: string, condition: string) =>
    classes.find((row) => row.direction === direction && row.class === first && row.condition === condition);
  const controls = ["mean", "tokonly", "global", "randrot", "otherdoc", "selfmap"].filter((name) => summary.conditions.includes(name));
  const provisional = summary.classes.filter((c) => c.note);
  return (
    <section aria-labelledby="method-title">
      <h2 id="method-title">Method</h2>
      <h3>The pipeline in five sentences</h3>
      <ol>
        <li>
          Each document is tokenized by both models, and one mid-depth state is read at every token: the output of
          block {A.layer} of <code>{A.hf}</code> and of block {B.layer} of <code>{B.hf}</code>.
        </li>
        <li>Each receiver token is paired with the last source token that ends at or before it.</li>
        <li>
          A map from source states to receiver states is fit on separate fit documents: a rotation with one scale,
          fit on web text (<code>global</code>), on every class (<code>pooled</code>) or on the class itself
          (<code>local</code>), or a ridge regression on the class (<code>flex</code>).
        </li>
        <li>
          On eval documents the receiver runs with its states at that block replaced by the translated ones, and its
          next-token loss and predictions are compared with its own untouched run.
        </li>
        <li>
          What the web-fit rotation loses is then split in order into coverage, curvature, shape and residual: what
          each next map recovers, and what none does.
        </li>
      </ol>

      <h3>Controls</h3>
      <p>
        Recovery is 0 at the <code>mean</code> floor and 1 at the receiver's own loss. A map has to beat{" "}
        <code>tokonly</code> to show that it carries more than the identity of the current token. The table
        is for <code>{first}</code>, the class the first map is fit on.
      </p>
      <dl className="glossary">
        {["native", ...controls].map((name) => (
          <div key={name}>
            <dt><code>{name}</code></dt>
            <dd>{CONDITION_NOTES[name]}</dd>
          </div>
        ))}
      </dl>
      <DataTable
        plain
        caption={`Controls on ${first}. Loss in nats per token; the other columns are recovery.`}
        columns={[
          { key: "direction", label: "Direction" },
          { key: "native", label: "native loss", numeric: true },
          { key: "mean", label: "mean loss", numeric: true },
          { key: "uniform", label: "uniform guess", numeric: true },
          ...controls.filter((name) => name !== "mean").map((name) => ({ key: name, label: name, numeric: true })),
        ]}
        rows={summary.directions.map((direction) => ({
          direction: direction.label,
          native: nats(num(cell(direction.id, "native")?.loss), 3),
          mean: nats(num(cell(direction.id, "mean")?.loss), 3),
          uniform: direction.vocab ? nats(Math.log(direction.vocab), 3) : "n/a",
          ...Object.fromEntries(controls.filter((name) => name !== "mean").map((name) => [name, nats(num(cell(direction.id, name)?.recovery), 3)])),
        }))}
      />
      <p>
        A uniform guess is the loss of predicting every token of the receiver's vocabulary with equal probability.
        Where the <code>mean</code> floor costs more than that, every recovery in that direction reads high, and a
        control that carries no information can recover some of it. Compare the two directions in nats, as the
        ledger does. The run set a limit of {summary.limits.control_recovery} on the recovery
        of <code>randrot</code> and <code>otherdoc</code>.
      </p>
      {summary.directions.some((direction) => direction.failures.length > 0) && (
        <ul className="notes">
          {summary.directions.flatMap((direction) =>
            direction.failures.map((failure) => <li key={failure}>A check on record failed. {failure}.</li>),
          )}
        </ul>
      )}

      <h3>Limits</h3>
      <ul>
        <li>The result covers one model pair and one layer pair, with both models under 3B parameters. A small pair may overstate what larger models lose.</li>
        <li>The ledger is sequential, so each line depends on the order of the split, and it depends on how many positions each map is fit on.</li>
        <li>
          Token positions line up only approximately across tokenizers.{" "}
          {summary.directions
            .map((direction) => `For ${direction.label}, ${percent(direction.exact_rate)} of ${count(direction.tokens)} eval tokens pair exactly.`)
            .join(" ")}
        </li>
        <li>Alignment in one pair says nothing about convergence across models. Those are separate questions.</li>
        <li>Recovery is measured from the <code>mean</code> floor, and that floor is not equally neutral in the two models.</li>
        {provisional.map((c) => (
          <li key={c.id}><code>{c.id}</code>: {c.note}</li>
        ))}
        <li>The passages shown are the first eval documents of each class in corpus order. They illustrate the numbers and are not a sample chosen to prove them.</li>
      </ul>

      <h3>Sources</h3>
      <h4>Text</h4>
      <DataTable
        plain
        caption="Where each class's text comes from. Only classes marked as shown appear in the passage view."
        columns={[
          { key: "cls", label: "Class" },
          { key: "source", label: "Source" },
          { key: "licence", label: "Licence" },
          { key: "shown", label: "Passages shown" },
        ]}
        rows={summary.classes.map((c) => ({
          cls: <code>{c.id}</code>,
          source: !c.source ? "not on record" : c.source_label === c.source ? c.source : <>{c.source_label} (<code>{c.source}</code>)</>,
          licence: c.licence ?? "not on record",
          shown: c.gallery ? "yes" : "no",
        }))}
      />
      <h4>Method and code</h4>
      <Works works={METHOD_SOURCES} />
      <h4>Framing and cautions</h4>
      <Works works={FRAMING_SOURCES} />
      <p className="hint">
        Run <code>{summary.run.id}</code>, config <code>{summary.run.config_hash}</code>, seed {summary.run.seed}. Every
        number on this site is computed from that run's result files.
      </p>
    </section>
  );
}
