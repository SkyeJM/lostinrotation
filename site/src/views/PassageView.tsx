import { memo, useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";
import { Segmented } from "../components/Segmented";
import {
  LIVE_API,
  loadPassages,
  predictionsOf,
  segmentsOf,
  tokensOf,
  translateLive,
  type Credit,
  type DirectionColumns,
  type DirectionInfo,
  type Passage,
  type PassageFile,
  type Segment,
  type Summary,
  type Token,
} from "../data";
import { CONDITION_NOTES, nats, percent, visible } from "../format";
import { klBin, klBinLabels } from "../scale";

const LIVE_LIMIT = 1200;

export function CreditLine({ credit }: { credit: Credit }) {
  const dataset = credit.source !== credit.label;
  return (
    <p className="credit" data-testid="credit">
      <strong>Source.</strong>{" "}
      {credit.title && (
        <>
          {credit.url ? <a href={credit.url} rel="noreferrer">{credit.title}</a> : credit.title},{" "}
        </>
      )}
      {credit.label}. Licence: {credit.licence}.
      {dataset && (
        <>
          {" "}Dataset <code>{credit.source}</code>, row {credit.row}.
        </>
      )}
      {credit.note ? ` ${credit.note}` : ""}
    </p>
  );
}

export function ScaleLegend() {
  const labels = klBinLabels();
  return (
    <div className="scale" role="group" aria-label="Colour scale">
      <span className="scale-title">KL from the receiver's own prediction, nats</span>
      <ul>
        {labels.map((label, bin) => (
          <li key={label}>
            <span className={`scale-swatch kl-${bin}`} aria-hidden="true" />
            {label}
          </li>
        ))}
      </ul>
      <span className="scale-extra">
        <span className="tok is-inexact scale-sample" aria-hidden="true">dotted</span> the two tokenizers do not end together here
      </span>
    </div>
  );
}

function tokenText(text: string): ReactNode {
  if (text === "") return <span className="glyph" aria-hidden="true">·</span>;
  if (!text.includes("\n")) return text;
  const pieces = text.split("\n");
  return pieces.map((piece, k) => (
    <span key={k}>
      {piece}
      {k < pieces.length - 1 && (
        <>
          <span className="glyph" aria-hidden="true">↵</span>
          {"\n"}
        </>
      )}
    </span>
  ));
}

const Tokens = memo(function Tokens({ segments, tokens, kl, condition, selected, focusable }: {
  segments: Segment[];
  tokens: Token[];
  kl: number[];
  condition: string;
  selected: number | null;
  focusable: number;
}) {
  return (
    <>
      {segments.map((segment, k) => {
        if (segment.token === null) return <span key={k} className="unscored">{segment.text}</span>;
        const token = tokens[segment.token];
        const value = kl[token.index] ?? 0;
        return (
          <span
            key={k}
            role="button"
            data-token={token.index}
            tabIndex={token.index === focusable ? 0 : -1}
            aria-pressed={token.index === selected}
            aria-label={`${visible(token.text)}, KL ${nats(value)} nats under ${condition}${token.exact ? "" : ", inexact pairing"}`}
            className={`tok kl-${klBin(value)}${token.exact ? "" : " is-inexact"}${token.index === selected ? " is-selected" : ""}`}
          >
            {tokenText(segment.text)}
          </span>
        );
      })}
    </>
  );
});

function Predictions({ items, target }: { items: { text: string; percent: number }[]; target: string }) {
  return (
    <span className="predictions">
      {items.map((item, k) => (
        <span key={k} className={item.text === target ? "prediction is-target" : "prediction"}>
          <code>{visible(item.text)}</code> {item.percent < 1 ? "<1" : item.percent}%
          {item.text === target && <span className="sr-only"> (the actual next token)</span>}
        </span>
      ))}
    </span>
  );
}

function TokenDetail({ file, columns, token, condition, tokens }: {
  file: PassageFile;
  columns: DirectionColumns;
  token: Token | null;
  condition: string;
  tokens: Token[];
}) {
  if (!token) {
    return <p className="hint">Hover over a token, tap it or move to it with the arrow keys to see what the receiver predicts after it.</p>;
  }
  const listed = ["native", "tokonly", "global", "pooled", "local", "flex"].filter((name) => file.conditions.includes(name));
  if (!listed.includes(condition) && file.conditions.includes(condition)) listed.push(condition);
  const next = tokens[token.index + 1];
  return (
    <>
      <h3>
        <code className="token-chip">{visible(token.text)}</code>
      </h3>
      <dl className="facts">
        <div><dt>Position</dt><dd>{token.pos}, after {token.pos} receiver tokens of context</dd></div>
        <div><dt>Token class</dt><dd>{token.tokenClass}</dd></div>
        <div><dt>Frequency</dt><dd>{token.freqBin === 0 ? "not seen in the web fit text" : `bin ${token.freqBin} of 5 (5 is the most frequent)`}</dd></div>
        <div>
          <dt>Pairing</dt>
          <dd>{token.exact ? "exact: the source token ends at the same character" : "inexact: the source token paired here ends earlier, so its state had not read all of this token"}</dd>
        </div>
        <div><dt>Actual next token</dt><dd><code>{visible(token.target)}</code>{next ? "" : " (the last token of the passage)"}</dd></div>
      </dl>
      <div className="table-scroll">
        <table className="detail-table">
          <caption>What the receiver predicts after this token</caption>
          <thead>
            <tr>
              <th scope="col">States</th>
              <th scope="col">Top three predictions</th>
              <th scope="col" className="numeric">Loss</th>
              <th scope="col" className="numeric">KL</th>
            </tr>
          </thead>
          <tbody>
            {listed.map((name) => (
              <tr key={name} className={name === condition ? "is-current" : undefined} aria-current={name === condition ? "true" : undefined}>
                <th scope="row" title={CONDITION_NOTES[name]}><code>{name}</code></th>
                <td><Predictions items={predictionsOf(file, columns, name, token.index)} target={token.target} /></td>
                <td className="numeric">{nats(columns.loss[name]?.[token.index])}</td>
                <td className="numeric">{nats(columns.kl[name]?.[token.index])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">Loss and KL are in nats. A prediction in bold is the actual next token.</p>
    </>
  );
}

/** One passage in one direction: the shaded tokens, the scale, the credit and the detail of one token. */
export function PassageBody({ file, passage, direction, condition }: {
  file: PassageFile;
  passage: Passage;
  direction: DirectionInfo;
  condition: string;
}) {
  const columns = passage.directions[direction.id];
  const tokens = useMemo(() => tokensOf(file, passage, direction.id), [file, passage, direction.id]);
  const segments = useMemo(() => segmentsOf(passage.text, tokens), [passage.text, tokens]);
  const [selected, setSelected] = useState<number | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  const container = useRef<HTMLDivElement>(null);

  if (!columns || !tokens.length) {
    return (
      <>
        <p>This passage was not scored for {direction.label}.</p>
        <CreditLine credit={passage.credit} />
      </>
    );
  }
  const kl = columns.kl[condition] ?? [];
  const active = hovered ?? selected;
  const indexOf = (target: EventTarget | null): number | null => {
    const node = target instanceof Element ? target.closest("[data-token]") : null;
    return node ? Number(node.getAttribute("data-token")) : null;
  };
  const focusToken = (index: number) => {
    setSelected(index);
    container.current?.querySelector<HTMLElement>(`[data-token="${index}"]`)?.focus();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const at = indexOf(event.target);
    if (at === null) return;
    const last = tokens.length - 1;
    const next =
      event.key === "ArrowRight" || event.key === "ArrowDown" ? Math.min(at + 1, last)
      : event.key === "ArrowLeft" || event.key === "ArrowUp" ? Math.max(at - 1, 0)
      : event.key === "Home" ? 0
      : event.key === "End" ? last
      : event.key === "Enter" || event.key === " " ? at
      : null;
    if (next === null) return;
    event.preventDefault();
    focusToken(next);
  };
  const mean = kl.reduce((sum, value) => sum + value, 0) / (kl.length || 1);
  const inexact = tokens.filter((token) => !token.exact).length;
  return (
    <div className="passage-layout">
      <div className="passage-main">
        <ScaleLegend />
        <div
          ref={container}
          className="passage"
          role="group"
          aria-label={`Passage, shaded by KL under ${condition}. The arrow keys move between tokens.`}
          onPointerOver={(event) => setHovered(indexOf(event.target))}
          onPointerLeave={() => setHovered(null)}
          onClick={(event) => { const at = indexOf(event.target); if (at !== null) focusToken(at); }}
          onFocus={(event) => { const at = indexOf(event.target); if (at !== null) setSelected(at); }}
          onKeyDown={onKeyDown}
        >
          <Tokens segments={segments} tokens={tokens} kl={kl} condition={condition} selected={selected} focusable={selected ?? 0} />
        </div>
        <p className="passage-stats">
          Under <code>{condition}</code>, the mean KL over these {tokens.length} tokens is {nats(mean)} nats.{" "}
          {inexact} of them ({percent(inexact / tokens.length)}) pair inexactly. Text without shading was not scored.
        </p>
        <CreditLine credit={passage.credit} />
      </div>
      <aside className="detail" aria-live="polite" aria-label="The selected token">
        <TokenDetail file={file} columns={columns} token={active === null ? null : tokens[active] ?? null} condition={condition} tokens={tokens} />
      </aside>
    </div>
  );
}

function LiveForm({ summary, shown, onResult }: {
  summary: Summary;
  shown: boolean;
  onResult: (file: PassageFile | null) => void;
}) {
  const [text, setText] = useState("");
  const [cls, setCls] = useState(summary.classes[0]?.id ?? "web");
  const [state, setState] = useState<{ busy: boolean; error: string | null }>({ busy: false, error: null });
  if (!LIVE_API) return null;
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!text.trim() || !LIVE_API) return;
    setState({ busy: true, error: null });
    translateLive(LIVE_API, text, cls)
      .then((file) => { onResult(file); setState({ busy: false, error: null }); })
      .catch((error: unknown) => setState({ busy: false, error: error instanceof Error ? error.message : String(error) }));
  };
  return (
    <form className="live" onSubmit={submit}>
      <h3>Live mode</h3>
      <p>
        This build talks to a local <code>lir serve</code> at <code>{LIVE_API}</code>. The text is scored in both
        directions and nothing is stored. Text past the run's token limit is shown without shading.
      </p>
      <label htmlFor="live-text">Text to translate, up to {LIVE_LIMIT} characters</label>
      <textarea id="live-text" value={text} maxLength={LIVE_LIMIT} rows={5} onChange={(event) => setText(event.target.value)} />
      <div className="filters">
        <label>
          Class for the <code>local</code> and <code>flex</code> maps{" "}
          <select value={cls} onChange={(event) => setCls(event.target.value)}>
            {summary.classes.map((c) => <option key={c.id} value={c.id}>{c.id}</option>)}
          </select>
        </label>
        <button type="submit" disabled={state.busy || !text.trim()}>{state.busy ? "Translating" : "Translate"}</button>
        {shown && <button type="button" onClick={() => onResult(null)}>Back to the gallery</button>}
      </div>
      {state.error && <p role="alert" className="error">The local server did not translate the text: {state.error}</p>}
    </form>
  );
}

export function PassageView({ summary, direction, params, setParams }: {
  summary: Summary;
  direction: DirectionInfo;
  params: Record<string, string>;
  setParams: (changes: Record<string, string | null>) => void;
}) {
  const classes = summary.classes.filter((c) => summary.passages[c.id]);
  const cls = params.class && summary.passages[params.class] ? params.class : classes[0]?.id;
  const [loaded, setLoaded] = useState<{ cls: string; file: PassageFile } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [live, setLive] = useState<PassageFile | null>(null);
  useEffect(() => {
    if (!cls) return undefined;
    let current = true;
    setError(null);
    loadPassages(summary.passages[cls].file)
      .then((file) => { if (current) setLoaded({ cls, file }); })
      .catch((problem: unknown) => { if (current) setError(problem instanceof Error ? problem.message : String(problem)); });
    return () => { current = false; };
  }, [cls, summary]);

  // A live answer appears above the form that asked for it, so bring it into view.
  const title = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (live) title.current?.scrollIntoView?.({ block: "start" });
  }, [live]);

  if (!cls) return <p>This run has no passages to show.</p>;
  const file = live ?? (loaded?.cls === cls ? loaded.file : null);
  const count = file ? file.passages.length : 0;
  const index = Math.min(Math.max(Number.parseInt(params.p ?? "0", 10) || 0, 0), Math.max(count - 1, 0));
  const conditions = file?.conditions ?? summary.conditions;
  const maps = summary.maps.filter((name) => conditions.includes(name));
  const controls = conditions.filter((name) => !maps.includes(name) && name !== "native");
  const condition = params.c && conditions.includes(params.c) && params.c !== "native" ? params.c : maps[0] ?? conditions[0];
  const passage = file?.passages[live ? 0 : index];
  const info = summary.passages[cls];
  return (
    <section aria-labelledby="passage-title">
      <h2 id="passage-title" ref={title}>A passage, token by token</h2>
      <p>
        Each token of the receiver is shaded by how far its next-token prediction moved when its state at that
        token was replaced by a translated one. Step through the maps to watch tokens recover.
      </p>
      <div className="filters">
        <label>
          Class{" "}
          <select value={cls} disabled={Boolean(live)} onChange={(event) => setParams({ class: event.target.value, p: null })}>
            {classes.map((c) => <option key={c.id} value={c.id}>{c.id}</option>)}
          </select>
        </label>
        {!live && (
          <span className="stepper">
            <button type="button" disabled={index <= 0} onClick={() => setParams({ p: String(index - 1) })} aria-label="Previous passage">‹</button>
            <span aria-live="polite">Passage {count ? index + 1 : 0} of {count}</span>
            <button type="button" disabled={index >= count - 1} onClick={() => setParams({ p: String(index + 1) })} aria-label="Next passage">›</button>
          </span>
        )}
        <Segmented
          label="Map"
          options={maps.map((id) => ({ id, label: id, title: CONDITION_NOTES[id] }))}
          value={maps.includes(condition) ? condition : ""}
          onChange={(id) => setParams({ c: id })}
        />
        <label>
          or a control{" "}
          <select value={controls.includes(condition) ? condition : ""} onChange={(event) => setParams({ c: event.target.value || null })}>
            <option value="">none</option>
            {controls.map((id) => <option key={id} value={id}>{id}</option>)}
          </select>
        </label>
      </div>
      <p className="filter-note">
        <code>{condition}</code>: {CONDITION_NOTES[condition]}.
      </p>
      {error && <p role="alert" className="error">The passages could not be loaded: {error}</p>}
      {!file && !error && <p>Loading passages.</p>}
      {file && passage && (
        <PassageBody key={`${passage.doc_id}-${direction.id}`} file={file} passage={passage} direction={direction} condition={condition} />
      )}
      {!live && (
        <p className="hint">
          These are the first {info.passages} eval documents of <code>{cls}</code> in corpus order, of the {info.available} the
          run kept predictions for. None was chosen by hand.
        </p>
      )}
      <LiveForm summary={summary} shown={Boolean(live)} onResult={setLive} />
    </section>
  );
}
