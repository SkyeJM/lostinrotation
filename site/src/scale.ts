// The colour scale of the passage view: KL divergence from the native prediction, in nats, in seven steps.
// The steps are one hue, lighter to darker on a light surface and the reverse on a dark one (styles.css).

export const KL_EDGES = [0.1, 0.5, 1, 2, 4, 8];

export function klBin(kl: number): number {
  let bin = 0;
  while (bin < KL_EDGES.length && kl >= KL_EDGES[bin]) bin += 1;
  return bin;
}

export function klBinLabels(): string[] {
  const labels = [`under ${KL_EDGES[0]}`];
  for (let k = 1; k < KL_EDGES.length; k += 1) labels.push(`${KL_EDGES[k - 1]} to ${KL_EDGES[k]}`);
  labels.push(`${KL_EDGES[KL_EDGES.length - 1]} or more`);
  return labels;
}

/** Round axis ticks that cover [min, max], about `wanted` of them. */
export function niceTicks(min: number, max: number, wanted = 5): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / wanted;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? 10 * power;
  const ticks: number[] = [];
  for (let k = Math.ceil(min / step - 1e-9); k * step <= max + 1e-9; k += 1) ticks.push(Number((k * step).toFixed(10)));
  return ticks;
}
