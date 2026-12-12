import type { ReactNode } from "react";

export interface Column {
  key: string;
  label: string;
  numeric?: boolean;
}

/** Every chart's numbers, readable without colour, hover or sight of the chart. */
export function DataTable({ caption, columns, rows, plain = false }: {
  caption: string;
  columns: Column[];
  rows: Record<string, ReactNode>[];
  /** True for a table that stands on its own. A chart's table folds away under the chart. */
  plain?: boolean;
}) {
  const table = (
      <div className="table-scroll">
        <table>
          <caption>{caption}</caption>
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column.key} scope="col" className={column.numeric ? "numeric" : undefined}>{column.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={index}>
                {columns.map((column, k) =>
                  k === 0 ? (
                    <th key={column.key} scope="row">{row[column.key]}</th>
                  ) : (
                    <td key={column.key} className={column.numeric ? "numeric" : undefined}>{row[column.key]}</td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
  );
  if (plain) return table;
  return (
    <details className="table-view">
      <summary>Show the numbers as a table</summary>
      {table}
    </details>
  );
}
