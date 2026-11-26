import type { Row } from "@/lib/api";
import { fmt } from "@/lib/sim";

interface Props {
  rows: Row[];
  columns: { key: string; label: string; digits?: number; title?: string }[];
  highlight?: (row: Row) => string;
}

export default function Table({ rows, columns, highlight }: Props) {
  return (
    <div className="scroll-x">
      <table className="grid">
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key} title={c.title}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={highlight?.(r) ?? ""}>
              {columns.map((c) => {
                const v = r[c.key];
                return <td key={c.key}>{typeof v === "number" ? fmt(v, c.digits ?? 1) : (v ?? "–")}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
