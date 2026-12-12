import { useRef, type KeyboardEvent } from "react";

export interface Option {
  id: string;
  label: string;
  title?: string;
}

/** A row of exclusive choices: one tab stop, and the arrow keys step through it. */
export function Segmented({ label, options, value, onChange }: {
  label: string;
  options: Option[];
  value: string;
  onChange: (id: string) => void;
}) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const move = (event: KeyboardEvent, index: number) => {
    const last = options.length - 1;
    const next =
      event.key === "ArrowRight" || event.key === "ArrowDown" ? (index === last ? 0 : index + 1)
      : event.key === "ArrowLeft" || event.key === "ArrowUp" ? (index === 0 ? last : index - 1)
      : event.key === "Home" ? 0
      : event.key === "End" ? last
      : -1;
    if (next < 0) return;
    event.preventDefault();
    onChange(options[next].id);
    buttons.current[next]?.focus();
  };
  const current = options.some((option) => option.id === value) ? value : options[0]?.id;
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map((option, index) => (
        <button
          key={option.id}
          ref={(node) => { buttons.current[index] = node; }}
          type="button"
          role="radio"
          aria-checked={option.id === current}
          tabIndex={option.id === current ? 0 : -1}
          title={option.title}
          onClick={() => onChange(option.id)}
          onKeyDown={(event) => move(event, index)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
