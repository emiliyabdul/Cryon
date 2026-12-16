/** Cryon wordmark: the "o" sinks below the baseline as two radar fringes (crimson outside, indigo inside). */
export function Brand({ size = 24, onClick, label = "Cryon" }: { size?: number; onClick?: () => void; label?: string }) {
  const inner = <span aria-hidden>cry<span className="brand-o" />n</span>;
  return onClick
    ? <button className="brand btn" style={{ fontSize: size, padding: 0 }} onClick={onClick} aria-label={label}>{inner}</button>
    : <span className="brand" style={{ fontSize: size }} role="img" aria-label={label}>{inner}</span>;
}
