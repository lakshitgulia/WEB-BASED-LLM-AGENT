export default function Icon({ name, className = "", size }) {
  return (
    <span className={`material-symbols-outlined ${className}`} style={size ? { fontSize: size } : undefined}>
      {name}
    </span>
  );
}
