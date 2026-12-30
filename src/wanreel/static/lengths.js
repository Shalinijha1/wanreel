// Film lengths in words, and how many renders a shot takes.

/** 9 becomes "9 s", 90 becomes "1 min 30 s", 3600 becomes "1 h". */
export function formatLength(seconds) {
  const tenths = Math.round(seconds * 10);
  const parts = [
    [Math.floor(tenths / 36000), "h"],
    [Math.floor((tenths % 36000) / 600), "min"],
    [(tenths % 600) / 10, "s"],
  ].filter(([amount]) => amount > 0);
  return parts.length ? parts.map(([amount, unit]) => `${amount} ${unit}`).join(" ") : "0 s";
}

/** A shot longer than one render is made in parts. */
export const rendersFor = (seconds, longest) => Math.max(1, Math.ceil(seconds / longest));
