import { describe, expect, it } from "vitest";
import { parseUtc } from "./parseUtc.js";

describe("parseUtc", () => {
  it("treats a naive backend string (no timezone marker) as UTC", () => {
    // What the backend actually sends (chat_log.py's datetime is UTC-aware,
    // but SQLite drops the tzinfo on the round trip): naive text that IS UTC.
    expect(parseUtc("2026-09-25T06:50:36.909248").getTime()).toBe(Date.UTC(2026, 8, 25, 6, 50, 36, 909));
  });

  it("respects an explicit Z suffix, unchanged", () => {
    expect(parseUtc("2026-09-25T06:50:36Z").getTime()).toBe(Date.UTC(2026, 8, 25, 6, 50, 36));
  });

  it("respects an explicit non-UTC offset, unchanged", () => {
    // 06:50:36 +05:30 is 01:20:36 UTC -- must NOT also be treated as UTC itself.
    expect(parseUtc("2026-09-25T06:50:36+05:30").getTime()).toBe(Date.UTC(2026, 8, 25, 1, 20, 36));
  });

  it("respects an explicit negative offset, unchanged", () => {
    expect(parseUtc("2026-09-25T06:50:36-05:00").getTime()).toBe(Date.UTC(2026, 8, 25, 11, 50, 36));
  });

  it("does not mistake the date's own dashes for a timezone offset", () => {
    // A naive string with no time-of-day fraction: nothing after "36" that a
    // careless regex could misread as "-xx:xx" from the date part.
    expect(parseUtc("2026-09-25T06:50:36").getTime()).toBe(Date.UTC(2026, 8, 25, 6, 50, 36));
  });
});
