import { describe, expect, it } from "vitest";
import { relativeTime } from "./relativeTime.js";

describe("relativeTime", () => {
  const now = new Date("2026-09-25T12:00:00Z").getTime();

  it("says 'Just now' for anything under a minute old", () => {
    expect(relativeTime(now - 30_000, now)).toBe("Just now");
    expect(relativeTime(now, now)).toBe("Just now");
  });

  it("shows minutes for 1-59 minutes old", () => {
    expect(relativeTime(now - 60_000, now)).toBe("1m ago");
    expect(relativeTime(now - 59 * 60_000, now)).toBe("59m ago");
  });

  it("shows hours for 1-23 hours old", () => {
    expect(relativeTime(now - 60 * 60_000, now)).toBe("1h ago");
    expect(relativeTime(now - 23 * 3_600_000, now)).toBe("23h ago");
  });

  it("says 'Yesterday' for exactly one day old", () => {
    expect(relativeTime(now - 24 * 3_600_000, now)).toBe("Yesterday");
  });

  it("shows days for anything older than a day", () => {
    expect(relativeTime(now - 3 * 86_400_000, now)).toBe("3 days ago");
  });

  it("advances as `now` advances, given the same fixed timestamp", () => {
    // The live bug: a label rendered once and never recalculated stays wrong
    // forever. relativeTime itself must produce a new answer once `now` moves
    // past a boundary -- proving the function is not the part that needs a
    // page reload to be correct (see useNow.test.js for the re-render half).
    const createdAt = now - 59_000;
    expect(relativeTime(createdAt, now)).toBe("Just now");
    expect(relativeTime(createdAt, now + 2_000)).toBe("1m ago");
  });

  it("defaults `now` to the real clock when not given", () => {
    const justNow = Date.now();
    expect(relativeTime(justNow)).toBe("Just now");
  });
});
