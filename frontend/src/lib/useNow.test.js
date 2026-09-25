import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useNow } from "./useNow.js";

describe("useNow", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("returns the current time on first render", () => {
    vi.setSystemTime(new Date("2026-09-25T12:00:00Z"));
    const { result } = renderHook(() => useNow());
    expect(result.current).toBe(Date.now());
  });

  it("re-renders with an updated time once the interval elapses, with no other trigger", () => {
    // This is the actual fix: a consumer of useNow gets a fresh render on a
    // timer alone -- unlike the old Sidebar, which only recomputed
    // relativeTime() when something else (a message, a session change)
    // happened to re-render it, so it could sit stale for hours.
    vi.setSystemTime(new Date("2026-09-25T12:00:00Z"));
    const { result } = renderHook(() => useNow(60_000));
    const first = result.current;

    act(() => {
      vi.advanceTimersByTime(60_000);
    });

    expect(result.current).toBeGreaterThan(first);
  });

  it("does not re-render before the interval elapses", () => {
    vi.setSystemTime(new Date("2026-09-25T12:00:00Z"));
    const { result } = renderHook(() => useNow(60_000));
    const first = result.current;

    act(() => {
      vi.advanceTimersByTime(59_000);
    });

    expect(result.current).toBe(first);
  });

  it("uses the given interval instead of the default", () => {
    vi.setSystemTime(new Date("2026-09-25T12:00:00Z"));
    const { result } = renderHook(() => useNow(5_000));
    const first = result.current;

    act(() => {
      vi.advanceTimersByTime(5_000);
    });

    expect(result.current).toBeGreaterThan(first);
  });
});
