import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Sidebar from "./Sidebar.jsx";

const noop = () => {};

function renderSidebar(sessions) {
  return render(
    <Sidebar
      sessions={sessions}
      currentSessionId={null}
      onSelectSession={noop}
      onNewChat={noop}
      onDeleteSession={noop}
      isOpen
      onClose={noop}
    />
  );
}

describe("Sidebar", () => {
  it("shows no hardcoded/placeholder user identity anywhere", () => {
    // There is no login/auth in this project -- "Alex Kim" / alex.kim@example.com
    // was leftover mock data from the design, never wired to anything real.
    renderSidebar([]);

    expect(screen.queryByText("Alex Kim")).not.toBeInTheDocument();
    expect(screen.queryByText("alex.kim@example.com")).not.toBeInTheDocument();
    expect(screen.queryByText("AK")).not.toBeInTheDocument();
  });

  describe("session timestamps", () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    it("keeps advancing on its own, with no prop change or re-render trigger from the app", () => {
      // The live bug: relativeTime() was only ever recomputed when something
      // else re-rendered Sidebar (a new message, a session list refresh) --
      // left idle, a label stayed frozen at whatever it read on the last one,
      // for as long as the tab was open ("stuck at 5h ago").
      vi.setSystemTime(new Date("2026-09-25T12:00:00Z"));
      const createdAt = new Date("2026-09-25T11:59:01Z").getTime(); // 59s old
      renderSidebar([{ id: "s1", title: "A conversation", updatedAt: createdAt }]);

      expect(screen.getByText("Just now")).toBeInTheDocument();

      act(() => {
        // Vitest's fake Date advances along with the timers, so this alone
        // both crosses the 1-minute boundary and fires useNow's interval --
        // no other trigger (a prop change, a re-fetch) is involved.
        vi.advanceTimersByTime(60_000);
      });

      expect(screen.getByText("1m ago")).toBeInTheDocument();
      expect(screen.queryByText("Just now")).not.toBeInTheDocument();
    });
  });
});
