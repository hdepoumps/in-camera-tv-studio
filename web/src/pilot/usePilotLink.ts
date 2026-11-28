// /ws/pilot link: receives the session state, instructions and alerts; sends commands.
// Automatic reconnection with growing delay; HTTP POST /api/command fallback when the socket is closed.
import { useCallback, useEffect, useRef, useState } from "react";
import { wsUrl, type CommandName, type MessageFromPilot } from "../shared/protocol";
import { applyMessage, extractState, INITIAL_LINK, parseMessage, reconnectDelay, type LinkState } from "./link";

export interface PilotLink extends LinkState {
  send: (name: CommandName, args?: Record<string, unknown>) => Promise<boolean>;
  dismissAlert: (code: string) => void;
}

export function usePilotLink(options: { path?: string; onReady?: () => void } = {}): PilotLink {
  const path = options.path ?? "/ws/pilot";
  const [link, setLink] = useState<LinkState>(INITIAL_LINK);
  const wsRef = useRef<WebSocket | null>(null);
  const onReadyRef = useRef(options.onReady);
  onReadyRef.current = options.onReady;

  useEffect(() => {
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let failures = 0;

    const schedule = () => {
      if (closed) return;
      clearTimeout(timer);
      timer = setTimeout(connect, reconnectDelay(failures));
    };

    function connect() {
      if (closed) return;
      let ws: WebSocket;
      try {
        ws = new WebSocket(wsUrl(path));
      } catch {
        failures += 1;
        schedule();
        return;
      }
      wsRef.current = ws;
      ws.onopen = () => {
        failures = 0;
        setLink((l) => ({ ...l, connected: true, attempts: 0, generation: l.generation + 1 }));
        // Initial state over HTTP in case the server does not push one on connection.
        fetch("/api/state", { headers: { Accept: "application/json" } })
          .then((r) => (r.ok ? r.json() : null))
          .then((json) => {
            const state = extractState(json);
            if (state && !closed) {
              setLink((l) => (l.state ? l : applyMessage(l, { type: "state", state }, Date.now())));
            }
          })
          .catch(() => undefined);
      };
      ws.onmessage = (ev) => {
        const msg = parseMessage(ev.data);
        if (!msg) return;
        setLink((l) => applyMessage(l, msg, Date.now()));
        if (msg.type === "ready_to_shoot") onReadyRef.current?.();
      };
      ws.onclose = () => {
        if (wsRef.current === ws) wsRef.current = null;
        if (closed) return;
        failures += 1;
        setLink((l) => ({ ...l, connected: false, attempts: failures }));
        schedule();
      };
      ws.onerror = () => {
        /* followed by onclose */
      };
    }

    connect();
    return () => {
      closed = true;
      clearTimeout(timer);
      const ws = wsRef.current;
      wsRef.current = null;
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
  }, [path]);

  const send = useCallback(async (name: CommandName, args?: Record<string, unknown>): Promise<boolean> => {
    const message: MessageFromPilot = args ? { type: "command", name, args } : { type: "command", name };
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(message));
      return true;
    }
    try {
      const res = await fetch("/api/command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(message),
      });
      return res.ok;
    } catch {
      return false;
    }
  }, []);

  const dismissAlert = useCallback((code: string) => {
    setLink((l) => ({ ...l, alerts: l.alerts.filter((a) => a.code !== code) }));
  }, []);

  return { ...link, send, dismissAlert };
}
