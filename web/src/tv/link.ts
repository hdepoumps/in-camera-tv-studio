// /ws/tv WebSocket link with automatic reconnection (exponential back-off).
import { wsUrl, type MessageFromTV, type MessageToTV } from "../shared/protocol";

export type LinkState = "connecting" | "connected" | "disconnected" | "replaced" | "refused";

/** Reconnection delays (ms): initial, maximum. */
const INITIAL_DELAY_MS = 500;
const MAX_DELAY_MS = 5000;
/** Close codes of /ws/tv (studio/orchestrator/tv.py). */
export const CLOSE_REPLACED = 4001; // another TV page took over: this one stays disconnected
export const CLOSE_ALREADY_CONNECTED = 4002; // a TV page is already connected: retry slowly (it may be stale)

/** What to do after the socket closed with `code`: reconnect delay in ms, or null to stay disconnected. */
export function afterClose(code: number, delay: number): { state: LinkState; retryMs: number | null } {
  if (code === CLOSE_REPLACED) return { state: "replaced", retryMs: null };
  if (code === CLOSE_ALREADY_CONNECTED) return { state: "refused", retryMs: MAX_DELAY_MS };
  return { state: "disconnected", retryMs: delay };
}

export class TVLink {
  state: LinkState = "disconnected";
  private ws: WebSocket | null = null;
  private delay = INITIAL_DELAY_MS;
  private timer: number | null = null;
  private takeover = false;

  constructor(
    private readonly path: string,
    private readonly onMessage: (m: MessageToTV) => void,
    private readonly onOpen: () => void,
    private readonly onState: (s: LinkState) => void = () => {},
  ) {}

  start(): void {
    this.open();
  }

  /** Reconnect asking the server to replace the TV page currently connected (key T). */
  takeOver(): void {
    this.takeover = true;
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    const ws = this.ws;
    this.ws = null;
    if (ws) {
      ws.onclose = null;
      ws.close();
    }
    this.open();
  }

  /** Send a message; false when the link is down (the message is dropped). */
  send(m: MessageFromTV): boolean {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(m));
      return true;
    }
    return false;
  }

  private setState(s: LinkState): void {
    this.state = s;
    this.onState(s);
  }

  private open(): void {
    this.timer = null;
    this.setState("connecting");
    let ws: WebSocket;
    try {
      ws = new WebSocket(wsUrl(this.takeover ? `${this.path}?takeover=1` : this.path));
    } catch {
      this.schedule();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      this.delay = INITIAL_DELAY_MS;
      this.takeover = false;
      this.setState("connected");
      this.onOpen();
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      let m: MessageToTV;
      try {
        m = JSON.parse(ev.data) as MessageToTV;
      } catch {
        return;
      }
      this.onMessage(m);
    };
    ws.onclose = (ev: CloseEvent) => {
      if (this.ws === ws) this.ws = null;
      const next = afterClose(ev.code, this.delay);
      this.setState(next.state);
      if (next.retryMs !== null) this.schedule(next.retryMs);
    };
    ws.onerror = () => {
      try {
        ws.close();
      } catch {
        /* already closed */
      }
    };
  }

  private schedule(delay: number = this.delay): void {
    if (this.timer !== null) return;
    this.timer = window.setTimeout(() => this.open(), delay);
    this.delay = Math.min(MAX_DELAY_MS, this.delay * 2);
  }
}
