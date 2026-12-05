import { thumbProps } from "../api";
import { useEffect, useRef, useState } from "react";
import type { RankedCase } from "../types";

export interface CompareData {
  query_id: string;
  /** Empty for an uploaded embedding, which has no thumbnail. */
  image: string;
  /** Null before the run finishes. */
  lead: { label: string; family: string } | null;
  cases: RankedCase[];
}

interface View {
  s: number;
  x: number;
  y: number;
}

const HOME: View = { s: 1, x: 0, y: 0 };
const MIN_ZOOM = 1;
const MAX_ZOOM = 8;

const clamp = (v: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, v));

/** Keep the zoomed image covering its frame. */
function fit(v: View, w: number, h: number): View {
  const s = clamp(v.s, MIN_ZOOM, MAX_ZOOM);
  const mx = ((s - 1) * w) / 2;
  const my = ((s - 1) * h) / 2;
  return { s, x: clamp(v.x, -mx, mx), y: clamp(v.y, -my, my) };
}

function ZoomPane(props: {
  src: string;
  alt: string;
  view: View;
  onView: (v: View) => void;
  priority?: boolean;
}) {
  const { view, onView } = props;
  const box = useRef<HTMLDivElement>(null);
  const drag = useRef<{ px: number; py: number; vx: number; vy: number } | null>(
    null,
  );
  const latest = useRef(view);
  latest.current = view;

  const apply = (next: View) => {
    const r = box.current?.getBoundingClientRect();
    if (r) onView(fit(next, r.width, r.height));
  };

  /** Zoom by a factor around a point given as an offset from the centre. */
  const zoomAt = (factor: number, cx: number, cy: number) => {
    const v = latest.current;
    const s = clamp(v.s * factor, MIN_ZOOM, MAX_ZOOM);
    const k = s / v.s;
    apply({ s, x: cx - (cx - v.x) * k, y: cy - (cy - v.y) * k });
  };

  // Ctrl or Cmd with the wheel zooms; a plain wheel keeps scrolling the page.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoomAt(
        e.deltaY < 0 ? 1.25 : 0.8,
        e.clientX - r.left - r.width / 2,
        e.clientY - r.top - r.height / 2,
      );
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  });

  const zoomed = view.s > 1;
  const btn =
    "grid h-10 min-w-10 place-items-center rounded-lg border border-edge px-3 text-sm font-semibold text-zinc-100 transition-colors hover:border-brand hover:bg-raised disabled:opacity-40 disabled:hover:border-edge disabled:hover:bg-transparent";

  return (
    <div>
      <div
        ref={box}
        tabIndex={0}
        role="group"
        aria-label={`${props.alt}. Zoom with plus and minus keys, pan with arrow keys, reset with 0.`}
        className={`relative aspect-[4/3] w-full select-none overflow-hidden rounded-xl border border-edge bg-raised ${
          zoomed ? "cursor-grab touch-none active:cursor-grabbing" : ""
        }`}
        onPointerDown={(e) => {
          if (!zoomed) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = {
            px: e.clientX,
            py: e.clientY,
            vx: view.x,
            vy: view.y,
          };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d) return;
          apply({
            s: view.s,
            x: d.vx + e.clientX - d.px,
            y: d.vy + e.clientY - d.py,
          });
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
        onPointerCancel={() => {
          drag.current = null;
        }}
        onDoubleClick={(e) => {
          if (zoomed) {
            onView(HOME);
            return;
          }
          const r = e.currentTarget.getBoundingClientRect();
          zoomAt(
            2.5,
            e.clientX - r.left - r.width / 2,
            e.clientY - r.top - r.height / 2,
          );
        }}
        onKeyDown={(e) => {
          const step = 48;
          if (e.key === "+" || e.key === "=") zoomAt(1.25, 0, 0);
          else if (e.key === "-" || e.key === "_") zoomAt(0.8, 0, 0);
          else if (e.key === "0") onView(HOME);
          else if (zoomed && e.key.startsWith("Arrow")) {
            const dx = e.key === "ArrowLeft" ? step : e.key === "ArrowRight" ? -step : 0;
            const dy = e.key === "ArrowUp" ? step : e.key === "ArrowDown" ? -step : 0;
            apply({ s: view.s, x: view.x + dx, y: view.y + dy });
          } else return;
          e.preventDefault();
        }}
      >
        <img
          {...thumbProps(props.src)}
          alt={props.alt}
          width={480}
          height={360}
          draggable={false}
          loading={props.priority ? undefined : "lazy"}
          fetchPriority={props.priority ? "high" : undefined}
          className="h-full w-full object-contain"
          style={{
            transform: `translate(${view.x}px, ${view.y}px) scale(${view.s})`,
            transformOrigin: "center",
          }}
        />
      </div>
      <div className="mt-2 flex items-center gap-2">
        <button
          type="button"
          className={btn}
          aria-label="Zoom out"
          disabled={view.s <= MIN_ZOOM}
          onClick={() => zoomAt(0.8, 0, 0)}
        >
          −
        </button>
        <span
          className="min-w-12 text-center text-sm tabular-nums text-zinc-300"
          aria-live="polite"
        >
          {Math.round(view.s * 100)}%
        </span>
        <button
          type="button"
          className={btn}
          aria-label="Zoom in"
          disabled={view.s >= MAX_ZOOM}
          onClick={() => zoomAt(1.25, 0, 0)}
        >
          +
        </button>
        <button
          type="button"
          className={btn}
          disabled={!zoomed}
          onClick={() => onView(HOME)}
        >
          Reset
        </button>
      </div>
    </div>
  );
}

function RailItem(props: {
  c: RankedCase;
  rank: number;
  active: boolean;
  compact: boolean;
  onPick: () => void;
  refCb: (el: HTMLButtonElement | null) => void;
}) {
  const { c } = props;
  return (
    <li>
      <button
        type="button"
        ref={props.refCb}
        aria-pressed={props.active}
        onClick={props.onPick}
        className={`flex w-full items-center gap-3 rounded-xl border-2 bg-card p-2 text-left transition-colors ${
          props.active
            ? "border-brand bg-brand-tint"
            : "border-line hover:border-brand-line"
        }`}
      >
        <span className="relative flex-none">
          <img
            {...thumbProps(c.image)}
            alt=""
            width={112}
            height={84}
            loading="lazy"
            className={`aspect-[4/3] rounded-lg bg-line object-cover ${
              props.compact ? "w-16" : "w-28"
            }`}
          />
          <span className="absolute left-1 top-1 grid h-6 min-w-6 place-items-center rounded-full bg-ink px-1.5 text-xs font-bold tabular-nums text-white">
            {props.rank}
          </span>
        </span>
        <span className="min-w-0">
          <span className="block text-sm font-semibold leading-snug [overflow-wrap:anywhere]">
            {c.label}
          </span>
          {!props.compact && (
            <span className="block text-xs text-muted">{c.family}</span>
          )}
          <span
            className="block truncate font-mono text-[11px] text-muted"
            translate="no"
          >
            {c.id}
          </span>
        </span>
      </button>
    </li>
  );
}

function Info(props: { eyebrow: string; title: string; sub: string }) {
  return (
    <div className="mt-3 flex-1 rounded-xl border border-edge bg-raised p-4">
      <div className="text-xs font-semibold uppercase tracking-wider text-brand">
        {props.eyebrow}
      </div>
      <div className="mt-1 text-xl font-bold leading-tight [overflow-wrap:anywhere]">
        {props.title}
      </div>
      <div className="mt-1 text-sm text-zinc-300">{props.sub}</div>
    </div>
  );
}

export default function Compare(props: { data: CompareData; running: boolean }) {
  const res = props.data;
  const [picked, setPicked] = useState<number | null>(null);
  const [vq, setVq] = useState<View>(HOME);
  const [vc, setVc] = useState<View>(HOME);
  const [linked, setLinked] = useState(false);
  const items = useRef<(HTMLButtonElement | null)[]>([]);

  const comparing = picked !== null && picked < res.cases.length;
  const chosen = comparing ? res.cases[picked as number] : null;

  const setQuery = (v: View) => {
    setVq(v);
    if (linked) setVc(v);
  };
  const setCase = (v: View) => {
    setVc(v);
    if (linked) setVq(v);
  };

  const pick = (i: number | null) => {
    setPicked(i);
    setVc(linked ? vq : HOME);
    if (i !== null) items.current[i]?.focus();
  };

  const onRailKey = (e: React.KeyboardEvent) => {
    const n = res.cases.length;
    if (n === 0) return;
    const cur = picked ?? -1;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") {
      pick(Math.min(n - 1, cur + 1));
    } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
      pick(Math.max(0, cur < 0 ? 0 : cur - 1));
    } else if (e.key === "Escape" && comparing) {
      pick(null);
    } else return;
    e.preventDefault();
  };

  const gridCols = comparing
    ? "xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_15rem]"
    : "xl:grid-cols-[minmax(0,2.2fr)_minmax(0,1fr)]";

  return (
    <section
      className={`grid gap-5 ${comparing ? "xl:items-stretch" : "xl:items-start"} ${gridCols}`}
      aria-labelledby="viewer-h"
    >
      <div className="flex flex-col rounded-2xl border border-edge bg-ink p-4 text-zinc-100 shadow-soft">
        <div className="mb-3 flex min-h-9 flex-wrap items-center justify-between gap-2">
          <h2 id="viewer-h" className="text-base font-semibold">
            Query slide
          </h2>
          <span
            className="rounded-full border border-edge bg-raised px-3 py-0.5 text-xs text-zinc-300"
            translate="no"
          >
            {res.query_id}
          </span>
        </div>
        {res.image ? (
          <>
            <ZoomPane
              src={res.image}
              alt={`Query slide ${res.query_id}`}
              view={vq}
              onView={setQuery}
              priority
            />
            {!comparing && (
              <p className="mt-3 text-xs text-zinc-400">
                Double-click to zoom. Hold Ctrl and scroll to zoom, drag to pan.
              </p>
            )}
          </>
        ) : (
          <div className="grid aspect-[4/3] w-full place-items-center rounded-xl border border-edge bg-raised p-6 text-center text-sm text-zinc-300">
            No preview for an uploaded embedding.
          </div>
        )}
        {res.lead && (
          <Info
            eyebrow="Most similar diagnosis"
            title={res.lead.label || "Not available"}
            sub={`Family: ${res.lead.family || "not available"}`}
          />
        )}
      </div>

      {chosen && (
        <div className="flex flex-col rounded-2xl border-2 border-brand bg-ink p-[15px] text-zinc-100 shadow-soft">
          <div className="mb-3 flex min-h-9 flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold">
              Case {(picked as number) + 1}
            </h2>
            <span className="flex items-center gap-2">
              <button
                type="button"
                aria-pressed={linked}
                className={`min-h-9 rounded-lg border px-3 text-xs font-semibold transition-colors ${
                  linked
                    ? "border-brand bg-brand text-ink"
                    : "border-edge text-zinc-200 hover:border-brand"
                }`}
                onClick={() => {
                  setLinked(!linked);
                  if (!linked) setVc(vq);
                }}
              >
                Link zoom
              </button>
              <button
                type="button"
                className="min-h-9 rounded-lg border border-edge px-3 text-xs font-semibold text-zinc-200 transition-colors hover:border-brand"
                onClick={() => pick(null)}
              >
                Back to overview
              </button>
            </span>
          </div>
          <ZoomPane
            src={chosen.image}
            alt={`Slide ${chosen.id}`}
            view={vc}
            onView={setCase}
            priority
          />
          <Info
            eyebrow={`Rank ${(picked as number) + 1} · ${chosen.id}`}
            title={chosen.label}
            sub={`Family: ${chosen.family}`}
          />
        </div>
      )}

      <div className="panel p-4">
        <h2 className="mb-3 text-base font-semibold">Closest cases</h2>
        {res.cases.length === 0 ? (
          <p className="text-muted">
            {props.running
              ? "Searching the bank…"
              : res.lead
                ? "No similar cases were returned."
                : "The closest cases appear here after you run the query."}
          </p>
        ) : (
          <>
            <ol
              className="space-y-2.5"
              aria-label="Closest cases. Select one to compare it with the query."
              onKeyDown={onRailKey}
            >
              {res.cases.map((c, i) => (
                <RailItem
                  key={c.id}
                  c={c}
                  rank={i + 1}
                  active={picked === i}
                  compact={comparing}
                  onPick={() => pick(picked === i ? null : i)}
                  refCb={(el) => {
                    items.current[i] = el;
                  }}
                />
              ))}
            </ol>
            <p className="mt-3 text-xs text-muted">
              Select a case to compare it side by side. Use arrow keys to move
              between cases and Esc to go back.
            </p>
          </>
        )}
      </div>
    </section>
  );
}
