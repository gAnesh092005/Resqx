"use client";

// 2D map of one simulation run at simulated time t (deck.gl, WebGL).
// Background = real Bengaluru main roads from OpenStreetMap, drawn from the backend's
// road graph, so the map works without internet map tiles.

import DeckGL from "@deck.gl/react";
import { GeoJsonLayer, PathLayer, ScatterplotLayer, TextLayer } from "@deck.gl/layers";
import type { PickingInfo } from "@deck.gl/core";
import { useMemo } from "react";

import type { Call, LonLat, Meta, RoadsGeoJSON, SimResult } from "@/lib/api";
import {
  ambulanceAt,
  callStateAt,
  hospitalAt,
  LEVEL_COLOUR,
  routeOf,
  SEV_COLOUR,
  SEV_LABEL,
  STATUS_COLOUR,
  type AmbulanceState,
} from "@/lib/sim";

interface Props {
  sim: SimResult;
  meta: Meta;
  roads: RoadsGeoJSON | null;
  t: number;
  selectedCallId: number | null;
  onSelectCall?: (id: number) => void;
  height?: number;
}

interface HospitalPoint {
  id: string;
  name: string;
  pos: LonLat;
  busy: number;
  bays: number;
  queued: number;
  level: "ok" | "busy" | "full";
}

interface CallPoint {
  call: Call;
  state: string;
}

export default function SimMap({ sim, meta, roads, t, selectedCallId, onSelectCall, height = 560 }: Props) {
  const initialViewState = useMemo(
    () => ({ longitude: meta.center.lon, latitude: meta.center.lat, zoom: 12.0, pitch: 0, bearing: 0 }),
    [meta.center.lat, meta.center.lon],
  );

  const ambulances: AmbulanceState[] = sim.tracks.map((tr) => ambulanceAt(tr, t));
  const hospitals: HospitalPoint[] = sim.hospitals.map((h, i) => {
    const s = hospitalAt(h, t);
    return { id: h.id, name: h.name, pos: [meta.hospitals[i].lon, meta.hospitals[i].lat], ...s };
  });
  const activeCalls: CallPoint[] = sim.calls
    .map((c) => ({ call: c, state: callStateAt(c, t) }))
    .filter((c) => c.state !== "future" && c.state !== "done");
  const selected = selectedCallId === null ? null : sim.calls.find((c) => c.id === selectedCallId) ?? null;
  const selRoute = selected ? routeOf(sim, selected) : null;

  const layers = [
    roads &&
      new GeoJsonLayer({
        id: "roads",
        data: roads as unknown as GeoJSON.FeatureCollection,
        stroked: true,
        filled: false,
        getLineColor: [176, 184, 196],
        lineWidthMinPixels: 1,
        getLineWidth: 2,
        pickable: false,
      }),
    new ScatterplotLayer({
      id: "bases",
      data: meta.bases,
      getPosition: (b: Meta["bases"][number]) => [b.lon, b.lat],
      getRadius: 90,
      radiusMinPixels: 4,
      getFillColor: [255, 255, 255],
      getLineColor: [90, 90, 90],
      stroked: true,
      lineWidthMinPixels: 1.5,
      pickable: true,
    }),
    // Nearest alternative for the selected call (grey), when the policy chose differently.
    selected?.near_route &&
      new PathLayer({
        id: "near-route",
        data: [selected.near_route.to_scene, selected.near_route.to_hospital],
        getPath: (p: LonLat[]) => p,
        getColor: [97, 97, 97, 170],
        getWidth: 5,
        widthMinPixels: 3,
      }),
    selRoute &&
      new PathLayer({
        id: "chosen-route",
        data: [selRoute.toScene, selRoute.toHospital],
        getPath: (p: LonLat[]) => p,
        getColor: (_: LonLat[], { index }: { index: number }) => (index === 0 ? [211, 47, 47, 220] : [123, 31, 162, 220]),
        getWidth: 6,
        widthMinPixels: 4,
      }),
    new PathLayer({
      id: "live-routes",
      data: ambulances.filter((a) => a.remaining.length > 1),
      getPath: (a: AmbulanceState) => a.remaining,
      getColor: (a: AmbulanceState) => [...STATUS_COLOUR[a.status], 140] as [number, number, number, number],
      getWidth: 3,
      widthMinPixels: 2,
      updateTriggers: { getPath: t },
    }),
    new ScatterplotLayer({
      id: "hospitals",
      data: hospitals,
      getPosition: (h: HospitalPoint) => h.pos,
      getRadius: 190,
      radiusMinPixels: 9,
      getFillColor: (h: HospitalPoint) => LEVEL_COLOUR[h.level],
      getLineColor: [255, 255, 255],
      stroked: true,
      lineWidthMinPixels: 2,
      pickable: true,
      updateTriggers: { getFillColor: t },
    }),
    new TextLayer({
      id: "hospital-labels",
      data: hospitals,
      getPosition: (h: HospitalPoint) => h.pos,
      getText: (h: HospitalPoint) => `${h.id} ${h.busy}/${h.bays}${h.queued ? ` +${h.queued}` : ""}`,
      getSize: 13,
      getColor: [33, 33, 33],
      getPixelOffset: [0, -20],
      fontWeight: 700,
      background: true,
      getBackgroundColor: [255, 255, 255, 220],
      backgroundPadding: [3, 1],
      updateTriggers: { getText: t },
    }),
    new ScatterplotLayer({
      id: "calls",
      data: activeCalls,
      getPosition: (c: CallPoint) => c.call.pos,
      getRadius: (c: CallPoint) => (c.call.id === selectedCallId ? 140 : 100),
      radiusMinPixels: 6,
      getFillColor: (c: CallPoint) => SEV_COLOUR[c.call.severity],
      getLineColor: (c: CallPoint) => (c.state === "waiting" ? [0, 0, 0] : [255, 255, 255]),
      stroked: true,
      lineWidthMinPixels: 2,
      pickable: true,
      onClick: (info: PickingInfo<CallPoint>) => info.object && onSelectCall?.(info.object.call.id),
      updateTriggers: { getRadius: selectedCallId, getLineColor: t },
    }),
    new ScatterplotLayer({
      id: "ambulances",
      data: ambulances,
      getPosition: (a: AmbulanceState) => a.pos,
      getRadius: 110,
      radiusMinPixels: 7,
      getFillColor: (a: AmbulanceState) => STATUS_COLOUR[a.status],
      getLineColor: [255, 255, 255],
      stroked: true,
      lineWidthMinPixels: 2,
      pickable: true,
      onClick: (info: PickingInfo<AmbulanceState>) =>
        info.object && info.object.callId !== null && onSelectCall?.(info.object.callId),
      updateTriggers: { getPosition: t, getFillColor: t },
    }),
    new TextLayer({
      id: "ambulance-labels",
      data: ambulances,
      getPosition: (a: AmbulanceState) => a.pos,
      getText: (a: AmbulanceState) => a.label,
      getSize: 11,
      getColor: [255, 255, 255],
      fontWeight: 700,
      updateTriggers: { getPosition: t },
    }),
  ].filter(Boolean);

  const getTooltip = ({ object, layer }: PickingInfo) => {
    if (!object || !layer) return null;
    if (layer.id === "hospitals") {
      const h = object as HospitalPoint;
      return `${h.id} ${h.name}\n${h.busy}/${h.bays} bays busy, ${h.queued} waiting for a bay\n(load is simulated)`;
    }
    if (layer.id === "ambulances") {
      const a = object as AmbulanceState;
      return `${a.label}: ${a.status}${a.callId !== null ? `\ncall #${a.callId} (click for decision)` : ""}`;
    }
    if (layer.id === "calls") {
      const c = object as CallPoint;
      return `Call #${c.call.id} at ${c.call.clock}\n${SEV_LABEL[c.call.severity]}, ${c.state}\nclick for the decision`;
    }
    if (layer.id === "bases") {
      const b = object as Meta["bases"][number];
      return `${b.id} ${b.name}${b.synthetic ? " (synthetic location)" : ""}`;
    }
    return null;
  };

  return (
    <div className="map" style={{ height }}>
      <DeckGL initialViewState={initialViewState} controller layers={layers} getTooltip={getTooltip} />
      <div className="map-attrib">{meta.attribution}</div>
    </div>
  );
}
