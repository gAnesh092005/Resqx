"use client";

// deck.gl needs WebGL and the browser window, so the map is only rendered on the client.
import dynamic from "next/dynamic";

const SimMap = dynamic(() => import("./SimMap"), {
  ssr: false,
  loading: () => <div className="map map-loading">Loading map…</div>,
});

export default SimMap;
