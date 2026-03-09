import { useState, useEffect, useRef, useCallback } from "react";
import { LineChart, Line, AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ScatterChart, Scatter, ZAxis } from "recharts";
const API_BASE = "http://127.0.0.1:8000";
// ─── SYNTHETIC DATA ENGINE ────────────────────────────────────────────────────
const RIVERS = [
  { id: "krishna", name: "Krishna River", state: "Andhra Pradesh", segments: 18, lat: 16.3, lng: 80.4 },
  { id: "godavari", name: "Godavari River", state: "Telangana", segments: 22, lat: 17.1, lng: 81.8 },
  { id: "cauvery", name: "Cauvery River", state: "Karnataka", segments: 14, lat: 12.3, lng: 76.7 },
  { id: "mahanadi", name: "Mahanadi River", state: "Odisha", segments: 16, lat: 20.4, lng: 85.8 },
];

const generateSegments = (river) =>
  Array.from({ length: river.segments }, (_, i) => {
    const risk = Math.random();
    const status = risk > 0.78 ? "CRITICAL" : risk > 0.55 ? "HIGH" : risk > 0.35 ? "MODERATE" : "LOW";
    return {
      id: `${river.id}-seg-${i + 1}`,
      label: `Segment ${i + 1}`,
      river: river.name,
      risk: parseFloat((risk * 100).toFixed(1)),
      status,
      lat: river.lat + (Math.random() - 0.5) * 1.2,
      lng: river.lng + (i * 0.12) - river.segments * 0.06,
      erosionRate: parseFloat((Math.random() * 35).toFixed(1)),
      sedimentLoss: parseFloat((Math.random() * 45).toFixed(1)),
      widthChange: parseFloat((-Math.random() * 20).toFixed(1)),
      vegLoss: parseFloat((Math.random() * 60).toFixed(1)),
      roadProximity: parseFloat((Math.random() * 800).toFixed(0)),
      nightLight: parseFloat((Math.random() * 100).toFixed(1)),
      lastDetected: `${Math.floor(Math.random() * 10) + 1}d ago`,
      confidence: parseFloat((55 + Math.random() * 43).toFixed(1)),
      predicted: risk > 0.65 && Math.random() > 0.4,
    };
  });

const ALL_SEGMENTS = RIVERS.flatMap(generateSegments);

const TIME_SERIES = Array.from({ length: 24 }, (_, i) => ({
  month: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][i % 12] + (i < 12 ? " '24" : " '25"),
  alerts: Math.floor(4 + Math.random() * 12),
  confirmed: Math.floor(2 + Math.random() * 8),
  predicted: Math.floor(1 + Math.random() * 5),
  healthIndex: parseFloat((35 + Math.random() * 30).toFixed(1)),
}));

const CLUSTERS = [
  { id: "C1", sites: 5, river: "Krishna", lat: 16.28, lng: 80.52, confidence: 91.2, type: "Organized", roads: 2, trucks: "Est. 12/day" },
  { id: "C2", sites: 3, river: "Godavari", lat: 17.05, lng: 81.94, confidence: 78.4, type: "Small Gang", roads: 1, trucks: "Est. 6/day" },
  { id: "C3", sites: 7, river: "Godavari", lat: 17.18, lng: 81.61, confidence: 86.7, type: "Cartel Network", roads: 3, trucks: "Est. 20/day" },
];

const ALERTS = [
  { id: 1, type: "PREDICTED", icon: "⚠", river: "Godavari", segment: "Segment 8", confidence: 78, days: 10, time: "2 min ago", severity: "high" },
  { id: 2, type: "CONFIRMED", icon: "🔴", river: "Krishna", segment: "Segment 12", confidence: 94, days: 0, time: "34 min ago", severity: "critical" },
  { id: 3, type: "CLUSTER", icon: "🔗", river: "Godavari", segment: "5 Sites", confidence: 86.7, days: 0, time: "1h ago", severity: "critical" },
  { id: 4, type: "PREDICTED", icon: "⚠", river: "Cauvery", segment: "Segment 4", confidence: 62, days: 15, time: "3h ago", severity: "moderate" },
  { id: 5, type: "HEALTH", icon: "🌊", river: "Mahanadi", segment: "Segment 9", confidence: 100, days: 0, time: "5h ago", severity: "high" },
];

// ─── COLOURS ──────────────────────────────────────────────────────────────────
const C = {
  bg: "#050810",
  panel: "#0a0f1e",
  border: "#1a2540",
  accent: "#00e5b0",
  accentDim: "#00835e",
  amber: "#ffb300",
  red: "#ff3b3b",
  blue: "#2979ff",
  muted: "#4a5568",
  text: "#e2e8f0",
  textDim: "#718096",
};

const STATUS_COLOR = { CRITICAL: C.red, HIGH: C.amber, MODERATE: "#ff9800", LOW: "#4caf50" };
const SEVERITY_COLOR = { critical: C.red, high: C.amber, moderate: "#ff9800" };

// ─── COMPONENTS ───────────────────────────────────────────────────────────────
const Glow = ({ color = C.accent, size = 120, x, y }) => (
  <div style={{ position: "absolute", top: y, left: x, width: size, height: size, background: color, borderRadius: "50%", filter: "blur(60px)", opacity: 0.08, pointerEvents: "none" }} />
);

const PulseRing = ({ color, size = 10 }) => (
  <span style={{ position: "relative", display: "inline-block", width: size, height: size }}>
    <span style={{ position: "absolute", inset: 0, borderRadius: "50%", background: color, animation: "pulse 2s ease-out infinite" }} />
    <span style={{ position: "absolute", inset: "20%", borderRadius: "50%", background: color }} />
  </span>
);

const RiskBadge = ({ status }) => (
  <span style={{ fontSize: 10, fontWeight: 700, letterSpacing: 1.5, color: STATUS_COLOR[status], border: `1px solid ${STATUS_COLOR[status]}40`, borderRadius: 4, padding: "2px 7px", background: `${STATUS_COLOR[status]}12` }}>
    {status}
  </span>
);

const Panel = ({ children, style }) => (
  <div style={{ background: C.panel, border: `1px solid ${C.border}`, borderRadius: 12, padding: 20, position: "relative", overflow: "hidden", ...style }}>
    {children}
  </div>
);

const SectionTitle = ({ icon, text, sub }) => (
  <div style={{ marginBottom: 16 }}>
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <span style={{ fontSize: 16 }}>{icon}</span>
      <span style={{ fontSize: 13, fontWeight: 700, letterSpacing: 2, color: C.accent, textTransform: "uppercase", fontFamily: "'Courier New', monospace" }}>{text}</span>
    </div>
    {sub && <div style={{ fontSize: 11, color: C.textDim, marginTop: 4 }}>{sub}</div>}
  </div>
);

// ─── RIVER MAP (SVG-based geospatial visualization) ───────────────────────────
const RiverMapPanel = ({ segments, selectedRiver, onSelectSegment, selectedSegment, timeSlice }) => {
  const svgRef = useRef(null);
  const riverSegs = segments.filter(s => !selectedRiver || s.river.includes(selectedRiver));

  const mapSegs = riverSegs.slice(0, 20).map((seg, i) => {
    const baseX = 40 + (i / Math.max(riverSegs.length - 1, 1)) * 600;
    const curve = Math.sin(i * 0.7) * 30;
    return { ...seg, svgX: baseX, svgY: 150 + curve };
  });

  return (
    <Panel style={{ gridColumn: "span 2", height: 340 }}>
      <SectionTitle icon="🛰" text="Geospatial Intelligence Map" sub={`${riverSegs.length} segments monitored • Time slice: Year ${2019 + timeSlice}`} />
      <div style={{ position: "relative" }}>
        {/* Time-lapse label */}
        <div style={{ position: "absolute", top: 0, right: 0, background: `${C.accent}20`, border: `1px solid ${C.accent}40`, borderRadius: 6, padding: "4px 10px", fontSize: 11, color: C.accent, fontFamily: "monospace" }}>
          EPOCH: {2019 + timeSlice} • SENTINEL-2
        </div>
        <svg ref={svgRef} width="100%" viewBox="0 0 680 230" style={{ display: "block" }}>
          <defs>
            <filter id="glow">
              <feGaussianBlur stdDeviation="2" result="blur" />
              <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
            </filter>
            <linearGradient id="riverGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#1a4a7a" />
              <stop offset="100%" stopColor="#0d2d4e" />
            </linearGradient>
          </defs>

          {/* India outline suggestion */}
          <rect width="680" height="230" fill="#0a0f1e" rx="8" />
          <text x="10" y="20" fill="#1a2540" fontSize="10" fontFamily="monospace">LAT: 12°N–22°N  LNG: 76°E–86°E  SOURCE: ESA/Sentinel-2  RESOLUTION: 10m</text>

          {/* Grid lines */}
          {[0, 1, 2, 3].map(i => (
            <line key={i} x1={40 + i * 170} y1="30" x2={40 + i * 170} y2="210" stroke="#1a2540" strokeWidth="0.5" strokeDasharray="4,4" />
          ))}
          {[0, 1, 2].map(i => (
            <line key={i} x1="10" y1={60 + i * 60} x2="670" y2={60 + i * 60} stroke="#1a2540" strokeWidth="0.5" strokeDasharray="4,4" />
          ))}

          {/* River path */}
          {mapSegs.length > 1 && (
            <polyline
              points={mapSegs.map(s => `${s.svgX},${s.svgY}`).join(" ")}
              fill="none"
              stroke="url(#riverGrad)"
              strokeWidth={Math.max(3 - timeSlice * 0.3, 1)}
              strokeLinecap="round"
              filter="url(#glow)"
            />
          )}

          {/* River erosion bands */}
          {mapSegs.map((seg, i) => (
            <ellipse key={seg.id} cx={seg.svgX} cy={seg.svgY} rx={6 + seg.sedimentLoss * 0.3} ry="3"
              fill={`${STATUS_COLOR[seg.status]}25`} stroke={`${STATUS_COLOR[seg.status]}50`} strokeWidth="0.5" />
          ))}

          {/* Segment dots */}
          {mapSegs.map((seg) => (
            <g key={seg.id} style={{ cursor: "pointer" }} onClick={() => onSelectSegment(seg)}>
              {seg.status === "CRITICAL" && (
                <circle cx={seg.svgX} cy={seg.svgY} r="12" fill="none" stroke={STATUS_COLOR[seg.status]} strokeWidth="1" opacity="0.4">
                  <animate attributeName="r" values="12;18;12" dur="2s" repeatCount="indefinite" />
                  <animate attributeName="opacity" values="0.4;0;0.4" dur="2s" repeatCount="indefinite" />
                </circle>
              )}
              <circle cx={seg.svgX} cy={seg.svgY} r={selectedSegment?.id === seg.id ? 7 : 5}
                fill={STATUS_COLOR[seg.status]} opacity={seg.predicted ? 0.6 : 1}
                strokeDasharray={seg.predicted ? "3,2" : "none"}
                stroke={selectedSegment?.id === seg.id ? "#fff" : "none"} strokeWidth="2" />
              {seg.predicted && (
                <circle cx={seg.svgX} cy={seg.svgY} r="9" fill="none" stroke={C.amber} strokeWidth="1" strokeDasharray="3,2" />
              )}
            </g>
          ))}

          {/* Cluster indicators */}
          {CLUSTERS.slice(0, 2).map((cl, i) => (
            <g key={cl.id}>
              <circle cx={150 + i * 280} cy={100 + i * 40} r="20" fill="none" stroke="#ff3b3b" strokeWidth="1" strokeDasharray="4,3">
                <animateTransform attributeName="transform" type="rotate" from={`0 ${150 + i * 280} ${100 + i * 40}`} to={`360 ${150 + i * 280} ${100 + i * 40}`} dur="8s" repeatCount="indefinite" />
              </circle>
              <text x={150 + i * 280} y={104 + i * 40} fill="#ff3b3b" fontSize="9" textAnchor="middle" fontFamily="monospace">CLUSTER {cl.id}</text>
            </g>
          ))}

          {/* Legend */}
          {[["CRITICAL", C.red], ["HIGH", C.amber], ["MODERATE", "#ff9800"], ["LOW", "#4caf50"]].map(([label, color], i) => (
            <g key={label} transform={`translate(${400 + i * 70}, 215)`}>
              <circle r="4" fill={color} />
              <text x="8" y="4" fill="#718096" fontSize="9" fontFamily="monospace">{label}</text>
            </g>
          ))}
          <g transform="translate(400, 225)">
            <circle r="4" fill="none" stroke={C.amber} strokeWidth="1" strokeDasharray="3,2" />
            <text x="8" y="4" fill="#718096" fontSize="9" fontFamily="monospace">PREDICTED</text>
          </g>
        </svg>
      </div>
    </Panel>
  );
};

// ─── RISK SCORE PANEL ─────────────────────────────────────────────────────────
const RiskScorePanel = ({ segment }) => {
  if (!segment) return (
    <Panel style={{ display: "flex", alignItems: "center", justifyContent: "center", height: 220 }}>
      <div style={{ textAlign: "center", color: C.muted }}>
        <div style={{ fontSize: 24, marginBottom: 8 }}>🎯</div>
        <div style={{ fontSize: 12, fontFamily: "monospace" }}>SELECT A SEGMENT</div>
      </div>
    </Panel>
  );

  const radarData = [
    { feature: "Erosion", value: segment.erosionRate * 2.5 },
    { feature: "Sediment", value: segment.sedimentLoss * 2 },
    { feature: "Road Access", value: Math.max(0, 100 - segment.roadProximity / 8) },
    { feature: "Veg Loss", value: segment.vegLoss },
    { feature: "Night Light", value: segment.nightLight },
    { feature: "Width Δ", value: Math.abs(segment.widthChange) * 4 },
  ];

  return (
    <Panel>
      <SectionTitle icon="🎯" text="Segment Analysis" />
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 12 }}>
        <div>
          <div style={{ fontSize: 13, color: C.text, fontWeight: 600 }}>{segment.river}</div>
          <div style={{ fontSize: 11, color: C.textDim }}>{segment.label}</div>
        </div>
        <RiskBadge status={segment.status} />
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 12 }}>
        <div style={{ position: "relative", width: 70, height: 70 }}>
          <svg width="70" height="70" viewBox="0 0 70 70">
            <circle cx="35" cy="35" r="28" fill="none" stroke="#1a2540" strokeWidth="6" />
            <circle cx="35" cy="35" r="28" fill="none" stroke={STATUS_COLOR[segment.status]} strokeWidth="6"
              strokeDasharray={`${(segment.risk / 100) * 175.9} 175.9`} strokeLinecap="round"
              transform="rotate(-90 35 35)" filter="url(#glow)" />
          </svg>
          <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", flexDirection: "column" }}>
            <span style={{ fontSize: 16, fontWeight: 800, color: STATUS_COLOR[segment.status], fontFamily: "monospace" }}>{segment.risk.toFixed(0)}</span>
            <span style={{ fontSize: 8, color: C.textDim, fontFamily: "monospace" }}>RISK%</span>
          </div>
        </div>
        <div style={{ flex: 1 }}>
          <ResponsiveContainer width="100%" height={70}>
            <RadarChart data={radarData} margin={{ top: 0, bottom: 0 }}>
              <PolarGrid stroke="#1a2540" />
              <PolarAngleAxis dataKey="feature" tick={{ fill: C.textDim, fontSize: 8 }} />
              <Radar dataKey="value" fill={`${STATUS_COLOR[segment.status]}40`} stroke={STATUS_COLOR[segment.status]} strokeWidth={1.5} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div style={{ fontSize: 11, color: C.textDim, fontFamily: "monospace", background: "#0a0f1e", borderRadius: 6, padding: 8, border: `1px solid ${C.border}` }}>
        <div style={{ color: C.accent, marginBottom: 4 }}>⚡ XAI EXPLANATION</div>
        <div>+ Riverbank erosion: <span style={{ color: C.amber }}>+{segment.erosionRate}%</span></div>
        <div>+ Road within: <span style={{ color: C.amber }}>{segment.roadProximity}m</span></div>
        <div>+ Sediment drop: <span style={{ color: C.amber }}>{segment.sedimentLoss}%</span></div>
        <div>+ Veg. loss: <span style={{ color: C.amber }}>{segment.vegLoss}%</span></div>
        <div style={{ marginTop: 4, color: C.textDim }}>Confidence: <span style={{ color: C.accent }}>{segment.confidence}%</span></div>
      </div>
    </Panel>
  );
};

// ─── RIVER HEALTH INDEX ───────────────────────────────────────────────────────
const RiverHealthPanel = ({ segment }) => {
  const health = segment
    ? Math.max(0, 100 - (segment.erosionRate * 0.8 + segment.sedimentLoss * 0.6 + segment.vegLoss * 0.4 + Math.abs(segment.widthChange) * 1.5)).toFixed(0)
    : 58;

  const getStatus = (h) => h < 30 ? ["CRITICAL", C.red] : h < 50 ? ["POOR", C.amber] : h < 70 ? ["FAIR", "#ff9800"] : ["GOOD", "#4caf50"];
  const [hLabel, hColor] = getStatus(health);

  const metrics = segment ? [
    { label: "River Width Change", value: `${segment.widthChange}m`, icon: "↔", bad: segment.widthChange < -5 },
    { label: "Sediment Depletion", value: `${segment.sedimentLoss}%`, icon: "⬇", bad: segment.sedimentLoss > 25 },
    { label: "Vegetation Loss", value: `${segment.vegLoss}%`, icon: "🌿", bad: segment.vegLoss > 30 },
    { label: "Erosion Rate", value: `${segment.erosionRate}%/yr`, icon: "🏔", bad: segment.erosionRate > 15 },
  ] : [];

  return (
    <Panel>
      <SectionTitle icon="🌊" text="River Health Index" />
      <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 14 }}>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: 36, fontWeight: 900, color: hColor, fontFamily: "monospace", lineHeight: 1 }}>{health}</div>
          <div style={{ fontSize: 9, color: C.textDim, fontFamily: "monospace" }}>/ 100</div>
          <div style={{ fontSize: 10, color: hColor, fontWeight: 700, marginTop: 2 }}>{hLabel}</div>
        </div>
        <div style={{ flex: 1 }}>
          <div style={{ height: 8, background: "#1a2540", borderRadius: 4, overflow: "hidden" }}>
            <div style={{ width: `${health}%`, height: "100%", background: `linear-gradient(90deg, ${C.red}, ${C.amber}, #4caf50)`, borderRadius: 4, transition: "width 0.6s ease" }} />
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9, color: C.textDim, marginTop: 3, fontFamily: "monospace" }}>
            <span>CRITICAL</span><span>FAIR</span><span>GOOD</span>
          </div>
        </div>
      </div>
      {metrics.map(m => (
        <div key={m.label} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "5px 0", borderBottom: `1px solid ${C.border}`, fontSize: 11 }}>
          <span style={{ color: C.textDim }}>{m.icon} {m.label}</span>
          <span style={{ color: m.bad ? C.red : "#4caf50", fontFamily: "monospace", fontWeight: 600 }}>{m.value}</span>
        </div>
      ))}
      {!segment && <div style={{ fontSize: 11, color: C.textDim, textAlign: "center", paddingTop: 8 }}>Select a segment for detailed metrics</div>}
    </Panel>
  );
};

// ─── ALERT FEED ───────────────────────────────────────────────────────────────
const AlertFeed = () => (
  <Panel>
    <SectionTitle icon="⚡" text="Live Alert Feed" sub="Real-time intelligence stream" />
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {ALERTS.map(alert => (
        <div key={alert.id} style={{
          background: `${SEVERITY_COLOR[alert.severity]}08`, border: `1px solid ${SEVERITY_COLOR[alert.severity]}30`,
          borderLeft: `3px solid ${SEVERITY_COLOR[alert.severity]}`, borderRadius: "0 8px 8px 0", padding: "10px 12px",
          display: "flex", alignItems: "flex-start", gap: 10,
        }}>
          <div style={{ fontSize: 14, marginTop: 1 }}>{alert.icon}</div>
          <div style={{ flex: 1 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
              <span style={{ fontSize: 11, fontWeight: 700, color: SEVERITY_COLOR[alert.severity], fontFamily: "monospace", letterSpacing: 1 }}>{alert.type}</span>
              <span style={{ fontSize: 10, color: C.textDim }}>{alert.time}</span>
            </div>
            <div style={{ fontSize: 12, color: C.text }}>{alert.river} · {alert.segment}</div>
            <div style={{ fontSize: 10, color: C.textDim, marginTop: 2 }}>
              Confidence: <span style={{ color: C.accent }}>{alert.confidence}%</span>
              {alert.days > 0 && <span> · Predicted in <span style={{ color: C.amber }}>{alert.days}d</span></span>}
            </div>
          </div>
        </div>
      ))}
    </div>
  </Panel>
);

// ─── TREND CHART ──────────────────────────────────────────────────────────────
const TrendPanel = () => (
  <Panel style={{ gridColumn: "span 2" }}>
    <SectionTitle icon="📈" text="Temporal Intelligence" sub="Monthly detection + prediction trend 2024–2025" />
    <ResponsiveContainer width="100%" height={160}>
      <AreaChart data={TIME_SERIES} margin={{ top: 5, right: 10, bottom: 5, left: -20 }}>
        <defs>
          <linearGradient id="alertGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor={C.red} stopOpacity={0.3} />
            <stop offset="95%" stopColor={C.red} stopOpacity={0} />
          </linearGradient>
          <linearGradient id="predGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor={C.amber} stopOpacity={0.3} />
            <stop offset="95%" stopColor={C.amber} stopOpacity={0} />
          </linearGradient>
          <linearGradient id="healthGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor={C.accent} stopOpacity={0.3} />
            <stop offset="95%" stopColor={C.accent} stopOpacity={0} />
          </linearGradient>
        </defs>
        <XAxis dataKey="month" tick={{ fill: C.textDim, fontSize: 9 }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fill: C.textDim, fontSize: 9 }} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={{ background: C.panel, border: `1px solid ${C.border}`, borderRadius: 8, fontSize: 11 }} labelStyle={{ color: C.accent }} />
        <Area type="monotone" dataKey="alerts" stroke={C.red} fill="url(#alertGrad)" strokeWidth={2} name="Alerts" />
        <Area type="monotone" dataKey="predicted" stroke={C.amber} fill="url(#predGrad)" strokeWidth={1.5} strokeDasharray="4 2" name="Predicted" />
        <Area type="monotone" dataKey="healthIndex" stroke={C.accent} fill="url(#healthGrad)" strokeWidth={1.5} name="Health Index" />
      </AreaChart>
    </ResponsiveContainer>
  </Panel>
);

// ─── CLUSTER PANEL ────────────────────────────────────────────────────────────
const ClusterPanel = () => (
  <Panel>
    <SectionTitle icon="🔗" text="Mining Networks" sub="Cluster intelligence analysis" />
    {CLUSTERS.map((cl) => (
      <div key={cl.id} style={{ marginBottom: 12, background: "#0a0f1e", borderRadius: 8, padding: 12, border: `1px solid ${C.border}` }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
          <div>
            <span style={{ fontSize: 12, fontWeight: 700, color: C.red, fontFamily: "monospace" }}>CLUSTER {cl.id}</span>
            <span style={{ fontSize: 10, color: C.textDim, marginLeft: 8 }}>{cl.type}</span>
          </div>
          <span style={{ fontSize: 10, color: C.accent, fontFamily: "monospace" }}>{cl.confidence}%</span>
        </div>
        <div style={{ fontSize: 11, color: C.textDim, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 3 }}>
          <span>🏞 {cl.river}</span>
          <span>📍 {cl.sites} sites</span>
          <span>🛤 {cl.roads} access roads</span>
          <span>🚛 {cl.trucks}</span>
        </div>
        <div style={{ marginTop: 6, height: 4, background: "#1a2540", borderRadius: 2 }}>
          <div style={{ width: `${cl.confidence}%`, height: "100%", background: `linear-gradient(90deg, ${C.red}, ${C.amber})`, borderRadius: 2 }} />
        </div>
      </div>
    ))}
  </Panel>
);

// ─── KPI BAR ──────────────────────────────────────────────────────────────────
const KPIBar = ({ segments }) => {
  const criticalCount = segments.filter(s => s.status === "CRITICAL").length;
  const predictedCount = segments.filter(s => s.predicted).length;
  const avgRisk = (segments.reduce((a, s) => a + s.risk, 0) / segments.length).toFixed(1);
  const avgHealth = Math.max(0, 100 - parseFloat(avgRisk)).toFixed(0);

  const kpis = [
    { label: "CRITICAL SITES", value: criticalCount, icon: "🔴", color: C.red, sub: "Immediate action" },
    { label: "PREDICTED HOTSPOTS", value: predictedCount, icon: "⚠", color: C.amber, sub: "Next 10–15 days" },
    { label: "AVG RISK SCORE", value: `${avgRisk}%`, icon: "🎯", color: C.blue, sub: "Across all segments" },
    { label: "RIVER HEALTH", value: `${avgHealth}/100`, icon: "🌊", color: C.accent, sub: "System average" },
    { label: "CLUSTERS DETECTED", value: CLUSTERS.length, icon: "🔗", color: "#9c27b0", sub: "Organized networks" },
    { label: "SEGMENTS MONITORED", value: segments.length, icon: "🛰", color: C.textDim, sub: "Active surveillance" },
  ];

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(6, 1fr)", gap: 10, marginBottom: 16 }}>
      {kpis.map(k => (
        <Panel key={k.label} style={{ padding: 14, textAlign: "center" }}>
          <div style={{ fontSize: 18, marginBottom: 4 }}>{k.icon}</div>
          <div style={{ fontSize: 22, fontWeight: 900, color: k.color, fontFamily: "monospace", lineHeight: 1 }}>{k.value}</div>
          <div style={{ fontSize: 9, fontWeight: 700, letterSpacing: 1.5, color: k.color, marginTop: 4, opacity: 0.8 }}>{k.label}</div>
          <div style={{ fontSize: 9, color: C.textDim, marginTop: 2 }}>{k.sub}</div>
        </Panel>
      ))}
    </div>
  );
};

// ─── SEGMENT TABLE ────────────────────────────────────────────────────────────
const SegmentTable = ({ segments, onSelect, selected }) => {
  const top = [...segments].sort((a, b) => b.risk - a.risk).slice(0, 8);
  return (
    <Panel style={{ gridColumn: "span 2" }}>
      <SectionTitle icon="📊" text="High-Risk Segment Registry" sub="Ranked by composite risk score" />
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
          <thead>
            <tr style={{ borderBottom: `1px solid ${C.border}` }}>
              {["SEGMENT", "RIVER", "RISK %", "STATUS", "EROSION", "SEDIMENT", "CONFIDENCE", "PREDICTED"].map(h => (
                <th key={h} style={{ padding: "6px 10px", textAlign: "left", color: C.accent, fontFamily: "monospace", fontSize: 10, letterSpacing: 1, fontWeight: 600 }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {top.map(seg => (
              <tr key={seg.id} onClick={() => onSelect(seg)}
                style={{ cursor: "pointer", borderBottom: `1px solid ${C.border}10`, background: selected?.id === seg.id ? `${C.accent}08` : "transparent", transition: "background 0.2s" }}>
                <td style={{ padding: "8px 10px", color: C.text, fontFamily: "monospace" }}>{seg.label}</td>
                <td style={{ padding: "8px 10px", color: C.textDim }}>{seg.river.replace(" River", "")}</td>
                <td style={{ padding: "8px 10px" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <div style={{ width: 40, height: 4, background: "#1a2540", borderRadius: 2 }}>
                      <div style={{ width: `${seg.risk}%`, height: "100%", background: STATUS_COLOR[seg.status], borderRadius: 2 }} />
                    </div>
                    <span style={{ color: STATUS_COLOR[seg.status], fontFamily: "monospace", fontWeight: 700 }}>{seg.risk}</span>
                  </div>
                </td>
                <td style={{ padding: "8px 10px" }}><RiskBadge status={seg.status} /></td>
                <td style={{ padding: "8px 10px", color: C.textDim, fontFamily: "monospace" }}>{seg.erosionRate}%</td>
                <td style={{ padding: "8px 10px", color: C.textDim, fontFamily: "monospace" }}>{seg.sedimentLoss}%</td>
                <td style={{ padding: "8px 10px", color: C.accent, fontFamily: "monospace" }}>{seg.confidence}%</td>
                <td style={{ padding: "8px 10px" }}>
                  {seg.predicted ? <span style={{ color: C.amber, fontSize: 10, fontFamily: "monospace" }}>YES ⚠</span> : <span style={{ color: C.textDim, fontSize: 10 }}>—</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
};

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
export default function ShadowMapDashboard() {
  const [activeTab, setActiveTab] = useState("overview");
  const [selectedRiver, setSelectedRiver] = useState(RIVERS[0]);
  const [segments, setSegments] = useState([]); // Start empty
  const [alerts, setAlerts] = useState([]);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedSegment, setSelectedSegment] = useState(null);
  const [timeSlice, setTimeSlice] = useState(0);
  const liveTime = new Date();

  // FETCH ALL DATA ON LOAD
  useEffect(() => {
    const loadDashboardData = async () => {
      setLoading(true);
      try {
        // 1. Fetch National Summary Stats
        const statsRes = await fetch(`${API_BASE}/report/summary`);
        const statsData = await statsRes.json();
        setStats(statsData);

        // 2. Fetch Alerts
        const alertsRes = await fetch(`${API_BASE}/alerts?limit=5`);
        const alertsData = await alertsRes.json();
        setAlerts(alertsData);

        // 3. Fetch Segments for the selected river
        const segmentsRes = await fetch(`${API_BASE}/rivers/${selectedRiver.id}/segments`);
        const segmentsData = await segmentsRes.json();
        setSegments(segmentsData);
        
      } catch (err) {
        console.error("Backend Connection Failed:", err);
      } finally {
        setLoading(false);
      }
    };

    loadDashboardData();
  }, [selectedRiver]); // Re-fetch when user changes the river in the dropdown

  const filteredSegments = selectedRiver
    ? segments.filter(s => s.river.toLowerCase().includes(selectedRiver.toLowerCase()))
    : segments;

  return (
    <div style={{ minHeight: "100vh", background: C.bg, color: C.text, fontFamily: "'Segoe UI', system-ui, sans-serif", padding: 16 }}>
      <style>{`
        @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.5;transform:scale(1.8)} }
        @keyframes scanline { 0%{transform:translateY(-100%)} 100%{transform:translateY(100vh)} }
        @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; } ::-webkit-scrollbar-track { background: #0a0f1e; } ::-webkit-scrollbar-thumb { background: #1a2540; border-radius: 2px; }
      `}</style>

      {/* SCANLINE EFFECT */}
      <div style={{ position: "fixed", inset: 0, pointerEvents: "none", background: "repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,229,176,0.015) 2px, rgba(0,229,176,0.015) 4px)", zIndex: 999 }} />

      {/* HEADER */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 20, padding: "12px 16px", background: C.panel, borderRadius: 12, border: `1px solid ${C.border}` }}>
        <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
          <div style={{ position: "relative" }}>
            <div style={{ width: 40, height: 40, borderRadius: 10, background: `linear-gradient(135deg, ${C.accentDim}, ${C.accent})`, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 20 }}>🛰</div>
            <div style={{ position: "absolute", bottom: -2, right: -2, width: 10, height: 10, borderRadius: "50%", background: C.accent, animation: "pulse 2s infinite" }} />
          </div>
          <div>
            <div style={{ fontSize: 18, fontWeight: 900, letterSpacing: 2, fontFamily: "'Courier New', monospace", color: C.accent }}>SHADOWMAP <span style={{ color: C.text }}>AI</span></div>
            <div style={{ fontSize: 10, color: C.textDim, letterSpacing: 3 }}>ILLEGAL MINING INTELLIGENCE PLATFORM v2.4.1</div>
          </div>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          {["map", "analysis", "clusters", "alerts"].map(tab => (
            <button key={tab} onClick={() => setActiveTab(tab)} style={{
              padding: "6px 14px", borderRadius: 6, border: `1px solid ${activeTab === tab ? C.accent : C.border}`,
              background: activeTab === tab ? `${C.accent}15` : "transparent", color: activeTab === tab ? C.accent : C.textDim,
              cursor: "pointer", fontSize: 11, fontFamily: "monospace", letterSpacing: 1, textTransform: "uppercase", transition: "all 0.2s"
            }}>
              {tab}
            </button>
          ))}
        </div>

        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 11, color: C.accent, fontFamily: "monospace", animation: "blink 2s infinite" }}>● LIVE MONITORING</div>
          <div style={{ fontSize: 12, color: C.text, fontFamily: "monospace" }}>{liveTime.toLocaleTimeString()}</div>
          <div style={{ fontSize: 10, color: C.textDim }}>IST · SENTINEL-2 SYNC</div>
        </div>
      </div>

      {/* RIVER FILTER */}
      <div style={{ display: "flex", gap: 8, marginBottom: 16, alignItems: "center" }}>
        <span style={{ fontSize: 11, color: C.textDim, fontFamily: "monospace", marginRight: 4 }}>FILTER:</span>
        {[null, ...RIVERS.map(r => r.name)].map(r => (
          <button key={r ?? "all"} onClick={() => { setSelectedRiver(r); setSelectedSegment(null); }} style={{
            padding: "5px 12px", borderRadius: 20, border: `1px solid ${selectedRiver === r ? C.accent : C.border}`,
            background: selectedRiver === r ? `${C.accent}18` : "transparent",
            color: selectedRiver === r ? C.accent : C.textDim, cursor: "pointer", fontSize: 11, transition: "all 0.2s"
          }}>
            {r ?? "All Rivers"}
          </button>
        ))}
        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ fontSize: 11, color: C.textDim, fontFamily: "monospace" }}>TIME-LAPSE: {2019 + timeSlice}</span>
          <input type="range" min={0} max={6} value={timeSlice} onChange={e => setTimeSlice(+e.target.value)}
            style={{ width: 120, accentColor: C.accent }} />
          <span style={{ fontSize: 11, color: C.accent, fontFamily: "monospace" }}>2025</span>
        </div>
      </div>

      {/* KPI BAR */}
      <KPIBar segments={filteredSegments} />

      {/* MAIN GRID */}
      {(activeTab === "map" || activeTab === "analysis") && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12, marginBottom: 12 }}>
          <RiverMapPanel segments={filteredSegments} selectedRiver={selectedRiver} onSelectSegment={setSelectedSegment} selectedSegment={selectedSegment} timeSlice={timeSlice} />
          <RiskScorePanel segment={selectedSegment} />
          <RiverHealthPanel segment={selectedSegment} />
          <TrendPanel />
          <AlertFeed />
        </div>
      )}

      {activeTab === "clusters" && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 12 }}>
          <ClusterPanel />
          <Panel>
            <SectionTitle icon="🗺" text="Network Topology" sub="Organized mining operation mapping" />
            <svg width="100%" viewBox="0 0 400 280" style={{ display: "block" }}>
              <rect width="400" height="280" fill="#0a0f1e" rx="8" />
              {CLUSTERS.map((cl, ci) => {
                const cx = 80 + ci * 120;
                const cy = 100;
                return (
                  <g key={cl.id}>
                    <circle cx={cx} cy={cy} r="22" fill={`${C.red}20`} stroke={C.red} strokeWidth="1.5" />
                    <text x={cx} y={cy + 4} fill={C.red} fontSize="10" textAnchor="middle" fontFamily="monospace" fontWeight="bold">{cl.id}</text>
                    <text x={cx} y={cy + 38} fill={C.textDim} fontSize="9" textAnchor="middle">{cl.sites} sites</text>
                    {Array.from({ length: cl.sites }, (_, si) => {
                      const angle = (si / cl.sites) * 2 * Math.PI;
                      const sx = cx + Math.cos(angle) * 50;
                      const sy = cy + 60 + Math.sin(angle) * 20;
                      return (
                        <g key={si}>
                          <line x1={cx} y1={cy + 22} x2={sx} y2={sy} stroke={`${C.amber}60`} strokeWidth="1" strokeDasharray="3,2" />
                          <circle cx={sx} cy={sy} r="5" fill={`${C.amber}30`} stroke={C.amber} strokeWidth="1" />
                        </g>
                      );
                    })}
                    {ci < CLUSTERS.length - 1 && (
                      <line x1={cx + 22} y1={cy} x2={80 + (ci + 1) * 120 - 22} y2={100} stroke={`${C.red}40`} strokeWidth="1" strokeDasharray="5,3" />
                    )}
                  </g>
                );
              })}
              <text x="200" y="240" fill={C.textDim} fontSize="10" textAnchor="middle" fontFamily="monospace">● EXTRACTION SITE  ── ACCESS ROUTE  ○ CLUSTER NODE</text>
            </svg>
          </Panel>
        </div>
      )}

      {activeTab === "alerts" && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 12 }}>
          <AlertFeed />
          <Panel>
            <SectionTitle icon="📡" text="Early Warning System" sub="Predictive alert configuration" />
            {[
              { label: "Prediction Horizon", value: "10–15 days", icon: "📅", color: C.amber },
              { label: "Min. Confidence Threshold", value: "60%", icon: "🎯", color: C.accent },
              { label: "Alert Channels", value: "Dashboard + API + Email", icon: "📨", color: C.blue },
              { label: "Satellite Revisit Frequency", value: "5 days", icon: "🛰", color: C.textDim },
              { label: "Model Update Cycle", value: "Weekly retrain", icon: "🔄", color: "#4caf50" },
              { label: "Coverage", value: "4 rivers · 70 segments", icon: "🗺", color: C.accent },
            ].map(item => (
              <div key={item.label} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "10px 0", borderBottom: `1px solid ${C.border}`, fontSize: 12 }}>
                <span style={{ color: C.textDim }}>{item.icon} {item.label}</span>
                <span style={{ color: item.color, fontFamily: "monospace", fontWeight: 600 }}>{item.value}</span>
              </div>
            ))}
            <div style={{ marginTop: 14, background: `${C.accent}10`, border: `1px solid ${C.accent}30`, borderRadius: 8, padding: 12, fontSize: 11, color: C.textDim, fontFamily: "monospace" }}>
              <div style={{ color: C.accent, fontWeight: 700, marginBottom: 6 }}>NEXT PREDICTED ALERT</div>
              <div>📍 Godavari Segment 8</div>
              <div>⏱ ETA: ~{10 - Math.floor(Math.random() * 3)} days</div>
              <div>🎯 Confidence: 78%</div>
              <div style={{ marginTop: 4, color: C.amber }}>STATUS: MONITORING ACTIVE</div>
            </div>
          </Panel>
        </div>
      )}

      {/* SEGMENT TABLE (always visible on map tab) */}
      {(activeTab === "map" || activeTab === "analysis") && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <SegmentTable segments={filteredSegments} onSelect={setSelectedSegment} selected={selectedSegment} />
          <ClusterPanel />
        </div>
      )}

      {/* FOOTER */}
      <div style={{ marginTop: 20, padding: "12px 16px", background: C.panel, borderRadius: 12, border: `1px solid ${C.border}`, display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11 }}>
        <span style={{ color: C.textDim, fontFamily: "monospace" }}>SHADOWMAP AI · ENVIRONMENTAL INTELLIGENCE DIVISION · INDIA</span>
        <span style={{ color: C.textDim, fontFamily: "monospace" }}>DATA: ESA/SENTINEL-2 + ISRO/RESOURCESAT · MODEL: XGB + LSTM · BUILT FOR GOI COMPLIANCE</span>
        <span style={{ color: C.accent, fontFamily: "monospace" }}>v2.4.1 · {liveTime.toLocaleDateString()}</span>
      </div>
    </div>
  );
}
