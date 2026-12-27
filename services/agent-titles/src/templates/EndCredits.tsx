import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig } from "remotion";

export interface CreditsSection {
  heading: string;
  items: string[];
}

export interface EndCreditsProps {
  style?: "retro8mm" | "classic" | "modern";
  title?: string;
  subtitle?: string;
  sections?: CreditsSection[];
}

export const EndCredits: React.FC<EndCreditsProps> = ({
  style = "retro8mm",
  title = "Konec filmu",
  subtitle = "Restaurováno v KinoLab Studio 2027",
  sections = [],
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames, height } = useVideoConfig();

  const accent = style === "modern" ? "#38bdf8" : style === "classic" ? "#d4af37" : "#e8a84a";
  const bg =
    style === "modern"
      ? "linear-gradient(180deg, #0b1120 0%, #060910 100%)"
      : style === "classic"
      ? "linear-gradient(180deg, #111216 0%, #050507 100%)"
      : "radial-gradient(ellipse at center, #20170f 0%, #090604 100%)";

  const scrollY = interpolate(frame, [0, durationInFrames], [height * 0.48, -height * 0.22], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const fadeIn = interpolate(frame, [0, Math.round(fps * 0.5)], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const fadeOut = interpolate(
    frame,
    [Math.max(0, durationInFrames - Math.round(fps * 0.9)), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  return (
    <AbsoluteFill
      style={{
        background: bg,
        alignItems: "center",
        justifyContent: "center",
        opacity: Math.min(fadeIn, fadeOut),
        overflow: "hidden",
        fontFamily: style === "modern" ? "'Noto Sans', 'Liberation Sans', sans-serif" : "'DejaVu Serif', Georgia, serif",
      }}
    >
      <div
        style={{
          transform: `translateY(${scrollY}px)`,
          textAlign: "center",
          width: "80%",
        }}
      >
        <div style={{ color: "#f8ebd2", fontSize: 64, fontWeight: 700, letterSpacing: "0.08em" }}>
          {title}
        </div>
        <div
          style={{
            width: 180,
            height: 2,
            background: accent,
            margin: "22px auto 34px auto",
            opacity: 0.85,
          }}
        />
        {subtitle && (
          <div style={{ color: "#d6c4a4", fontSize: 28, marginBottom: 42, fontStyle: "italic" }}>
            {subtitle}
          </div>
        )}
        {sections.map((sec, idx) => (
          <div key={idx} style={{ marginBottom: 34 }}>
            <div
              style={{
                color: accent,
                fontSize: 22,
                letterSpacing: "0.24em",
                textTransform: "uppercase",
                marginBottom: 10,
                fontFamily: "'DejaVu Sans', sans-serif",
              }}
            >
              {sec.heading}
            </div>
            {(sec.items || []).map((item, j) => (
              <div key={j} style={{ color: "#f3eee2", fontSize: 28, lineHeight: 1.5 }}>
                {item}
              </div>
            ))}
          </div>
        ))}
        <div
          style={{
            marginTop: 48,
            color: "#9ca3af",
            fontSize: 18,
            letterSpacing: "0.25em",
            textTransform: "uppercase",
            fontFamily: "'DejaVu Sans', sans-serif",
          }}
        >
          KinoLab Studio 2027 · OpenTimelineIO · Remotion
        </div>
      </div>
    </AbsoluteFill>
  );
};
