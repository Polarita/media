import React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";

export interface LowerThirdProps {
  style?: "retro8mm" | "classic" | "modern";
  text?: string;
  subtext?: string;
}

export const LowerThird: React.FC<LowerThirdProps> = ({
  style = "retro8mm",
  text = "Popisek",
  subtext = "",
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const slide = spring({ frame, fps, config: { damping: 18, stiffness: 80 } });
  const fadeOut = interpolate(
    frame,
    [Math.max(0, durationInFrames - Math.round(fps * 0.45)), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  const accent = style === "modern" ? "#38bdf8" : style === "classic" ? "#d4af37" : "#e8a84a";

  return (
    <AbsoluteFill style={{ justifyContent: "flex-end", padding: "0 72px 88px 72px" }}>
      <div
        style={{
          display: "inline-flex",
          flexDirection: "column",
          maxWidth: 900,
          background: "rgba(10, 10, 12, 0.78)",
          borderLeft: `6px solid ${accent}`,
          padding: "16px 26px",
          borderRadius: 6,
          transform: `translateX(${interpolate(slide, [0, 1], [-40, 0])}px)`,
          opacity: Math.min(slide, fadeOut),
          fontFamily: "'Noto Sans', 'DejaVu Sans', sans-serif",
        }}
      >
        <div style={{ color: "#f8fafc", fontSize: 34, fontWeight: 700 }}>{text}</div>
        {subtext && <div style={{ color: "#cbd5e1", fontSize: 22, marginTop: 4 }}>{subtext}</div>}
      </div>
    </AbsoluteFill>
  );
};
