import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig } from "remotion";

export interface ChapterCardProps {
  style?: "retro8mm" | "classic" | "modern";
  chapterNumber?: number;
  title?: string;
  subtitle?: string;
}

export const ChapterCard: React.FC<ChapterCardProps> = ({
  style = "retro8mm",
  chapterNumber = 1,
  title = "Kapitola",
  subtitle = "",
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const fadeIn = interpolate(frame, [0, Math.round(fps * 0.45)], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const fadeOut = interpolate(
    frame,
    [Math.max(0, durationInFrames - Math.round(fps * 0.5)), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  const accent = style === "modern" ? "#38bdf8" : style === "classic" ? "#d4af37" : "#e8a84a";
  const bg =
    style === "modern"
      ? "linear-gradient(120deg, #0b1120 0%, #111827 100%)"
      : style === "classic"
      ? "radial-gradient(circle, #181a21 0%, #090a0d 100%)"
      : "radial-gradient(circle, #241b12 0%, #0c0805 100%)";

  return (
    <AbsoluteFill
      style={{
        background: bg,
        justifyContent: "center",
        alignItems: "center",
        opacity: Math.min(fadeIn, fadeOut),
        fontFamily: style === "modern" ? "'Noto Sans', 'Liberation Sans', sans-serif" : "'DejaVu Serif', Georgia, serif",
      }}
    >
      <div style={{ textAlign: "center", padding: "0 90px" }}>
        <div
          style={{
            color: accent,
            fontSize: 26,
            letterSpacing: "0.32em",
            textTransform: "uppercase",
            marginBottom: 16,
            fontFamily: "'DejaVu Sans', sans-serif",
          }}
        >
          Kapitola {chapterNumber}
        </div>
        <div
          style={{
            color: "#f7f0e2",
            fontSize: 64,
            fontWeight: 600,
            letterSpacing: "0.04em",
            textShadow: "0 6px 24px rgba(0,0,0,0.65)",
          }}
        >
          {title}
        </div>
        {subtitle && (
          <div style={{ color: "#cbbba0", fontSize: 26, marginTop: 18, fontStyle: "italic" }}>
            {subtitle}
          </div>
        )}
      </div>
    </AbsoluteFill>
  );
};
