import React from "react";
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

export interface IntroTitleProps {
  style?: "retro8mm" | "classic" | "modern";
  title?: string;
  subtitle?: string;
  year?: string;
}

const PALETTES = {
  retro8mm: {
    bg: "radial-gradient(ellipse at center, #2d2116 0%, #140e09 68%, #070503 100%)",
    accent: "#e8a84a",
    text: "#f8ebd2",
    sub: "#d8be92",
    font: "'DejaVu Serif', 'Liberation Serif', Georgia, serif",
    mono: "'DejaVu Sans Mono', monospace",
    frameBorder: "rgba(232, 168, 74, 0.35)",
  },
  classic: {
    bg: "radial-gradient(ellipse at center, #1b1d24 0%, #0d0e12 72%, #050507 100%)",
    accent: "#d4af37",
    text: "#f5f5f0",
    sub: "#c9c4b0",
    font: "'Liberation Serif', 'DejaVu Serif', Georgia, serif",
    mono: "'DejaVu Sans', sans-serif",
    frameBorder: "rgba(212, 175, 55, 0.42)",
  },
  modern: {
    bg: "linear-gradient(135deg, #0f172a 0%, #111827 55%, #090d16 100%)",
    accent: "#38bdf8",
    text: "#f8fafc",
    sub: "#cbd5e1",
    font: "'Noto Sans', 'Liberation Sans', 'DejaVu Sans', sans-serif",
    mono: "'DejaVu Sans', sans-serif",
    frameBorder: "rgba(56, 189, 248, 0.35)",
  },
};

export const IntroTitle: React.FC<IntroTitleProps> = ({
  style = "retro8mm",
  title = "Archivní film",
  subtitle = "",
  year = "",
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const pal = PALETTES[style] || PALETTES.retro8mm;

  const enter = spring({ frame, fps, config: { damping: 20, stiffness: 60 } });
  const fadeOut = interpolate(
    frame,
    [Math.max(0, durationInFrames - Math.round(fps * 0.7)), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  const fadeIn = interpolate(frame, [0, Math.round(fps * 0.6)], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const opacity = Math.min(fadeIn, fadeOut);
  const scale = interpolate(frame, [0, durationInFrames], [0.985, 1.035]);
  const lineWidth = interpolate(enter, [0, 1], [0, 260]);
  const flicker =
    style === "retro8mm" ? 0.96 + 0.04 * Math.sin(frame * 1.9) : 1.0;

  return (
    <AbsoluteFill
      style={{
        background: pal.bg,
        justifyContent: "center",
        alignItems: "center",
        fontFamily: pal.font,
        opacity: opacity * flicker,
      }}
    >
      {/* Film grain & sprocket framing for retro8mm */}
      {style === "retro8mm" && (
        <div
          style={{
            position: "absolute",
            inset: 34,
            boxShadow: "inset 0 0 180px rgba(0,0,0,0.85)",
            border: `2px solid ${pal.frameBorder}`,
            borderRadius: 10,
            pointerEvents: "none",
          }}
        />
      )}
      {style === "classic" && (
        <div
          style={{
            position: "absolute",
            inset: 48,
            border: `1px solid ${pal.frameBorder}`,
            pointerEvents: "none",
          }}
        />
      )}

      <div
        style={{
          transform: `scale(${scale}) translateY(${interpolate(enter, [0, 1], [22, 0])}px)`,
          textAlign: "center",
          padding: "0 100px",
        }}
      >
        {year && (
          <div
            style={{
              fontFamily: pal.mono,
              color: pal.accent,
              fontSize: 32,
              letterSpacing: style === "modern" ? "0.28em" : "0.35em",
              textTransform: "uppercase",
              marginBottom: 22,
              fontWeight: 600,
            }}
          >
            {year}
          </div>
        )}
        <div
          style={{
            color: pal.text,
            fontSize: title.length > 26 ? 68 : 88,
            fontWeight: style === "modern" ? 700 : 600,
            letterSpacing: style === "modern" ? "0.02em" : "0.06em",
            lineHeight: 1.12,
            textShadow: "0 8px 36px rgba(0,0,0,0.72)",
          }}
        >
          {title}
        </div>
        <div
          style={{
            width: lineWidth,
            height: 3,
            background: pal.accent,
            margin: "28px auto",
            borderRadius: 2,
            opacity: 0.85,
          }}
        />
        {subtitle && (
          <div
            style={{
              color: pal.sub,
              fontSize: 30,
              letterSpacing: "0.08em",
              fontStyle: style === "modern" ? "normal" : "italic",
              opacity: interpolate(frame, [Math.round(fps * 0.45), Math.round(fps * 1.1)], [0, 1], {
                extrapolateLeft: "clamp",
                extrapolateRight: "clamp",
              }),
            }}
          >
            {subtitle}
          </div>
        )}
      </div>

      {/* Subtle footer badge */}
      <div
        style={{
          position: "absolute",
          bottom: 58,
          color: pal.sub,
          opacity: 0.45,
          fontFamily: "'DejaVu Sans', sans-serif",
          fontSize: 18,
          letterSpacing: "0.22em",
          textTransform: "uppercase",
        }}
      >
        KinoLab Studio · Remastered Archive
      </div>
    </AbsoluteFill>
  );
};
