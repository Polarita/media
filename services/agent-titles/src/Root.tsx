import React from "react";
import { Composition } from "remotion";
import { IntroTitle } from "./templates/IntroTitle";
import { ChapterCard } from "./templates/ChapterCard";
import { LowerThird } from "./templates/LowerThird";
import { EndCredits } from "./templates/EndCredits";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="IntroTitle"
        component={IntroTitle}
        durationInFrames={112}
        fps={25}
        width={1920}
        height={1080}
        defaultProps={{
          style: "retro8mm",
          title: "1991 · Mejdan",
          subtitle: "Rodinný archiv · Restaurováno",
          year: "1991",
        }}
      />
      <Composition
        id="ChapterCard"
        component={ChapterCard}
        durationInFrames={75}
        fps={25}
        width={1920}
        height={1080}
        defaultProps={{
          style: "retro8mm",
          chapterNumber: 1,
          title: "Úvodní část",
          subtitle: "",
        }}
      />
      <Composition
        id="LowerThird"
        component={LowerThird}
        durationInFrames={100}
        fps={25}
        width={1920}
        height={1080}
        defaultProps={{
          style: "retro8mm",
          text: "Mejdan 1991",
          subtext: "8mm archiv",
        }}
      />
      <Composition
        id="EndCredits"
        component={EndCredits}
        durationInFrames={150}
        fps={25}
        width={1920}
        height={1080}
        defaultProps={{
          style: "retro8mm",
          title: "Konec filmu",
          subtitle: "Restaurováno v KinoLab Studio 2027",
          sections: [
            { heading: "Obraz & Kolorizace", items: ["SCUNet-GAN · DDColor-Large · Real-ESRGAN 2×"] },
            { heading: "Titulky & Střih", items: ["Remotion 4 · OpenTimelineIO"] },
          ],
        }}
      />
    </>
  );
};
