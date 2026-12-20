# Tuning guide

| Situation | Try |
|---|---|
| Scan is too slow | Fast preset, a smaller frame size, time ranges instead of the full video, turn off Small-face mode |
| Person only appears briefly | Raise frames per second, or re-scan around a timestamp |
| Faces are tiny (people far from the camera) | Small-face mode on, lower minimum face width, lower detection confidence |
| Too many false candidates | Raise "Keep candidates scoring above", raise detection confidence, add more varied reference faces |
| No candidates at all | Lower the score threshold (0.25 is reasonable for blurry footage) and check the video is good enough to see the face by eye |
| Browser can't play the file | Convert to H.264 MP4 at 1080p or 1440p, for example with ffmpeg |

Scores on clear selfies are typically 0.5 to 0.75. On small, compressed or screen-captured faces a true match is often only 0.25 to 0.45, so rank and review rather than relying on a fixed cutoff.
