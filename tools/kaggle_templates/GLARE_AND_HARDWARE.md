# Reflections on transparent packaging - evaluation and hardware

Synthetic glare in training (screen-blended highlights that keep >= 75 % of the packet's edge energy) teaches the
models to tolerate MILD reflections. It cannot recover detail that a real reflection hides: when a pin, ring or end
shape is washed out, the correct output is UNCERTAIN, not a guessed class. Fix the optics first.

## Glare evaluation set (real images, never synthetic)
Record at the station camera (Live Inspection → Record), one session per condition, every packet type, 20-40 s each:
| condition | purpose |
|---|---|
| existing room light | baseline |
| diffuse light (softbox / diffuser sheet over the station) | removes specular hot spots |
| linear polariser on the lens, rotated for minimum glare | removes much of the reflection off plastic |
| cross-polarised: polarising film on the light + polariser on the lens at 90° | strongest suppression |
| exposure / gain fixed manually (auto-exposure off), 2-3 settings | avoids blown-out highlights |
Annotate these as their own capture sessions and keep them out of training until they have been evaluated: they are
the honest test of glare robustness. Report per condition: per-class recall, UNCERTAIN rate, P3→P2 and P4→P3.

## Hardware recommendations (separate from training)
1. Diffuse, even lighting from two sides or a ring diffuser; no bare point light above the station.
2. Polarising filter on the camera; cross-polarisation if the light can be filtered.
3. Manual exposure and gain, set so the brightest bag area is not saturated; fixed white balance.
4. Matte, uniform station background; the camera fixed at the height used for the training captures.
5. Keep the camera resolution of the training data (the live 1280×720 stream vs 1920×1080 stills was a measured
   domain shift - record training data from the live stream where possible).
