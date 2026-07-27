# The Source of All

A ~45-second video meditation on Marcus Aurelius, *Meditations* VI.36:

> Asia, Europe are corners of the universe: all the sea a drop in the
> universe; Athos a little clod of the universe: all the present time is a
> point in eternity. All things are little, changeable, perishable. All
> things come from thence... And accordingly the lion's gaping jaws, and
> that which is poisonous, and every harmful thing, as a thorn, as mud,
> are after-products of the grand and beautiful... form a just opinion of
> the source of all.

## Scenes

1. **Corners of the universe** — a labelled Earth (Asia, Europe) recedes
   until it is a speck among the stars.
2. **A drop in the universe** — a full-screen ocean contracts into a single
   droplet adrift in space.
3. **A point in eternity** — an infinite shimmering line with one burning
   point: the present.
4. **Little, changeable, perishable** — forms of light coalesce, hold for a
   moment, and dissolve into rising motes.
5. **The source of all** — a radiant center streams particles outward; all
   are born gold, and some turn crimson and mud-dark as they travel — the
   thorn and the mud as after-products of the grand and beautiful.
6. **Return** — everything is drawn back into the source, leaving a single
   quiet star.

## Build

Requires `numpy`, `Pillow`, and `ffmpeg`.

```sh
python3 render.py video          # renders source_of_all_silent.mp4
python3 audio.py                 # renders ambience.wav (drone soundtrack)
ffmpeg -i source_of_all_silent.mp4 -i ambience.wav \
       -c:v copy -c:a aac -b:a 160k -shortest source_of_all.mp4
```

`python3 render.py preview <t> ...` writes still PNGs at the given times
for quick inspection.

The final video is `source_of_all.mp4` (1280x720, 30 fps, H.264 + AAC).
