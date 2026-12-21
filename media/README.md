# Media

Videos are not stored in git (GitHub rejects files over 100 MB and the repo
gets slow well before that). They go in the repository's **Releases** as
assets, up to 2 GB per file.

Suggested clips:

- the same task at the b = 1e-4 reference and at a larger backlash, side by side (corrected model only)
- one failure where the arm visibly oscillates near the goal
- the hardware rig once it runs: a slow reversal showing the dead zone

Make a side-by-side clip and a small GIF for the README:

```bash
ffmpeg -i nominal.mp4 -i backlash_0p1.mp4 -filter_complex hstack=inputs=2 side_by_side.mp4
ffmpeg -i side_by_side.mp4 -vf "fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" -loop 0 side_by_side.gif
```

Keep README GIFs under ~10 MB; small GIFs can be committed here and
embedded with `![](media/side_by_side.gif)`.
