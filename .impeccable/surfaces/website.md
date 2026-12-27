---
version: 1
slug: "website"
primary_target: "website"
related_targets: ["website/app.js","website/style.css","website/index.html"]
---

# Surface brief: PitGenius website (all pages)

Scope: restyle every page of website/ (Season, Races, Race, Replay list, Replay, Method, Next race). Content
and features unchanged; new features are suggested, not built.
Mode: operate. Audience: assessors/recruiters and F1 fans, equally.
Constraints (owner): Windows 11 title bar with window controls and icon navigation in it; icons for buttons
wherever possible; no eyebrow text, no explanatory text about UI features; no information tiles, pills or
tablet buttons; extremely simple but elegant; no purple.

## Direction contract

THESIS: Every page is an official timing sheet: the results laid out as ruled classification tables, the
model always printed next to its baseline. It refuses the dark dashboard of KPI tiles and glowing red lines.

OWN-WORLD: White sheet (#ffffff) under a light Windows title bar (#f3f3f3); ink #111315 in Arial; 3px ink
rule under each sheet title, 1px ink rule under table heads, #d9dcdf hairlines and #f5f6f7 alternate rows;
navy #1f4e79 carries the model and the current selection; red #c8102e only for soft tyres and losses;
square corners everywhere; uppercase bold sheet and section titles.

STORY: The visitor sees at once how far off the predictions were against the grid, opens a race from the
chart or the race table, reads the driver classification and strategy, and plays a replay with standard
controls.

FIRST VIEWPORT: 40px title bar (mark, PitGenius, four icon nav buttons, window controls right); sheet
title with date range on the right over a 3px rule; one lead paragraph; the measures table (Measure,
PitGenius, Baseline, Baseline is); the race-by-race chart filling the width below.

FORM: Timing sheet, list position 1 (Impeccable's pick, over assigned 4), seed:ea8472d39942067c.

FINISH: "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
