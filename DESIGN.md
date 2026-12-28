---
name: PitGenius
description: Formula 1 finishing-position predictions, pit strategy and lap-by-lap replays, laid out as a timing sheet in black, white and red.
colors:
  paper: "#0f1012"
  chrome: "#17181b"
  chrome-hover: "#24262a"
  ink: "#f2f3f5"
  ink-secondary: "#c3c7cd"
  ink-tertiary: "#979ca4"
  hairline: "#2c2f34"
  alternate-row: "#141619"
  model-red: "#e6002b"
  model-red-deep: "#b80022"
  model-wash: "#3a1219"
  grid-grey: "#8b9099"
  gain-green: "#3ccf7f"
  loss-orange: "#ff8a3d"
  soft-tyre-red: "#ff3344"
  medium-tyre-yellow: "#f2c200"
  hard-tyre-white: "#f2f3f5"
  safety-car-yellow: "#f2c400"
typography:
  call:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "28px"
    fontWeight: 700
    letterSpacing: "0.01em"
  display:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "24px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "0.02em"
  plan:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "18px"
    fontWeight: 700
  brand:
    fontFamily: "Segoe UI Variable Text, Segoe UI, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 700
  nav:
    fontFamily: "Segoe UI Variable Text, Segoe UI, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 600
  title:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "14px"
    fontWeight: 700
    letterSpacing: "0.03em"
  lead:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.65
  body:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.6
    fontFeature: "tnum"
  small:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Arial, Helvetica Neue, Helvetica, sans-serif"
    fontSize: "11.5px"
    fontWeight: 700
    letterSpacing: "0.06em"
  mono:
    fontFamily: "ui-monospace, Consolas, monospace"
    fontSize: "12px"
    lineHeight: 1.5
rounded:
  none: "0px"
  mark: "6px"
  nav: "8px"
  ring: "50%"
spacing:
  cell: "8px 10px"
  cell-tight: "5px 8px"
  section: "32px"
  gutter: "40px"
  sheet: "28px 32px 56px"
  sheet-sm: "20px 16px 40px"
components:
  site-header:
    backgroundColor: "{colors.chrome}"
    textColor: "{colors.ink}"
    height: "58px"
  brand:
    textColor: "{colors.ink}"
    typography: "{typography.brand}"
  nav-link:
    textColor: "{colors.ink-secondary}"
    typography: "{typography.nav}"
    rounded: "{rounded.nav}"
    padding: "7px 12px"
  nav-link-hover:
    backgroundColor: "{colors.chrome-hover}"
    textColor: "{colors.ink}"
  nav-link-active:
    backgroundColor: "{colors.chrome-hover}"
    textColor: "{colors.ink}"
  icon-button:
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    size: "32px"
  icon-button-hover:
    backgroundColor: "{colors.chrome-hover}"
  icon-button-disabled:
    textColor: "{colors.hairline}"
  icon-button-solid:
    backgroundColor: "{colors.model-red}"
    textColor: "{colors.paper}"
    rounded: "{rounded.none}"
    size: "32px"
  icon-button-solid-hover:
    backgroundColor: "{colors.model-red-deep}"
  table-head:
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    padding: "8px 10px"
  table-cell:
    typography: "{typography.body}"
    padding: "{spacing.cell}"
  table-row-even:
    backgroundColor: "{colors.alternate-row}"
  table-row-link-hover:
    backgroundColor: "{colors.model-wash}"
  select:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "4px 6px"
  tyre-ring:
    backgroundColor: "{colors.paper}"
    typography: "{typography.label}"
    rounded: "{rounded.ring}"
    size: "24px"
  tooltip:
    backgroundColor: "{colors.chrome-hover}"
    textColor: "{colors.ink}"
    typography: "{typography.small}"
    padding: "7px 10px"
---

# Design System: PitGenius

## Overview
**Creative North Star: "The Timing Sheet"**

Every page is a timing sheet printed in black, white and red: a near-black sheet under a quiet site header, results set as ruled classification tables, the model always printed beside its baseline. The data leads and the chrome recedes; red is the one colour that speaks for itself, and red always means the model or the current selection.

The sheet refuses the glowing motorsport dashboard: no KPI tiles, no neon lines, no cards, no pills. Hierarchy comes from rules of different weights (a 3px white rule under the sheet title, a 1px white rule under each section and table head, dark hairlines between rows), from uppercase bold titles, and from tabular figures that line up column by column. Page navigation is four plain text links in the header, then a hairline divider and a GitHub icon link to the source code; actions on the sheet are icon buttons, labelled for assistive technology and by tooltip rather than by visible captions.

**Key Characteristics:**
- Near-black paper, white ink in Arial, tabular figures wherever numbers appear.
- A 58px sticky site header holds the red-and-white brand mark, the name and four text links.
- Ruled tables with alternate-row tint are the main content form.
- Red for the model and selection; orange for losses, green for gains, a brighter red only for soft tyres.
- Square corners on the sheet; the only round forms are the header's mark and links and the tyre rings.

## Colors
A dark, near-monochrome sheet in black, white and red, with a small set of motorsport signal colours, each bound to a single meaning.

### Primary
- **Model Red** (#e6002b): the model's line and points in charts, the solid play button, sort-active arrows, pit marks and the BOX call, the next-race chevron, focus rings, range-input accent, and the red half of the brand mark.
- **Model Red Deep** (#b80022): hover of the solid icon button only.
- **Model Wash** (#3a1219): hover row of a linked table row, selected driver row in the replay tower, chart point hover, text selection.

### Signal
- **Gain Green** (#3ccf7f): better-than-baseline figures; green-flag status square.
- **Loss Orange** (#ff8a3d): worse-than-baseline figures, DNF marks, P(DNF) bar fill, red-flag status. Losses are orange so they never read as the model's red.
- **Soft Tyre Red** (#ff3344), **Medium Tyre Yellow** (#f2c200), **Hard Tyre White** (#f2f3f5): Pirelli sidewall rings only.
- **Safety Car Yellow** (#f2c400): SC status square (VSC at half opacity) and the SC band in replay strips.
- **Grid Grey** (#8b9099): the starting-grid baseline series in charts (one step darker than Ink Tertiary).

### Neutral
- **Paper** (#0f1012): the sheet and tyre ring fills.
- **Chrome** (#17181b): site header and footer.
- **Chrome Hover** (#24262a): hover and active fill for header links, icon-button hover, tooltip background.
- **Ink** (#f2f3f5): text, the heavy rules, axis lines, the white half of the brand mark.
- **Ink Secondary** (#c3c7cd): idle header links, lead text, meta, team names, chart labels, definition terms.
- **Ink Tertiary** (#979ca4): retired rows in the tower, idle sort arrows, select borders, plan arrows.
- **Hairline** (#2c2f34): row rules, chart gridlines, header and footer borders, tooltip border, tool separators, disabled icons.
- **Alternate Row** (#141619): even table rows, code blocks, bar tracks, next-race hover.

### Named Rules
**The Red Means Model Rule.** Model red appears only where the model, its output or the current selection is shown (and in the brand mark); nothing decorative is red.

**The One Meaning Rule.** Each signal colour carries one meaning: orange is a loss, green is a gain, yellow is a safety car or a medium tyre, the brighter red is a soft tyre. Never use them as decoration or emphasis. Purple is never used.

## Typography
**Sheet font:** Arial, falling back to Helvetica Neue and Helvetica, the face of printed timing sheets; neutral, dense, and with figures that set cleanly in tabular columns (`font-variant-numeric: tabular-nums` on all table cells and figures).
**Header font:** Segoe UI Variable Text, falling back to Segoe UI, only in the site header (brand and links), so the frame reads apart from the sheet.
**Mono:** ui-monospace or Consolas, 12px, only for code-like notes on the Method page.

### Hierarchy
- **Call** (700, 28px, uppercase, 0.01em): the replay's live STAY OUT / BOX call; red when it says box.
- **Display** (700, 24px, line-height 1.2, uppercase, 0.02em; 19px under 560px): the sheet title, one per page, over the 3px ink rule.
- **Plan** (700, 18px): the recommended pit strategy line with tyre rings.
- **Brand** (700, 17px, header font): the PitGenius name beside the mark.
- **Nav** (600, 14px, header font): the four header links.
- **Title** (700, 13px, uppercase, 0.03em): section headings over a 1px ink rule.
- **Body** (400, 15px, line-height 1.6): table cells and prose. **Lead** (400, 16px, line-height 1.65, secondary ink; 15px under 560px): the paragraph under each sheet title, running the full sheet width.
- **Small** (400, 13px): meta, chart keys, footer, tooltips.
- **Label** (700, 11.5px, uppercase, 0.06em, secondary ink): table column heads.

**The Uppercase Is Structure Rule.** Uppercase bold is reserved for structural headings (sheet title, section title, column heads, the next-race name and the call). Never use it for decorative kicker or eyebrow lines above headings.

## Layout
The header and the sheet share one centred column, max 1180px wide. The header has 32px side padding and the sheet is padded 28px top, 32px sides and 56px bottom; under 560px these drop to 16px sides and 20px / 40px top and bottom. The footer's text aligns to the same column. Sections sit 32px apart. Two-column pages (race strategy, replay) use a grid of roughly 1.1fr to 1fr with a 40px gutter, collapsing to one column at 860px. Tables fill the width and scroll horizontally inside their wrapper rather than squeezing. Under 560px cells tighten to 6px side padding, non-essential columns hide, and the measures table restacks into a three-column grid with its explanation on a full-width second line. The season chart keeps a 720px minimum and scrolls.

Density is sheet-like: 10px by 12px cells (6px by 8px in the replay tower), 16px above the lead, 44px between sections, no decorative whitespace bands.

## Elevation & Depth
The sheet is flat. Depth comes from rules and tonal layers only: chrome (#17181b) frames the near-black paper top and bottom, and alternate rows tint the tables one step lighter.

**Shadow Vocabulary**
- **Tooltip** (`0 4px 14px rgba(0, 0, 0, .5)`): the chart tooltip, the only floating element, also edged with a 1px hairline.

**The Rules Not Shadows Rule.** Separate content with rules (3px ink, 1px ink or 1px hairline), never with shadows, cards or raised panels.

## Shapes
The sheet is square-cornered: icon buttons, selects (`border-radius: 0` set explicitly), tooltips, bars and status marks. Round forms are limited to three places. The header's links are softly rounded (8px) and its brand mark is a 22px square with 6px corners, split diagonally into hard red and white halves (a 135deg gradient with no blend). Tyre rings are circles (50%) with a coloured border, because that is what a Pirelli sidewall looks like. Status marks are 10px squares.

## Components

### Site Header
The quiet frame. It is sticky and 58px high, with a chrome background, a hairline bottom border and Segoe UI. On the left is the brand: the 22px red-and-white mark and "PitGenius" in bold 17px (the name hides under 560px). On the right are four text links (Season, Races, Replay, Method) with 4px gaps and 7px by 12px padding (6px by 8px on small screens) in 600-weight 14px secondary ink. Hover and active both fill chrome-hover with ink text and 8px corners.

### Icons
Inline SVG on a 20px viewBox, drawn at 18px, no fill, 1.5px round-capped strokes in currentColor. Every icon-only control has `aria-label` and a `title` tooltip.

### Icon Buttons
The only button form on the sheet. 32px square, transparent, ink icon; hover fills chrome-hover over 0.15s. Disabled (`aria-disabled`) fades the icon to hairline and drops pointer events. Solid variant (replay play/pause only): model red fill, paper icon, hover red deep. Groups sit right of the sheet title, 2px apart, divided by a 1px by 20px hairline separator.

### Tables
The signature component. Head cells are 11.5px bold uppercase secondary ink, padded 10px by 12px, with a 1px ink rule beneath. Body cells have a hairline rule beneath, even rows tinted alternate-row, and numbers right-aligned (`.r`) in tabular figures. Driver codes are bold with 0.02em tracking; team names are secondary ink. Better figures are green, worse figures orange; DNF is bold orange. On linked rows the whole row is clickable, and hover tints it model wash and underlines the bold link. Sortable heads hold a bare button with a 4px CSS triangle (ink-tertiary, red when ascending); hover turns the label red. The measures table sets the figure bold and right-aligned beside a secondary-ink baseline column.

### Definition List
Two-column facts: secondary-ink terms left, bold tabular values right, 7px vertical padding, hairline beneath each pair.

### Selects
Native selects for replay speed (1×, 2×, 4× speed) and driver choice, restyled: 36px high, 600 14px Arial, chrome fill, 1px hairline border (ink-tertiary and chrome-hover on hover), square, with a drawn 12px chevron on the right; options on chrome. Focus shows the 2px red ring.

### Play button
40px red button with 8px rounded corners and a filled white play or pause icon (24px); deep red on hover, slight press on click. The only filled control on the site.

### Race status grid
Two rows, Official and Estimated (from lap times). Each row has its bold name, the current status as a square mark plus label, and a strip of one cell per lap: dark green for green laps, olive for VSC, yellow for safety car, bright red for red flag. Laps after the current one are dimmed and the current lap is outlined in ink. Below: the estimated SC and VSC chances, a lap scale (1, every 10, last), and a colour key.

### Tyre Rings
24px circle, 3px border in the compound colour, paper fill, 11px bold letter (S in soft red; M and H in ink). Mini variant 18px with 2px border for table cells; plan variant 30px with 4px border.

### Status and Bars
Race status: bold label preceded by a 10px square (green, SC yellow, VSC yellow at half opacity, orange for red flag). P(DNF): a 48px by 6px alternate-row track with an orange fill.

### Charts
Full-width inline SVG. Axis lines are ink, gridlines hairline and labels 12px secondary ink. The model series is red, the grid baseline grey, and dashed lines mark secondary series. Points are focusable: hover or focus fills the hit area with model wash and shows the tooltip (chrome-hover, hairline border, ink text). Keys are 13px secondary-ink rows of short line samples, not boxes.

### Next Race Line
A full-width link row: 10px vertical padding, hairline beneath, bold uppercase 12px race name, red chevron icon right; hover tints alternate-row.

### Replay Transport
The transport row holds the solid play button, a flexible range input with a red accent, a bold lap label (min 96px) and the speed select, with a hairline beneath. Below it sit a status line and a 40px status strip with 11px row labels.

## Do's and Don'ts

### Do:
- **Do** print the model's figure next to its baseline in every table and chart: the model in red (#e6002b), the baseline in grid grey (#8b9099) or secondary ink (#c3c7cd).
- **Do** use icon buttons (32px square, 18px stroke icons) with `aria-label` and `title` for every action on the sheet.
- **Do** separate content with rules: 3px ink under the sheet title, 1px ink under section and table heads, 1px hairline (#2c2f34) between rows.
- **Do** set every number in tabular figures and right-align numeric columns.
- **Do** keep the sheet square-cornered; rounding belongs only to the header links (8px), the brand mark (6px) and the tyre rings.

### Don't:
- **Don't** add eyebrow or kicker text above headings, or explanatory captions about how the UI works.
- **Don't** build information tiles, KPI cards, pills, badges or tablet-shaped buttons; a figure belongs in a table row or a facts list.
- **Don't** use purple anywhere.
- **Don't** name any Formula 1 team as the source of the palette; describe it as black, white and red.
- **Don't** add text-labelled buttons where an icon can carry the action.
- **Don't** use shadows for separation; the tooltip is the only shadowed element.
- **Don't** use the signal colours (orange, green, yellows, soft-tyre red) for decoration or emphasis outside their single meaning.
- **Don't** add glow, neon or gradient effects; the brand mark's hard diagonal split is the only gradient.
