# Movie Matcher — Design spec: "Neon picture house"

Source of truth: the three static mockups in `docs/design/` (`mockup-daily.html`, `mockup-home.html`, `mockup-results.html`), designed at **400px wide**. Open them in a browser beside the app. If this spec and a mockup disagree, the mockup wins.

## Fonts (Google Fonts)
`https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;600;700&family=Libre+Baskerville:ital@1&family=Limelight&family=Yellowtail&display=swap`

| Role | Font |
|---|---|
| Neon page title ("Daily Challenge", "Movie Matcher") | Yellowtail 58–60px |
| Letter-board sign | Anton, uppercase |
| Film titles in reels | Limelight 20px |
| Link / clue text in overlaps | Libre Baskerville italic 12px / 15px line height |
| Everything else (labels, inputs, buttons) | Inter |

## Colours
| Token | Value | Use |
|---|---|---|
| bg | `#1B0B0C` | Page |
| cream | `#F3E6CC` / `#FFF1D6` | Body text / film titles |
| muted | `#C9A97A` | Small caps labels, years |
| neon | `#FFD39A` | Title, with text-shadow `0 0 1px #FFF1D6, 0 0 6px rgba(255,150,60,.55), 0 0 18px rgba(255,90,40,.22)` (subtle, not blown out) |
| amber | `#FFC27A` | Active reel, middle reels on results, focus |
| red | `#C8242F` | Primary buttons |
| sign frame | `#2A0F10` | Behind the bulbs |
| board | `#F8F2E4` | Letter board, `inset 0 0 18px rgba(255,214,150,.55)` |
| endpoint rim | `#E9D3A8` | First and last film |
| solved rim | `#6FBF8B` (label `#8FD6A6`) | Correct guess |
| missed rim | `#C8242F` | Out of guesses |
| waiting rim | `#5C3B33` | Not yet played |
| input | bg `#2A1415`, border `#6A4A3A` | Search fields |

## The sign (letter board with bulbs)
- Outer frame: padding **18px**, radius 8px, background `#2A0F10` plus bulbs: `radial-gradient(circle, #FFF8E1 0 1.8px, #FFD27A 3.4px, rgba(255,196,96,.45) 4.4px, transparent 6px) 0 0 / 18px 18px`.
- **Frame width and height must be multiples of 18px** (e.g. 342 × 162) so bulbs run evenly all the way round.
- Board sits inside the padding: bulbs never touch the white board.
- Rows of Anton uppercase separated by 1px `#D9CFBB` lines, black text `#141010`.

## Reels (the core component)
Measurements at 400px; scale everything with the reel diameter **D** on narrower screens (D = min(372px, viewport − 28px)).

| Part | Value at D = 372 |
|---|---|
| Reel | circle, diameter 372, rim 10px solid (state colour), transparent inside |
| Sprocket holes | a second circle inset 3.5px, `border: 3px dotted <bg colour>` |
| Spacing | each reel's top is **236px** below the previous (0.634 D) → overlaps of 136px |
| Film content | box 300 × 100, centred on the reel's centre: small label, title, year |
| Link text | box 180 × 60, centred on the midpoint between two reel centres, text centred |
| Five reels | total height 1,316px |

- **Link text must never touch a rim.** At these sizes a 3-line, 180px-wide block has ≥14px clearance. Keep link text **≤ 80 characters / 12 words**.
- Reels are drawn in order (later on top). Rims cross visibly in each overlap.

## Text rules for links (main page AND Daily)
- One short description that is true of **both** films: e.g. "Directed by Martin Scorsese." or "A true story of a young man living outside the law."
- **Never** start with "Both…", never "AI note:", no scores, no name lists.
- ≤ 12 words / 80 characters.

## Pages
- **Daily Challenge:** neon title → sign (No., both end films, "3 hidden features · 3 guesses each") → 5 reels (opening feature, 3 hidden, closing feature) with 4 link clues → progress squares.
- **Home:** neon "Movie Matcher" → sign "Tonight's main feature / The Daily Challenge" → mini preview (end films + 3 "?") → big red "Play today's challenge" → "Second feature: Link any two films" form.
- **Results:** sign with the two picks → Route A / Route B tabs (random which is A) → 5 reels for the selected route with link text in overlaps → "Route A is better" (primary) / "See route B" / "How these films link" (opens the old details: scores, genres, people).

## Accessibility
Real buttons, inputs with labels, 44px touch targets, text contrast ≥ 4.5:1. Reels are decorative (`aria-hidden`); film names and link text are real text in reading order.
