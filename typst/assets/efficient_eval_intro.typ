// Native Typst diagram for Figure 2 (in-progress efficient evaluation matrix).
// Evaluated cells use the paper's green/light-pink score palette; robots, target
// dashed outline, and arrow use neutral monochrome grays to avoid color confusion.

#let COL_GREEN_HI = rgb("#bce0c3")
#let COL_GREEN_TEXT = rgb("#103b19")

#let COL_ORANGE_MID = rgb("#f6d4a8")
#let COL_ORANGE_TEXT = rgb("#5a360c")

#let COL_PINK_CELL = rgb("#fad6d2")
#let COL_PINK_TEXT = rgb("#681e17")

#let COL_UNEVAL = luma(237)
#let COL_UNEVAL_TEXT = luma(110)
#let COL_NEUTRAL_DARK = luma(45)

#let _chevron-head(x, y, ux, uy, col, width, head: 3.4pt) = {
  let px = -uy
  let py = ux
  let st = (paint: col, thickness: width, cap: "round", join: "round")
  let bx = x - ux * head
  let by = y - uy * head
  place(top + left, curve(
    fill: none,
    stroke: st,
    curve.move((bx + px * (head * 0.62), by + py * (head * 0.62))),
    curve.line((x, y)),
    curve.line((bx - px * (head * 0.62), by - py * (head * 0.62))),
  ))
}

#let _arrow-line(x0, y0, x1, y1, col: COL_NEUTRAL_DARK, width: 1.2pt, head: 3.4pt) = {
  let dx = (x1 - x0) / 1pt
  let dy = (y1 - y0) / 1pt
  let len = calc.sqrt(dx * dx + dy * dy)
  let ux = dx / len
  let uy = dy / len
  place(top + left, line(
    start: (x0, y0),
    end: (x1, y1),
    stroke: (paint: col, thickness: width, cap: "round"),
  ))
  _chevron-head(x1, y1, ux, uy, col, width, head: head)
}

// Three distinct neutral-gray cute robot silhouettes:
// kind: "boxy" (classic antenna bot) | "dome" (astromech droid) | "twin" (visor / twin-antenna bot)
#let _robot-icon(kind: "boxy", size: 20pt) = box(width: size, height: size * 1.04, {
  let u = size / 38pt
  let cx = size / 2
  let cy = size * 0.54

  let body-light = luma(186)
  let body-mid = luma(156)
  let accent = luma(92)
  let dark = luma(46)

  if kind == "boxy" {
    // Classic boxy robot: single vertical antenna + orb, ears, two round eyes + smile
    let head-w = 22pt * u
    let head-h = 15.5pt * u
    let head-cy = cy - 5.0pt * u
    let torso-w = 15pt * u
    let torso-h = 10pt * u
    let torso-y = cy + 4.4pt * u

    // Legs & arms
    place(top + left, line(start: (cx - 3.6pt * u, torso-y + torso-h - 0.4pt * u), end: (cx - 3.6pt * u, torso-y + torso-h + 4.2pt * u), stroke: (paint: accent, thickness: 2.0pt * u, cap: "round")))
    place(top + left, line(start: (cx + 3.6pt * u, torso-y + torso-h - 0.4pt * u), end: (cx + 3.6pt * u, torso-y + torso-h + 4.2pt * u), stroke: (paint: accent, thickness: 2.0pt * u, cap: "round")))
    let ay = torso-y + 2.6pt * u
    place(top + left, line(start: (cx - torso-w / 2, ay), end: (cx - torso-w / 2 - 3.6pt * u, ay + 3.2pt * u), stroke: (paint: accent, thickness: 1.8pt * u, cap: "round")))
    place(top + left, line(start: (cx + torso-w / 2, ay), end: (cx + torso-w / 2 + 3.6pt * u, ay + 3.2pt * u), stroke: (paint: accent, thickness: 1.8pt * u, cap: "round")))

    // Torso
    place(top + left, dx: cx - torso-w / 2, dy: torso-y, rect(width: torso-w, height: torso-h, radius: 2pt * u, fill: body-mid, stroke: none))
    place(top + left, dx: cx - 4pt * u, dy: torso-y + 3pt * u, rect(width: 8pt * u, height: 2.4pt * u, radius: 1pt * u, fill: luma(228), stroke: none))

    // Antenna & ears
    let ant-top = head-cy - head-h / 2
    place(top + left, line(start: (cx, ant-top + 0.5pt * u), end: (cx, ant-top - 4.8pt * u), stroke: (paint: accent, thickness: 1.4pt * u, cap: "round")))
    place(top + left, dx: cx - 2.0pt * u, dy: ant-top - 6.8pt * u, circle(radius: 2.0pt * u, fill: accent))
    place(top + left, dx: cx - head-w / 2 - 1.8pt * u, dy: head-cy - 2.6pt * u, rect(width: 2.0pt * u, height: 5.2pt * u, radius: 0.8pt * u, fill: accent))
    place(top + left, dx: cx + head-w / 2 - 0.2pt * u, dy: head-cy - 2.6pt * u, rect(width: 2.0pt * u, height: 5.2pt * u, radius: 0.8pt * u, fill: accent))

    // Head + face
    place(top + left, dx: cx - head-w / 2, dy: head-cy - head-h / 2, rect(width: head-w, height: head-h, radius: 2.4pt * u, fill: body-light, stroke: none))
    let er = 1.9pt * u
    place(top + left, dx: cx - 4.8pt * u - er, dy: head-cy - 1.8pt * u - er, circle(radius: er, fill: dark))
    place(top + left, dx: cx + 4.8pt * u - er, dy: head-cy - 1.8pt * u - er, circle(radius: er, fill: dark))
    place(top + left, curve(
      fill: none,
      stroke: (paint: dark, thickness: 1.3pt * u, cap: "round"),
      curve.move((cx - 3.8pt * u, head-cy + 3.2pt * u)),
      curve.quad((cx, head-cy + 5.4pt * u), (cx + 3.8pt * u, head-cy + 3.2pt * u)),
    ))
  } else if kind == "dome" {
    // Astromech / dome-headed droid: semi-circular dome, single lens eye, barrel body with side struts
    let body-w = 17.5pt * u
    let body-h = 15pt * u
    let dome-y = cy - 3.5pt * u
    let barrel-y = dome-y

    // Side struts & feet
    place(top + left, dx: cx - body-w / 2 - 3.2pt * u, dy: barrel-y + 1.5pt * u, rect(width: 2.6pt * u, height: body-h + 2.5pt * u, radius: 1pt * u, fill: accent))
    place(top + left, dx: cx + body-w / 2 + 0.6pt * u, dy: barrel-y + 1.5pt * u, rect(width: 2.6pt * u, height: body-h + 2.5pt * u, radius: 1pt * u, fill: accent))
    place(top + left, dx: cx - body-w / 2 - 4.0pt * u, dy: barrel-y + body-h + 2.5pt * u, rect(width: 4.4pt * u, height: 2.2pt * u, radius: 0.8pt * u, fill: dark))
    place(top + left, dx: cx + body-w / 2 - 0.4pt * u, dy: barrel-y + body-h + 2.5pt * u, rect(width: 4.4pt * u, height: 2.2pt * u, radius: 0.8pt * u, fill: dark))

    // Dome + cylindrical torso
    place(top + left, dx: cx - body-w / 2, dy: dome-y - body-w / 2, circle(radius: body-w / 2, fill: body-mid))
    place(top + left, dx: cx - body-w / 2, dy: barrel-y, rect(width: body-w, height: body-h, radius: 1.8pt * u, fill: luma(205)))
    // Neck band + chest stripes
    place(top + left, dx: cx - body-w / 2, dy: barrel-y - 0.6pt * u, rect(width: body-w, height: 1.8pt * u, fill: accent))
    for k in range(3) {
      place(top + left, dx: cx - 4.6pt * u, dy: barrel-y + (3.6pt + k * 3.4pt) * u, rect(width: 9.2pt * u, height: 1.7pt * u, radius: 0.6pt * u, fill: accent))
    }
    // Single large optical sensor on dome + tiny indicator dot
    place(top + left, dx: cx - 2.6pt * u, dy: dome-y - 6.6pt * u, circle(radius: 2.6pt * u, fill: dark))
    place(top + left, dx: cx - 1.1pt * u, dy: dome-y - 5.7pt * u, circle(radius: 0.8pt * u, fill: luma(235)))
    place(top + left, dx: cx + 3.4pt * u, dy: dome-y - 4.2pt * u, circle(radius: 1.1pt * u, fill: dark))
  } else {
    // Monitor / visor robot: rounded CRT monitor head with dark screen visor, V-antennae, raised wave arm
    let head-w = 23pt * u
    let head-h = 16pt * u
    let head-cy = cy - 4.8pt * u
    let torso-w = 14pt * u
    let torso-h = 10.5pt * u
    let torso-y = cy + 4.4pt * u

    // Treads / wide base instead of thin legs
    place(top + left, dx: cx - 8.5pt * u, dy: torso-y + torso-h + 0.6pt * u, rect(width: 17pt * u, height: 3.8pt * u, radius: 1.9pt * u, fill: dark))
    place(top + left, dx: cx - 6.2pt * u, dy: torso-y + torso-h + 1.6pt * u, circle(radius: 0.9pt * u, fill: luma(210)))
    place(top + left, dx: cx - 0.9pt * u, dy: torso-y + torso-h + 1.6pt * u, circle(radius: 0.9pt * u, fill: luma(210)))
    place(top + left, dx: cx + 4.4pt * u, dy: torso-y + torso-h + 1.6pt * u, circle(radius: 0.9pt * u, fill: luma(210)))

    // Arms (one raised, one down)
    let ay = torso-y + 2.6pt * u
    place(top + left, line(start: (cx - torso-w / 2, ay), end: (cx - torso-w / 2 - 3.8pt * u, ay - 2.4pt * u), stroke: (paint: accent, thickness: 1.8pt * u, cap: "round")))
    place(top + left, line(start: (cx + torso-w / 2, ay), end: (cx + torso-w / 2 + 3.8pt * u, ay + 2.6pt * u), stroke: (paint: accent, thickness: 1.8pt * u, cap: "round")))

    // Torso
    place(top + left, dx: cx - torso-w / 2, dy: torso-y, rect(width: torso-w, height: torso-h, radius: 2pt * u, fill: body-mid))
    place(top + left, dx: cx - 2.2pt * u, dy: torso-y + 3pt * u, circle(radius: 2.2pt * u, fill: luma(230)))

    // Twin V-antennae
    let ant-top = head-cy - head-h / 2
    place(top + left, line(start: (cx - 4pt * u, ant-top + 0.5pt * u), end: (cx - 7pt * u, ant-top - 4.6pt * u), stroke: (paint: accent, thickness: 1.3pt * u, cap: "round")))
    place(top + left, line(start: (cx + 4pt * u, ant-top + 0.5pt * u), end: (cx + 7pt * u, ant-top - 4.6pt * u), stroke: (paint: accent, thickness: 1.3pt * u, cap: "round")))

    // Monitor head + dark visor inset + bright glowing eyes
    place(top + left, dx: cx - head-w / 2, dy: head-cy - head-h / 2, rect(width: head-w, height: head-h, radius: 3.8pt * u, fill: body-light))
    let vw = head-w - 4.8pt * u
    let vh = head-h - 5.4pt * u
    place(top + left, dx: cx - vw / 2, dy: head-cy - vh / 2, rect(width: vw, height: vh, radius: 2.2pt * u, fill: dark))
    let er = 1.65pt * u
    place(top + left, dx: cx - 4.2pt * u - er, dy: head-cy - 0.5pt * u - er, circle(radius: er, fill: luma(240)))
    place(top + left, dx: cx + 4.2pt * u - er, dy: head-cy - 0.5pt * u - er, circle(radius: er, fill: luma(240)))
  }
})

#let _score-cell(val, next: false, w: 23.5pt, h: 19.5pt) = {
  let (bg, fg, st) = if next {
    (
      COL_UNEVAL,
      COL_NEUTRAL_DARK,
      (paint: COL_NEUTRAL_DARK, thickness: 1.15pt, dash: (2.6pt, 1.8pt)),
    )
  } else if val == none {
    (COL_UNEVAL, COL_UNEVAL_TEXT, none)
  } else if val >= 85 {
    (COL_GREEN_HI, COL_GREEN_TEXT, none)
  } else if val >= 50 {
    (COL_ORANGE_MID, COL_ORANGE_TEXT, none)
  } else {
    (COL_PINK_CELL, COL_PINK_TEXT, none)
  }

  rect(
    width: w,
    height: h,
    radius: 3.6pt,
    fill: bg,
    stroke: st,
    align(center + horizon, text(
      size: 8.8pt,
      weight: if val != none { "medium" } else { "regular" },
      fill: fg,
      if val == none [–] else [#val],
    )),
  )
}

#align(center, box(width: 186pt, height: 136pt, {
  set text(size: 8.8pt, fill: black)
  set par(justify: false, leading: 0.34em)

  let mod-w = 38pt
  let x0 = 42pt
  let cw = 23.5pt
  let ch = 19.5pt
  let cg = 3.5pt
  let dots-w = 13pt

  let col-xs = (
    x0,
    x0 + (cw + cg),
    x0 + 2 * (cw + cg),
    x0 + 3 * (cw + cg),
    x0 + 4 * cw + 3 * cg,
    x0 + 4 * cw + 3 * cg + dots-w,
  )
  let items-total-w = 5 * cw + 3 * cg + dots-w

  // Top header: Evaluation Items
  place(
    top + left,
    dx: x0,
    dy: 0pt,
    box(width: items-total-w, align(center, text(size: 8.8pt, weight: "bold")[Evaluation Items])),
  )

  // Subheaders: Models and x_1 .. x_N
  let hdr-y = 12pt
  place(
    top + left,
    dx: 0pt,
    dy: hdr-y,
    box(width: mod-w, height: 12pt, align(center + horizon, text(size: 8.5pt)[Models])),
  )
  let item-labels = ($x_1$, $x_2$, $x_3$, $x_4$, $dots.h$, $x_N$)
  for (idx, lbl) in item-labels.enumerate() {
    let w = if idx == 4 { dots-w } else { cw }
    place(
      top + left,
      dx: col-xs.at(idx),
      dy: hdr-y,
      box(width: w, height: 12pt, align(center + horizon, lbl)),
    )
  }

  // Model rows
  let row-ys = (26pt, 49pt, 80pt)
  let rows = (
    ($m_1$, "boxy", (70, none, 24, none, none), none),
    ($m_2$, "dome", (none, 99, none, none, 14), none),
    ($m_M$, "twin", (95, none, none, none, none), 3),
  )

  for (r-idx, (m-lbl, r-kind, vals, next-col)) in rows.enumerate() {
    let ry = row-ys.at(r-idx)
    place(
      top + left,
      dx: 0pt,
      dy: ry,
      box(width: 16pt, height: ch, align(right + horizon, m-lbl)),
    )
    place(
      top + left,
      dx: 17.5pt,
      dy: ry - 0.5pt,
      _robot-icon(kind: r-kind, size: 19.5pt),
    )

    let cell-cols = (0, 1, 2, 3, 5)
    for (v-idx, c-idx) in cell-cols.enumerate() {
      place(
        top + left,
        dx: col-xs.at(c-idx),
        dy: ry,
        _score-cell(vals.at(v-idx), next: next-col == v-idx, w: cw, h: ch),
      )
    }
  }

  // Compact ellipsis row between m_2 and m_M
  place(
    top + left,
    dx: 17.5pt,
    dy: 69.5pt,
    box(width: 19.5pt, height: 10pt, align(center + horizon, text(size: 9pt)[$dots.h$])),
  )

  // Neutral upward arrow pointing to target dashed cell (m_M, x_4)
  let target-cx = col-xs.at(3) + cw / 2
  _arrow-line(target-cx, 113pt, target-cx, 102pt, col: COL_NEUTRAL_DARK, width: 1.2pt, head: 3.4pt)

  // Policy caption callout
  place(
    top + left,
    dx: 0pt,
    dy: 115.5pt,
    box(width: 186pt, align(center, text(size: 8.5pt)[
      An *efficient evaluation* policy $pi$ decides \
      which model + item to evaluate next
    ])),
  )
}))
