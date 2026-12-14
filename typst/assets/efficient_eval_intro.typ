// Native Typst diagram for Figure 2 (in-progress efficient evaluation matrix).
// Evaluated cells use the exact `white.mix((green, ...), (red, ...))` color scale
// from `macros.typ`; robot icons, target dashed outline, and arrow use neutral grays.

#let COL_UNEVAL = luma(240)
#let COL_UNEVAL_TEXT = luma(125)
#let COL_NEUTRAL_DARK = luma(45)

// Exact continuous table cell colormap from `macros.typ` (`min = 0`, `max = 100`).
#let _data-cell-fill(val, min: 0, max: 100) = {
  let t = (float(val) - min) / (max - min)
  white.mix(
    (green, calc.max(0%, t * 100%)),
    (red, 40% - calc.max(0%, t * 20%)),
  )
}

#let _chevron-head(x, y, ux, uy, col, width, head: 3.1pt) = {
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

#let _arrow-line(x0, y0, x1, y1, col: COL_NEUTRAL_DARK, width: 1.1pt, head: 3.1pt) = {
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

// Four simplified, distinct neutral-gray mini-robot head silhouettes:
// "antenna" | "dome" | "visor" | "twin"
#let _robot-icon(kind: "antenna", size: 13.5pt) = box(width: size, height: size, {
  let u = size / 24pt
  let cx = size / 2

  let fill-light = luma(194)
  let fill-mid = luma(168)
  let accent = luma(96)
  let dark = luma(46)

  if kind == "antenna" {
    // 1. Boxy head + single center antenna + two round eyes
    let cy = size * 0.60
    let hw = 16.5pt * u
    let hh = 12.5pt * u
    let top-y = cy - hh / 2
    place(top + left, line(
      start: (cx, top-y + 0.5pt * u),
      end: (cx, top-y - 3.0pt * u),
      stroke: (paint: accent, thickness: 1.7pt * u, cap: "round"),
    ))
    place(top + left, dx: cx - 1.65pt * u, dy: top-y - 4.7pt * u, circle(radius: 1.65pt * u, fill: accent))
    place(top + left, dx: cx - hw / 2, dy: top-y, rect(width: hw, height: hh, radius: 2.4pt * u, fill: fill-light))
    let er = 1.55pt * u
    place(top + left, dx: cx - 3.6pt * u - er, dy: cy - 0.4pt * u - er, circle(radius: er, fill: dark))
    place(top + left, dx: cx + 3.6pt * u - er, dy: cy - 0.4pt * u - er, circle(radius: er, fill: dark))
  } else if kind == "dome" {
    // 2. Semicircular dome droid + base band + single central lens eye
    let cy = size * 0.55
    let r = 8.2pt * u
    let base-y = cy + 3.6pt * u
    place(top + left, dx: cx - r, dy: base-y - r, circle(radius: r, fill: fill-mid))
    place(top + left, dx: cx - r - 0.5pt * u, dy: base-y, rect(width: 2 * r + 1pt * u, height: 3.4pt * u, radius: 1pt * u, fill: fill-light))
    place(top + left, dx: cx - r, dy: base-y - 0.8pt * u, rect(width: 2 * r, height: 1.5pt * u, fill: accent))
    place(top + left, dx: cx - 2.3pt * u, dy: base-y - 6.2pt * u, circle(radius: 2.3pt * u, fill: dark))
    place(top + left, dx: cx - 0.9pt * u, dy: base-y - 5.4pt * u, circle(radius: 0.7pt * u, fill: luma(240)))
  } else if kind == "visor" {
    // 3. Wide rounded pill head + dark visor strip with glowing eye dots
    let cy = size * 0.52
    let hw = 18.5pt * u
    let hh = 13pt * u
    let top-y = cy - hh / 2
    place(top + left, dx: cx - hw / 2, dy: top-y, rect(width: hw, height: hh, radius: 4.5pt * u, fill: fill-light))
    let vw = 13.5pt * u
    let vh = 5.4pt * u
    place(top + left, dx: cx - vw / 2, dy: cy - vh / 2, rect(width: vw, height: vh, radius: 2.4pt * u, fill: dark))
    let er = 1.25pt * u
    place(top + left, dx: cx - 3.3pt * u - er, dy: cy - er, circle(radius: er, fill: luma(242)))
    place(top + left, dx: cx + 3.3pt * u - er, dy: cy - er, circle(radius: er, fill: luma(242)))
  } else {
    // 4. Square bot with side ear-bolts + twin V-antennae + eyes & mouth bar
    let cy = size * 0.58
    let hw = 15.5pt * u
    let hh = 12.5pt * u
    let top-y = cy - hh / 2
    place(top + left, line(start: (cx - 3.2pt * u, top-y + 0.5pt * u), end: (cx - 5.4pt * u, top-y - 3.0pt * u), stroke: (paint: accent, thickness: 1.6pt * u, cap: "round")))
    place(top + left, line(start: (cx + 3.2pt * u, top-y + 0.5pt * u), end: (cx + 5.4pt * u, top-y - 3.0pt * u), stroke: (paint: accent, thickness: 1.6pt * u, cap: "round")))
    place(top + left, dx: cx - hw / 2 - 1.8pt * u, dy: cy - 2.2pt * u, rect(width: 2pt * u, height: 4.4pt * u, radius: 0.7pt * u, fill: accent))
    place(top + left, dx: cx + hw / 2 - 0.2pt * u, dy: cy - 2.2pt * u, rect(width: 2pt * u, height: 4.4pt * u, radius: 0.7pt * u, fill: accent))
    place(top + left, dx: cx - hw / 2, dy: top-y, rect(width: hw, height: hh, radius: 1.8pt * u, fill: fill-mid))
    let er = 1.4pt * u
    place(top + left, dx: cx - 3.4pt * u - er, dy: cy - 1.3pt * u - er, circle(radius: er, fill: dark))
    place(top + left, dx: cx + 3.4pt * u - er, dy: cy - 1.3pt * u - er, circle(radius: er, fill: dark))
    place(top + left, dx: cx - 3.2pt * u, dy: cy + 2.4pt * u, rect(width: 6.4pt * u, height: 1.3pt * u, radius: 0.6pt * u, fill: dark))
  }
})

#let _score-cell(val, next: false, w: 18pt, h: 14.5pt) = {
  let bg = if val == none { COL_UNEVAL } else { _data-cell-fill(val) }
  let st = if next {
    (paint: COL_NEUTRAL_DARK, thickness: 1.05pt, dash: (2.3pt, 1.6pt))
  } else {
    none
  }

  rect(
    width: w,
    height: h,
    fill: bg,
    stroke: st,
    align(center + horizon, if val == none {
      text(
        size: 6.8pt,
        fill: if next { COL_NEUTRAL_DARK } else { COL_UNEVAL_TEXT },
        [?],
      )
    } else {
      text(size: 7.8pt, fill: black, [#val])
    }),
  )
}

#{
  let cw = 19.3pt
  let ch = 15.5pt
  let cg = 2.2pt
  let rg = 2.2pt
  let n-cols = 9
  let n-rows = 4

  let ylabel-w = 10pt
  let mlbl-w = 15pt
  let icon-w = 13.5pt
  let x0 = ylabel-w + mlbl-w + icon-w + 4.5pt // 43pt

  let grid-w = n-cols * cw + (n-cols - 1) * cg // 159.4pt
  let grid-h = n-rows * ch + (n-rows - 1) * rg // 64.6pt
  let total-w = x0 + grid-w // 202.4pt

  let title-y = 0pt
  let hdr-y = 8pt
  let grid-y0 = 18pt
  let grid-bottom = grid-y0 + grid-h // 82.6pt
  let total-h = 111.5pt

  align(left, box(width: total-w, height: total-h, {
    set text(size: 8pt, fill: black)
    set par(justify: false, leading: 0.32em)

    // Top x-axis label: regular weight (not bold), close to column headers
    place(
      top + left,
      dx: x0,
      dy: title-y,
      box(width: grid-w, align(center, text(size: 8pt)[Evaluation Items])),
    )

    // Item headers x_1 .. x_8
    for c in range(n-cols) {
      place(
        top + left,
        dx: x0 + c * (cw + cg),
        dy: hdr-y,
        box(width: cw, height: 9pt, align(center + horizon, text(size: 7.6pt)[$x_#(c + 1)$])),
      )
    }

    // Rotated y-axis label: "Models"
    place(
      top + left,
      dx: 0pt,
      dy: grid-y0,
      box(
        width: ylabel-w,
        height: grid-h,
        align(center + horizon, rotate(-90deg, reflow: true, text(size: 8pt)[Models])),
      ),
    )

    // Four model rows: m_1 .. m_4 (x_1 evaluated for all 4 models; x_2 for 3 models)
    let rows = (
      ($m_1$, "antenna", (70, 58, 24, none, none, 54, none, none, none), none),
      ($m_2$, "dome", (84, 99, none, none, 88, none, 14, none, none), none),
      ($m_3$, "visor", (38, none, 62, none, none, none, none, 32, none), none),
      ($m_4$, "twin", (95, 21, none, 42, none, none, none, none, none), 5),
    )

    for (r-idx, (m-lbl, r-kind, vals, next-col)) in rows.enumerate() {
      let ry = grid-y0 + r-idx * (ch + rg)
      place(
        top + left,
        dx: ylabel-w,
        dy: ry,
        box(width: mlbl-w, height: ch, align(right + horizon, text(size: 8pt, m-lbl))),
      )
      place(
        top + left,
        dx: ylabel-w + mlbl-w + 2pt,
        dy: ry + (ch - icon-w) / 2,
        _robot-icon(kind: r-kind, size: icon-w),
      )

      for c in range(n-cols) {
        place(
          top + left,
          dx: x0 + c * (cw + cg),
          dy: ry,
          _score-cell(vals.at(c), next: next-col == c, w: cw, h: ch),
        )
      }
    }

    // Neutral upward arrow pointing to target dashed cell (m_4, item 6)
    let target-cx = x0 + 5 * (cw + cg) + cw / 2
    _arrow-line(
      target-cx,
      grid-bottom + 11pt,
      target-cx,
      grid-bottom + 2pt,
      col: COL_NEUTRAL_DARK,
      width: 1.1pt,
      head: 3.1pt,
    )

    // Policy callout centered under the 8-column matrix
    place(
      top + left,
      dx: x0,
      dy: grid-bottom + 13pt,
      box(width: grid-w, align(center, text(size: 8pt)[
        An *efficient evaluation* policy $pi$ decides \
        which model + item to evaluate next
      ])),
    )
  }))
}
