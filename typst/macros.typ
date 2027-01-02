#let changed(body) = text(fill: blue, body)
#let proposal(body) = text(fill: rgb("#6a1b9a"), body)
#let TODO(body) = text(fill: red)[[TODO: #body]]

// custom style
#let noindent = block(above: 1pt)
#let paragraph(body) = {
  noindent
  strong(body)
}

// Unified poppy palette (shared across Typst tables/callouts/diagrams and Python figures)
#let COL_GOOD = rgb("#16a34a")
#let COL_BAD = rgb("#ef4444")
#let COL_WARN = rgb("#f97316")

#let COL_NEUTRAL_CELL = rgb("#eceff3")
#let COL_GOOD_CELL = rgb("#68e397")
#let COL_BAD_CELL = rgb("#ff8f8f")
#let COL_WARN_CELL = rgb("#ffb86c")

#let div_color(x, worst, mid, best) = {
  let v = float(x)
  if best > worst {
    if v >= mid {
      let t = calc.clamp((v - mid) / (best - mid), 0.0, 1.0)
      let p = calc.pow(t, 0.75) * 100%
      color.mix((COL_NEUTRAL_CELL, 100% - p), (COL_GOOD_CELL, p))
    } else {
      let t = calc.clamp((mid - v) / (mid - worst), 0.0, 1.0)
      let p = calc.pow(t, 0.75) * 100%
      color.mix((COL_NEUTRAL_CELL, 100% - p), (COL_BAD_CELL, p))
    }
  } else {
    if v <= mid {
      let t = calc.clamp((mid - v) / (mid - best), 0.0, 1.0)
      let p = calc.pow(t, 0.75) * 100%
      color.mix((COL_NEUTRAL_CELL, 100% - p), (COL_GOOD_CELL, p))
    } else {
      let t = calc.clamp((v - mid) / (worst - mid), 0.0, 1.0)
      let p = calc.pow(t, 0.75) * 100%
      color.mix((COL_NEUTRAL_CELL, 100% - p), (COL_BAD_CELL, p))
    }
  }
}

#let cell = (x, worst, mid, best, body: none) => if x == none { [] } else {
  table.cell(
    inset: 0pt,
    fill: div_color(x, worst, mid, best),
    if body != none { body } else { x },
  )
}

#let round(x, digits: 2) = {
  if digits == 0 { return str(calc.round(x, digits: 0)) }

  let s = str(calc.round(x, digits: digits))
  let parts = s.split(".")

  if parts.len() == 1 {
    parts.push("")
  }

  parts.at(0) + "." + parts.at(1) + "0" * (digits - parts.at(1).len())
}
#let fmt(x, digits: 2) = if x == none or str(x) == "NaN" or str(x) == "nan" { [--] } else { round(x, digits: digits) }
#let cell_colored_tau = x => cell(round(x), 0.62, 0.78, 0.92)
#let cell_colored_wtau = x => cell(round(x), 0.65, 0.82, 0.94)
#let cell_colored_item_mae = x => cell(round(x), 0.38, 0.30, 0.14)
#let cell_colored_model_mae = x => cell(round(x), 0.10, 0.03, 0.01)

