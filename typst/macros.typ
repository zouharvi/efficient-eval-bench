#import "@preview/algo:0.3.6": algo, i, d, comment, code

#let draft = sys.inputs.at("draft", default: "false") == "true"
#let changed(body) = text(fill: blue, body)
#let TODO(body) = text(fill: red)[[TODO: #body]]
#let WIP = (body) => text(fill: green.mix(black))[(?) #body (?)]
#let vilem = (body) => text(fill: rgb("#595"))[[Vilém: #body]]
#let kocmi = (body) => text(fill: rgb("#599"))[[Kocmi: #body]]
#let mrinmaya = (body) => text(fill: rgb("#559"))[[Mrinmaya: #body]]

#let taud = $"Stab."(tau_omega)$

// custom style
#let noindent = block(above: 1pt)
#let paragraph(body) = {
  noindent
  strong(body)
}

#let algo2 = algo.with(
    line-numbers: true,
    strong-keywords: true,
    fill: none,
    stroke: none,
    block-align: left,
    indent-guides: 1pt + gray,
    row-gutter: 4pt,
    main-text-styles: (size: 9pt),
    line-number-styles: (size: 7pt),
    indent-size: 6pt,
    column-gutter: 6pt,
)

#let theorem-state = state("theorem-state", (:))
#let lemma-counter = counter("lemma-counter")
#let theorem-counter = counter("theorem-counter")


// Command to define and display a Lemma
#let theorem-all(key, name, type, counter, show_ref: true, body) = {
  counter.step()
  context {
    let number = counter.get().first()
    // Store the lemma data for later retrieval
    theorem-state.update(dict => {
      dict.insert(key, (name: name, number: number, type: type, body: body))
      dict
    })
    // Display the lemma immediately
    block(below: 0.25em, above: 0.5em, fill: rgb("#a9d1f2").mix((white, 100%)), inset: 4pt, outset: 1pt)[
      *#type #number * (#name#{ if show_ref { ", " + ref(label("proof-" + key))+h(-2pt)} else {} }): #body
      #figure(
        kind: "",
        supplement: type,
        numbering: _ => str(number),
        none
      )
      #label(key)
      #v(-5pt)
    ]
  }
}

#let lemma(key, name, show_ref: true, body) = {
  theorem-all(key, name, "Lemma", lemma-counter, show_ref: show_ref, body)
}

#let theorem(key, name, show_ref: true, body) = {
  theorem-all(key, name, "Theorem", theorem-counter, show_ref: show_ref, body)
}

// Command to generate a Proof, recalling the associated Lemma
#let proof(key, show_statement: true, body) = {
  context {
    let dict = theorem-state.get()
    let l = dict.at(key)
    // Re-display the lemma (visual context)
    if show_statement {
      block(below: 0.25em, above: 0.5em, fill: rgb("#a9d1f2").mix((white, 100%)), inset: 4pt, outset: 1pt)[
        *#l.type #l.number * (#l.name): #l.body
      ]
    }
    [ 
      #figure(
        kind: "",
        supplement: [proof in @sec:proofs],
        numbering: _ => h(-1mm),
        // + l.type,
        // numbering: _ => str(l.number),
        none
      )
      #label("proof-" + key)
    ]
    // Display the proof structure
    [
      *Proof*:
      #body
    ]
  }
  v(2em)
}



#let cell = (x, min, max, body: none) => if x == none { [] } else { table.cell(
  inset: 0pt,
  fill: white.mix(
    (green, calc.max(0%, (float(x) - min)/(max - min) * 100%)),
    (red, 40% - calc.max(0%, (float(x) - min)/(max - min) * 20%)),
  ),
  if body != none { body } else { x }
)}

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
#let cell_colored_tau = x => cell(round(x), 0.80,  0.99)
#let cell_colored_wtau = x => cell(round(x), 0.80,  0.99)
#let cell_colored_item_mae = x => cell(round(x), 0.5,  0.1)
#let cell_colored_model_mae = x => cell(round(x), 0.05,  0.0)

