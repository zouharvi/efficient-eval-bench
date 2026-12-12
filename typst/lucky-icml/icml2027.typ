// Typst adaptation of https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip
#import "icml2024.typ": icml2024, itoa

// The review copy has 55 consecutive labels per page, including appendices.
#let review-ruler = context {
  let start = (here().page() - 1) * 55
  set text(font: "Nimbus Roman", size: 10pt, fill: rgb("#b3b3b3"))
  place(top + left, dx: 24pt, dy: 71pt, grid(
    columns: (15pt,), rows: 11.955pt, align: right + top,
    ..range(start, start + 55).map(itoa),
  ))
}

// accepted: false for review, none for a preprint, true for proceedings.
#let icml2027(accepted: false, aux: (:), ..args) = {
  // The style archive and example disagree about the proceedings details.
  if accepted == true {
    assert("public-notice" in aux, message: "Supply the confirmed ICML 2027 proceedings notice in aux.public-notice.")
  }
  aux.insert("font-family", aux.at("font-family", default: "Nimbus Roman"))
  set page(background: review-ruler) if accepted == false
  icml2024(accepted: accepted, aux: aux, ..args)
}
