// Typst adaptation of https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip

#let font-family = "Nimbus Roman"

#let font = (
  Large: 14.4pt,
  large: 12pt,
  normal: 10pt,
  small: 9pt,
  footnote: 9pt,
  script: 7pt,
)

#let toprule = table.hline(stroke: (thickness: 0.08em))
#let bottomrule = toprule
#let midrule = table.hline(stroke: (thickness: 0.05em))

#let itoa(val) = {
  if val > 999 { str(val) }
  else if val > 99 { str(val) }
  else if val > 9 { "0" + str(val) }
  else { "00" + str(val) }
}

// The review copy has 55 consecutive line numbers per page, including appendices.
#let review-ruler = context {
  let start = (here().page() - 1) * 55
  set text(font: font-family, size: 10pt, fill: rgb("#b3b3b3"))
  place(top + left, dx: 24pt, dy: 71pt, grid(
    columns: (15pt,), rows: 11.955pt, align: right + top,
    ..range(start, start + 55).map(itoa),
  ))
}

#let make_figure_caption(it) = {
  set align(center)
  block(width: 100%, {
    set align(left)
    set text(size: font.small)
    emph({
      it.supplement
      if it.numbering != none {
        [ ]
        context { it.counter.display(it.numbering) }
      }
      it.separator
    })
    [ ]
    it.body
  })
}

#let make_figure(caption_above: false, it) = {
  let inner = block(breakable: false, width: 100%, align(center, {
    if caption_above {
      it.caption
    }
    v(0.1in, weak: true)
    it.body
    v(0.1in, weak: true)
    if not caption_above {
      it.caption
    }
  }))
  if it.placement == none {
    inner
  } else {
    let pos = if it.placement == auto { auto } else { center + it.placement }
    place(pos, float: true, scope: it.scope, inner)
  }
}

#let anonymous-author = (
  name: "Anonymous Authors",
  corresponding-name: "Anonymous Author",
  email: "anon.email@domain.com",
  affl: ("anonymous-affl",),
)

#let anonymous-affl = (
  department: none,
  institution: "Anonymous Institution",
  location: "Anonymous City, Anonymous Region",
  country: "Anonymous Country",
)

#let anonymous-notice = [
  Preliminary work. Under review by the International Conference on Machine
  Learning (ICML). Do not distribute.
]

#let make-author(author, affl2idx) = {
  let affl = author.at("affl")
  if type(affl) == str {
    affl = (affl,)
  }

  let indices = affl.map(it => str(affl2idx.at(it)))
  if author.at("equal", default: false) {
    indices.insert(0, "*")
  }

  set text(size: font.normal, weight: "regular")
  strong(author.name) + super(typographic: false, [#indices.join(" ")])
}

#let make-affilations-and-notice(authors, affls) = {
  let info = ()

  let has-equal-contrib = authors.any(it => it.at("equal", default: false))
  if has-equal-contrib {
    info.push(super[\*] + h(0.05em) + [Equal contribution])
  }

  let ordered-affls = authors.map(it => it.affl).flatten().dedup()
  let affilations = ordered-affls.enumerate(start: 1).map(pair => {
    let (ix, it) = pair
    let affl = affls.at(it, default: none)
    assert(affl != none, message: "unknown affiliation: " + it)

    if type(affl) == dictionary {
      let keys = ("department", "institution", "location", "country")
      affl = keys.map(k => affl.at(k, default: none)).filter(v => v != none)
    }

    assert(type(affl) == array and affl.len() > 0, message: "invalid affiliation: " + it)
    super(str(ix)) + h(0.05em) + affl.join(", ")
  })
  if affilations != () {
    info.push(affilations.join([ ]) + [.])
  }

  let correspondents = authors.fold((), (acc, it) => {
    let email = it.at("email", default: none)
    if email != none {
      let mailto = link("mailto:" + email, email)
      let name = it.at("corresponding-name", default: it.name)
      acc.push([#name \<#mailto\>])
    }
    acc
  })
  if correspondents != () {
    info.push([Correspondence to: ] + correspondents.join(", ") + [.])
  }

  info
}

// accepted: false for review, none for a preprint, true for proceedings.
#let icml2027(
  title: [],
  authors: (),
  keywords: (),
  date: auto,
  abstract: none,
  bibliography: none,
  header: none,
  appendix: none,
  accepted: false,
  aux: (:),
  body,
) = {
  if accepted == true {
    assert(
      "public-notice" in aux,
      message: "Supply the confirmed ICML 2027 proceedings notice in aux.public-notice.",
    )
  }

  if header == none {
    header = title
  }
  let public-notice = aux.at("public-notice", default: [])
  let body-font = aux.at("font-family", default: font-family)

  if accepted != none and not accepted {
    authors = ((anonymous-author,), (anonymous-affl: anonymous-affl))
  } else if authors == () {
    authors = ((), (:))
  }
  let (authors, affls) = authors

  set document(
    title: title,
    author: authors.map(it => it.name),
    keywords: keywords,
    date: date,
  )

  let ordered-affls = authors.map(it => it.affl).flatten().dedup()
  let affl2idx = ordered-affls.enumerate(start: 1).fold((:), (acc, it) => {
    let (ix, affl) = it
    acc.insert(affl, ix)
    acc
  })
  let make-authors() = authors.map(it => make-author(it, affl2idx))

  let contrib-info = make-affilations-and-notice(authors, affls)
  let notice = if accepted == none {
    none
  } else if accepted {
    public-notice
  } else {
    anonymous-notice
  }
  let make-contribs() = {
    if contrib-info != () or notice != none {
      footnote(numbering: _ => [])[
        #if contrib-info != () {
          contrib-info.join([ ])
        }
        #if contrib-info != () and notice != none {
          parbreak()
        }
        #if notice != none {
          notice
        }
      ]
    }
    counter(footnote).update(ordered-affls.len())
  }

  set page(
    paper: "us-letter",
    margin: (
      left: 0.75in,
      right: 8.5in - (0.75in + 6.75in),
      top: 1.0in,
      bottom: 11in - 1in - 9in,
    ),
    columns: 2,
    background: if accepted == false { review-ruler } else { none },
    header-ascent: 10pt,
    header: context {
      if counter(page).get().first() == 1 {
        return
      }
      set align(center)
      set text(size: font.footnote, weight: "bold")
      block(spacing: 0pt, fill: none, {
        set block(spacing: 0em)
        text(size: font.small, header)
        v(3.5pt)
        line(length: 100%, stroke: (thickness: 1pt))
      })
    },
    footer-descent: 25pt - font.normal,
    footer: context {
      let i = counter(page).get().first()
      align(center, text(size: font.normal, [#i]))
    },
  )
  set columns(gutter: 0.25in)
  set par(justify: true, leading: 0.54em)
  set text(font: body-font, size: font.normal)
  set footnote.entry(
    separator: line(length: 0.8in, stroke: (thickness: 0.05em)),
    indent: 1em,
  )
  show footnote.entry: set text(size: font.small, weight: "regular")
  show footnote.entry: set par(leading: 0.5em, justify: true, spacing: 0.55em)

  set heading(numbering: "1.")
  show heading: it => {
    let number = if it.numbering != none {
      counter(heading).display(it.numbering)
    }
    set align(left)
    if it.level <= 3 {
      let (above, below) = ((0.25in, 0.15in), (0.2in, 0.13in), (0.18in, 0.1in)).at(it.level - 1)
      block(sticky: true, above: above, below: below, {
        if it.level == 3 {
          text(size: font.normal, weight: "regular")[#number #smallcaps(it.body)]
        } else {
          text(size: if it.level == 1 { font.large } else { font.normal }, weight: "bold")[#number #it.body]
        }
      })
    }
  }

  set figure(placement: top)
  show figure.where(kind: ""): set figure(placement: none)
  set figure.caption(separator: [.])
  show figure: set block(breakable: false)
  show figure.caption.where(kind: table): it => make_figure_caption(it)
  show figure.caption.where(kind: image): it => make_figure_caption(it)
  show figure.where(kind: image): it => make_figure(it)
  show figure.where(kind: table): it => make_figure(it, caption_above: true)

  set enum(indent: 1.4em, spacing: 0.9em)
  show enum: set block(above: 1.63em)

  set list(indent: 1.4em, spacing: 0.9em, marker: ([•], [‣], [⁃]))
  show list: set block(above: 1.63em)

  set math.equation(numbering: "(1)")
  show ref: it => {
    let eq = math.equation
    let el = it.element
    let color = rgb(0%, 8%, 45%)
    if el != none and el.func() == eq {
      let numb = numbering("1", ..counter(eq).at(el.location()))
      [(#link(el.location(), text(fill: color, numb)))]
    } else if el != none and el.func() == heading {
      let numb = numbering(el.numbering, ..counter(el.func()).at(el.location()))
      if numb.at(-1) == "." {
        numb = numb.slice(0, -1)
      }
      let supplement = if numb.at(0) not in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9") {
        [Appendix]
      } else {
        el.supplement
      }
      link(el.location())[#supplement~#text(fill: color, numb)]
    } else if el != none and el.func() == figure {
      let numb = numbering(el.numbering, ..counter(figure.where(kind: el.kind)).at(el.location()))
      if numb.at(-1) == "." {
        numb = numb.slice(0, -1)
      }
      link(el.location())[#el.supplement~#text(fill: color, numb)]
    } else {
      it
    }
  }

  counter(figure.where(kind: "algorithm")).update(0)
  show figure.caption.where(kind: "algorithm"): it => block(width: 100%, {
    set align(left)
    context { strong[#it.supplement #it.counter.display(it.numbering)] }
    [ ]
    it.body
  })
  show figure.where(kind: "algorithm"): it => {
    let render() = block(breakable: false, width: 100%, {
      set block(spacing: 0em)
      line(length: 100%, stroke: (thickness: 0.08em))
      block(spacing: 0.4em, it.caption)
      line(length: 100%, stroke: (thickness: 0.05em))
      it.body
      line(length: 100%, stroke: (thickness: 0.08em))
    })
    if it.placement == none {
      render()
    } else {
      place(it.placement, float: true, render())
    }
  }

  place(top + center, float: true, scope: "parent", {
    {
      set align(center)
      set par(spacing: 18pt)
      set text(size: font.Large, weight: "bold")
      v(0.5pt)
      line(length: 100%, stroke: 1pt)
      v(1pt)
      title
      v(1pt)
      line(length: 100%, stroke: 1pt)
    }
    v(0.1in - 1pt)
    {
      set align(center)
      make-authors().map(it => box(inset: (left: 0.5em, right: 0.5em), it)).join()
    }
  })

  v(0.2in)

  {
    set text(size: font.normal)
    set par(spacing: 11pt)
    align(center, {
      text(size: 11pt, weight: "bold")[Abstract]
      make-contribs()
    })
    pad(left: 2em, right: 2em, abstract)
    v(0.12in)

    set text(size: font.normal)
    body

    if bibliography != none {
      show std.bibliography: set text(size: font.normal)
      set std.bibliography(title: "References", style: "icml.csl")
      bibliography
    }
  }

  if appendix != none {
    set page(columns: 1)
    pagebreak(weak: true)
    counter(heading).update(0)
    counter("appendices").update(1)
    set heading(
      numbering: (..nums) => {
        let vals = nums.pos()
        let value = "ABCDEFGHIJ".at(vals.at(0) - 1)
        value + "." + vals.slice(1).map(str).join(".")
      },
    )
    appendix
  }
}
