#import "@preview/booktabs:0.0.4": *
#import "macros.typ": *

#let data_papers = toml("assets/papers.toml").papers
#let data_results = toml("assets/01-results_all.toml")

// stress-test scenarios, with the unperturbed Homosc. setup as baseline
#let columns = (
  ([Base], "base"),
  ([4\ models], "4 models"),
  // ([64\ models], "64 models"),
  ([256\ models], "256 models"),
  ([Item\ hetero.], "Item heteroscedasticity 2"),
  ([Model\ hetero.], "Model heteroscedasticity 2"),
  ([Metric\ noise], "Metric noise 1.0"),
  ([Annot.\ strict], "Annotator strict 2"),
  ([Annot.\ incons.], "Annotator inconsistency 2"),
  ([Annot.\ repl.], "Annotator replacement 2"),
  ([Metric\ group], "Metric by group"),
)

#let results-table(cell_fn, key) = {
  let get = (v, c) => v.at(c.at(1), default: none)
  // average only over the scenarios the method has results for
  let avg = v => {
    let xs = columns.map(c => get(v, c)).filter(x => x != none).map(x => x.at(key))
    if xs.len() == 0 { none } else { xs.sum() / xs.len() }
  }
  // sort by average across scenarios
  let flip = if key.contains("mae_") { 1 } else { -1 }
  let methods = data_results.pairs().sorted(key: x => {
    let a = avg(x.at(1))
    if a == none { 0 } else { a * flip }
  })
  show "Random": strong[Random]

  table(
    columns: (1fr,) + (30pt,) + (30pt,) * columns.len(),
    column-gutter: (0pt, 2pt) + (-5pt,),
    row-gutter: -3.85pt,
    align: (left,) + (center + horizon,) * (columns.len() + 1),
    toprule(),
    strong[Method],
    strong[Avg.],
    ..columns.map(x => rotate(reflow: true, -90deg, par(leading: 0.15em, strong(x.at(0))))),
    midrule(),
    ..methods.map(x => {
      let v = x.at(1)
      (
        x.at(0)+h(-100pt),
        { let a = avg(v); if a == none [] else { cell_fn(a) } },
        ..columns.map(c => {
          let r = get(v, c)
          if r == none [] else { cell_fn(r.at(key)) }
        }),
      )
    }).flatten(),
    bottomrule(),
  )
}

#figure(
  results-table(cell_colored_tau, "corr_tau"),
  scope: "parent",
  placement: auto,
  caption: [Efficient evaluation for *model ranking* (Kendall $tau$ #sym.arrow.t).]
)
<tab:res_tau>

#figure(
  results-table(cell_colored_wtau, "corr_wtau"),
  scope: "parent",
  placement: top,
  caption: [Efficient evaluation for *top-model ranking* (weighted Kendall $tau$ #sym.arrow.t with weights $1/"rank"^2$).]
)
<tab:res_wtau>

#figure(
  results-table(cell_colored_item_mae, "mae_item"),
  scope: "parent",
  placement: auto,
  caption: [Efficient evaluation for *item-level model score* prediction (mean absolute error #sym.arrow.b).]
)
<tab:res_item_mae>

#figure(
  results-table(cell_colored_model_mae, "mae_model"),
  scope: "parent",
  placement: auto,
  caption: [Efficient evaluation for *model-level model score* prediction (mean absolute error #sym.arrow.b).]
)
<tab:res_bench_mae>




#figure(
  placement: top,
  caption: [
    Overview of methods used in this paper.
    *Selects*: whether the method selects items, models, model pairs, or both; *Seq.*: whether selection is sequential/adaptive; *Src.*: whether it only needs source inputs without model outputs; *Item*: whether it uses structured item features e.g. embeddings.
  ],
  table(
    align: horizon+left,
    columns: (100pt, 1fr, auto, auto, auto, auto),
    row-gutter: -3pt,
    column-gutter: -3pt,
    toprule(),
    ..(
      [Method],
      [Paper],
      [Selects],
      [Seq.],
      [Src.],
      [Item],
    ).map(x => strong(text(size: 8pt, x))),
    midrule(),
    ..data_papers
      .filter(x => x.at("Implemented", default: false))
      .map(x => {
        (
          x.Methodname,
          x.Paper + " " + cite(label(x.bibtex)),
          x.Problem.replace(" selection", "").replace("+", "&\n").replace(" ", "\n"),
          x.Sequential,
          x.Source-only,
          x.Structured-items,
        )
      }).flatten().map(x => text(size: 7pt, par(leading: 0.4em, justify: false, x))),
    bottomrule()
  )
)
<tab:papers_overview>

= The "_EfficientEvalBench_" Scenarios
<sec:scenarios_all>

The base scenario has 16 models, 500 items, continuous scores in $[0, 1]$, homoscedastic noise, an automated metric with noise $sigma$ = 0.05, and no annotator effects.
Each other scenario changes one factor of the base scenario (@tab:scenarios); the _16 models_ scenario is identical to the base scenario.
Each scenario is generated with 5 data seeds, each method is run with budgets of 10%, 20%, ..., 100% of all model-item pairs, and reported numbers average over budgets and data seeds.

#box[#figure(
  table(
    columns: (auto, 1fr),
    align: left,
    toprule(),
    strong[Scenarios], strong[Change from the base scenario],
    midrule(),
    [4, 16, 64, 256 models], [Number of models.],
    [Item hetero. 1, 2, 3], [Noise standard deviation multiplied by $e^(-gamma_"item" d_x)$ with $gamma_"item"$ = 1, 2, 4, so harder items are noisier.],
    [Model hetero. 1, 2, 3], [Noise standard deviation multiplied by $e^(gamma_"model" z_m)$ with $gamma_"model"$ = 1, 2, 4, where $z_m$ is the standardized ability, so better models are noisier.],
    [Metric noise 0.5, 1.0, 2.0], [Noise of the automated metric $sigma$ = 0.5, 1, 2.],
    [Metric by group], [Items split at random into two halves with metric noise 0.02 and 0.40; the half is exposed as the item's domain.],
    [Annot. strict 1, 2, 3], [Annotators get stricter over time, $delta_"strict"$ = 0.25, 0.5, 1.],
    [Annot. incons. 1, 2, 3], [Annotators get less consistent over time, $delta_"incons"$ = 0.5, 1, 2.],
    [Annot. repl. 1, 2, 3], [Pool of 5 initially calibrated annotators; at each item an annotator is replaced with probability 0.005, 0.02, 0.10 by an uncalibrated annotator with bias $b tilde cal(N)(0, 0.25^2)$ and noise $tau tilde U(0.10, 0.40)$, drawn per model-item pair.],
    [Binary, Likert], [Scores rounded to $\{0, 1\}$ or $\{0, 0.25, 0.5, 0.75, 1\}$.],
    bottomrule(),
  ),
  placement: auto,
  caption: [All _EfficientEvalBench_ scenarios. In the annotator scenarios, 5 annotators with noise $tau$ = 0.05 and no bias annotate items in dataset order unless stated otherwise.],
)
<tab:scenarios>]

= Method Description
<sec:methods_description>

#changed[
@tab:papers_overview summarizes the properties of all methods, and we briefly describe each below.
#TODO[merge table into this list]

#list(
  ..data_papers
    .filter(x => x.at("Implemented", default: false))
    .map(x => [*#x.Methodname* #cite(label(x.bibtex)). #x.Method])
)
]


= Data Generation

#changed[
#TODO[I think we talked about moving this up to the main paper]
@fig:synth_data_gen shows the generative process.
Model abilities are drawn as $theta_m tilde "clip"(cal(N)(0.7, 0.25^2), 0, 1)$ and item easiness as $d_x tilde cal(N)(0, 1)$.
The noise has standard deviation equal to the average ability, multiplied by the heteroscedasticity factors, which are normalized to an average of 1 so that heteroscedasticity changes how the noise is distributed but not its average level.
Scores and metric scores are clipped to $[0, 1]$.
Item embeddings are a fixed random projection of the vector of clean scores of all models plus small Gaussian noise.
In the annotator scenarios, items are annotated in dataset order by a pool of 5 annotators, while item presentation order is randomized during evaluation; methods only see the observed scores, whereas meta-evaluation uses the clean scores.
]

#{
  let cmodel = rgb("#1b5e20")
  let citem = rgb("#0d47a1")
  let cmetric = rgb("#e65100")
  let cannot = rgb("#b71c1c")
  let clr(c, body) = text(fill: c, body)
  let lbl(s) = text(size: 8pt, s)

  set math.equation(numbering: none)
  [
    #figure(
      placement: auto,
      caption: [
        Generative process for synthetic _EfficientEvalBench_ scores of model $m$ on item $x$ at annotation time $t_x in [0, 1]$, where $z_m$ is standardized model ability.
        Setting $gamma_"model" = gamma_"item" = 0$ recovers homoscedastic noise, and setting the annotator terms to $0$ yields the clean score $v_(m,x)^*$.
      ],
      block(width: 100%, inset: (y: 8pt))[
        #set text(size: 10.5pt)
        $
          tilde(v)_(m,x)
          &= clr(cmodel, overbrace(theta_m, lbl("model ability")))
          + clr(citem, underbrace(d_x, lbl("item easiness")))
          + cal(N)(
            0,
            clr(cmodel, overbrace(e^(gamma_"model" z_m), lbl("model hetero.")))
            dot clr(citem, underbrace(e^(-gamma_"item" d_x), lbl("item hetero.")))
          )
          + clr(cannot, overbrace(b_(a_x) - delta_"strict" t_x, lbl("annotator bias & strictness")))
          + clr(cannot, underbrace(cal(N)(0, (tau + delta_"incons" t_x)^2), lbl("annotator inconsistency")))
          \
          #v(6pt)
          hat(v)_(m,x)^"metric"
          &= v_(m,x)^*
          + clr(cmetric, overbrace(cal(N)(0, sigma_"metric"^2), lbl("automated metric noise")))
        $
      ],
    ) <fig:synth_data_gen>
  ]
}


= Replication Validity
<sec:reimplementation>

#changed[
For each method with public code, we check whether the original code reproduces the numbers of its paper, and whether our re-implementation matches the original code on the same data.
Most methods reproduce fully or partially; the remaining differences are mostly in fitted parameters rather than in the selection or the estimator.

#TODO[\@Antonio]
]