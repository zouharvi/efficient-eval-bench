// Standalone Writing-Tips Revision Proposal for typst/main.typ
// Applies lessons from https://github.com/nedjmaou/Writing-Tips ("On Academic Writing in the Age of LLMs", Nedjma Ousidhoum)

#import "macros.typ": *

// Exact data macros from typst/main.typ so all snippets render identically
#let data_papers = toml("assets/papers.toml").papers
#let data_results = toml("assets/01-results_all.toml")
#let data_meta = toml("assets/04-results_meta.toml")
#let data_fam = toml("assets/06-family_analyses.toml")
#let data_repro = toml("assets/07-repro.toml").row
#let data_stoch = toml("assets/08-stochasticity.toml")
#let data_real = toml("assets/09-real_exploration.toml")

#let n_methods = data_results.keys().filter(k => not k.starts-with("Random")).len()
#let n_scenarios = data_results.at("Metric Variance").len()
#let n_suites = data_real.suite_order.len()
#let n_matched = data_real.suite_order.filter(sk => {
  let r = data_real.suites.at(sk)
  r.predicted_family == r.best_family_top3
}).len()
#let n_pred_beat_rand = data_real.suite_order.filter(sk => {
  let r = data_real.suites.at(sk)
  r.family_top3_ranks.at(r.predicted_family) < r.random_avg_rank
}).len()
#let n_beat_all = {
  let obj_dirs = (("corr_tau", 1), ("corr_wtau", 1), ("mae_model", -1), ("mae_item", -1))
  let mean_obj(d, k) = {
    let vs = d.values().filter(v => k in v and str(v.at(k)) != "NaN" and str(v.at(k)) != "nan").map(v => float(v.at(k)))
    vs.sum() / vs.len()
  }
  let rand_d = data_results.at("Random (uniform)")
  let rand_m = obj_dirs.map(o => (o.at(0), mean_obj(rand_d, o.at(0)))).to-dict()
  data_results.keys().filter(k => not k.starts-with("Random")).filter(m => {
    let md = data_results.at(m)
    obj_dirs.all(o => (mean_obj(md, o.at(0)) - rand_m.at(o.at(0))) * o.at(1) > 0)
  }).len()
}
#let n_beat_base_sig = data_stoch.methods.keys().filter(k => not k.starts-with("Random")).filter(m => {
  let md = data_stoch.methods.at(m)
  ("corr_tau", "corr_wtau", "mae_model", "mae_item").all(o => md.at(o).status == "better")
}).len()

#let citet = cite.with(form: "prose")
#let citep = cite.with()

// Palette
#let BLUE_HI = rgb("#0b4f8a")
#let ICML_REF = rgb(0%, 8%, 45%)
#let SLATE_DARK = rgb("#0f172a")
#let SLATE_TEXT = rgb("#1e293b")
#let SLATE_MUTED = rgb("#475569")
#let BORDER_COL = rgb("#cbd5e1")
#let BORDER_CUR = rgb("#d6dce5")
#let BORDER_PROP = rgb("#93c5fd")
#let BG_BANNER = rgb("#f8fafc")
#let BG_CUR_HDR = rgb("#f1f5f9")
#let BG_PROP_HDR = rgb("#eff6ff")
#let BG_CUR_BOX = rgb("#fcfcfd")
#let BG_PROP_BOX = rgb("#fafcff")
#let BG_META = rgb("#f8fafc")
#let GOOD_BADGE = rgb("#dcfce7")
#let GOOD_TEXT = rgb("#166534")

// Highlight helper for changed/new text in proposed snippets
#let chg(body) = {
  show text.where(fill: ICML_REF): set text(fill: BLUE_HI)
  text(fill: BLUE_HI, body)
}

// Exact cross-reference targets matching compiled typst/main.typ numbering
#let ref_targets = {
  metadata((kind: "sec", sup: "Section", num: "2"))
}
#[
  #metadata((kind: "sec", sup: "Section", num: "2")) <sec:related_work>
  #metadata((kind: "sec", sup: "Section", num: "3.1")) <sec:problem>
  #metadata((kind: "sec", sup: "Section", num: "3.2")) <sec:objectives>
  #metadata((kind: "sec", sup: "Section", num: "3.3")) <sec:categorization>
  #metadata((kind: "sec", sup: "Section", num: "4")) <sec:bench>
  #metadata((kind: "sec", sup: "Section", num: "5")) <sec:experiments>
  #metadata((kind: "sec", sup: "Section", num: "5.1")) <sec:exp_global>
  #metadata((kind: "sec", sup: "Section", num: "5.2")) <sec:exp_few_models>
  #metadata((kind: "sec", sup: "Section", num: "5.3")) <sec:exp_multitask>
  #metadata((kind: "sec", sup: "Section", num: "5.4")) <sec:exp_hetero>
  #metadata((kind: "sec", sup: "Section", num: "5.5")) <sec:exp_faulty_metrics>
  #metadata((kind: "sec", sup: "Section", num: "5.6")) <sec:exp_annot_drift>
  #metadata((kind: "sec", sup: "Section", num: "6")) <sec:which_to_use>
  #metadata((kind: "sec", sup: "Section", num: "6.1")) <sec:real_benchmarks>
  #metadata((kind: "sec", sup: "Appendix", num: "A")) <sec:scenarios_all>
  #metadata((kind: "sec", sup: "Appendix", num: "B")) <sec:methods_description>
  #metadata((kind: "sec", sup: "Appendix", num: "C")) <sec:reimplementation>
  #metadata((kind: "sec", sup: "Appendix", num: "D")) <sec:stochasticity>
  #metadata((kind: "sec", sup: "Appendix", num: "E")) <sec:real_benchmarks_details>
  #metadata((kind: "sec", sup: "Appendix", num: "F")) <sec:real_world>
  #metadata((kind: "fig", sup: "Figure", num: "1")) <fig:dist_global>
  #metadata((kind: "fig", sup: "Figure", num: "2")) <fig:efficient_eval_intro>
  #metadata((kind: "fig", sup: "Figure", num: "3")) <fig:synth_data_gen>
  #metadata((kind: "tab", sup: "Table", num: "1")) <tab:susceptibility>
  #metadata((kind: "tab", sup: "Table", num: "2")) <tab:results_meta_meta>
  #metadata((kind: "tab", sup: "Table", num: "3")) <tab:abl_model_count>
  #metadata((kind: "tab", sup: "Table", num: "4")) <tab:multitask_families>
  #metadata((kind: "tab", sup: "Table", num: "5")) <tab:hetero_families>
  #metadata((kind: "tab", sup: "Table", num: "6")) <tab:metric_noise>
  #metadata((kind: "tab", sup: "Table", num: "7")) <tab:annot_families>
  #metadata((kind: "tab", sup: "Table", num: "8")) <tab:real_benchmarks>
  #metadata((kind: "tab", sup: "Table", num: "9")) <tab:res_tau>
  #metadata((kind: "tab", sup: "Table", num: "10")) <tab:res_wtau>
  #metadata((kind: "tab", sup: "Table", num: "11")) <tab:res_item_mae>
  #metadata((kind: "tab", sup: "Table", num: "12")) <tab:res_bench_mae>
  #metadata((kind: "tab", sup: "Table", num: "13")) <tab:scenarios>
  #metadata((kind: "tab", sup: "Table", num: "14")) <tab:abl_hist_pool>
  #metadata((kind: "tab", sup: "Table", num: "15")) <tab:repro>
  #metadata((kind: "tab", sup: "Table", num: "16")) <tab:stochasticity>
  #metadata((kind: "tab", sup: "Table", num: "17")) <tab:eval-practices>
  #metadata((kind: "eq", sup: "", num: "5")) <eq:base_scenario>
  #metadata((kind: "eq", sup: "", num: "6")) <eq:multitask>
  #metadata((kind: "eq", sup: "", num: "7")) <eq:hetero>
  #metadata((kind: "eq", sup: "", num: "8")) <eq:metric>
  #metadata((kind: "eq", sup: "", num: "9")) <eq:annotator>
]

#show ref: it => {
  let el = it.element
  if el != none and el.func() == metadata {
    let d = el.value
    if d.kind == "eq" {
      [(#text(fill: ICML_REF, d.num))]
    } else {
      [#d.sup~#text(fill: ICML_REF, d.num)]
    }
  } else {
    it
  }
}

// US-letter page geometry engineered so two 234pt (3.25 in) ICML column boxes fit with exact precision:
// 44pt left + 9pt cardpad + (7pt + 234pt + 7pt) + 10pt gutter + (7pt + 234pt + 7pt) + 9pt cardpad + 44pt right = 612pt (8.5 in)
#set document(
  title: [Writing-Tips Revision Proposal: When and How does Efficient Benchmarking Fail?],
)
#set page(
  paper: "us-letter",
  margin: (x: 44pt, top: 34pt, bottom: 34pt),
  header-ascent: 12pt,
  header: context {
    if counter(page).get().first() > 1 {
      set text(font: "Nimbus Roman", size: 8.5pt, fill: SLATE_MUTED)
      grid(
        columns: (1fr, auto),
        align: (left, right),
        [Writing-Tips Revision Proposal · _When and How does Efficient Benchmarking Fail?_],
        [`typst/main.typ` (`nedjmaou/Writing-Tips` audit)],
      )
      v(3pt)
      line(length: 100%, stroke: 0.5pt + BORDER_COL)
    }
  },
  footer-descent: 14pt,
  footer: context {
    let cur = counter(page).get().first()
    let tot = counter(page).final().first()
    set text(font: "Nimbus Roman", size: 8.5pt, fill: SLATE_MUTED)
    grid(
      columns: (1fr, auto),
      align: (left, right),
      [Blue text (`#0b4f8a`) marks proposed wording changes; each snippet box has an exact `3.25 in` (`234pt`) ICML inner column width.],
      [Page #cur of #tot],
    )
  },
)

#set text(font: "Nimbus Roman", size: 10pt, fill: SLATE_TEXT)
#set par(justify: true, leading: 0.52em)

// ICML column snippet box with exact 234pt (3.25 in) inner width and icml2027.typ typography
#let icml_snippet_box(is_proposed: false, body) = {
  let hdr_bg = if is_proposed { BG_PROP_HDR } else { BG_CUR_HDR }
  let box_bg = if is_proposed { BG_PROP_BOX } else { BG_CUR_BOX }
  let bdr = if is_proposed { BORDER_PROP } else { BORDER_CUR }
  let hdr_txt = if is_proposed {
    text(size: 7.6pt, weight: "bold", fill: BLUE_HI)[PROPOSED REPLACEMENT · 3.25 IN (`234pt`) ICML COLUMN]
  } else {
    text(size: 7.6pt, weight: "bold", fill: SLATE_MUTED)[CURRENT `typst/main.typ` · 3.25 IN (`234pt`) ICML COLUMN]
  }

  block(
    width: 248pt,
    radius: 3pt,
    stroke: 0.65pt + bdr,
    fill: box_bg,
    clip: true,
    spacing: 0pt,
    {
      block(
        width: 100%,
        fill: hdr_bg,
        inset: (x: 7pt, y: 4pt),
        below: 0pt,
        hdr_txt,
      )
      line(length: 100%, stroke: 0.5pt + bdr)
      block(
        width: 248pt,
        inset: (x: 7pt, y: 6.5pt),
        {
          // Guaranteed 234pt (3.25 in) inner column matching icml2027.typ body settings
          block(width: 234pt, {
            show "https://": ""
            set text(font: "Nimbus Roman", size: 10pt, fill: black)
            set par(justify: true, leading: 0.54em, spacing: 11pt)
            set list(indent: 0pt, spacing: 0.9em, marker: ([•], [‣], [⁃]))
            body
          })
        },
      )
    },
  )
}

// Proposal card component
#let proposal_card(
  num: 1,
  section_tag: "",
  title: "",
  lines_label: "",
  lesson: [],
  concern_solution: [],
  current: [],
  proposed: [],
) = {
  let num_str = if num < 10 { "0" + str(num) } else { str(num) }
  block(
    width: 524pt,
    breakable: false,
    radius: 4pt,
    stroke: 0.75pt + BORDER_COL,
    fill: white,
    inset: (x: 9pt, y: 7.5pt),
    below: 8pt,
    {
      // Card header
      grid(
        columns: (auto, 1fr, auto),
        column-gutter: 6pt,
        align: (left + horizon, left + horizon, right + horizon),
        box(
          fill: BLUE_HI,
          radius: 2.5pt,
          inset: (x: 5.5pt, y: 2.5pt),
          text(size: 8.5pt, weight: "bold", fill: white)[Proposal \##num_str],
        ),
        text(size: 10.5pt, weight: "bold", fill: SLATE_DARK)[#section_tag: #title],
        box(
          fill: BG_CUR_HDR,
          stroke: 0.5pt + BORDER_COL,
          radius: 2.5pt,
          inset: (x: 5.5pt, y: 2.5pt),
          text(size: 8.2pt, weight: "bold", fill: SLATE_MUTED)[`typst/main.typ` · #lines_label],
        ),
      )
      v(5pt)
      // Lesson + Concern & Solution banner
      block(
        width: 100%,
        fill: BG_META,
        stroke: 0.5pt + rgb("#e2e8f0"),
        radius: 3pt,
        inset: (x: 7pt, y: 5pt),
        below: 6.5pt,
        {
          set text(size: 9pt, fill: SLATE_TEXT)
          set par(justify: true, leading: 0.45em, spacing: 4pt)
          [*Writing-Tips lesson:* #lesson]
          parbreak()
          [*Concern & solution:* #concern_solution]
        },
      )
      // Side-by-side 3.25 in (234pt) ICML column boxes
      grid(
        columns: (248pt, 248pt),
        column-gutter: 10pt,
        align: top,
        icml_snippet_box(is_proposed: false, current),
        icml_snippet_box(is_proposed: true, proposed),
      )
    },
  )
}

// ============================================================================
// OVERVIEW BANNER
// ============================================================================
#block(
  width: 524pt,
  fill: BG_BANNER,
  stroke: 1pt + BLUE_HI,
  radius: 4.5pt,
  inset: (x: 10pt, y: 8.5pt),
  below: 8.5pt,
  {
    grid(
      columns: (1fr, auto),
      column-gutter: 8pt,
      align: (left + horizon, right + horizon),
      {
        text(size: 13.5pt, weight: "bold", fill: SLATE_DARK)[
          Writing-Tips Audit & Revision Proposal
        ]
        linebreak()
        v(1pt)
        text(size: 9.5pt, fill: SLATE_MUTED)[
          Target manuscript: _When and How does Efficient Benchmarking Fail?_ (`typst/main.typ`, commit `09722f0`) \
          Principles applied: `nedjmaou/Writing-Tips` (_"On Academic Writing in the Age of LLMs"_, Nedjma Ousidhoum)
        ]
      },
      box(
        fill: GOOD_BADGE,
        stroke: 0.65pt + rgb("#86efac"),
        radius: 3pt,
        inset: (x: 7pt, y: 4.5pt),
        align(center)[
          #text(size: 8.5pt, weight: "bold", fill: GOOD_TEXT)[8.0-PAGE ICML FIT VERIFIED]\
          #text(size: 7.8pt, fill: GOOD_TEXT)[19 cards · 0 Typst warnings]
        ],
      ),
    )

    v(6pt)
    line(length: 100%, stroke: 0.6pt + BORDER_COL)
    v(6pt)

    set text(size: 8.9pt, fill: SLATE_TEXT)
    set par(justify: true, leading: 0.44em, spacing: 5pt)

    grid(
      columns: (1fr, 1.28fr),
      column-gutter: 11pt,
      {
        text(size: 9.3pt, weight: "bold", fill: SLATE_DARK)[What the Paper Already Does Well]
        v(3pt)
        list(
          spacing: 4pt,
          indent: 0pt,
          [*Zoom-lens macro-structure (Tips 4 & 5):* Progresses coherently from evaluation cost motivation (Sec. 1) and meta-evaluation gaps (Sec. 2) to the unified $(pi, delta)$ formalization and four objectives (Sec. 3), controlled single-factor stress tests (Secs. 4 to 5), real-benchmark diagnostic rules (Sec. 6), and outlook (Sec. 7).],
          [*Mechanistic failure analysis (Tip 8):* Sections 5.1 to 5.6 explain empirical failures through violated policy and estimator assumptions rather than merely reciting numbers.],
          [*Evidence-backed claims (Tip 9):* Substantiates the `<0.5%` adoption claim via an 8,850-paper ACL/ICML 2026 survey (@sec:real_world), 100-seed paired Wilcoxon + BH-FDR tests (@sec:stochasticity), and replication checks (@sec:reimplementation).],
        )
      },
      {
        text(size: 9.3pt, weight: "bold", fill: SLATE_DARK)[Grouped Themes of Improvements (Preamble & Tips 1, 3 to 9)]
        v(3pt)
        list(
          spacing: 4pt,
          indent: 0pt,
          [*Direct ownership & concrete scope (Tips 3, 6, 9; Proposals 01, 04, 11):* State concrete benchmark scale upfront, replace inanimate paper subjects (`EfficientEvalBench investigates...`) with active `"we"`, and lead decision rules with what to _use_ rather than what to _avoid_.],
          [*Connectors, coherence & consistent terms (Preamble, Tips 5, 6; Proposals 03, 11, 14, 19):* Remove misused or stacked connectors (`On the other hand`, `More interestingly, however`, `Moreover, ... also`), explain why four objectives map to three rules, and align objective and survey labels across text and tables.],
          [*Cutting padding, duplicate math & stamped-out closers (Preamble, Tips 6, 7; Proposals 02, 05 to 10, 15, 18):* Trim passive prepositional chains, delete the duplicate $mu_m$ definition in Sec. 3.2, remove the formulaic `[For X], [Y] therefore/thus [Z]` closer repeated across Secs. 5.2 to 5.5, and split 55 to 76-word sentences.],
          [*Deeper analysis, evidence alignment & post-reader conclusion (Tips 1, 4, 8, 9; Proposals 12, 13, 16, 17, 19):* Explain the three orange diagnostic mismatches in @tab:real_benchmarks and the 2.4x ACL-vs-ICML subsampling gap in @tab:eval-practices, align @sec:reimplementation with @tab:repro, and rewrite Sec. 7 for a reader who has read the paper. _(Tips 2 and 10 cover early drafting and authorship ethics.)_],
        )
      },
    )

    v(6pt)
    block(
      width: 100%,
      fill: white,
      stroke: 0.55pt + BORDER_PROP,
      radius: 3pt,
      inset: (x: 7.5pt, y: 4.5pt),
      text(size: 8.6pt, fill: SLATE_TEXT)[
        *8.0-page ICML main-body fit confirmation:* Upstream `typst/main.typ` (`09722f0`, following the Sec. 2 expansion in `0579924`) currently spills 2 lines of `7. Conclusion` onto Page 9. Applying all 19 proposals together onto a temporary copy (`computed/test_main.typ`) saves about 14 column lines across Sections 1 to 5 (net of +2 lines of real-suite mismatch analysis in Sec. 6.1), restoring a clean Page 8 finish for `7. Conclusion` with zero Typst warnings and zero float collisions while obeying every paper style constraint.
      ],
    )
  },
)

// ============================================================================
// PROPOSAL CARDS (1..19 IN STRICT DOCUMENT ORDER)
// ============================================================================

#proposal_card(
  num: 1,
  section_tag: "Abstract",
  title: "Lead with Concrete Scope, Parallel Stress Tests & Consistent Naming",
  lines_label: "Lines 117-122",
  lesson: [
    *Tip 3* (_"Lead with what you actually did... Be direct, precise, and concise"_), *Tip 6* (_"Do not vary your vocabulary just for the sake of avoiding repetition"_), and *Tip 9* (ground claims in concrete evidence).
  ],
  concern_solution: [
    The current abstract hides the benchmark's scale behind vague meta-language (`"approaches under a scenario-based framework"`), omits multi-task benchmarks while breaking list parallelism (`"presence of heteroscedastic noise"`), leaves out the #(n_suites)-suite real-world validation, and synonym-cycles `"benchmark"` into `"this reproducible environment"`. State #n_methods methods across #n_scenarios scenarios and #n_suites real suites directly, make all five stress-test factors parallel noun phrases, and call _EfficientEvalBench_ `"our benchmark"`.
  ],
  current: [
    Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, yet practitioners still largely rely on exhaustive evaluation or random sampling from large benchmarks.
    To test whether this skepticism is warranted, we unify published efficient evaluation approaches under a scenario-based framework and benchmark them across four objectives: item-level score estimation, model-level score estimation, global model ranking, and top-weighted model ranking.
    We find that most methods outperform random sampling by only a slim margin.
    Worse, they break predictably under realistic evaluation scenarios, such as evaluating only a few models, presence of heteroscedastic noise, noisy automated metrics, or annotator drift.
    By connecting these failure modes to the assumptions of each method, we provide guidelines for when to use efficient evaluation in practice and which method to choose.
    We release this reproducible environment as EfficientEvalBench along with a public leaderboard of methods.
  ],
  proposed: [
    Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, yet practitioners still largely rely on exhaustive evaluation or random sampling from large benchmarks.
    To test whether this skepticism is warranted, we #chg[benchmark #n_methods] published efficient evaluation #chg[methods across #n_scenarios controlled scenarios and] four objectives: item-level score estimation, model-level score estimation, global model ranking, and top-weighted model ranking.
    We find that most methods outperform random sampling by only a slim margin.
    Worse, they break predictably under realistic evaluation #chg[conditions, including small model pools, multi-task benchmarks,] heteroscedastic noise, noisy automated metrics, #chg[and] annotator drift.
    By #chg[tracing] these failure modes to the assumptions of each method #chg[family], we #chg[derive practical selection rules and validate them across #n_suites real evaluation suites].
    We release #chg[our benchmark] as #chg[_EfficientEvalBench_] along with a public leaderboard of methods.
  ],
)

#proposal_card(
  num: 2,
  section_tag: "Section 1 (Introduction)",
  title: "Tighten Passive Constructions & Stacked Prepositional Chains",
  lines_label: "Lines 139-142",
  lesson: [
    *Tip 6* (_"Write short, simple sentences and do not aim for 'sophistication'"_) and *Tip 7* (_"Do not confuse fluent writing with meaningful content"_).
  ],
  concern_solution: [
    The opening paragraph slows down on passive scaffolding (`"have been developed that work by estimating"`), repeats `"budget"` twice in one sentence, and ends on an 11-word prepositional chain (`"concerns surrounding the reliability of resulting estimates from using such methods"`). Replace these with active verbs and direct nouns, saving 3 column lines on Page 1.
  ],
  current: [
    Evaluating frontier generative models at scale is expensive, whether the bottleneck is inference compute across massive benchmarks @bommasani2023holistic @mcfadyen2026inference or the cost of human evaluation @snow2008cheap.
    To manage costs, methods for _efficient evaluation_ have been developed that work by estimating model scores and rankings from only a small fraction of all possible evaluations @lalor2016building @rodriguez-etal-2021-evaluation @subset2evaluate.
    However, despite promising budget reductions, fewer than 0.5% of recent ACL and ICML empirical papers adopt these methods, while evaluators still overwhelmingly rely on exhaustive evaluation or random subsampling to fit the evaluation budget (@sec:real_world).
    This adoption gap likely stems from concerns surrounding the reliability of resulting estimates from using such methods.
  ],
  proposed: [
    Evaluating frontier generative models at scale is expensive, whether the bottleneck is inference compute across massive benchmarks @bommasani2023holistic @mcfadyen2026inference or the cost of human evaluation @snow2008cheap.
    To #chg[cut this cost], _efficient evaluation_ #chg[methods estimate] model scores and rankings from a small fraction of #chg[benchmark] evaluations @lalor2016building @rodriguez-etal-2021-evaluation @subset2evaluate.
    #chg[Yet] despite promising #chg[savings], fewer than 0.5% of recent ACL and ICML empirical papers adopt these methods, #chg[and] evaluators still overwhelmingly rely on #chg[full benchmarks] or random subsampling (@sec:real_world).
    This adoption gap #chg[points to doubts about whether efficient evaluation estimates are reliable].
  ],
)

#proposal_card(
  num: 3,
  section_tag: "Section 1 (Introduction)",
  title: "Remove Misused or Stacked Connectors & Replace Vague Hedges",
  lines_label: "Lines 157-168",
  lesson: [
    *Preamble* (avoiding sprinkled `"fancy"` connectors: _"'Yikes, why are you doing this?'"_), *Tip 5* (coherent storyline transitions), *Tip 6* (plain, direct phrasing), and *Tip 9* (confident claims backed by evidence).
  ],
  concern_solution: [
    Line 163 misuses `"On the other hand"` for a complementary axis (scenarios vs. objectives) without any prior contrast, Lines 166-167 stack `"Overall, it seems to justify..."` right into `"More interestingly, however,"`, and Line 168 hedges with `"compile and trace"` and `"some concrete decision rules"`. Remove the false-contrast and stacked connectors and state the synthesis directly, saving 4 column lines.
  ],
  current: [
    Existing methods come from largely separate literatures, such as psychometric testing @hofmann2025fluidlanguagemodelbenchmarking, proxy regression @pacchiardi2024100instancesneedpredicting @bowyer2026efficientbenchmarkingjustfeature, active testing @kossen2021activetestingsampleefficientmodel @zhang2026benchmarkpredictionfewerdata, and bandit allocation @mohankumar2022activeevaluationefficientnlg @son-etal-2025-arena.
    As a result, such methods are often evaluated under different assumptions and objectives, leaving unclear which methods' performance persists under a common evaluation protocol and when each method is most useful to adopt.


    We introduce _EfficientEvalBench_ (@sec:bench), a controlled benchmark comparing #n_methods published methods from five method families across #n_scenarios scenarios and four practical evaluation objectives (@sec:objectives).
    Each scenario isolates real-world challenges one-by-one: evaluating only a handful of models @lord2012applications, bundling multiple tasks @srivastava2023beyond, facing uneven item noise @gema-etal-2025-done or uneven model noise @dell2026navigating, relying on imperfect automated metrics @rei2020comet @zheng2023judging, and encountering temporal annotator drift @abercrombie-etal-2023-temporal.
    On the other hand, each evaluation objective reflects a common goal of practitioners using such methods: _item-level score estimation_ (checking item-level discrepancies), _model-level score estimation_ (checking aggregate performance of a model), _global model ranking_ (maintaining model leaderboards), and _top-weighted model ranking_ (selecting the strongest models to deploy).

    Across scenarios and objectives (@sec:experiments), few methods reliably outperform uniform random sampling (@fig:dist_global), and methods strong at one objective often fail at others.
    Overall, it seems to justify practitioners' hesitation in implementing these methods for reliable estimates.
    More interestingly, however, each method family breaks predictably when an evaluation condition violates its assumptions (@tab:susceptibility): small model pools and multi-task benchmarks break latent-ability models, heteroscedastic noise breaks unweighted selectors and single-noise rankers, faulty automated metrics break uncorrected proxy regression, and annotator drift degrades every family.
    We compile and trace such failure patterns to checkable modeling assumptions and identify some concrete decision rules (@sec:which_to_use) that predict the best-performing method family on #n_matched of #n_suites real evaluation suites (@sec:real_benchmarks), motivating our practical recommendations:
  ],
  proposed: [
    Existing methods come from largely separate literatures, such as psychometric testing @hofmann2025fluidlanguagemodelbenchmarking, proxy regression @pacchiardi2024100instancesneedpredicting @bowyer2026efficientbenchmarkingjustfeature, active testing @kossen2021activetestingsampleefficientmodel @zhang2026benchmarkpredictionfewerdata, and bandit allocation @mohankumar2022activeevaluationefficientnlg @son-etal-2025-arena.
    #chg[Because each literature evaluates] under different assumptions and #chg[metrics, it remains] unclear which #chg[methods hold up] under a common protocol and when each #chg[should be used].

    We introduce _EfficientEvalBench_ (@sec:bench), a controlled benchmark comparing #n_methods published methods from five method families across #n_scenarios scenarios and four practical evaluation objectives (@sec:objectives).
    Each scenario isolates #chg[one real-world challenge at a time]: evaluating only a handful of models @lord2012applications, bundling multiple tasks @srivastava2023beyond, facing uneven item noise @gema-etal-2025-done or uneven model noise @dell2026navigating, relying on imperfect automated metrics @rei2020comet @zheng2023judging, and encountering temporal annotator drift @abercrombie-etal-2023-temporal.
    #chg[Each] evaluation objective reflects a #chg[distinct practitioner goal]: _item-level score estimation_ (#chg[auditing prompt-level errors]), _model-level score estimation_ (#chg[tracking] aggregate #chg[model] performance), _global model ranking_ (maintaining model leaderboards), and _top-weighted model ranking_ (selecting the strongest models to deploy).

    Across scenarios and objectives (@sec:experiments), few methods reliably outperform uniform random sampling (@fig:dist_global), and methods strong at one objective often fail at others#chg[, justifying practitioners' caution].
    #chg[Each] method family breaks predictably when an evaluation condition violates its assumptions (@tab:susceptibility): small model pools and multi-task benchmarks break latent-ability models, heteroscedastic noise breaks unweighted selectors and single-noise rankers, faulty automated metrics break uncorrected proxy regression, and annotator drift degrades every family.
    #chg[Tracing these failures] to checkable modeling assumptions #chg[yields diagnostic] decision rules (@sec:which_to_use) that predict the best-performing method family on #n_matched of #n_suites real evaluation suites (@sec:real_benchmarks), motivating our practical recommendations:
  ],
)

#proposal_card(
  num: 4,
  section_tag: "Section 2 (Related Work)",
  title: "Own Contributions with \"We\", Fix Citation Precision & Restore One-Sentence-Per-Line",
  lines_label: "Lines 263-268",
  lesson: [
    *Tip 6* (_"Own your contribution. Your paper or project does not 'analyse', 'investigate', or 'present' something by itself. You did the work. You can say what 'we' or 'I' analyse, investigate, or present"_), *Preamble* (avoiding `"Moreover, ... also"`), *Tip 7* (cutting filler), and *Tip 9* (accurate citation summaries).
  ],
  concern_solution: [
    Lines 263-268 pack multiple sentences per source line, repeat `"such/these methods"` four times, stack `"Moreover, ... also"` around `"understate uncertainty estimation"` (whereas @pmlr-v267-bowyer25a show small benchmarks _underestimate statistical uncertainty_), attribute agency to the benchmark (`"EfficientEvalBench investigates..."`, `"Our meta-evaluation spans..."`), and end on a disconnected one-line pointer. Rewrite concisely in active `"we"` voice, include multi-task structure, fold in the @sec:methods_description pointer, and save 7 column lines.
  ],
  current: [
    In studies comparing such methods, random sampling of items with regression can outperform many targeted item selection methods while prediction accuracy of these methods deteriorates when extrapolating to stronger models @zhang2026benchmarkpredictionfewerdata. Improvements from changing the predictor further suggest that gains cannot always be attributed to item selection alone @bowyer2026efficientbenchmarkingjustfeature. Broader evaluation collections such as WILD @krumdick2026costefficientestimationgeneralabilities enable method comparisons across many datasets and examine whether limited observations support prediction on unseen tasks. In production, predictive accuracy alone may not determine practical usefulness: comparisons of fixed and adaptive strategies have favored deploying simpler fixed subsets despite adaptive testing achieving better score fidelity @she2026efficientbenchmarkingproductionstudy. Moreover, small evaluation sets also understate uncertainty estimation in such practical settings @pmlr-v267-bowyer25a.
    These findings raise the question of which evaluation conditions explain when such methods succeed or fail, and whether those patterns hold across different evaluation objectives.

    EfficientEvalBench investigates this question through targeted synthetic scenarios that isolate factors such as model pool size, heteroscedasticity, metric noise, and annotator drift. Our meta-evaluation spans four objectives and a broad range of methods across adjacent literatures, identifying shared failure patterns within method families and connecting them to underlying assumptions to inform practical insights for using such methods.

    We discuss all the specific efficient evaluation methods in @sec:methods_description.
  ],
  proposed: [
    #chg[Comparative meta-evaluations reinforce this caution.]
    #chg[Random item] sampling #chg[paired] with regression #chg[often outperforms] targeted #chg[selectors, and] prediction accuracy #chg[degrades] when extrapolating to stronger models @zhang2026benchmarkpredictionfewerdata.
    #chg[Changing] the #chg[regression] predictor #chg[alone can outweigh changing the item selector] @bowyer2026efficientbenchmarkingjustfeature, #chg[while multi-dataset suites] such as WILD #chg[test] whether limited observations #chg[predict performance] on unseen tasks @krumdick2026costefficientestimationgeneralabilities.
    In production, #chg[teams often prefer simple] fixed subsets #chg[over] adaptive testing despite #chg[lower] score fidelity @she2026efficientbenchmarkingproductionstudy, #chg[and] small evaluation sets #chg[routinely underestimate statistical] uncertainty @pmlr-v267-bowyer25a.
    These findings #chg[leave open] which evaluation conditions #chg[govern success or failure] across #chg[downstream] objectives.

    #chg[We address] this question #chg[with controlled] synthetic scenarios that isolate model pool size, #chg[multi-task structure,] heteroscedasticity, metric noise, and annotator drift.
    #chg[Comparing #n_methods] methods across #chg[four objectives (detailed individually in] @sec:methods_description#chg[), we trace] shared #chg[family-level] failure #chg[modes] to #chg[checkable modeling] assumptions.
  ],
)

#proposal_card(
  num: 5,
  section_tag: "Section 3.2 (Evaluation Objectives)",
  title: "Remove Duplicate Formula for True Benchmark Average",
  lines_label: "Lines 332-333",
  lesson: [
    *Tip 7* (_"Every sentence should contribute to the overall argument... Writing is also about knowing what to remove"_).
  ],
  concern_solution: [
    Section 3.1 (Line 294) already defines model $m$'s ground-truth benchmark score as $mu_m = 1 / (|cal(X)|) sum_(x in cal(X)) v^*_(m,x)$, so repeating the exact same equation 38 lines later adds inline math clutter without new information. Keep the focus solely on how estimators form $hat(mu)_m$, saving 1 column line.
  ],
  current: [
    Here $mu_m = 1 / (|cal(X)|) sum_(x in cal(X)) v^*_(m,x)$, while $hat(mu)_m$ is either the mean of predicted item scores $1 / (|cal(X)|) sum_(x in cal(X)) hat(v)_(m,x)$ or a direct subset estimate such as $sum_(x in S_m) w_x v_(m,x)$ (@sec:categorization).
    Low model error lets practitioners track absolute progress over checkpoints or test whether a candidate model clears a quality threshold without exhaustive evaluation @polo2024tinybenchmarksevaluatingllmsfewer @zhang2026benchmarkpredictionfewerdata @krumdick2026costefficientestimationgeneralabilities.
  ],
  proposed: [
    #chg[The estimate] $hat(mu)_m$ is either the mean of predicted item scores $1 / (|cal(X)|) sum_(x in cal(X)) hat(v)_(m,x)$ or a direct subset estimate such as $sum_(x in S_m) w_x v_(m,x)$ (@sec:categorization).
    Low model error lets practitioners track absolute progress over checkpoints or test whether a candidate model clears a quality threshold without exhaustive evaluation @polo2024tinybenchmarksevaluatingllmsfewer @zhang2026benchmarkpredictionfewerdata @krumdick2026costefficientestimationgeneralabilities.
  ],
)

#proposal_card(
  num: 6,
  section_tag: "Section 5.2 (Few Models)",
  title: "Cut Redundant Stamped-Out Subsection Closer",
  lines_label: "Lines 451-452",
  lesson: [
    *Preamble* (_"academic narratives are becoming flattened, and... we are starting to see the same patterns, expressions... repeated over and over"_) and *Tip 7* (_"Sometimes the best edit is deleting a sentence"_).
  ],
  concern_solution: [
    Subsections 5.2, 5.3, 5.4, and 5.5 all end on the exact same stamped-out `[For X / Gerund], [doing Y] therefore/thus [abstract takeaway]` sentence structure. Here Line 452 merely restates Lines 446 and 451 in vaguer terms; folding `"Without historical leaderboard runs"` into Line 451 and cutting Line 452 sharpens the ending and saves 3 column lines.
  ],
  current: [
    When historical runs are unavailable, families that avoid per-item response curves, notably _Proxy Regression_ and _Reweighted Coresets_, remain accurate even at $|cal(M)| = 4$ by pooling information across prompts through proxy scores or item clusters.
    For day-to-day checkpoint comparisons without an archival leaderboard matrix, avoiding per-item parameterization is therefore essential to keep score estimates trustworthy.
  ],
  proposed: [
    #chg[Without historical leaderboard runs,] _Proxy Regression_ and _Reweighted Coresets_ remain accurate even at $|cal(M)| = 4$ by pooling information across prompts through proxy scores or item clusters.
  ],
)

#proposal_card(
  num: 7,
  section_tag: "Section 5.3 (Multi-Task)",
  title: "Break Second Consecutive \"For X, ... therefore ...\" Closer",
  lines_label: "Lines 548-549",
  lesson: [
    *Preamble* (avoiding mechanically repeated paragraph templates) and *Tip 7* (removing sentences that merely restate the preceding mechanism).
  ],
  concern_solution: [
    Line 549 repeats the identical `"For [X], [gerund] therefore [verb]..."` formula used at the end of Section 5.2 without adding any fact beyond Line 548's proportional subtask coverage explanation. Anchor Line 548 on composite suites and drop the redundant closer, saving 2 column lines.
  ],
  current: [
    _Reweighted Coresets_ and _Proxy Regression_ remain accurate across all task counts because cluster stratification and full-benchmark proxy features preserve proportional coverage across every subtask.
    For composite leaderboards, preserving balanced task representation therefore matters more than fitting a single global ability curve.
  ],
  proposed: [
    #chg[On composite suites,] _Reweighted Coresets_ and _Proxy Regression_ remain accurate across all task counts because cluster stratification and full-benchmark proxy features preserve proportional #chg[subtask coverage].
  ],
)

#proposal_card(
  num: 8,
  section_tag: "Section 5.4 (Heteroscedasticity)",
  title: "Parallelize Subsection Ending & Cut Third \"therefore\" Summary",
  lines_label: "Lines 564-565",
  lesson: [
    *Preamble* (breaking repetitive LLM-like closers), *Tip 6* (concise phrasing), and *Tip 7* (removing restatement sentences).
  ],
  concern_solution: [
    The first paragraph of Section 5.4 (*Item heteroscedasticity*, Line 558) already ends cleanly on why _Reweighted Coresets_ and _Proxy Regression_ remain unbiased, whereas the second paragraph (*Model heteroscedasticity*) appends a third consecutive `"therefore calls for..."` restatement on Line 565. Fold `"on high-variance models"` into Line 564 and remove Line 565 for clean paragraph symmetry, saving 3 column lines.
  ],
  current: [
    _Reweighted Coresets_ and _Proxy Regression_ stay ahead of random sampling by stabilizing model averages across strata or proxy features, though _Proxy Regression_ relies on having an accurate automated metric.
    Evaluating high-variance reasoning models under tight budgets therefore calls for stratified or regression-based aggregation rather than adaptive policies driven by early pairwise upsets.
  ],
  proposed: [
    _Reweighted Coresets_ and _Proxy Regression_ stay ahead of random sampling #chg[on high-variance models] by #chg[averaging] across #chg[item] strata or proxy features, #chg[provided the proxy] metric #chg[is accurate].
  ],
)

#proposal_card(
  num: 9,
  section_tag: "Section 5.5 (Faulty Metrics)",
  title: "Trim Doubled Human-Audit Clause & Fourth Stamped-Out Closer",
  lines_label: "Lines 616-620",
  lesson: [
    *Preamble* (avoiding formulaic `"thus captures..."` closers), *Tip 6* (short, simple sentences), and *Tip 7* (cutting internal repetition).
  ],
  concern_solution: [
    Line 616 states the purpose of human labels twice in one 41-word sentence (`"pay for human evaluation specifically to audit such judge blind spots"` and `"precisely when human labels were meant to correct the proxy"`), and Line 620 appends a fourth stamped-out `"thus"` summary after Line 619 already gives the concrete `0.03` MAE result. Tighten Line 616, specify `"human-scored"` in Line 618, and cut Line 620, saving 5 column lines.
  ],
  current: [
    Teams pay for human evaluation specifically to audit such judge blind spots, yet uncorrected proxy regression lets the miscalibrated proxy dominate predictions across unannotated items, outputting confident yet biased benchmark averages precisely when human labels were meant to correct the proxy.
    Unweighted selectors that use the proxy only to pick items remain worse than random sampling throughout, though proxy noise partially dilutes their selection bias toward uniform sampling.
    By contrast, debiased and reweighted estimators (such as _Misses the Mark_) treat $v^"metric"_(m,x)$ only as an initial prediction and subtract its average error on a uniform sample (@sec:scenarios_all).
    As proxy correlation weakens, their effective weight on the proxy shrinks toward zero, holding Model MAE at $0.03$ across all noise levels.
    Pairing proxy predictions with a uniform human-scored calibration subset thus captures the efficiency gains of strong automated judges without risking silent score bias when judge calibration falters.
  ],
  proposed: [
    #chg[When teams collect human labels] to audit #chg[these] blind spots, uncorrected proxy regression #chg[still] lets the miscalibrated proxy dominate unannotated items #chg[and bias] benchmark averages.
    Unweighted selectors that use the proxy only to pick items remain worse than random sampling throughout, though proxy noise partially dilutes their selection bias toward uniform sampling.
    By contrast, debiased and reweighted estimators (such as _Misses the Mark_) treat $v^"metric"_(m,x)$ as an initial prediction and subtract its average error on a uniform #chg[human-scored] sample (@sec:scenarios_all).
    As proxy correlation weakens, their effective weight on the proxy shrinks toward zero, holding Model MAE at $0.03$ across all noise levels.
  ],
)

#proposal_card(
  num: 10,
  section_tag: "Section 5.6 (Annotator Drift)",
  title: "Consolidate Repeated Collection-Time Safeguards & Metadata Logging",
  lines_label: "Lines 667-669",
  lesson: [
    *Tip 6* (active, straightforward phrasing without clumsy word echoes) and *Tip 7* (consolidating overlapping sentences).
  ],
  concern_solution: [
    Lines 667-669 repeat `"timestamps and rater identifiers"` / `"rater identifiers and session timestamps"`, echo `"Efficient human evaluation ... alongside efficient sampling"` / `"alongside human judgments"`, and split three parallel collection-time safeguards across two overlapping sentences. Combine all three safeguards into one clean parallel sentence, saving 2 column lines.
  ],
  current: [
    Once timestamps and rater identifiers are discarded in released evaluation logs @prabhakaran-etal-2021-releasing, no post-hoc estimator or subsampling policy can repair this confounding.
    Efficient human evaluation therefore requires collection-time safeguards alongside efficient sampling, randomizing evaluation order across models to protect rankings @van-der-lee-etal-2019-best and routing shared anchor items across sessions to calibrate model scores @engelhard1996evaluating.
    Logging rater identifiers and session timestamps alongside human judgments is equally important so downstream estimators can audit and adjust for rater drift.
  ],
  proposed: [
    Once #chg[released evaluation logs discard] timestamps and rater identifiers @prabhakaran-etal-2021-releasing, no post-hoc estimator or subsampling policy can repair this confounding.
    #chg[Human] evaluation #chg[campaigns should] therefore #chg[randomize item] order across models to protect rankings @van-der-lee-etal-2019-best#chg[, route] shared anchor items across sessions to calibrate scores @engelhard1996evaluating#chg[, and retain rater identifiers and timestamps for downstream drift adjustment].
  ],
)

#proposal_card(
  num: 11,
  section_tag: "Section 6 (Method Selection)",
  title: "Bridge Four Objectives to Three Rules, Align Names & Lead Positively",
  lines_label: "Lines 718-725",
  lesson: [
    *Tip 3* (lead directly with what to do rather than what _not_ to do), *Tip 5* (make implicit logical bridges explicit), and *Tip 6* (keep terminology consistent across sections).
  ],
  concern_solution: [
    After framing the entire paper around _four_ evaluation objectives, Line 718 abruptly announces `"three evaluation objectives"` under drifted names (`Item-level score prediction`, `Model-level benchmark score`, `Model ranking`), introduces undefined `"trained methods"` and `"CAT"`, and starts every fallback sentence with `"avoid X and use Y"`. Explain why global and top-weighted ranking share one rule group, restore Section 3.2's exact objective and family names, and lead every recommendation directly with `"use ..."`.
  ],
  current: [
    Because every failure traces back to a verifiable modeling assumption, practitioners can choose a method by checking their setting against three evaluation objectives before committing their budget:

    - *Item-level score prediction:* With a large model pool or historical training set, use trained adaptive testing (_Cost-Efficient Estimation_, _Fluid Benchmarking_).
      With only a few models, avoid trained methods and use matrix completion (_CollabEval_) or feature-based prediction (_100 Instances_ with a reliable proxy).
    - *Model-level benchmark score:* When a proxy metric correlates reliably with human scores on a pilot sample, use proxy regression (_SparseEval_, _mRMR_, _Optimal Eval Efficiency_).
      Otherwise, avoid unweighted filtering and use reweighted coresets (_Misses the Mark_, _Scales++_) or uniform random sampling.
    - *Model ranking:* When candidate models have comparable output variance, use proxy-guided selectors (_mRMR_, _Metric Consistency_) or multi-armed bandits (_UCB_) without a proxy.
      When top models have higher score variance, avoid pairwise arenas and single-noise CAT models in favor of reweighted coresets (_Anchor Points_, _Misses the Mark_) or uniform random sampling.
  ],
  proposed: [
    Because every failure traces back to a #chg[checkable] modeling assumption, practitioners can #chg[select] a method #chg[from our four] objectives #chg[(grouping global and top-weighted ranking, which share rules except under top-end variance)]:

    - *Item-level score #chg[estimation]:* With a large model pool or historical #chg[runs], use adaptive testing (_Cost-Efficient Estimation_, _Fluid Benchmarking_).
      With only a few models, use matrix completion (_CollabEval_) or feature-based #chg[regression] (_100 Instances_ with a reliable proxy) #chg[rather than item-parametric models].
    - *Model-level #chg[score estimation]:* When a proxy metric correlates reliably with human scores on a pilot sample, use proxy regression (_SparseEval_, _mRMR_, _Optimal Eval Efficiency_).
      Otherwise, use reweighted coresets (_Misses the Mark_, _Scales++_) or uniform random sampling #chg[rather than unweighted filtering].
    - *#chg[Global and top-weighted model] ranking:* When candidate models have comparable #chg[score] variance, use proxy-guided selectors (_mRMR_, _Metric Consistency_) or multi-armed bandits (_UCB_) without a proxy.
      When top models have higher score variance, use reweighted coresets (_Anchor Points_, _Misses the Mark_) or uniform random sampling #chg[rather than] pairwise arenas #chg[or] single-noise #chg[adaptive testing].
  ],
)

#proposal_card(
  num: 12,
  section_tag: "Section 6.1 (Real Benchmarks)",
  title: "Split 64/55-Word Sentences & Analyze the Three Orange Mismatches",
  lines_label: "Lines 734-735",
  lesson: [
    *Tip 6* (_"Write short, simple sentences"_) and *Tip 8* (_"Your analysis should add value... help them understand what those results mean or think through intriguing observations"_).
  ],
  concern_solution: [
    Lines 734 and 735 pack 64 words and 55 words into two dense sentences while leaving the three orange mismatch cells in @tab:real_benchmarks (_LiveBench_, _ICL Templates_, and _Desai et al._) completely unexplained. Break both long sentences into crisp statements and add one mechanistic sentence explaining how competing diagnostics (large $|cal(M)| = 195$ vs. borderline model heteroscedasticity on _LiveBench_, and multi-dimensionality or $47$ subtasks on _ICL Templates_ and _Desai et al._) drive those three mismatches.
  ],
  current: [
    For example, _MT-Bench_ pairs a small model pool with an accurate LLM judge, causing _IRT & Adaptive Testing_ to fail while _Proxy Regression_ leads; _SummEval_ and the _WMT_ human evaluations combine weak automated proxies with item heteroscedasticity, causing _Proxy Regression_ to fall behind while _Reweighted Coresets_ win; and large model pools with mild heteroscedasticity such as _SWE-bench_ and _OpenLLM_ favor _IRT & Adaptive Testing_.
    Under the same 10% to 50% budget protocol, ranking families by the mean rank of their top three methods across objectives, our diagnostic rule matches the actual best family on #n_matched of #n_suites suites, outperforms uniform random sampling on nearly every suite (#n_pred_beat_rand of #n_suites), and achieves a better average method rank across suites than defaulting to any single fixed family.
  ],
  proposed: [
    For example, _MT-Bench_ pairs a small model pool with an accurate LLM judge, causing _IRT & Adaptive Testing_ to fail while _Proxy Regression_ leads.
    #chg[Conversely,] _SummEval_ and the _WMT_ human evaluations combine weak proxies with item heteroscedasticity, #chg[favoring] _Reweighted Coresets_, #chg[whereas] large pools with mild heteroscedasticity #chg[(_SWE-bench_, _OpenLLM_)] favor _IRT & Adaptive Testing_.
    #chg[We evaluate all suites under] the 10% to 50% budget protocol #chg[and rank] families by the mean rank of their top three methods across objectives.
    #chg[Our] diagnostic #chg[rules identify] the #chg[best-performing] family on #n_matched of #n_suites suites, #chg[outperform] uniform random sampling on #n_pred_beat_rand of #n_suites #chg[suites], and #chg[achieve] a better average rank than defaulting to any single family.
    #chg[The three mismatches occur where diagnostics pull in opposite directions: abundant models ($|cal(M)| = 195$) let _IRT & Adaptive Testing_ overcome borderline model heteroscedasticity on _LiveBench_, whereas multi-dimensionality on _ICL Templates_ and $47$ fine-grained subtasks on _Desai et al._ favor _Proxy Regression_ and _Reweighted Coresets_.]
  ],
)

#proposal_card(
  num: 13,
  section_tag: "Section 7 (Conclusion)",
  title: "Write the Conclusion for a Reader Who Has Now Read the Paper",
  lines_label: "Lines 825-828",
  lesson: [
    *Tip 4* (_"'your conclusion is your introduction, but written for someone who has now read your paper.' In other words, you can use terminology you have already introduced, refer to specific findings, and assume readers have followed your argument"_) and *Tip 5* (zooming back out coherently to future work).
  ],
  concern_solution: [
    Lines 825-827 read like a second Abstract rather than building on the paper's $(pi, delta)$ decomposition, and Line 828 jumps abruptly to drift-aware estimators without recalling that annotator drift is the lone regime that breaks every current family. Rewrite using $(pi, delta)$, specific family mechanisms, safe defaults (_Reweighted Coresets_, debiased proxy calibration), and the universal annotator-drift bottleneck, finishing cleanly on Page 8.
  ],
  current: [
    Practitioners have been slow to adopt efficient evaluation over exhaustive evaluation or random sampling, and our results across four objectives show that this caution is warranted.
    Most methods outperform random sampling by only a slim margin in favorable settings and fall behind it once an assumption about the model pool, task structure, noise distribution, proxy metric, or annotation process fails.
    Efficient evaluation is therefore not yet a drop-in replacement for full benchmarks: practitioners must match the policy and estimator to checkable assumptions, and method developers should stress-test new methods across objectives and failure regimes.
    Future work can extend our diagnostic profiling (@sec:real_benchmarks) with live leaderboard interventions and estimators that account for annotator drift or fall back to debiased sampling.
  ],
  proposed: [
    #chg[Across #n_methods methods and #n_scenarios scenarios, practitioners' reluctance to replace full benchmarks or uniform] random sampling #chg[with efficient evaluation is well founded].
    #chg[Informed sampling policies $pi$ paired with unweighted estimators $delta$ often sharpen rankings yet bias model-level score estimates worse than] random sampling#chg[, while per-item response curves, single-skill models, and uncorrected proxy regressors break once small pools, multi-task structure, heteroscedasticity, or miscalibrated judges violate their assumptions].
    #chg[Reliable deployment] therefore #chg[requires matching $(pi, delta)$] to checkable #chg[diagnostics (@sec:real_benchmarks), defaulting to _Reweighted Coresets_ or debiased proxy calibration when assumptions are uncertain,] and #chg[stress-testing] new methods across #chg[all four] objectives.
    #chg[Because non-stationary annotator drift degrades every current family, logging rater timestamps and developing drift-aware] estimators #chg[with automatic fallback] to #chg[uniform] sampling #chg[remain key next steps].
  ],
)

#proposal_card(
  num: 14,
  section_tag: "Appendix A (Tables 9-12 Captions)",
  title: "Align Full-Results Table Captions with Section 3.2 Objective Names",
  lines_label: "Lines 960, 969, 978, 987",
  lesson: [
    *Tip 6* (_"Repetition is not necessarily bad writing: sometimes using the same word is precisely what makes your writing clearer"_).
  ],
  concern_solution: [
    The captions of @tab:res_tau to @tab:res_bench_mae rename all four Section 3.2 objectives (`*model ranking*`, `*top-model ranking*`, `*item-level model score* prediction`, and the stuttering `*model-level model score* prediction`) and write unweighted `$tau$` instead of `$tau_w$` in Table 10. Align all four captions verbatim with Section 3.2's defined objective names and `$tau_w$` notation.
  ],
  current: [
    #set text(size: 9pt)
    _Table 9._ Efficient evaluation for *model ranking* (Kendall $tau$ #sym.arrow.t).

    _Table 10._ Efficient evaluation for *top-model ranking* (weighted Kendall $tau$ #sym.arrow.t with weights $1/"rank"^2$).

    _Table 11._ Efficient evaluation for *item-level model score* prediction (mean absolute error #sym.arrow.b).

    _Table 12._ Efficient evaluation for *model-level model score* prediction (mean absolute error #sym.arrow.b).
  ],
  proposed: [
    #set text(size: 9pt)
    _Table 9._ Efficient evaluation for *#chg[global] model ranking* (Kendall $tau$ #sym.arrow.t).

    _Table 10._ Efficient evaluation for *#chg[top-weighted] model ranking* (weighted Kendall #chg[$tau_w$] #sym.arrow.t with weights $1/"rank"^2$).

    _Table 11._ Efficient evaluation for *item-level #chg[score estimation]* (mean absolute error #sym.arrow.b).

    _Table 12._ Efficient evaluation for *model-level #chg[score estimation]* (mean absolute error #sym.arrow.b).
  ],
)

#proposal_card(
  num: 15,
  section_tag: "Appendix B (Methods Description)",
  title: "Split 70-Word Metadata Sentence & Unpack Parenthetical Rule",
  lines_label: "Line 1142",
  lesson: [
    *Tip 6* (_"Write short, simple sentences... Straightforward language is often much more enjoyable to read"_).
  ],
  concern_solution: [
    Line 1142 stretches to 70 words by stuffing a 25-word implementation rule (`"methods that accept either embeddings or proxy-metric vectors..."`) after a semicolon inside a parenthetical example. Split the metadata schema and the proxy-versus-embedding routing rule into two direct sentences.
  ],
  current: [
    Below we summarize each implemented method together with its family, what its policy selects (_item_, _model_, _model pair_, or _item+model_), whether selection is _sequential_, whether it is _source-only_ (needs no new target-model evaluations at selection time), and whether it uses structured _item features_ (e.g. item embeddings; methods that accept either embeddings or proxy-metric vectors use the proxy matrix when no separate embedding pathway is required).
  ],
  proposed: [
    Below we summarize each implemented method #chg[by] its family, #chg[selection unit] (_item_, _model_, _model pair_, or _item+model_), #chg[and] whether #chg[it] is _sequential_, _source-only_ (#chg[requiring] no target-model evaluations at selection time), #chg[or] uses structured _item features_ (e.g. item embeddings).
    #chg[Methods] that accept either #chg[item] embeddings or proxy-metric vectors use the proxy matrix #chg[unless they require a] separate embedding pathway.
  ],
)

#proposal_card(
  num: 16,
  section_tag: "Appendix C (Replication Validity)",
  title: "Order Two-Check Setup Coherently & Align Claims with Table 15",
  lines_label: "Lines 1179-1185",
  lesson: [
    *Tip 1* (avoiding overclaims), *Tip 5* (coherent sentence ordering), *Tip 8* (honest analysis of discrepancies), and *Tip 9* (_"be honest about what you have and have not established"_).
  ],
  concern_solution: [
    Line 1180 interrupts the setup of the two checks before Lines 1181-1182 explain them, Line 1184 inaccurately claims @tab:repro `"lists all methods and marks the results that differ"` (@tab:repro covers #data_repro.len() checks across #data_repro.map(r => r.method).dedup().len() methods and applies no visual marking), and Line 1185 cites @sec:which_to_use instead of @sec:experiments. Present both checks in order, state @tab:repro's exact coverage and why larger gaps concentrate on `Orig. = N/A` paper-only reproductions, and point to @sec:experiments.
  ],
  current: [
    For each method with public code, we check whether the original code reproduces the numbers of its paper, and whether our re-implementation matches the original code on the same data.
    Most methods reproduce fully or partially; the remaining differences are mostly in fitted parameters rather than in the selection or the estimator.
    The first check tells us whether the original code is a trustworthy reference; since the paper numbers were obtained with other hardware and library versions, we accept small differences there.
    The second check then compares item selections, estimates, and final scores against the original code rather than the paper.
    For methods without public code we compare our re-implementation directly with the numbers reported in the paper.
    @tab:repro lists all methods and marks the results that differ from their reference.
    The failure modes in @sec:which_to_use therefore reflect the method families rather than our implementation.
  ],
  proposed: [
    For each method with public code, we #chg[run two checks:] whether the #chg[authors'] code reproduces the #chg[paper's reported] numbers, and whether our re-implementation matches the #chg[authors'] code on #chg[identical inputs and seeds].
    The first check #chg[establishes] whether the #chg[public] code is a #chg[reliable] reference #chg[despite minor] hardware #chg[or] library #chg[differences, while] the second compares item selections, #chg[predictions], and final scores #chg[directly] against #chg[that] code.
    #chg[When] public code #chg[is unavailable or cannot be rerun (`Orig.` marked N/A),] we compare our re-implementation directly #chg[against] the #chg[paper's] reported #chg[values].
    @tab:repro #chg[reports #data_repro.len() benchmark checks across #data_repro.map(r => r.method).dedup().len() methods: our re-implementations closely track runnable author code, while larger gaps occur mainly on paper-only reproductions with underspecified preprocessing or hyperparameters].
    The #chg[family-level] failure modes in #chg[@sec:experiments] therefore reflect #chg[modeling assumptions] rather than #chg[re-implementation artifacts].
  ],
)

#proposal_card(
  num: 17,
  section_tag: "Appendix D (Stochasticity)",
  title: "Specify Base Scenario, Exact Win Count & Seed-to-Seed Spread",
  lines_label: "Lines 1345-1347",
  lesson: [
    *Tip 5* (connecting cross-referenced claims explicitly), *Tip 8* (interpreting distribution spread beyond averages), and *Tip 9* (reporting exact evidence).
  ],
  concern_solution: [
    Lines 1345-1347 omit that the #data_stoch.n_seeds runs regenerate the _base scenario_, say `"very few"` instead of #n_beat_base_sig of #n_methods, and omit the per-seed variance and left-tail outliers in @tab:stochasticity that Section 5.1 (Line 438) cites @sec:stochasticity to support. State the base scenario and #n_beat_base_sig of #n_methods count explicitly and add one sentence summarizing the family-level seed dispersion visible in @tab:stochasticity.
  ],
  current: [
    We evaluate every method across #data_stoch.n_seeds regenerated benchmarks.
    For each objective, we test paired per-seed differences against _Random (uniform)_ with a two-sided Wilcoxon signed-rank test and Benjamini-Hochberg false-discovery-rate correction ($q < 0.05$).
    Most methods significantly outperform random sampling on item-level score estimation and roughly half outperform it on model ranking, whereas over half perform worse on model-level score estimation and very few win across all four objectives (@tab:stochasticity).
  ],
  proposed: [
    We evaluate every method across #data_stoch.n_seeds regenerated #chg[instances of the base scenario (@tab:stochasticity)].
    For each objective, we test paired per-seed differences against _Random (uniform)_ #chg[using] a two-sided Wilcoxon signed-rank test #chg[with] Benjamini-Hochberg false-discovery-rate correction ($q < 0.05$).
    Most methods significantly outperform random sampling on item-level score estimation and roughly half outperform it on model ranking, whereas over half perform #chg[significantly] worse on model-level score estimation and #chg[only #n_beat_base_sig of #n_methods] win #chg[on] all four objectives.
    #chg[Beyond mean differences, _Reweighted Coresets_ and _Proxy Regression_ show tight seed-to-seed distributions, whereas several _Bandits & Arenas_ and active-testing policies exhibit wide dispersion and severe left-tail outlier runs.]
  ],
)

#proposal_card(
  num: 18,
  section_tag: "Appendix E (Real Benchmark Details)",
  title: "Split 76-Word Diagnostic Estimator Sentence into Two Clear Steps",
  lines_label: "Line 1354",
  lesson: [
    *Tip 6* (_"Write short, simple sentences"_).
  ],
  concern_solution: [
    Line 1354 chains four distinct statistical estimators across 76 words in a single sentence. Separate latent-ability and heteroscedasticity maximum-likelihood fitting from the rank, proxy-correlation, and temporal-drift diagnostics for effortless reading.
  ],
  current: [
    For each score matrix, we jointly estimate additive latent abilities, item easiness, and heteroscedasticity parameters ($hat(gamma)_"item"$, $hat(gamma)_"model"$) via censored or probit maximum likelihood under the generative model of @fig:synth_data_gen, compute multi-dimensionality via bi-cross-validated singular value decomposition @owen2009bi as the fraction of predictable variance beyond rank one, measure Pearson correlation $r$ between paired automated proxy and human scores where available, and estimate within-session strictness drift $hat(beta)_"strict"$ from temporal score trends across annotation order.
  ],
  proposed: [
    For each score matrix, we jointly estimate additive latent abilities, item easiness, and heteroscedasticity ($hat(gamma)_"item"$, $hat(gamma)_"model"$) via censored or probit maximum likelihood under the #chg[model in] @fig:synth_data_gen.
    #chg[We then measure] multi-dimensionality via bi-cross-validated singular value decomposition @owen2009bi as the fraction of predictable variance beyond rank one, #chg[compute] Pearson correlation $r$ between paired proxy and human scores where available, and estimate within-session strictness drift $hat(beta)_"strict"$ from temporal score trends across annotation order.
  ],
)

#proposal_card(
  num: 19,
  section_tag: "Appendix F (Real-World Survey)",
  title: "Align Category Labels with Table 17 & Analyze Cross-Venue Subsampling",
  lines_label: "Lines 1363-1367",
  lesson: [
    *Tip 6* (consistent category names between prose and tables) and *Tip 8* (_"Your analysis should add value. It should not simply repeat what is already visible in a table or figure"_).
  ],
  concern_solution: [
    Line 1363 uses slightly different label names from @tab:eval-practices (`_full-set evaluation_`, `_random sampling_`, `_efficient evaluation_`), and Lines 1365-1367 simply read the `Total` column aloud without analyzing the ACL-versus-ICML columns. Align the prose labels with @tab:eval-practices and highlight the key empirical pattern: ACL papers subsample more than twice as often as ICML papers (`24.2%` vs. `10.0%`), yet over `96%` of papers that cut evaluation cost still pick uniform random subsampling over efficient evaluation (`1,181` vs. `39`).
  ],
  current: [
    Each paper receives one of five labels: _full-set evaluation_ (evaluating on the entire test benchmark), _random sampling_ (drawing a uniform random subset of test items), _syntactic or semantic sampling_ (filtering items by surface or semantic attributes such as length or similarity to study a specific research question), _efficient evaluation_ (reducing evaluation cost via informed subset selection, adaptive testing, early stopping, or budget allocation), or _no original empirical evaluation_.

    Across both venues, 8,579 papers report original empirical evaluations (@tab:eval-practices).
    Of these, 7,285 evaluate on the full test set, 1,181 use random subsampling, and 74 apply syntactic or semantic filtering.
    Only 39 papers (0.45%) adopt an efficient evaluation method.
  ],
  proposed: [
    Each paper receives one of five labels #chg[matching @tab:eval-practices]: _#chg[full evaluation set]_ (evaluating on the entire test benchmark), _random #chg[subsampling]_ (drawing a uniform random subset of test items), _syntactic or semantic sampling_ (#chg[selecting] items by surface or semantic attributes such as length or similarity to #chg[answer a targeted] research question), _efficient evaluation #chg[sampling]_ (#chg[cutting] evaluation cost via informed subset selection, adaptive testing, early stopping, or budget allocation), or _no original empirical evaluation_.

    Across #chg[the] 8,579 #chg[empirical] papers #chg[in] @tab:eval-practices#chg[, 84.9% evaluate on the full benchmark while] only 39 papers (0.45%) adopt an efficient evaluation method #chg[(0.31% at ACL and 0.51% at ICML)].
    #chg[Notably, ACL papers resort to random subsampling at more than twice the rate of ICML papers (24.2% versus 10.0%), reflecting costlier generative and human NLP evaluations, yet across both venues over 96% of papers that subsample choose uniform random subsampling over efficient evaluation (1,181 versus 39 papers).]
  ],
)

// Hidden bibliography so all @citations across snippets format via icml.csl without appending extra pages
#show std.bibliography: none
#bibliography(("bibliography.bib", "assets/papers.bib"), style: "icml.csl")
