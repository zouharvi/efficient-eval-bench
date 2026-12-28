#import "icml2027.typ": icml2027, appendix
#import "@preview/booktabs:0.0.4": *
#show: booktabs-default-table-style
#import "macros.typ": *
#show "https://": ""
#set math.equation(numbering: "(1)")
#show table.cell: text.with(size: 9pt)
#show table: set par(justify: false)
#set footnote.entry(clearance: 0.4em)

#let ANONYMOUS = true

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

#let nishant = x => text(fill: green.mix(black), [Nishant: ] + x)
#let mrinmaya = x => text(fill: rgb("#f51"), [Mrinmaya: ] + x)

#let cmodel = rgb("#1b5e20")
#let citem = rgb("#0d47a1")
#let cmetric = rgb("#e65100")
#let cannot = rgb("#b71c1c")
#let clr(c, body) = text(fill: c, body)
#let lbl(s) = text(size: 8pt, s)

// Hofmann et al., (2025)
#let citet = cite.with(form: "prose")
// (Hofmann et al., 2025)
#let citep = cite.with()

// #page(height: auto, margin: 1cm)[
//   #set text(fill: red)
//   = Writing
//   - Write in textbook, not paper style. Don't add extra statements just to defend from reviewers.\ Remember to *#underline[KISSS]*: Keep it simple, short, and stupid. It's fine to sacrifice some accuracy in favor of enjoyable-to-read text.
//   - Use one sentence per line in code.
//   - Feel free to edit things directly if you're certain. When you make a change, make sure that the layout is not broken.
//   - Don't use em-dash---I know, I miss it too #emoji.face.tear.smile.
//   - Avoid abbreviations unless they occur many (>10) times in the paper. LLM is fine but spell out "machine translation" for easier reading experience.
//   - Use "model" instead of "system"
//   - Use e.g. without comma
//   - Don't use contractions: don't $arrow$ do not
//   - Don't use LLM for writing. People can tell.
// ]


#let affls = (
  ethz: ("ETH Zurich", ),
  sapienza: ("Sapienza University Rome",),
  umd: ("University of Maryland", ),
  copenhagen: ("University of Copenhagen", )
)
#let authors = (
  (
    name: "Vilém Zouhar",
    affl: ("ethz",),
    email: "vzouhar@ethz.ch",
  ),
  (
    name: "Antonio Purificato",
    affl: ("sapienza",),
  ),
  (
    name: "Nishant Balepur",
    affl: ("umd",),
  ),
  (
    name: "Ruchira Dhar",
    affl: ("copenhagen",),
  ),
  (
    name: "Fabrizio Silvestri",
    affl: ("sapienza",),
  ),
  (
    name: "Mrinmaya Sachan",
    affl: ("ethz",),
  ),
)

#show: icml2027.with(
  title: [When and How Efficient Benchmarking Fails?],
  authors: (authors, affls),
  abstract: [
    Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, yet practitioners still largely rely on exhaustive evaluation or random sampling from large benchmarks.
    To test whether this skepticism is warranted, we unify published efficient evaluation approaches under a scenario-based framework and benchmark them across four objectives: item-level score estimation, model-level score estimation, global model ranking, and top-weighted model ranking.
    We find that most methods outperform random sampling by only a slim margin.
    Worse, they break predictably under realistic evaluation scenarios, such as evaluating only a few models, presence of heteroscedastic noise, noisy automated metrics, or annotator drift.
    By connecting these failure modes to the assumptions of each method, we provide guidelines for when to use efficient evaluation in practice and which method to choose.
    We release this reproducible environment as EfficientEvalBench along with a public leaderboard.
    #if not ANONYMOUS {
      footnote[
        Code: https://github.com/zouharvi/efficient-eval-bench \
        Public benchmark: https://efficient-eval-bench.vilda.net \
        Dataset: https://hf.co/datasets/zouhar/efficient-eval-bench
      ]
    }
  ],
  accepted: if ANONYMOUS { false } else { none },
)

#set figure(gap: 0pt)
#show heading.where(level: 5): x => paragraph(x.body)

= Introduction

Evaluating frontier generative models at scale is expensive, whether the bottleneck is inference compute across massive benchmarks @bommasani2023holistic @mcfadyen2026inference or the cost of human evaluation @snow2008cheap.
To manage costs, methods for _efficient evaluation_ have been developed that work by estimating model scores and rankings from only a small fraction of all possible evaluations @lalor2016building @rodriguez-etal-2021-evaluation @subset2evaluate.
However, despite promising budget reductions, these methods seem to have seen little adoption in practice, where evaluators still overwhelmingly rely on exhaustive evaluation or random subsampling to fit the evaluation budget (@sec:real_world).
This adoption gap likely stems from two concerns:
(1) the engineering overhead of deploying complex efficient evaluation pipelines, and
(2) a suspicion that the resulting estimates cannot be trusted.

#figure(
  caption: [Performance of efficient evaluation methods on four objectives: item-level score MAE #sym.arrow.b, model-level score MAE #sym.arrow.b, model ranking (Kendall's $tau$ #sym.arrow.t), and top-weighted model ranking (weighted $tau$ #sym.arrow.t), each averaged over all _EfficientEvalBench_ scenarios. Green: methods better than uniform random sampling, red: worse. Over half of the methods estimate model-level scores worse than random sampling, whereas most improve model ranking and item-level score estimation.],
  placement: top,
  image("assets/03-dist_global.svg")
)
<fig:dist_global>



Existing methods come from largely separate literatures, including psychometric adaptive testing  @hofmann2025fluidlanguagemodelbenchmarking, proxy regression @pacchiardi2024100instancesneedpredicting @bowyer2026efficientbenchmarkingjustfeature, active testing @kossen2021activetestingsampleefficientmodel @zhang2026benchmarkpredictionfewerdata, and bandit or arena allocation @mohankumar2022activeevaluationefficientnlg @son-etal-2025-arena.
Most papers compare only against baselines from their own sub-area, report a single meta-evaluation metric, or test on historical leaderboards where confounding factors cannot be varied independently.

We introduce _EfficientEvalBench_ (@sec:bench), a controlled benchmark comparing #n_methods published methods from five method families across #n_scenarios scenarios and four practical evaluation objectives (@sec:objectives): _item-level score estimation_ (locating prompt-level failures), _model-level score estimation_ (checking aggregate quality thresholds), _global model ranking_ (maintaining model leaderboards), and _top-weighted model ranking_ (selecting the strongest models to deploy).
Starting from an idealized additive baseline, each scenario isolates real-world challenges one-by-one: evaluating only a handful of models @lord2012applications, bundling multiple tasks @srivastava2023beyond, facing uneven item noise @gema-etal-2025-done or uneven model noise @dell2026navigating, relying on imperfect automated metrics @rei2020comet @zheng2023judging, and encountering temporal annotator drift @abercrombie-etal-2023-temporal.

Across scenarios (@sec:experiments), few methods outperform uniform random sampling on all objectives (@fig:dist_global), and over half perform worse on model-level score estimation.
Each method family breaks predictably once an evaluation constraint violates its modeling assumptions (@tab:susceptibility).
Tracing these failures yields a concrete decision rule (@sec:which_to_use) that predicts the best-performing method family on #n_matched of #n_suites real evaluation suites (@sec:real_benchmarks), motivating our recommendations:

#block(inset: 4pt, fill: COL_GOOD_CELL.lighten(20%), width: 100%)[
*Recommendation for developers of efficient evaluation methods:*
(1) Complement real leaderboards with controlled synthetic stress tests (_EfficientEvalBench_) that isolate common points of failure.
(2) Report multiple meta-evaluation objectives.
(3) State which assumptions your efficient evaluation method requires to work. \
*Recommendation for users of efficient evaluation methods:*
Default to uniform random sampling or reweighted coresets (_Misses the Mark_, _Anchor Points_), which remain safe under few models, multi-task benchmarks, heteroscedastic noise, and noisy metrics.
Switch to proxy regression (_mRMR_, _SparseEval_) only with a pilot-validated metric and to adaptive testing (_Cost-Efficient Estimation_) only with a large model pool, while randomizing human annotation order to prevent drift.
Refer to @tab:susceptibility for choosing the right method.
]

#box[#figure(
  {
    show table.cell: set text(size: 7.6pt)
    set par(leading: 0.25em)
    table(
      columns: (auto,) + (1fr,) * 6,
      rows: (20pt,) + (13.8pt,) * 5,
      inset: (x: 1.5pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 6,
      toprule(),
      strong[Method family],
      strong[Few\ models],
      strong[Multi-\ task],
      strong[Item\ hetero.],
      strong[Model\ hetero.],
      strong[Faulty\ metric],
      strong[Annot.\ drift],
      midrule(),
      [IRT & Adaptive],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      table.cell(fill: COL_WARN_CELL)[Mild],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      table.cell(fill: COL_WARN_CELL)[Mild],
      table.cell(fill: COL_BAD_CELL)[Breaks],

      [Proxy Regression],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      table.cell(fill: COL_WARN_CELL)[Mild],

      [Heuristic Filtering],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      table.cell(fill: COL_WARN_CELL)[Mild],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_BAD_CELL)[Breaks],

      [Reweighted Cores.],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_BAD_CELL)[Breaks],

      [Bandits & Arenas],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_WARN_CELL)[Mild],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      table.cell(fill: COL_GOOD_CELL)[Safe],
      table.cell(fill: COL_BAD_CELL)[Breaks],
      bottomrule(),
    )
  },
  // placement: bottom,
  caption: [Qualitative susceptibility summary from @sec:experiments: _Safe_ matches or outperforms random sampling, _Mild_ degrades moderately, and _Breaks_ falls behind random sampling.],
)
<tab:susceptibility>
]


= Related Work
<sec:related_work>

// Vilém: the related work is about meta-evaluation
// Most efficient evaluation methods optimize the evaluation process of models by selecting a subset of items (sometimes called a _coreset_) from the full test set or benchmark @kossen2021activetestingsampleefficientmodel @hofmann2025fluidlanguagemodelbenchmarking.
// The general goal is to cut evaluation costs while keeping model scores and rankings close to those on the full benchmark.

//(as shown in #ref(<fig:efficient_eval_intro>)).

Several studies empirically compare a selection of efficient evaluation methods.
#citet(<Ruan_Pu_Gao_Wan_Zhu_2024>) show that micro-benchmarks often fail to preserve model rankings and that random sampling is often competitive.
#citet(<Gusev_2026>) compare dataset selection strategies and find that their advantages over random sampling depend on the domain.
Similarly, #citet(<she2026efficientbenchmarkingproductionstudy>) compare fixed and adaptive evaluation strategies in a production setting.
#citet(<zhang2026benchmarkpredictionfewerdata>) evaluate benchmark prediction methods across diverse benchmarks and show that random sampling with regression outperforms most selectors and that all methods degrade when extrapolating to stronger models.
Closest to our goal, #citet(<krumdick2026costefficientestimationgeneralabilities>) introduce the WILD dataset, which is a collection of many existing datasets where efficient evaluation methods can be tested.

Different from these works, EfficientEvalBench relies on targeted synthetic scenarios to identify the causes of poor performance, such as model sample size, heteroscedasticity, and annotator drift.
Further, our meta-evaluation spans a broad range of methods across adjacent literatures, whereas existing comparisons consider only a handful.

#figure(
  caption: [
    Sketch of in-progress evaluation where models have been evaluated on some items with item-level evaluation scores between 0% and 100%.
    An efficient evaluation method has a policy $pi$ that answers _which model to evaluate next and on which item?_ (top) and an estimator $delta$ that predicts the remaining scores (bottom).
  ],
  placement: top,
  include "assets/efficient_eval_intro.typ",
)
<fig:efficient_eval_intro>


= Efficient Evaluation

Evaluating every candidate model in $cal(M)$ on every benchmark item in $cal(X)$ requires $|cal(M)| times |cal(X)|$ evaluations, which is often too costly.
Efficient evaluation instead uses a smaller budget of $B << |cal(M)| |cal(X)|$ evaluations to approximate the full-benchmark results (see @fig:efficient_eval_intro).
Each method pairs (1) a _sampling policy_ $pi$ that chooses which item and model pairs to evaluate with (2) an _estimator_ $delta$ that predicts full-benchmark scores or rankings from the observed scores.

== Formalization
<sec:problem>

Let $cal(X)$ denote a finite set of evaluation items and $cal(M)$ a set of candidate models, where each model maps an item to an output $m: cal(X) arrow cal(Y)$.
An evaluation function $"eval": cal(X) times cal(Y) arrow RR$ scores a model output, giving model $m$'s ground-truth score $v^*_(m,x) = "eval"(x, m(x))$ on item $x$ and its overall benchmark score $mu_m = 1 / (|cal(X)|) sum_(x in cal(X)) v^*_(m,x)$.

Under a budget of $B$ item-model evaluations, we write selection over steps $i = 1, dots, B$ so the same notation covers static methods that pick all pairs upfront and adaptive methods that condition on earlier scores.
At step $i$, given previous observations $D_(i-1)^pi = {(x_j, m_j, y_j, v_j) : 1 <= j < i}$ (with $D_0^pi = emptyset$, ignored by static policies), the policy selects the next item and model:
$
  x_i, m_i = pi(D_(i-1)^pi, cal(X), cal(M)).
$
Evaluating model $m_i$ on item $x_i$ yields output $y_i = m_i (x_i)$ and score $v_i = "eval"(x_i, y_i)$, forming after $B$ steps the dataset $D_B^pi = {(x_i, m_i, y_i, v_i) : 1 <= i <= B}$.

From $D_B^pi$, the estimator $delta$ outputs predicted item scores $hat(v)_(m,x)$ and predicted benchmark scores $hat(mu)_m$ for all $m in cal(M)$ and $x in cal(X)$.
To judge a method, an $"Objective"$ (@sec:objectives) compares these predictions $delta(D_B^pi)$ against the full-benchmark ground truth $v^*$ (e.g. via rank correlation or negative prediction error).
Efficient evaluation seeks a policy and estimator maximizing the expected objective under budget $B$:
$
  pi^star, delta^star =
  limits(arg max)_(pi, delta) #h(4pt) bb(E)_(D_B^pi)["Objective"(delta(D_B^pi), v^*)].
$

== Evaluation Objectives
<sec:objectives>

Evaluators adopt efficient benchmarking with different downstream decisions in mind: some audit where a model fails across prompts, whereas others only need an aggregate score or a leaderboard ordering.
Because a method tailored to one goal can perform poorly on another, we instantiate $"Objective"$ through four distinct evaluation goals.#footnote[Some works search for evaluation items that maximally challenge models @proietti-etal-2025-estimating @xu2026searchinginternetchallengingbenchmarks.
Such methods shift evaluation toward harder capability regimes rather than approximating an existing benchmark at lower cost, leaving them outside our scope.]

#paragraph[Item-level score estimation]:
Measures how accurately a method recovers the $|cal(M)| times |cal(X)|$ matrix of ground-truth item scores $v^*_(m,x)$ via item-level mean absolute error (lower is better):
$
  "MAE"_"item" = 1 / (|cal(M)| |cal(X)|) sum_(m in cal(M)) sum_(x in cal(X)) |hat(v)_(m, x) - v^*_(m, x)|.
$
Some methods output only overall model scores $hat(mu)_m$ and do not natively predict individual items (@sec:categorization).
To include them on $"MAE"_"item"$ without ignoring item difficulty, we keep the observed score $v_(m,x)$ on evaluated pairs and complete unevaluated pairs with a simple additive baseline $hat(v)_(m,x) = hat(mu)_m + hat(b)_x$, where $hat(b)_x$ is item $x$'s average offset $v_(m',x) - hat(mu)_(m')$ across the models $m'$ that evaluated $x$ (or $0$ if none).
Low item error supports fine-grained error analysis across prompts @pacchiardi2024100instancesneedpredicting @fisch2026collabevalstatisticallyefficientcollaborative.

#paragraph[Model-level score estimation]:
Measures point-estimation error on each model's benchmark average $mu_m$ via model-level mean absolute error (lower is better):
$
  "MAE"_"model" = 1 / (|cal(M)|) sum_(m in cal(M)) |hat(mu)_m - mu_m|.
$
Here $mu_m = 1 / (|cal(X)|) sum_(x in cal(X)) v^*_(m,x)$, while $hat(mu)_m$ is either the mean of predicted item scores $1 / (|cal(X)|) sum_(x in cal(X)) hat(v)_(m,x)$ or a direct subset estimate such as $sum_(x in S_m) w_x v_(m,x)$ (@sec:categorization).
Low model error lets practitioners track absolute progress over checkpoints or test whether a candidate model clears a quality threshold without exhaustive evaluation @polo2024tinybenchmarksevaluatingllmsfewer @zhang2026benchmarkpredictionfewerdata @krumdick2026costefficientestimationgeneralabilities.

#paragraph[Global model ranking]:
Measures pairwise ordering agreement between the estimated benchmark scores ${hat(mu)_m}_(m in cal(M))$ and the true scores ${mu_m}_(m in cal(M))$ using Kendall's rank correlation $tau in [-1, 1]$ (higher is better).
Note that a constant additive bias across models hurts $"MAE"_"model"$ while leaving $tau$ unchanged.
Methods tuned for global ranking support low-cost general leaderboards @perlitz-etal-2024-efficient @vivek2024anchorpointsbenchmarkingmodels @bowyer2026efficientbenchmarkingjustfeature.

#paragraph[Top-weighted model ranking]:
Measures ordering agreement via weighted Kendall's $tau_w$ @vigna2015weightedtau with inverse-squared rank weights $1 / "rank"^2$ on ${mu_m}_(m in cal(M))$ and ${hat(mu)_m}_(m in cal(M))$ (higher is better).
Disagreements among top-ranked models are penalized more heavily than swaps near the bottom, matching model-selection workflows where practitioners only deploy top contenders @mohankumar2022activeevaluationefficientnlg @zouhar-etal-2026-dynamically @tolochinsky2026validbestmodelidentificationllm.

== Categorization of Methods
<sec:categorization>

We survey AI venues from 2017 to 2026 (e.g. ICML, ICLR, ACL, EMNLP, NAACL, TACL, and COLM) and collect #n_methods efficient evaluation methods from #data_papers.filter(x => x.Implemented).len() published papers.
We retain black-box methods that estimate item scores, benchmark averages, or rankings on a fixed pool $(cal(M), cal(X))$ under a budget $B$ (excluding methods that require internal model weights or generate new test items), and compare them against two uniform random baselines (shared random item subset or independent item+model pairs).

We implement each method following its original paper (@sec:methods_description) and group them into five families by how they instantiate $pi$ and $delta$ from @sec:problem:
- _IRT & Adaptive Testing_: $delta$ fits latent model abilities $hat(theta)_m$ and item parameters $hat(psi)_x$ to predict $hat(v)_(m,x) = g(hat(theta)_m, hat(psi)_x)$, and $pi$ targets informative pairs where uncertainty under $delta$ is highest @sedoc-ungar-2020-item @hofmann2025fluidlanguagemodelbenchmarking @li2026adaptivetestingllmevaluation @krumdick2026costefficientestimationgeneralabilities.
- _Proxy Regression_: $pi$ selects a small anchor subset $S subset.eq cal(X)$, and $delta$ fits a regression model predicting scores directly from anchor evaluations and automated proxy features @pacchiardi2024100instancesneedpredicting @yuan-etal-2025-beyond-one @ICLR2026_b059de46 @bowyer2026efficientbenchmarkingjustfeature.
- _Heuristic Filtering_: $pi$ selects a fixed subset $S subset.eq cal(X)$ of hard, diverse, or high-variance items, and $delta$ takes the unweighted average $hat(mu)_m = 1 / (|S|) sum_(x in S) v_(m,x)$ @perlitz-etal-2024-efficient @ashury-tahan-etal-2024-label @gupta-etal-2025-improving @zouhar-etal-2025-select.
- _Reweighted Coresets_: $pi$ selects a representative or stratified item subset $S subset.eq cal(X)$, and $delta$ reweights the observed scores, e.g. $hat(mu)_m = sum_(x in S) w_x v_(m,x)$, to remain unbiased for the full benchmark @kossen2021activetestingsampleefficientmodel @polo2024tinybenchmarksevaluatingllmsfewer @vivek2024anchorpointsbenchmarkingmodels @zhang2026benchmarkpredictionfewerdata @fisch2026collabevalstatisticallyefficientcollaborative.
- _Bandits & Arenas_: $pi$ adaptively concentrates evaluations on top-contending models while sampling items at random, and $delta$ estimates model scores or pairwise win rates without fitting item parameters @haffari-etal-2017-efficient @mohankumar2022activeevaluationefficientnlg @son-etal-2025-arena @zouhar-etal-2026-dynamically @ICLR2026_496cdedf.



= EfficientEvalBench
// : A controlled benchmark for efficient evaluation
<sec:bench>

Most meta-evaluations for efficient evaluation rely on data from existing evaluation runs (@sec:related_work).
While historical score matrices reflect real model behavior, they entangle multiple challenges at once (such as small model pools, multi-task structure, and uneven noise) without exposing uncorrupted ground-truth scores $v^*_(m,x)$, making it difficult to isolate why a method fails.

To separate these effects, we release _EfficientEvalBench_, a controlled evaluation benchmark spanning #n_scenarios realistic evaluation scenarios.
Each scenario defines a generative data distribution with known ground-truth scores $v^*_(m,x)$.
We start with an idealized base scenario grounded in standard additive measurement assumptions, and then vary one factor at a time to test how methods respond to limited model pools, multi-task structure, heteroscedastic noise, annotator drift, and noisy automated metrics.
We summarize each factor below, with exact parameter values in @sec:scenarios_all and diagnostic profiles of real benchmarks in @sec:real_benchmarks.

*Base scenario.*
Inspired by common modeling assumptions in Item Response Theory #citep(<lord1968statistical>), we start with an additive generative process where a model $m$'s score on item $x$ depends on model ability $theta_m$, item easiness $d_x$, and homoscedastic noise $epsilon_(m,x)$ (@sec:scenarios_all):
$
  v^*_(m,x) = clr(cmodel, theta_m) + clr(citem, d_x) + epsilon_(m,x),
  quad
  epsilon_(m,x) ~ cal(N)(0, sigma_0^2).
$<eq:base_scenario>
Real benchmarks rarely follow this additive model exactly, so we treat it as a reference point: each scenario below introduces one realistic deviation from it, and @sec:real_benchmarks quantifies these deviations on real evaluation suites.

*Number of models.*
While efficient evaluation methods often draw from measurement theory approaches with hundreds of test-takers @lord2012applications, model pools in AI evaluation are often much smaller, comparing only a handful of candidate models.
To capture this, we vary the number of models
$clr(cmodel, |cal(M)|)$ sampled from Equation @eq:base_scenario and assess how sensitive methods are to model pool size.
We later show that small model pools challenge methods that estimate item parameters from evaluation data.

*Multi-task structure.*
Benchmarks often combine multiple subtasks (e.g. coding, math, and reasoning), where a model strong on one task may lag on another.
To capture this without changing overall score variance, we assign each item to a task $g_x in {1, dots, K}$ and split the unit-variance latent score between shared item easiness $d_x$ and per-model task specialization $alpha_(m, g_x) tilde cal(N)(0, 1)$:
$
  v^*_(m,x) = clr(cmodel, theta_m + sqrt(1 - 1 / K) thin alpha_(m, g_x)) + clr(citem, sqrt(1 / K) thin d_x) + epsilon_(m,x).
$<eq:multitask>
Setting $K = 1$ recovers Equation @eq:base_scenario, while larger $K$ tests methods that assume a single latent ability.

*Model and item heteroscedasticity.*
Model performance is often uneven across prompts: a strong model can solve difficult problems yet fail unexpectedly on simpler ones #citep(<dell2026navigating>).
Models can therefore differ in how unpredictably their item scores vary around their average ability, while items can differ in their noise level (e.g. ambiguous or flawed prompts yield erratic scores across models).
To represent this, we relax the assumption of homogeneous variance $epsilon_(m,x)$:
$
  epsilon_(m,x) &~ cal(N)(0, sigma_(m,x)^2), \
  sigma_(m,x) &= sigma_0
  dot clr(cmodel, underbrace(
    c_m e^(gamma_"model" z_m),
    "model hetero."
  ))
  dot clr(citem, underbrace(
    c_x e^(-gamma_"item" d_x),
    "item hetero."
  )),
$<eq:hetero>
where $z_m$ is standardized model ability and $c_m, c_x$ normalize each multiplier to unit mean so overall noise remains comparable to the base scenario.
We later show that these conditions challenge methods that assume items or models share a uniform noise scale.

*Annotator bias and drift.*
Many evaluations (e.g. Chatbot Arena) use human annotations #citep(<zheng2023judging>) as a target signal, which introduces variability over time: annotators can become more or less strict @wolfe1999detecting, or drop out and get replaced by less consistent annotators @mccaffrey2022best.
Let $a_(m,x)$ denote the assigned annotator and $t_x in [0, 1]$ denote normalized progress through the annotation session in dataset order ($t_x = 0$ on the first item to $t_x = 1$ on the last).
Approximating gradual session fatigue as a linear trend in $t_x$, we perturb the score with constant annotator bias $b_(a_(m,x))$, linear strictness drift $beta_"strict" t_x$, and noise standard deviation $sigma_"annot" + beta_"incons" t_x$ to obtain the observed score $tilde(v)_(m,x)$:
$
  tilde(v)_(m,x) &=
    clr(cmodel, theta_m)
    + clr(citem, d_x)
    + epsilon_(m,x) \
    &#h(1.1em) + clr(cannot, underbrace(b_(a_(m,x)), "bias"))
    - clr(cannot, underbrace(beta_"strict" t_x, "strictness"))
    + clr(cannot, underbrace(eta_(m,x), "inconsistency")), \
  clr(cannot, eta_(m,x)) &~
    clr(cannot, cal(N)(
      0,
      (sigma_"annot" + beta_"incons" t_x)^2
    )).
$<eq:annotator>

*Noisy automated metrics.*
Automated evaluation metrics are often used as inexpensive but noisy proxies for stronger signals like human judgments @rei2020comet.
To simulate this noise, we perturb the clean score $v^*_(m,x)$ with adjustable Gaussian error:
$
  v^"metric"_(m,x)
  = v^*_(m,x)
  + clr(cmetric, underbrace(
    cal(N)(0, sigma_"metric"^2),
    "metric noise"
  )).
$<eq:metric>
This condition allows us to assess the robustness of methods that rely on inexpensive proxy scores to select items or predict benchmark scores.

*Evaluation scenarios.*
We vary one factor of our sampler at a time (number of models, number of tasks, item and model heteroscedasticity, annotator drift, and automated metric noise), and attach a synthetic prompt embedding to each item for methods that cluster item representations (@sec:scenarios_all).
Real benchmarks where several of these factors co-occur are analyzed in @sec:real_benchmarks.
The combined generative process is summarized in @fig:synth_data_gen (@sec:scenarios_all), with exact scenario parameters and budget protocol in @tab:scenarios.




= Experiments
<sec:experiments>

// Vilém: I think this subsection shouldn't be mixed up with the section above
We test all #n_methods methods on the #n_scenarios _EfficientEvalBench_ scenarios (@tab:scenarios).
Alongside the base scenario, these vary the number of candidate models ($4, 64, 256$), the number of benchmark subtasks ($K = 2, 4, 8, 16$), and three severity levels each for item heteroscedasticity, model heteroscedasticity, automated metric noise, annotator strictness drift, annotator inconsistency, and annotator replacement.
We run budgets from 10% to 50% (in steps of 10%) of all $|cal(M)| |cal(X)|$ pairs over five seeds.
During evaluation, each method observes the scenario's generated scores (such as drift-corrupted annotations $tilde(v)_(m,x)$), whereas its final predictions are always evaluated against the uncorrupted ground-truth scores $v^*_(m,x)$.

== Aggregate results

@fig:dist_global summarizes all methods averaged over budgets and _EfficientEvalBench_ scenarios.
Most methods surpass uniform random sampling on model ranking and item-level score prediction, especially when weighting the top of the leaderboard.
Estimating overall model-level benchmark scores is harder: more than half of the methods perform worse than uniform random sampling.

Different objectives require different methods and there is no clear winner.
Ranking all #n_methods methods from best to worst on each objective (averaged over scenarios and budgets), @tab:results_meta_meta reports the pairwise Spearman rank correlation between these method orderings.
Global and top-weighted ranking align closely ($0.74$), whereas item-level prediction correlates weakly negatively with global ranking ($-0.22$), indicating that methods strong at item prediction rarely excel at model ranking.

#let objectives = (
  ("corr_tau", [Ranking Global], [Ranking\ Global]),
  ("corr_wtau", [Ranking Weighted], [Ranking\ Weighted]),
  ("mae_model", [MAE Model], [MAE \ Model]),
  ("mae_item", [MAE Item], [MAE\ Item]),
)
#let cell_colored_spearman = x => {
  let s = round(x)
  let body = if s.starts-with(sym.minus) or s.starts-with("-") { s } else { [#hide(sym.minus)#s] }
  cell(calc.round(x, digits: 2), -0.25, 0.00, 0.80, body: body)
}

#figure(
  {
    show table.cell: set text(size: 8.5pt)
    set par(leading: 0.25em)
    table(
      columns: (1fr,) + (38pt,) * 4,
      rows: (20pt,) + (13.8pt,) * 4,
      inset: (x: 3pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 4,
      toprule(),
      strong[Objective], ..objectives.map(o => strong(o.at(2))),
      midrule(),
      ..objectives.map(a => (
        a.at(1),
        ..objectives.map(b => cell_colored_spearman(data_meta.spearman.at(a.at(0)).at(b.at(0)))),
      )).flatten(),
      bottomrule(),
    )
  },
  placement: top,
  caption: [Pairwise Spearman rank correlation between the #n_methods methods' performance rankings across the four objectives (higher means the same methods rank best on both objectives).],
)
<tab:results_meta_meta>

Across all scenarios (@tab:res_tau to @tab:res_bench_mae), only #n_beat_all of the #n_methods methods outperform uniform random sampling on all four objectives.
Improvements in ranking do not guarantee accurate score estimates, and the best method depends on the evaluation scenario.

== Item-parametric methods fail with few models

// #figure(
//   image("assets/02-dist_models.svg"),
//   placement: top,
//   caption: [Model MAE #sym.arrow.b with growing number of evaluated models.],
// )
// <fig:model_count>

Educational testing fits item parameters across hundreds of test-takers @lord2012applications, whereas AI benchmarks often compare only a few models.
When evaluating $|cal(M)| = 4$ models on $|cal(X)| = 500$ items at a $10%$ budget, each model is scored on $50$ items, which is enough to estimate its average score accurately.
By contrast, each item is scored on at most $4$ models.
To test how model pool size affects each method family, we vary the number of evaluated models $|cal(M)| in {4, 16, 64, 256}$ (@sec:bench, @tab:abl_model_count).

_IRT & Adaptive Testing_ fits a separate parameter vector $hat(psi)_x$ (e.g. difficulty and discrimination) for each item directly from the scores observed on that item, without using prompt embeddings to share information across items.
With only four models, at most four observations determine each item curve, producing noisy estimates that misguide adaptive selection and bias score predictions.
Model MAE reaches $0.09$ at $|cal(M)| = 4$ and $0.08$ at $|cal(M)| = 16$, compared with $0.03$ for uniform random sampling.
Once the pool grows to $|cal(M)| = 256$ models, each item has enough observations for reliable item curves and Model MAE drops to $0.03$.
Pre-fitting item parameters on historical model runs achieves the same recovery when evaluating only four target models (@tab:abl_hist_pool).
Families that avoid per-item response curves remain stable even at $|cal(M)| = 4$, including _Proxy Regression_ ($0.01$ MAE), _Reweighted Coresets_ ($0.03$), and _Bandits & Arenas_ ($0.05$).
In particular, _Reweighted Coresets_ and _Proxy Regression_ group or weight items across all $500$ prompts using upfront item embeddings or proxy scores rather than fitting separate parameters per item.

#figure(
  {
    show table.cell: set text(size: 8.5pt)
    let model_scens = (("4", "4 models"), ("16", "base"), ("64", "64 models"), ("256", "256 models"))
    table(
      columns: (1fr,) + (32pt,) * 4,
      rows: (13.5pt, 13.5pt) + (13.8pt,) * 6,
      inset: (x: 3pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 4,
      toprule(),
      table.cell(rowspan: 2, align: left + horizon, strong[Method family]),
      table.cell(colspan: 4, strong[Evaluated models $|cal(M)|$]),
      ..model_scens.map(s => strong(s.at(0))),
      midrule(),
      ..(
        "IRT & Adaptive Testing",
        "Proxy Regression",
        "Reweighted Coresets",
        "Bandits & Arenas",
        "Heuristic Filtering",
        "Random (uniform)",
      ).map(fam => (
        fam,
        ..model_scens.map(s => {
          let r = data_fam.family_scenarios.at(fam).at(s.at(1))
          cell_colored_model_mae(r.mae_model)
        }),
      )).flatten(),
      bottomrule(),
    )
  },
  placement: top,
  caption: [
    Model MAE #sym.arrow.b as the number of evaluated models $|cal(M)|$ grows (@sec:bench).
    _IRT & Adaptive Testing_ fails with few models because each item has too few observations, whereas families that avoid per-item response curves work even at $|cal(M)| = 4$.
  ],
)
<tab:abl_model_count>



== Heteroscedasticity breaks different objectives

// #figure(
//   image("assets/02-dist_item_hetero.svg", width: 100%)+v(-12pt)+
//   image("assets/02-dist_model_hetero.svg", width: 100%),
//   placement: top,
//   caption: [Model MAE #sym.arrow.b with increasing item-dependent noise (top) and Weighted $tau$ #sym.arrow.t with increasing model-dependent noise (bottom).],
// )
// <fig:heterosc>

Equation @eq:base_scenario assumes uniform noise across all items and models.
Relaxing this assumption in Equation @eq:hetero shows that uneven item noise and uneven model noise break two different evaluation goals (@tab:hetero_families).

*Item heteroscedasticity* harms model score estimation (@tab:hetero_families, left).
In real benchmarks, harder or ambiguous prompts produce noisier scores across models @gema-etal-2025-done.
_Heuristic Filtering_ methods select items where models disagree most, mistaking noisy hard items for informative ones.
Averaging this disproportionately hard subset without reweighting biases predicted model scores downward, doubling Model MAE from $0.12$ to $0.24$.
_Reweighted Coresets_ weight each selected item by the size of its cluster or stratum, keeping Model MAE at $0.03$.

*Model heteroscedasticity* instead harms top-weighted model ranking (@tab:hetero_families, right).
When stronger models have more variable scores, a few noisy evaluations can swap closely matched contenders, lowering uniform random sampling from $0.84$ to $0.75$ weighted $tau$.
Methods that assume a single shared noise scale across models degrade most: _IRT & Adaptive Testing_ drops from $0.80$ to $0.63$, and _Bandits & Arenas_ drops from $0.84$ to $0.74$.
_Reweighted Coresets_ ($0.79$) and _Proxy Regression_ ($0.93$) stay ahead of random sampling because cluster reweighting and full-benchmark proxy features stabilize model averages.
For _Proxy Regression_, this advantage depends on having an accurate automated metric, which we test next.

// #paragraph[Model heteroscedasticity] instead breaks ranking estimation.
// Zero-mean model noise leaves sample averages unbiased, so Model MAE barely changes.
// However, latent-ability and pairwise arena rankers infer ordering from standardized differences; for instance, pairwise win rates follow $P(v_(m,x) > v_(m',x)) = Phi((theta_m - theta_(m')) / sqrt(sigma_m^2 + sigma_(m')^2))$.
// When stronger models have larger score variance $sigma_m^2$, the denominator grows with $theta_m$ and pulls win rates and bounded $[0, 1]$ scores toward $0.5$.
// Methods assuming a single shared noise scale across models (IRT/CAT and pairwise arenas) therefore underestimate noisy top models and misrank the top of the leaderboard (@tab:hetero_families).

// #changed[
// #paragraph[Item heteroscedasticity] breaks unweighted score estimation.
// When a policy samples items $S$ with non-uniform inclusion weights $p_x$ and estimates a model's score by an unweighted mean $hat(mu)_m = 1 / (|S|) sum_(x in S) v_(m,x)$, its expected bias is proportional to the covariance between selection propensity and item easiness $d_x$:
// $
// EE[hat(mu)_m] - mu_m prop "Cov"(p_x, EE[v_(m,x)]).
// $
// Because clipped scores remain monotone in item easiness $d_x$, this covariance has the same sign as $"Cov"(p_x, d_x)$; clipping only shrinks the bias for models near the bounds. When harder items ($d_x < 0$) carry more noise, spread and diversity heuristics mistake that noise for informativeness and oversample hard items ($"Cov"(p_x, d_x) < 0$), biasing unweighted score averages downward while leaving model order intact (@tab:hetero_families).
// Reweighted coresets (such as #box[_Scales++_] and _Neyman Allocation_) weight each selected item inversely to its cluster or stratum propensity, canceling $p_x$ and remaining unbiased.

// #paragraph[Model heteroscedasticity] instead breaks ranking estimation.
// Zero-mean model noise leaves sample averages unbiased, so Model MAE barely changes.
// However, latent-ability and pairwise arena rankers infer ordering from standardized differences; for instance, pairwise win rates follow $P(v_(m,x) > v_(m',x)) = Phi((theta_m - theta_(m')) / sqrt(sigma_m^2 + sigma_(m')^2))$.
// When stronger models have larger score variance $sigma_m^2$, the denominator grows with $theta_m$ and pulls win rates and bounded $[0, 1]$ scores toward $0.5$.
// Methods assuming a single shared noise scale across models (IRT/CAT and pairwise arenas) therefore underestimate noisy top models and misrank the top of the leaderboard (@tab:hetero_families).

#figure(
  {
    show table.cell: set text(size: 8.5pt)
    table(
      columns: (1fr,) + (32pt,) * 4,
      rows: (13.5pt, 13.5pt) + (13.8pt,) * 6,
      inset: (x: 2pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 4,
      toprule(),
      table.cell(rowspan: 2, align: left + horizon, strong[Method family]),
      table.cell(colspan: 2, strong[Model MAE #sym.arrow.b]),
      table.cell(colspan: 2, strong[Weighted $tau$ #sym.arrow.t]),
      strong[Base], strong[ItemH.], strong[Base], strong[ModelH.],
      midrule(),
      ..(
        "Heuristic Filtering",
        "Reweighted Coresets",
        "IRT & Adaptive Testing",
        "Bandits & Arenas",
        "Proxy Regression",
        "Random (uniform)",
      ).map(fam => {
        let d = data_fam.family_scenarios.at(fam)
        (
          fam,
          cell_colored_model_mae(d.at("base").mae_model),
          cell_colored_model_mae(d.at("Item heteroscedasticity 2").mae_model),
          cell_colored_wtau(d.at("base").corr_wtau),
          cell_colored_wtau(d.at("Model heteroscedasticity 2").corr_wtau),
        )
      }).flatten(),
      bottomrule(),
    )
  },
  placement: top,
  caption: [Heteroscedasticity breaks different families depending on the objective. Item heteroscedasticity (_ItemH._) biases unweighted _Heuristic Filtering_ on Model MAE while _Reweighted Coresets_ remain unbiased. Model heteroscedasticity (_ModelH._) degrades top-weighted ranking for _IRT & Adaptive_ and _Bandits & Arenas_.],
)
<tab:hetero_families>
//]

== Faulty automated metrics break uncorrected proxy methods

// #figure(
//   image("assets/02-dist_metric_noise.svg"),
//   placement: top,
//   caption: [Weighted $tau$ #sym.arrow.t with increasingly noisy automated metric.],
// )
// <fig:metric_noise>

Many methods use an automated metric as a cheap proxy in their policy or estimator.
But in practice, such proxies, like COMET @rei2020comet or LLM-as-a-judge @zheng2023judging, are imperfect.
We test metric degradation by increasing the Gaussian proxy noise $sigma_"metric"$ in Equation @eq:metric.

How a method responds depends on how its estimator uses the noisy proxy $v^"metric"_(m,x)$ (@tab:metric_noise).
Uncorrected proxy regression predicts benchmark scores directly from $v^"metric"_(m,x)$, achieving $0.01$ Model MAE when the proxy is accurate ($r = 1.00$) yet degrading to between $0.04$ and $0.05$ once $sigma_"metric" >= 0.5$ ($r <= 0.68$), worse than random sampling ($0.03$).
Debiased estimators instead use $v^"metric"_(m,x)$ only as an initial prediction and subtract its average error on a uniform evaluation sample.
As metric correlation drops, their learned weight on the proxy shrinks toward zero and Model MAE stays at $0.03$ across all noise levels.
Unweighted methods that use the proxy only to select items improve from $0.12$ to $0.06$ MAE as proxy noise washes out their selection bias toward uniform sampling.

#figure(
  {
    show table.cell: set text(size: 8.5pt)
    set par(leading: 0.25em)
    table(
      columns: (1fr,) + (32pt,) * 4,
      rows: (20pt,) + (13.8pt,) * 6,
      inset: (x: 3pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 4,
      toprule(),
      strong[Proxy role], strong[Base], strong[$sigma_"metric"$\ = 0.5], strong[$sigma_"metric"$\ = 1.0], strong[$sigma_"metric"$\ = 2.0],
      midrule(),
      [$r$ (metric, human)],
      ..("base", "Metric noise 0.5", "Metric noise 1.0", "Metric noise 2.0").map(sc => round(data_fam.metric_correlation.at(sc).r)),
      midrule(),
      ..(
        ("Uncorrected proxy regression", [Uncorrected regression]),
        ("Debiased / reweighted proxy", [Debiased / reweighted]),
        ("Proxy selection only (unweighted)", [Selection only]),
        ("No proxy metric", [No proxy used]),
        ("Random (uniform)", [Random (uniform)]),
      ).map(role => (
        role.at(1),
        ..("base", "Metric noise 0.5", "Metric noise 1.0", "Metric noise 2.0").map(sc =>
          cell_colored_model_mae(data_fam.proxy_role_scenarios.at(role.at(0)).at(sc).mae_model)
        ),
      )).flatten(),
      bottomrule(),
    )
  },
  placement: top,
  caption: [Model MAE #sym.arrow.b across increasing metric noise ($sigma_"metric"$). Uncorrected proxy regression excels with a clean proxy ($r approx 1$) but falls behind random sampling under metric noise, whereas debiased/reweighted estimators never fall behind random sampling.],
)
<tab:metric_noise>

== Annotator drift is a data-collection problem
#mrinmaya[Rethink the title; say something about the evaluation result?]

// #figure(
//   image("assets/02-dist_annot_strict.svg")+v(-12pt)+
//   image("assets/02-dist_annot_inconsistency.svg")+v(-12pt)+
//   image("assets/02-dist_annot_replacement.svg"),
//   placement: top,
//   caption: [Model MAE #sym.arrow.b with increasingly strict, inconsistent, and replaced annotators (top to bottom).],
// )
// <fig:annot_drift>

Many efficient evaluation methods assume that human annotations come from a stationary distribution, yet annotator behavior shifts over long sessions @kiritchenko-mohammad-2017-best @abercrombie-etal-2023-temporal, e.g. due to priming effects @vriezen1995priming.
We simulate three realistic forms of drift via Equation @eq:annotator: annotators becoming stricter over time, becoming less consistent over time, or being replaced by uncalibrated annotators.

All three forms of annotator drift degrade every method family (@tab:annot_families).
None of our tested estimators $delta$ use annotator identity or annotation time as covariates, so if different models are evaluated at different time points or with different annotators, a drift in annotators can be mistaken for a difference in model abilities.
Such temporal or annotator data may not be released @prabhakaran-etal-2021-releasing, making them particularly vulnerable to this problem and hard to fix post-hoc.
Thus, annotator drift is best mitigated _during_ data collection: randomizing evaluation order protects model rankings @van-der-lee-etal-2019-best, while anchor items calibrate model scores @engelhard1996evaluating.

#figure(
  {
    show table.cell: set text(size: 8.0pt)
    table(
      columns: (1fr, 30.5pt, 30.5pt, 24.5pt, 27pt, 24.5pt),
      rows: (13.5pt, 13.5pt) + (13.8pt,) * 6,
      inset: (x: 1.5pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 5,
      toprule(),
      table.cell(rowspan: 2, align: left + horizon, strong[Method family]),
      table.cell(colspan: 2, strong[Model MAE #sym.arrow.b]),
      table.cell(colspan: 3, strong[Kendall $tau$ #sym.arrow.t]),
      strong[Base], strong[Strict.], strong[Base], strong[Incons.], strong[Repl.],
      midrule(),
      ..(
        "Proxy Regression",
        "Reweighted Coresets",
        "IRT & Adaptive Testing",
        "Bandits & Arenas",
        "Heuristic Filtering",
        "Random (uniform)",
      ).map(fam => {
        let d = data_fam.family_scenarios.at(fam)
        (
          fam,
          cell_colored_model_mae(d.at("base").mae_model),
          cell_colored_model_mae(d.at("Annotator strict 2").mae_model),
          cell_colored_tau(d.at("base").corr_tau),
          cell_colored_tau(d.at("Annotator inconsistency 2").corr_tau),
          cell_colored_tau(d.at("Annotator replacement 2").corr_tau),
        )
      }).flatten(),
      bottomrule(),
    )
  },
  placement: top,
  caption: [
    Annotator drift degrades every method family (per-method results in @tab:res_tau to @tab:res_bench_mae).
    Growing strictness (_Strict._) biases Model MAE across all families, while growing inconsistency (_Incons._) and uncalibrated replacement (_Repl._) lower global ranking.
  ],
)
<tab:annot_families>

// Growing strictness introduces a downward trend over annotation time, biasing Model MAE across all human-calibrated families (@tab:res_bench_mae); the only methods partially insulated are uncorrected proxy regressors, purely because automated metrics do not suffer human session fatigue.
// Growing inconsistency and uncalibrated annotator turnover inflate per-judgment variance and cross-model annotator mismatch, degrading both item-level accuracy and model ranking across all families (@tab:res_tau).

// Because no efficient evaluation method models temporal annotator state or annotator identity, sampling policies cannot fix drift after the fact.
// Drift must instead be mitigated during data collection: randomizing the order of models and items across time, routing shared anchor items across annotators for calibration, and avoiding sequential evaluation of one model after another.

== Multi-task breaks unidimensional methods

// #figure(
//   image("assets/02-dist_multitask.svg"),
//   placement: top,
//   caption: [Model MAE #sym.arrow.b with growing number of tasks $K$; $K = 1$ is the single-task base scenario.],
// )
// <fig:multitask>

Modern benchmarks bundle diverse tasks under one headline score, violating the assumption that a single ability governs every item @srivastava2023beyond.
We study this by increasing the number of tasks $K$ in Equation @eq:multitask while holding total score variance and true model averages fixed.

Global ranking degrades across single-ability methods as $K$ grows (@tab:multitask_families).
Unidimensional _IRT & Adaptive Testing_ assumes a single latent ability and misranks task-specialist models immediately at $K = 2$, dropping from $0.80$ to $0.61$ Kendall's $tau$.
_Heuristic Filtering_ drops similarly from $0.84$ to $0.64$ because its policy concentrates items in whichever task shows the widest cross-model spread.
Multi-dimensional factor models (_Cost-Efficient Estimation_, _IQ Test for LLMs_) hold up at $K = 2$ ($0.78$) yet fall behind random sampling once $K$ exceeds their fitted rank ($0.62$ versus $0.70$ at $K = 16$).
_Reweighted Coresets_ ($0.77$ to $0.81$) and _Proxy Regression_ ($0.92$ to $0.94$) remain reliable across all $K$ by weighting item clusters or proxy features across every task.

#figure(
  {
    show table.cell: set text(size: 8.2pt)
    let mt_scens = (
      ("1", "base"),
      ("2", "Multitask 2"),
      ("4", "Multitask 4"),
      ("8", "Multitask 8"),
      ("16", "Multitask 16"),
    )
    table(
      columns: (1fr,) + (25pt,) * 5,
      rows: (13.5pt, 13.5pt) + (13.8pt,) * 7,
      inset: (x: 2pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 5,
      toprule(),
      table.cell(rowspan: 2, align: left + horizon, strong[Method group]),
      table.cell(colspan: 5, strong[Tasks $K$ (Kendall $tau$ #sym.arrow.t)]),
      ..mt_scens.map(s => strong(s.at(0))),
      midrule(),
      ..(
        ("IRT 1D", [IRT & CAT (1D)]),
        ("IRT Multi-D", [IRT & Factor (Multi-D)]),
        ("Heuristic Filtering", [Heuristic Filtering]),
        ("Bandits & Arenas", [Bandits & Arenas]),
        ("Reweighted Coresets", [Reweighted Coresets]),
        ("Proxy Regression", [Proxy Regression]),
        ("Random (uniform)", [Random (uniform)]),
      ).map(row => {
        let d = data_fam.family_scenarios.at(row.at(0))
        (
          row.at(1),
          ..mt_scens.map(s => cell_colored_tau(d.at(s.at(1)).corr_tau)),
        )
      }).flatten(),
      bottomrule(),
    )
  },
  placement: top,
  caption: [Global ranking (Kendall $tau$ #sym.arrow.t) as the number of tasks $K$ grows. Unidimensional IRT/CAT and heuristic filters break immediately at $K = 2$, multi-dimensional factor models degrade once $K >= 4$ exceeds their fitted rank, and reweighted coresets and proxy regression stay ahead of random sampling.],
)
<tab:multitask_families>

#{
  let short_fam(f) = {
    if f == "IRT & Adaptive Testing" [IRT & Adaptive] else [#f]
  }
  let signed_num(x) = {
    let v = float(x)
    let s = round(calc.abs(v), digits: 2)
    if v > 0.0001 [+#s] else if v < -0.0001 [#sym.minus#s] else [#hide[+]#s]
  }
  let lvl_fill(lvl) = {
    if lvl == "bad" { COL_BAD_CELL }
    else if lvl == "warn" { COL_WARN_CELL }
    else if lvl == "good" { COL_GOOD_CELL }
    else { COL_NEUTRAL_CELL }
  }
  let dcell(lvl, body) = table.cell(fill: lvl_fill(lvl), inset: (x: 1.5pt, y: 0pt), body)

  let render_row(lbl, r) = {
    let m_lvl = if r.n_models <= 8 { "bad" } else if r.n_models <= 20 { "warn" } else { "good" }
    let gi_abs = calc.abs(r.gamma_item)
    let gi_lvl = if gi_abs >= 0.55 { "bad" } else if gi_abs >= 0.22 { "warn" } else { "good" }
    let gm_lvl = if r.gamma_model >= 0.40 { "bad" } else if calc.abs(r.gamma_model) >= 0.22 { "warn" } else { "good" }
    let md_lvl = if r.multidim_pct >= 30.0 { "bad" } else if r.multidim_pct >= 15.0 { "warn" } else { "good" }

    let pr_lvl = if not r.has_proxy { "neutral" } else if r.metric_r <= 0.40 { "bad" } else if r.metric_r < 0.70 { "warn" } else { "good" }
    let pr_txt = if r.has_proxy { round(r.metric_r, digits: 2) } else [#sym.dash.en]

    let dr_abs = calc.abs(r.delta_strict)
    let dr_lvl = if not r.has_drift { "neutral" } else if dr_abs >= 0.15 { "bad" } else if dr_abs >= 0.045 { "warn" } else { "good" }
    let dr_txt = if r.has_drift { signed_num(r.delta_strict) } else [#sym.dash.en]

    let matched = r.predicted_family == r.best_family_top3
    let act_lvl = if matched { "good" } else { "warn" }

    (
      emph(lbl),
      dcell(m_lvl)[#r.n_models],
      [#r.n_items],
      dcell(gi_lvl, signed_num(r.gamma_item)),
      dcell(gm_lvl, signed_num(r.gamma_model)),
      dcell(md_lvl)[#round(r.multidim_pct, digits: 0)%],
      dcell(pr_lvl, pr_txt),
      dcell(dr_lvl, dr_txt),
      short_fam(r.predicted_family),
      dcell(act_lvl, short_fam(r.best_family_top3)),
    )
  }

  figure(
    scope: "parent",
    placement: top,
    caption: [
      Diagnostic properties and best method family across synthetic scenarios (top) and #data_real.suite_order.len() real suites (bottom).
      Shading runs from green (favorable) to red (@tab:susceptibility violated), and _Actual best_ is green when matching _Predicted_.
    ],
    {
      show table.cell: set text(size: 7.3pt)
      set par(leading: 0.2em)
      let total_rows = data_real.synth_rows.len() + data_real.suite_order.len()
      table(
        columns: (1fr, 26pt, 30pt, 35pt, 35pt, 32pt, 32pt, 34pt, 86pt, 86pt),
        rows: (17.5pt,) + (10pt,) * total_rows,
        align: (left + horizon,) + (center + horizon,) * 9,
        column-gutter: -1pt,
        inset: (x: 1.5pt, y: 1.5pt),
        toprule(),
        strong[Scenario / Benchmark],
        strong[$|cal(M)|$],
        strong[$|cal(X)|$],
        strong[Item\ hetero.],
        strong[Model\ hetero.],
        strong[Multi-\ dim.],
        strong[Proxy\ $r$],
        strong[Annot.\ drift],
        strong[Predicted\ best],
        strong[Actual\ best],
        midrule(),
        ..data_real.synth_rows.map(r => render_row(r.label, r)).flatten(),
        midrule(),
        ..data_real.suite_order.map(sk => render_row(sk, data_real.suites.at(sk))).flatten(),
        bottomrule(),
      )
    }
  )
} <tab:real_benchmarks>

== Stochasticity and statistical significance
#mrinmaya[change title to the eval message being given]

To test run-to-run reliability, we evaluate every method across #data_stoch.n_seeds random seeds on the base scenario and run paired Wilcoxon signed-rank tests against uniform random sampling (@sec:stochasticity, @tab:stochasticity).
Even in this favorable setting, only #n_beat_base_sig of the #n_methods methods significantly outperform random sampling on all four objectives jointly, while over half are significantly worse on Model MAE.
_Reweighted Coresets_ and _Proxy Regression_ exhibit tight seed-to-seed variance, whereas _Bandits & Arenas_ and uncalibrated adaptive methods vary widely across runs.

= Which Efficient Evaluation Method to Use?
<sec:which_to_use>

@tab:susceptibility (page 2) summarizes which method families break under each evaluation constraint.
Because every failure traces back to a verifiable modeling assumption, practitioners can choose a method by checking their setting against three evaluation objectives before committing their budget:

- *Item-level score prediction:* With a large model pool or historical training set, use trained adaptive testing (_Cost-Efficient Estimation_, _Fluid Benchmarking_).
  With only a few models, avoid trained methods and use matrix completion (_CollabEval_) or feature-based prediction (_100 Instances_ with a reliable proxy).
- *Model-level benchmark score:* When a proxy metric correlates reliably with human scores on a pilot sample, use proxy regression (_SparseEval_, _mRMR_, _Optimal Eval Efficiency_).
  Otherwise, avoid unweighted filtering and use reweighted coresets (_Misses the Mark_, _Scales++_) or uniform random sampling.
- *Model ranking:* When candidate models have comparable output variance, use proxy-guided selectors (_mRMR_, _Metric Consistency_) or multi-armed bandits (_UCB_) without a proxy.
  When top models have higher score variance, avoid pairwise arenas and single-noise CAT models in favor of reweighted coresets (_Anchor Points_, _Misses the Mark_) or uniform random sampling.

== Validation on real benchmarks
<sec:real_benchmarks>

To test whether these single-factor findings hold when complications co-occur, we profile #data_real.n_matrices_total score matrices across #n_suites real evaluation suites (@tab:real_benchmarks), spanning human judgments and automated benchmarks (references and diagnostic estimators in @sec:real_benchmarks_details).
For each suite, we estimate item and model heteroscedasticity ($hat(gamma)_"item"$, $hat(gamma)_"model"$), multi-dimensionality (predictable score variance beyond rank one), proxy correlation $r$, and within-session strictness drift $hat(beta)_"strict"$.
We compute these on full matrices here for validation, whereas practitioners can check them from benchmark metadata or a small pilot.
Real suites often violate several assumptions at once, such as small model pools paired with strong item heteroscedasticity and multi-dimensionality.
Under the same 10% to 50% budget protocol, ranking families by the mean rank of their top three methods across objectives, our recommendation above matches the actual best family on #n_matched of #n_suites suites.

= Conclusion

Practitioners have been slow to adopt efficient evaluation over exhaustive evaluation or random sampling, and our results across four objectives show that this caution is warranted.
Most methods outperform random sampling by only a slim margin in favorable settings and fall behind it once an assumption about the model pool, task structure, noise distribution, proxy metric, or annotation process fails.
Efficient evaluation is therefore not yet a drop-in replacement for full benchmarks: practitioners must match the policy and estimator to checkable assumptions, and method developers should stress-test new methods across objectives and failure regimes.
Future work can extend our diagnostic profiling (@sec:real_benchmarks) with live leaderboard interventions and estimators that account for annotator drift or fall back to debiased sampling.

#heading(numbering: none)[AI Disclosure Statement]

AI agents re-implemented efficient evaluation methods using the original authors' code when available.
@sec:reimplementation describes the verification procedure.

#heading(numbering: none)[Impact Statement]

This paper presents work whose goal is to advance the field of machine
learning. There are many potential societal consequences of our work, none
which we feel must be specifically highlighted here.

#bibliography(("bibliography.bib", "assets/papers.bib"))

#show: appendix


#figure(
  scope: "parent",
  placement: top,
  caption: [
    Generative process for synthetic _EfficientEvalBench_ scores of model $m$ on item $x$ (all observed and clean scores are clipped to $[0, 1]$, and heteroscedasticity multipliers are normalized to unit mean).
  ]+v(10pt),
  block(width: 100%, inset: (y: 8pt))[
    #set math.equation(numbering: none)
    #set text(size: 8.8pt)
    $
      tilde(v)_(m,x)
      &= clr(cmodel, overbrace(theta_m + sqrt(1 - 1 / K) thin alpha_(m, g_x), lbl("model & task ability")))
      + clr(citem, underbrace(sqrt(1 / K) thin d_x, lbl("item easiness")))
      + cal(N)(
        0,
        sigma_0^2
        dot clr(cmodel, overbrace(c_m^2 e^(2 gamma_"model" z_m), lbl("model hetero.")))
        dot clr(citem, underbrace(c_x^2 e^(-2 gamma_"item" d_x), lbl("item hetero.")))
      )
      + clr(cannot, overbrace(b_(a_(m,x)) - beta_"strict" t_x, lbl("annotator bias & strictness")))
      + clr(cannot, underbrace(cal(N)(0, (sigma_"annot" + beta_"incons" t_x)^2), lbl("annotator inconsistency")))
      \
      #v(6pt)
      v^"metric"_(m,x)
      &= v_(m,x)^*
      + clr(cmetric, overbrace(cal(N)(0, sigma_"metric"^2), lbl("automated metric noise")))
    $
  ],
) <fig:synth_data_gen>

// stress-test scenarios, with the unperturbed Homosc. setup as baseline
#let columns = (
  ([Base], "base"),
  ([4\ models], "4 models"),
  // ([64\ models], "64 models"),
  ([256\ models], "256 models"),
  ([Multi-\ task], "Multitask 8"),
  ([Item\ hetero.], "Item heteroscedasticity 2"),
  ([Model\ hetero.], "Model heteroscedasticity 2"),
  ([Metric\ noise], "Metric noise 1.0"),
  ([Annot.\ strict], "Annotator strict 2"),
  ([Annot.\ incons.], "Annotator inconsistency 2"),
  ([Annot.\ repl.], "Annotator replacement 2"),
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

= The "_EfficientEvalBench_" Scenarios
<sec:scenarios_all>

The base scenario has 16 models ($theta_m tilde "clip"(cal(N)(0.70, 0.25^2), 0, 1)$), 500 items ($d_x tilde cal(N)(0, 1)$), continuous scores clipped to $[0, 1]$, homoscedastic noise with standard deviation $sigma_0 = 1 / (|cal(M)|) sum_(m in cal(M)) theta_m$, an automated metric with noise $sigma_"metric"$ = 0.05, and no annotator effects.
Because raw sums outside $[0, 1]$ are clipped to the boundary, about $70%$ of base-scenario scores equal $0$ or $1$ and $30%$ take intermediate values, resembling benchmarks that mix binary pass/fail items with partial credit.
Each item also receives a 64-dimensional unit vector built from eight random item features: one reflects item easiness $d_x$ and seven are random noise (grouped by subtask when $K > 1$), without using any model scores.
Each other scenario changes one factor of the base scenario (@tab:scenarios).
Each scenario is generated with 5 data seeds, each method is run with budgets of 10%, 20%, 30%, 40%, and 50% of all item+model pairs (starting at 10% to avoid degenerate subsets on smaller benchmarks), and reported numbers average over budgets and data seeds.
Weighting the seven scenario groups equally instead of averaging uniformly across all #n_scenarios scenarios changes the share of methods behind random sampling in @fig:dist_global by at most 2% on every objective.
The public leaderboard website also supports inspecting results separately at each evaluation budget. #TODO[website: support browsing individual evaluation budgets]

#box[#figure(
  table(
    columns: (auto, 1fr),
    align: left,
    toprule(),
    strong[Scenarios], strong[Change from the base scenario],
    midrule(),
    [4, 64, 256 models], [Number of models (base has 16).],
    [Multitask 2, 4, 8, 16], [Items split across $K$ tasks with variance-preserving shared easiness $sqrt(1 / K) thin d_x$ and zero-centered per-model task specialization $sqrt(1 - 1 / K) thin alpha_(m, g_x)$, $alpha_(m,k) tilde cal(N)(0, 1)$; task identity is encoded in the item embeddings.],
    [Item hetero. 1, 2, 3], [Noise standard deviation multiplied by unit-mean normalized $e^(-gamma_"item" d_x)$ with $gamma_"item"$ = 1, 2, 4, so harder items are noisier.],
    [Model hetero. 1, 2, 3], [Noise standard deviation multiplied by unit-mean normalized $e^(gamma_"model" z_m)$ with $gamma_"model"$ = 1, 2, 4, where $z_m$ is standardized ability, so better models are noisier.],
    [Metric noise 0.5, 1.0, 2.0], [Noise of the automated metric $sigma_"metric"$ = 0.5, 1, 2.],
    [Annot. strict 1, 2, 3], [Annotators get stricter over time, $beta_"strict"$ = 0.25, 0.5, 1.],
    [Annot. incons. 1, 2, 3], [Annotators get less consistent over time, $beta_"incons"$ = 0.5, 1, 2.],
    [Annot. repl. 1, 2, 3], [Pool of 5 initially calibrated annotators; at each item an annotator is replaced with probability 0.005, 0.02, 0.10 by an uncalibrated annotator with bias $b tilde cal(N)(0, 0.25^2)$ and noise $sigma_"annot" tilde U(0.10, 0.40)$, drawn per item+model pair.],
    bottomrule(),
  ),
  placement: auto,
  caption: [All _EfficientEvalBench_ scenarios. In the annotator scenarios, 5 annotators with noise $sigma_"annot"$ = 0.05 and no bias annotate items in dataset order unless stated otherwise.],
)
<tab:scenarios>]

To verify that item-parameter failure at $|cal(M)| = 4$ stems from scarce observations per item rather than which models are evaluated, @tab:abl_hist_pool holds four target models fixed and grows a historical training pool $|cal(M)_"train"| in {4, 16, 64, 256}$ from the same distribution to fit item parameters, clusters, or regressors.
Under the metric-noise scenarios, a debiased proxy estimator on a uniform sample $S subset.eq cal(X)$ takes the form $hat(mu)_m = beta overline(v)^"metric"_(m, cal(X)) + 1 / (|S|) sum_(x in S) (v_(m,x) - beta v^"metric"_(m,x))$, where $overline(v)^"metric"_(m, cal(X))$ is model $m$'s mean proxy score across $cal(X)$.
At optimal weight $beta$, this estimator has zero bias and variance $approx (1 - r^2) sigma_v^2 / (|S|)$ for proxy-score correlation $r$ and item-score variance $sigma_v^2$.

#figure(
  placement: none,
  caption: [
    Model MAE #sym.arrow.b on four fixed target models as the historical training pool $|cal(M)_"train"|$ grows.
    _IRT & Adaptive Testing_ fails when fitted only on the four target models, yet recovers once item parameters are pre-fitted on historical model runs.
  ],
  {
    show table.cell: set text(size: 8.5pt)
    table(
      columns: (150pt,) + (40pt,) * 4,
      rows: (13.5pt, 13.5pt) + (13.8pt,) * 6,
      inset: (x: 4pt, y: 0pt),
      align: (left + horizon,) + (center + horizon,) * 4,
      toprule(),
      table.cell(rowspan: 2, align: left + horizon, strong[Method family]),
      table.cell(colspan: 4, strong[Training pool $|cal(M)_"train"|$]),
      ..("4", "16", "64", "256").map(strong),
      midrule(),
      ..(
        "IRT & Adaptive Testing",
        "Proxy Regression",
        "Reweighted Coresets",
        "Bandits & Arenas",
        "Heuristic Filtering",
        "Random (uniform)",
      ).map(fam => (
        fam,
        ..("4", "16", "64", "256").map(n => {
          let r = data_fam.calibration_41b_family.at(fam).at(n)
          cell_colored_model_mae(r.mae_model)
        }),
      )).flatten(),
      bottomrule(),
    )
  },
)
<tab:abl_hist_pool>

= Methods Description
<sec:methods_description>

Below we summarize each implemented method together with its family, what its policy selects (_item_, _model_, _model pair_, or _item+model_), whether selection is _sequential_, whether it is _source-only_ (needs no new target-model evaluations at selection time), and whether it uses structured _item features_ (e.g. item embeddings; methods that accept either embeddings or proxy-metric vectors use the proxy matrix when no separate embedding pathway is required).
When a method uses upfront auxiliary inputs (item embeddings, automated proxy scores, or historical runs), these are provided at no budget cost, while @sec:experiments tests sensitivity when historical data are scarce or proxies are noisy.

#let family_order = (
  "IRT & Adaptive Testing",
  "Proxy Regression",
  "Heuristic Filtering",
  "Reweighted Coresets",
  "Bandits & Arenas",
)

#text(size: 8pt, list(
  ..data_papers
    .filter(x => x.at("Implemented", default: false))
    .sorted(key: x => (family_order.position(f => f == x.Family), lower(x.Methodname)))
    .map(x => {
      let meta = (
        [family: #x.Family],
        [selects: #x.Problem.replace(" selection", "")],
        [sequential: #x.Sequential],
        [source-only: #x.Source-only],
        [item features: #x.Structured-items],
      ).join([;#h(0.5em)])
      block(breakable: false)[
        *#x.Methodname* by #cite(label(x.bibtex), form: "prose") \
        #meta \
        #x.Method
      ]
    })
))

#pagebreak()

= Replication Validity
<sec:reimplementation>


For each method with public code, we check whether the original code reproduces the numbers of its paper, and whether our re-implementation matches the original code on the same data.
Most methods reproduce fully or partially; the remaining differences are mostly in fitted parameters rather than in the selection or the estimator.
The first check tells us whether the original code is a trustworthy reference; since the paper numbers were obtained with other hardware and library versions, we accept small differences there.
The second check then compares item selections, estimates, and final scores against the original code rather than the paper.
For methods without public code we compare our re-implementation directly with the numbers reported in the paper.
@tab:repro lists all methods and marks the results that differ from their reference.
The failure modes in @sec:which_to_use therefore reflect the method families rather than our implementation.

#figure(
  placement: none,
  caption: [
    Verification of re-implemented methods on the original papers' target benchmarks.
    *Paper*: value reported by the authors; *Orig.*: authors' code rerun (N/A if not run); *Ours*: our re-implementation on identical inputs and seeds.
    Seed-dependent results are averaged over 3 seeds; $plus.minus$ is the standard deviation over seeds, runs or splits, shown where available.
    ],
  {
    show table.cell: set text(size: 8pt)
    let flag(v, d) = if d [#v] else [#v]
    let sd(r, k) = if r.at(k, default: none) != none [#text(size: 6pt)[$plus.minus$#r.at(k)]]
    table(
      columns: (auto, auto, auto, auto, auto, auto),
      align: (left, left, left, right, right, right),
      row-gutter: -3pt,
      column-gutter: -5pt,
      toprule(),
      strong[Method], strong[Original benchmark], strong[Metric], strong[Paper], strong[Orig.], strong[Ours],
      midrule(),
      ..data_repro.map(r => (
        emph(r.method), eval(r.bench, mode: "markup"), eval(r.metric, mode: "markup"), [#r.paper#sd(r, "paper_sd")], [#flag(r.orig, r.orig_differs)#sd(r, "orig_sd")], [#flag(r.ours, r.ours_differs)#sd(r, "ours_sd")],
      )).flatten(),
      bottomrule(),
    )
  }
) <tab:repro>


#pagebreak()

= Stochasticity and Statistical Testing
<sec:stochasticity>

#{
  let stoch_cols = (
    (key: "corr_tau", title: [Ranking Global], lo: 0.45, hi: 1.00, higher: true, l_lbl: [0.45 (bad)], r_lbl: [1.00 (good)]),
    (key: "corr_wtau", title: [Ranking Weighted], lo: 0.45, hi: 1.00, higher: true, l_lbl: [0.45 (bad)], r_lbl: [1.00 (good)]),
    (key: "mae_model", title: [MAE Model], lo: 0.10, hi: 0.00, higher: false, l_lbl: [0.10 (bad)], r_lbl: [0.00 (good)]),
    (key: "mae_item", title: [MAE Item], lo: 0.45, hi: 0.00, higher: false, l_lbl: [0.45 (bad)], r_lbl: [0.00 (good)]),
  )

  let plot_w = 62pt
  let plot_h = 9pt
  let badge_s = 7.8pt
  let badge_gap = 0.2pt

  let map_t = (v, col) => if col.higher {
    (v - col.lo) / (col.hi - col.lo)
  } else {
    (col.lo - v) / (col.lo - col.hi)
  }

  let status_badge = status => {
    if status == "better" {
      box(width: badge_s, height: badge_s, radius: 1.4pt, fill: COL_GOOD_CELL, {
        place(top + left, line(start: (1.6pt, 4.1pt), end: (3.3pt, 5.8pt), stroke: 1.0pt + black))
        place(top + left, line(start: (3.1pt, 5.8pt), end: (6.3pt, 2.0pt), stroke: 1.0pt + black))
      })
    } else if status == "worse" {
      box(width: badge_s, height: badge_s, radius: 1.4pt, fill: COL_BAD_CELL, {
        place(top + left, line(start: (2.1pt, 2.1pt), end: (5.7pt, 5.7pt), stroke: 1.0pt + black))
        place(top + left, line(start: (5.7pt, 2.1pt), end: (2.1pt, 5.7pt), stroke: 1.0pt + black))
      })
    } else if status == "ref" {
      box(width: badge_s, height: badge_s)
    } else {
      box(width: badge_s, height: badge_s, radius: 1.4pt, fill: COL_NEUTRAL_CELL, {
        place(top + left, line(start: (2.0pt, 3.9pt), end: (5.8pt, 3.9pt), stroke: 1.0pt + luma(95)))
      })
    }
  }

  let strip_cell = (entry, col) => {
    let st = entry.status
    let dot_col = if st == "better" {
      COL_GOOD.darken(12%).transparentize(45%)
    } else if st == "worse" {
      COL_BAD.darken(8%).transparentize(45%)
    } else {
      luma(85).transparentize(45%)
    }
    let mean_col = if st == "better" {
      COL_GOOD.darken(35%)
    } else if st == "worse" {
      COL_BAD.darken(30%)
    } else {
      luma(40)
    }

    let rand_mean = data_stoch.summary.at(col.key).rand_mean
    let rx = calc.clamp(map_t(rand_mean, col), 0.0, 1.0) * plot_w
    let mx = calc.clamp(map_t(entry.mean, col), 0.0, 1.0) * plot_w
    let has_left_outlier = entry.points.any(v => map_t(v, col) < 0.0)

    let strip = box(width: plot_w, height: plot_h, {
      // Continuous dashed reference line for Random (uniform) mean
      place(top + left, dx: rx, line(start: (0pt, 0pt), end: (0pt, plot_h), stroke: (paint: luma(85), thickness: 0.6pt, dash: (1.4pt, 1.0pt))))
      // Individual seed points with deterministic vertical jitter
      for (i, v) in entry.points.enumerate() {
        let t = map_t(v, col)
        if t >= 0.0 {
          let x = calc.clamp(t, 0.0, 1.0) * (plot_w - 2.0pt) + 1.0pt
          let jy = ((calc.rem(i * 37 + 11, 53) / 52.0) - 0.5) * 4.2pt
          place(top + left, dx: x - 0.85pt, dy: plot_h / 2 + jy - 0.85pt, circle(radius: 0.85pt, fill: dot_col, stroke: none))
        }
      }
      // Left-edge triangle marker when one or more seeds fall past the worst display bound
      if has_left_outlier {
        place(top + left, polygon(fill: mean_col, (0.4pt, plot_h / 2), (2.8pt, plot_h / 2 - 1.7pt), (2.8pt, plot_h / 2 + 1.7pt)))
      }
      // Vertical tick at the multi-seed mean
      if map_t(entry.mean, col) >= 0.0 {
        place(top + left, dx: mx, line(start: (0pt, 1.0pt), end: (0pt, plot_h - 1.0pt), stroke: 1.1pt + mean_col))
      }
    })

    box(baseline: 0pt)[#strip#h(badge_gap)#status_badge(st)]
  }

  let axis_header = col => {
    box(width: plot_w + badge_gap + badge_s, height: 9pt, {
      place(top + left, text(size: 5.8pt, fill: luma(90), col.l_lbl))
      place(top + left, dx: plot_w - 32pt, box(width: 32pt, align(right, text(size: 5.8pt, fill: luma(90), col.r_lbl))))
    })
  }

  figure(
    scope: "parent",
    placement: top,
    caption: [
      Per-seed distributions and paired statistical significance against _Random (uniform)_ on the _Base_ scenario across #data_stoch.n_seeds independent seeds (right is always better; dashed line marks the _Random (uniform)_ mean; vertical tick marks each method's mean; left triangle flags seeds worse than the left display bound).
      Badges indicate two-sided paired Wilcoxon signed-rank tests with Benjamini-Hochberg FDR correction ($q < 0.05$): green checkmark = significantly better, gray dash = statistically indistinguishable, red cross = significantly worse.
      Methods are sorted by net significant wins minus losses across the four objectives.
    ],
    {
      set text(size: 7.6pt)
      set par(leading: 0.45em)
      show "Random (uniform)": strong[Random (uniform)]
      table(
        columns: (auto,) + (84pt,) * 4,
        rows: (20pt,) + (11.6pt,) * data_stoch.method_order.len(),
        column-gutter: 1fr,
        inset: (x: 3pt, y: 0pt),
        align: (left + horizon,) + (center + horizon,) * 4,
        toprule(),
        strong[Method],
        ..stoch_cols.map(c => strong(c.title)+ linebreak()+axis_header(c)+v(-5pt)),
        midrule(),
        ..data_stoch.method_order.map(m => (
          m+h(-20pt),
          ..stoch_cols.map(c => strip_cell(data_stoch.methods.at(m).at(c.key), c)),
        )).flatten(),
        bottomrule(),
      )
    },
  )
} <tab:stochasticity>

We evaluate every method across #data_stoch.n_seeds regenerated benchmarks.
For each objective, we test paired per-seed differences against _Random (uniform)_ with a two-sided Wilcoxon signed-rank test and Benjamini-Hochberg false-discovery-rate correction ($q < 0.05$).
Most methods significantly beat random sampling on item-level score estimation and roughly half beat it on model ranking, whereas over half perform worse on model-level score estimation and very few win across all four objectives (@tab:stochasticity).


= Real Evaluation Benchmark Details
<sec:real_benchmarks_details>

@tab:real_benchmarks (@sec:real_benchmarks) profiles #data_real.n_matrices_total score matrices across #n_suites real evaluation suites covering human judgments (_MT-Bench_ @zheng2023judging, _SummEval_ @fabbri2021summeval, _BioMQM_ @zouhar-etal-2024-fine, and _WMT22_ through _WMT26 cESA_ @kocmi-etal-2022-findings @kocmi-etal-2023-findings @kocmi-etal-2024-findings @kocmi-etal-2024-error @kocmi-etal-2025-findings) and automated metrics (_HELM Lite_ @bommasani2023holistic, _OpenLLM_ @bee2023openllm @tinybenchmarks, _AlpacaEval v2_ @dubois2024length, _OpenVLM_ @duan2024vlmevalkit, _SWE-bench_ @jimenez2024swebench, _LiveBench_ @white2025livebench, _ICL Templates_ and _Desai et al._ @desai2025what, and _WILD_ @krumdick2026costefficientestimationgeneralabilities).
For each score matrix, we jointly estimate additive latent abilities, item easiness, and heteroscedasticity parameters ($hat(gamma)_"item"$, $hat(gamma)_"model"$) via censored or probit maximum likelihood under the generative model of @fig:synth_data_gen, compute multi-dimensionality via bi-cross-validated singular value decomposition @owen2009bi as the fraction of predictable variance beyond rank one, measure Pearson correlation $r$ between paired automated proxy and human scores where available, and estimate within-session strictness drift $hat(beta)_"strict"$ from temporal score trends across annotation order.

#pagebreak()

= Efficient Evaluation in Real World
<sec:real_world>

To analyze the use of efficient evaluation methods, we conduct a survey of recent works in the field of machine learning and NLP from two venues: International Conference on Machine Learning (ICML), 2026 with 6,554 papers  and Association of Computational Linguistics (ACL), 2026 with 2,296 papers giving us a total of 8850 papers. We use automated searches to identify how people choose test samples during evaluation in their papers. Each paper received one of five tags: _efficient evaluation_ (indicating the use of a method with the goal of reducing evaluation effort through informed selection, adaptive testing or stopping, or evaluation-budget allocation etc.), _random sampling_ (randomly selecting a subset of the evaluation set), _syntactic or semantic sampling_ (a method to select subset based on specific syntactic or semantic features of the evaluation set such as length or semantic similarity), _full-set evaluation_ (the use of entire set of evaluation samples), or _no original empirical evaluation_ (this was used for papers which performed no significant evaluation).

Out of the surveyed papers, 8579 papers across both venues had original evaluations in them. Of these, 7285 papers used full set evaluation while 1181 papers used random sampling to select evaluation set. Around 74 papers used syntactic or semantic sampling (based on a paper's relevant research question). However, we find that only 39 papers used efficient evaluation methods in total.  @tab:eval-practices summarizes the use of different sampling methods in practice, including efficient evaluation methods, by venue.

#figure(
  {
    show table.cell: set text(size: 8.5pt)
    set par(leading: 0.25em)
    table(
      columns: (1fr, 35pt, 35pt, 35pt),
      inset: (x: 3pt, y: 3pt),
      align: (left + horizon,) + (center + horizon,) * 3,

      toprule(),
      [*Evaluation practice*], [*ACL*], [*ICML*], [*Total*],
      midrule(),

      [Full Evaluation Set], [1,681], [5,604], [7,285],
      [Random Subsampling], [549], [632], [1,181],
      [Syntactic or Semantic Sampling], [33], [41], [74],
      [Efficient Evaluation Sampling], [7], [32], [39],

      midrule(),
      [*Total*], [*2,270*], [*6,309*], [*8,579*],
      bottomrule(),
    )
  },
  // placement: top,
  caption: [
    Evaluation sampling methods in ACL and ICML 2026
    main-conference papers containing original empirical
    evaluations.
  ],
)
<tab:eval-practices>
