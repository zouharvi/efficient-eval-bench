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
  title: [When and How does Efficient Benchmarking Fail?],
  authors: (authors, affls),
  abstract: [
    Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, yet practitioners still largely rely on exhaustive evaluation or random sampling from large benchmarks.
    To test whether this skepticism is warranted, we unify published efficient evaluation approaches under a scenario-based framework and benchmark them across four objectives: item-level score estimation, model-level score estimation, global model ranking, and top-weighted model ranking.
    We find that most methods outperform random sampling by only a slim margin.
    Worse, they break predictably under realistic evaluation scenarios, such as evaluating only a few models, presence of heteroscedastic noise, noisy automated metrics, or annotator drift.
    By connecting these failure modes to the assumptions of each method, we provide guidelines for when to use efficient evaluation in practice and which method to choose.
    We release this reproducible environment as EfficientEvalBench along with a public leaderboard of methods.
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
However, despite promising budget reductions, fewer than 0.5% of recent ACL and ICML empirical papers adopt these methods, while evaluators still overwhelmingly rely on exhaustive evaluation or random subsampling to fit the evaluation budget (@sec:real_world).
This adoption gap likely stems from concerns surrounding the reliability of resulting estimates from using such methods.

#figure(
  caption: [
    Performance of efficient evaluation methods on four objectives: item-level score MAE #sym.arrow.b, model-level score MAE #sym.arrow.b, model ranking (Kendall's $tau$ #sym.arrow.t), and top-weighted model ranking (weighted $tau$ #sym.arrow.t), each averaged over all _EfficientEvalBench_ scenarios.
    Green: methods better than uniform random sampling, red: worse.
    Over half of the methods estimate model-level scores worse than random sampling, whereas most improve model ranking and item-level score estimation.
  ],
  placement: top,
  image("assets/03-dist_global.svg")
)
<fig:dist_global>



Existing methods come from largely separate literatures, such as psychometric testing @hofmann2025fluidlanguagemodelbenchmarking, proxy regression @pacchiardi2024100instancesneedpredicting @bowyer2026efficientbenchmarkingjustfeature, active testing @kossen2021activetestingsampleefficientmodel @zhang2026benchmarkpredictionfewerdata, and bandit allocation @mohankumar2022activeevaluationefficientnlg @son-etal-2025-arena.
As a result, such methods are often evaluated under different assumptions and objectives, leaving unclear which methods' performance persists under a common evaluation protocol and when each method is most useful to adopt.


We introduce _EfficientEvalBench_ (@sec:bench), a controlled benchmark comparing #n_methods published methods from five method families across #n_scenarios scenarios and four practical evaluation objectives (@sec:objectives).
Each scenario isolates real-world challenges one-by-one: evaluating only a handful of models @lord2012applications, bundling multiple tasks @srivastava2023beyond, facing uneven item noise @gema-etal-2025-done or uneven model noise @dell2026navigating, relying on imperfect automated metrics @rei2020comet @zheng2023judging, and encountering temporal annotator drift @abercrombie-etal-2023-temporal.
On the other hand, each evaluation objective reflects a common goal of practitioners using such methods: _item-level score estimation_ (checking item-level discrepancies), _model-level score estimation_ (checking aggregate performance of a model), _global model ranking_ (maintaining model leaderboards), and _top-weighted model ranking_ (selecting the strongest models to deploy).

Across scenarios and objectives (@sec:experiments), few methods reliably outperform uniform random sampling (@fig:dist_global), and methods strong at one objective often fail at others.
Overall, it seems to justify practitioners' hesitation in implementing these methods for reliable estimates.
More interestingly, however, each method family breaks predictably when an evaluation condition violates its assumptions (@tab:susceptibility): small model pools and multi-task benchmarks break latent-ability models, heteroscedastic noise breaks unweighted selectors and single-noise rankers, faulty automated metrics break uncorrected proxy regression, and annotator drift degrades every family.
We compile and trace such failure patterns to checkable modeling assumptions and identify some concrete decision rules (@sec:which_to_use) that predict the best-performing method family on #n_matched of #n_suites real evaluation suites (@sec:real_benchmarks), motivating our practical recommendations:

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

Efficient evaluation has roots in psychometric testing, where a central concern is how reliably ability can be measured from limited observations while preserving the conclusions an evaluator needs to draw @lord1968statistical @lord1983unbiased.
// The utility of any such method should thus consider both the resources saved and the reliability of the resulting scores or model rankings @perlitz-etal-2024-efficient. 
// , with similar gains in evaluation reliability reported for language model benchmarks 
Such methods have shown promising results in preserving model rankings @Ruan_Pu_Gao_Wan_Zhu_2024 @zouhar-etal-2025-select @hofmann2025fluidlanguagemodelbenchmarking @zhou2026lostbenchmarksrethinkinglarge.
However, advantages over random selection can vary across domains @Gusev_2026 while ranking reliability can decline among similarly performing models @hardy2026benchmarks, suggesting that methods demonstrated in one setting need not transfer to another.

In studies comparing such methods, random sampling of items with regression can outperform many targeted item selection methods while prediction accuracy of these methods deteriorates when extrapolating to stronger models @zhang2026benchmarkpredictionfewerdata. Improvements from changing the predictor further suggest that gains cannot always be attributed to item selection alone @bowyer2026efficientbenchmarkingjustfeature. Broader evaluation collections such as WILD @krumdick2026costefficientestimationgeneralabilities enable method comparisons across many datasets and examine whether limited observations support prediction on unseen tasks. In production, predictive accuracy alone may not determine practical usefulness: comparisons of fixed and adaptive strategies have favored deploying simpler fixed subsets despite adaptive testing achieving better score fidelity @she2026efficientbenchmarkingproductionstudy. Moreover, small evaluation sets also understate uncertainty estimation in such practical settings @pmlr-v267-bowyer25a.
These findings raise the question of which evaluation conditions explain when such methods succeed or fail, and whether those patterns hold across different evaluation objectives.

EfficientEvalBench investigates this question through targeted synthetic scenarios that isolate factors such as model pool size, heteroscedasticity, metric noise, and annotator drift. Our meta-evaluation spans four objectives and a broad range of methods across adjacent literatures, identifying shared failure patterns within method families and connecting them to underlying assumptions to inform practical insights for using such methods.

We discuss all the specific efficient evaluation methods in @sec:methods_description.

// #mrinmaya[Should be a longer and more rigorous section. The related work section lets one argue about the contributions of a paper]
// Vilém: while I generally agree, I'd try to keep this section succint to keep it intresting to the readers rather than pitching ourselves. We can directly say that we do this intentionally because the methods list is discusses in the methods section.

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
<sec:bench>

Historical score matrices (@sec:related_work) entangle multiple complications without exposing uncorrupted ground-truth scores $v^*_(m,x)$, obscuring why a method fails.
To isolate these causes, _EfficientEvalBench_ tests methods across #n_scenarios generative scenarios with known ground truth $v^*_(m,x)$ (equations in @fig:synth_data_gen and @sec:scenarios_all; real-benchmark validation in @sec:real_benchmarks).
Our idealized *base scenario* follows additive measurement theory @lord1968statistical: each clean score across $16$ models and $500$ items sums model ability, item easiness, and uniform Gaussian noise in $[0, 1]$, paired with a low-noise proxy metric and item features.
Each stress test varies one challenge at a time (@tab:scenarios):
- *Number of models:* evaluating $4$, $64$, or $256$ models instead of $16$ @lord2012applications.
- *Multi-task structure:* splitting items across subtasks with distinct model skills at fixed total variance @srivastava2023beyond.
- *Item and model heteroscedasticity:* making harder prompts noisier @gema-etal-2025-done or stronger models more variable @dell2026navigating.
- *Faulty automated metrics:* adding noise to the automated proxy metric @rei2020comet @zheng2023judging.
- *Annotator bias and drift:* corrupting human scores over a session via growing strictness @wolfe1999detecting, growing inconsistency, or uncalibrated turnover @mccaffrey2022best.


= Experiments
<sec:experiments>

We evaluate all #n_methods methods across all #n_scenarios _EfficientEvalBench_ scenarios (@tab:scenarios) at budgets from 10% to 50% (in 10% steps) of all $|cal(M)| |cal(X)|$ pairs over five seeds.
Testing budgets from 10% to 50% covers the practical regime where teams seek two-fold to ten-fold cost reductions without collapsing into degenerate tiny subsets (@sec:scenarios_all).
During evaluation, each method observes the scenario's generated scores (such as drift-corrupted annotations $tilde(v)_(m,x)$ or noisy proxy scores $v^"metric"_(m,x)$), whereas its predictions are always judged against the uncorrupted ground-truth scores $v^*_(m,x)$.
We first evaluate aggregate performance and run-to-run reliability across all four objectives (@sec:exp_global), showing that strong leaderboard correlation rarely translates to accurate score estimation.
We then step through the five single-factor stress tests (@sec:exp_few_models to @sec:exp_annot_drift) in the order of @tab:susceptibility.

Across these stress tests, failures split cleanly by which downstream decision they corrupt.
Some challenges systematically _bias absolute benchmark scores_ while leaving relative rankings largely intact, typically when a non-uniform policy $pi$ or miscalibrated proxy is paired with an estimator $delta$ that omits bias correction.
Other challenges _scramble model orderings_ right where deployment decisions are made, occurring when $pi$ and $delta$ misweight observations across distinct skills, uneven model variance, or drifting human raters.
Every failure traces directly to a modeling assumption violated by that method family, turning these failure modes into checkable rules for choosing a reliable evaluator (@sec:which_to_use).

== Few methods outperform random sampling across objectives
<sec:exp_global>

@fig:dist_global summarizes all methods averaged over budgets and _EfficientEvalBench_ scenarios.
Most methods outperform uniform random sampling on model ranking and item-level score prediction, especially when weighting the top of the leaderboard.
Estimating overall model-level benchmark scores is harder: more than half of the methods perform worse than uniform random sampling.
Uniform random sampling remains inherently unbiased for every model's benchmark average $mu_m$, whereas many informed policies oversample hard or high-disagreement prompts without reweighting, trading away point-estimation accuracy for sharper pairwise separation.

Different objectives require different methods and there is no clear winner.
Ranking all #n_methods methods from best to worst on each objective (averaged over scenarios and budgets), @tab:results_meta_meta reports the pairwise Spearman rank correlation between these method orderings.
Global and top-weighted ranking align closely ($0.74$), whereas item-level prediction correlates weakly negatively with global ranking ($-0.22$), indicating that methods strong at item prediction rarely excel at model ranking.
This divergence reflects a structural tension between concentrating evaluations on boundary models or high-spread items to sharpen rankings and sampling representatively across prompts to keep aggregate scores unbiased.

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
This gap persists even on the idealized base scenario across #data_stoch.n_seeds random seeds: under paired Wilcoxon signed-rank tests (@sec:stochasticity, @tab:stochasticity), only #n_beat_base_sig of the #n_methods methods significantly outperform random sampling on all four objectives, while over half are significantly worse on Model MAE.
_Reweighted Coresets_ and _Proxy Regression_ also exhibit tight seed-to-seed variance, whereas _Bandits & Arenas_ and uncalibrated adaptive methods vary widely across runs.
In practice, choosing an efficient evaluator based on a ranking paper can silently corrupt absolute capability tracking across training checkpoints, and reusing a leaderboard selector for prompt-level error auditing yields poor per-item diagnostics.
Moreover, because real teams typically conduct a single evaluation run rather than averaging over seeds, high-variance adaptive policies can misorder candidate models on the very run used for a release decision.

== Item-parametric methods fail with few models
<sec:exp_few_models>

Evaluating only a few candidate models breaks model-level score estimation for _IRT & Adaptive Testing_, raising Model MAE to $0.09$ at $|cal(M)| = 4$ compared with $0.03$ for uniform random sampling (@tab:abl_model_count).
Small candidate pools represent routine development workflows, such as comparing a base checkpoint against a few ablations on an internal or domain-specific test set where dozens of prior model runs do not exist.
Because routine training or data-mixture ablations often shift benchmark scores by only a few percentage points, a tripled estimation error completely swamps genuine checkpoint improvements.
Item-parametric methods fail here because they fit a separate parameter vector $hat(psi)_x$ (e.g. difficulty and discrimination) for each item directly from observed scores without sharing information across prompts.
With a small model pool, each model is still scored on dozens of items, whereas each item receives too few observations to estimate reliable response curves, which misguides adaptive selection and biases score predictions.
Once the pool grows to $|cal(M)| = 256$ models, or when item parameters are pre-fitted on historical model runs (@tab:abl_hist_pool), _IRT & Adaptive Testing_ recovers to match random sampling.
When historical runs are unavailable, families that avoid per-item response curves, notably _Proxy Regression_ and _Reweighted Coresets_, remain accurate even at $|cal(M)| = 4$ by pooling information across prompts through proxy scores or item clusters.
For day-to-day checkpoint comparisons without an archival leaderboard matrix, avoiding per-item parameterization is therefore essential to keep score estimates trustworthy.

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

== Multi-task breaks unidimensional methods
<sec:exp_multitask>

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
  placement: bottom,
  caption: [
    Global ranking (Kendall $tau$ #sym.arrow.t) as the number of tasks $K$ grows.
    Unidimensional IRT/CAT and heuristic filters break immediately at $K = 2$, multi-dimensional factor models degrade once $K >= 4$ exceeds their fitted rank, and reweighted coresets and proxy regression stay ahead of random sampling.
  ],
)
<tab:multitask_families>

Bundling multiple subtasks into one benchmark breaks global model ranking for methods that assume a single skill dimension (@tab:multitask_families).
This directly affects standard evaluation practice because flagship LLM suites routinely aggregate coding, math, reasoning, and general knowledge under a single headline score.
On such composite suites, unidimensional _IRT & Adaptive Testing_ fits one scalar ability per model and systematically misranks domain specialists as soon as $K = 2$, dropping from $0.80$ to $0.61$ Kendall's $tau$.
_Heuristic Filtering_ degrades similarly because its selection policy concentrates items in whichever subtask exhibits the widest cross-model spread, silently changing the benchmark's effective task weights by letting one high-spread subtask dominate item selection.
Practitioners comparing a balanced generalist against a coding or math specialist can therefore discard the stronger candidate simply because unrepresented subtasks were starved of budget.
Multi-dimensional factor models (_Cost-Efficient Estimation_, _IQ Test for LLMs_) hold up at $K = 2$, yet fall behind uniform random sampling once $K >= 4$ exceeds their fitted latent rank.
_Reweighted Coresets_ and _Proxy Regression_ remain accurate across all task counts because cluster stratification and full-benchmark proxy features preserve proportional coverage across every subtask.
For composite leaderboards, preserving balanced task representation therefore matters more than fitting a single global ability curve.

== Heteroscedasticity breaks different objectives
<sec:exp_hetero>

*Item heteroscedasticity* breaks model-level score estimation for unweighted item selectors (@tab:hetero_families, left).
When harder prompts carry higher score variance, _Heuristic Filtering_ mistakes noisy items for informative ones because models disagree on them most.
Averaging this disproportionately hard subset without reweighting biases predicted benchmark scores downward, doubling Model MAE from $0.12$ to $0.24$.
Because real benchmarks routinely contain pockets of ambiguous instructions or brittle reference checks, this systematic downward bias causes teams to underestimate absolute capability and misjudge whether a candidate model clears a required release threshold.
_Reweighted Coresets_ and _Proxy Regression_ remain unbiased because cluster weights and full-benchmark regression correct for non-uniform item selection.

*Model heteroscedasticity* instead breaks top-weighted model ranking for single-noise adaptive methods (@tab:hetero_families, right).
Uneven model variance arises routinely with frontier reasoning models or sampling-based decoding, where stronger models achieve higher overall accuracy yet exhibit occasional formatting or reasoning collapses that swap closely matched leaders and compress standardized win rates.
Methods that assume a shared noise scale across models degrade sharply, with _IRT & Adaptive Testing_ dropping from $0.80$ to $0.63$ weighted $tau$ and _Bandits & Arenas_ also falling behind uniform random sampling.
In deployment decisions that pick only the top-ranked contender, these top-end swaps risk selecting an inferior but steadier baseline over the genuinely strongest model.
_Reweighted Coresets_ and _Proxy Regression_ stay ahead of random sampling by stabilizing model averages across strata or proxy features, though _Proxy Regression_ relies on having an accurate automated metric.
Evaluating high-variance reasoning models under tight budgets therefore calls for stratified or regression-based aggregation rather than adaptive policies driven by early pairwise upsets.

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
  caption: [
    Heteroscedasticity breaks different families depending on the objective.
    Item heteroscedasticity (_ItemH._) biases unweighted _Heuristic Filtering_ on Model MAE while _Reweighted Coresets_ remain unbiased.
    Model heteroscedasticity (_ModelH._) degrades top-weighted ranking for _IRT & Adaptive_ and _Bandits & Arenas_.
  ],
)
<tab:hetero_families>

== Faulty automated metrics break uncorrected proxy methods
<sec:exp_faulty_metrics>

Degrading automated proxy quality breaks model-level score estimation for uncorrected _Proxy Regression_ while leaving debiased and reweighted estimators intact (@tab:metric_noise).
Uncorrected regressors predict benchmark scores directly from proxy values $v^"metric"_(m,x)$, achieving $0.01$ Model MAE with a clean proxy yet falling behind uniform random sampling once proxy-human correlation drops to $r <= 0.68$.
This poses an acute practical trap because LLM judges and learned metrics frequently lose calibration on new domains, low-resource languages, or models stronger than the judge.
Teams pay for human evaluation specifically to audit such judge blind spots, yet uncorrected proxy regression lets the miscalibrated proxy dominate predictions across unannotated items, outputting confident yet biased benchmark averages precisely when human labels were meant to correct the proxy.
Unweighted selectors that use the proxy only to pick items remain worse than random sampling throughout, though proxy noise partially dilutes their selection bias toward uniform sampling.
By contrast, debiased and reweighted estimators (such as _Misses the Mark_) treat $v^"metric"_(m,x)$ only as an initial prediction and subtract its average error on a uniform sample (@sec:scenarios_all).
As proxy correlation weakens, their effective weight on the proxy shrinks toward zero, holding Model MAE at $0.03$ across all noise levels.
Pairing proxy predictions with a uniform human-scored calibration subset thus captures the efficiency gains of strong automated judges without risking silent score bias when judge calibration falters.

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
  caption: [
    Model MAE #sym.arrow.b across increasing metric noise ($sigma_"metric"$).
    Uncorrected proxy regression excels with a clean proxy ($r approx 1$) but falls behind random sampling under metric noise, whereas debiased/reweighted estimators never fall behind random sampling.
  ],
)
<tab:metric_noise>

== Annotator drift degrades every method family
<sec:exp_annot_drift>

Non-stationary human annotation degrades every method family, with growing strictness biasing model-level score estimation and growing inconsistency or uncalibrated turnover hurting global model ranking (@tab:annot_families).
Under strictness drift, even accurate regressors and reweighted coresets reach at least $0.14$ Model MAE because anchor and subset evaluations absorb the downward session trend, while inconsistency and replacement lower Kendall's $tau$ across all families.
None of the tested estimators $delta$ condition on annotator identity or annotation timestamp, confounding temporal drift with model ability whenever models are scored at different times or by different annotators.
In multi-day human campaigns and rolling arenas where new models enter asynchronously, session drift systematically penalizes later-evaluated models so genuine improvements appear to regress, while crowdworker turnover scrambles leaderboards across evaluation batches.
Once timestamps and rater identifiers are discarded in released evaluation logs @prabhakaran-etal-2021-releasing, no post-hoc estimator or subsampling policy can repair this confounding.
Efficient human evaluation therefore requires collection-time safeguards alongside efficient sampling, randomizing evaluation order across models to protect rankings @van-der-lee-etal-2019-best and routing shared anchor items across sessions to calibrate model scores @engelhard1996evaluating.
Logging rater identifiers and session timestamps alongside human judgments is equally important so downstream estimators can audit and adjust for rater drift.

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
We compute these diagnostics on full matrices here for validation, whereas practitioners can check them from benchmark metadata or a small pilot.
Real suites often combine several constraints at once, shifting which family wins in line with @tab:susceptibility.
For example, _MT-Bench_ pairs a small model pool with an accurate LLM judge, causing _IRT & Adaptive Testing_ to fail while _Proxy Regression_ leads; _SummEval_ and the _WMT_ human evaluations combine weak automated proxies with item heteroscedasticity, causing _Proxy Regression_ to fall behind while _Reweighted Coresets_ win; and large model pools with mild heteroscedasticity such as _SWE-bench_ and _OpenLLM_ favor _IRT & Adaptive Testing_.
Under the same 10% to 50% budget protocol, ranking families by the mean rank of their top three methods across objectives, our diagnostic rule matches the actual best family on #n_matched of #n_suites suites, outperforms uniform random sampling on nearly every suite (#n_pred_beat_rand of #n_suites), and achieves a better average method rank across suites than defaulting to any single fixed family.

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

= Conclusion

Practitioners have been slow to adopt efficient evaluation over exhaustive evaluation or random sampling, and our results across four objectives show that this caution is warranted.
Most methods outperform random sampling by only a slim margin in favorable settings and fall behind it once an assumption about the model pool, task structure, noise distribution, proxy metric, or annotation process fails.
Efficient evaluation is therefore not yet a drop-in replacement for full benchmarks: practitioners must match the policy and estimator to checkable assumptions, and method developers should stress-test new methods across objectives and failure regimes.
Future work can extend our diagnostic profiling (@sec:real_benchmarks) with live leaderboard interventions and estimators that account for annotator drift or fall back to debiased sampling.

#heading(numbering: none)[AI Disclosure Statement]

AI agents re-implemented efficient evaluation methods using the original authors' code when available.
@sec:reimplementation describes the verification procedure. We also used AI for code cleaning and writing assistance.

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

= The "_EfficientEvalBench_" Scenarios
<sec:scenarios_all>

== Base Scenario and Evaluation Protocol

Inspired by additive measurement models in Item Response Theory @lord1968statistical, the base scenario generates scores over $|cal(M)| = 16$ candidate models and $|cal(X)| = 500$ evaluation items (full generative diagram in @fig:synth_data_gen).
Each model $m in cal(M)$ draws a latent ability $theta_m tilde "clip"(cal(N)(0.70, 0.25^2), 0, 1)$, and each item $x in cal(X)$ draws a latent easiness $d_x tilde cal(N)(0, 1)$.
Before boundary clipping, model $m$'s ground-truth score on item $x$ combines model ability, item easiness, and homoscedastic Gaussian noise $epsilon_(m,x)$:
$
  v^*_(m,x) = clr(cmodel, theta_m) + clr(citem, d_x) + epsilon_(m,x),
  quad
  epsilon_(m,x) ~ cal(N)(0, sigma_0^2),
$<eq:base_scenario>
with baseline noise standard deviation $sigma_0 = 1 / (|cal(M)|) sum_(m in cal(M)) theta_m$, after which all clean and observed scores are clipped to $[0, 1]$.
Because raw sums outside $[0, 1]$ clip to the boundary, roughly $70%$ of base-scenario scores equal $0$ or $1$ while $30%$ take intermediate values, resembling benchmarks that mix binary pass/fail items with partial-credit scoring.

To support proxy-based and feature-based methods, the base scenario also provides an inexpensive automated proxy score $v^"metric"_(m,x)$ drawn with low Gaussian noise $sigma_"metric" = 0.05$ around $v^*_(m,x)$ and clipped to $[0, 1]$, with no annotator effects ($tilde(v)_(m,x) = v^*_(m,x)$).
Each item $x$ additionally receives a $64$-dimensional unit feature vector constructed from eight item attributes without using any model outputs: one coordinate reflects item easiness $d_x$ and seven contain independent Gaussian noise, grouped by subtask when $K > 1$ so prompt clusters carry partial difficulty and topic signal without leaking model scores.

Every scenario is generated across five independent data seeds, and every method runs at budgets of 10%, 20%, 30%, 40%, and 50% of all $|cal(M)| |cal(X)|$ item+model pairs, starting at 10% to avoid degenerate subsets on smaller matrices.
During a run, each method's sampling policy $pi$ and estimator $delta$ access only the observed scenario scores $tilde(v)_(m,x)$ along with auxiliary inputs permitted by that method (@sec:methods_description).
All four objectives (@sec:objectives) evaluate final predictions against the uncorrupted ground-truth matrix $v^*_(m,x)$, averaging across budgets and data seeds, with per-method scores across representative scenarios in @tab:res_tau to @tab:res_bench_mae.
The public leaderboard website also supports inspecting results separately at each evaluation budget. #TODO[website: support browsing individual evaluation budgets]

#pagebreak()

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
  placement: none,
  caption: [Efficient evaluation for *model ranking* (Kendall $tau$ #sym.arrow.t).]
)
<tab:res_tau>

#pagebreak()

#figure(
  results-table(cell_colored_wtau, "corr_wtau"),
  placement: none,
  caption: [Efficient evaluation for *top-model ranking* (weighted Kendall $tau$ #sym.arrow.t with weights $1/"rank"^2$).]
)
<tab:res_wtau>

#pagebreak()

#figure(
  results-table(cell_colored_item_mae, "mae_item"),
  placement: none,
  caption: [Efficient evaluation for *item-level model score* prediction (mean absolute error #sym.arrow.b).]
)
<tab:res_item_mae>

#pagebreak()

#figure(
  results-table(cell_colored_model_mae, "mae_model"),
  placement: none,
  caption: [Efficient evaluation for *model-level model score* prediction (mean absolute error #sym.arrow.b).]
)
<tab:res_bench_mae>

#pagebreak()

== Single-Factor Stress-Test Scenarios

Starting from the base scenario, the remaining $25$ scenarios vary one evaluation challenge at a time across five stress-test groups (@tab:scenarios).

#figure(
  table(
    columns: (auto, 1fr),
    align: left,
    toprule(),
    strong[Scenarios], strong[Change from the base scenario],
    midrule(),
    [4, 64, 256 models], [Candidate pool size $|cal(M)| in {4, 64, 256}$ under Equation @eq:base_scenario (base has $|cal(M)| = 16$).],
    [Multitask 2, 4, 8, 16], [Items split across $K$ tasks under Equation @eq:multitask with shared easiness $sqrt(1 / K) thin d_x$ and zero-centered per-model specialization $sqrt(1 - 1 / K) thin alpha_(m, g_x)$, $alpha_(m,k) tilde cal(N)(0, 1)$; task identity is encoded in the item feature vectors.],
    [Item hetero. 1, 2, 3], [Noise standard deviation scaled by unit-mean normalized $c_x e^(-gamma_"item" d_x)$ with $gamma_"item" in {1, 2, 4}$ and $gamma_"model" = 0$ under Equation @eq:hetero, making harder items noisier.],
    [Model hetero. 1, 2, 3], [Noise standard deviation scaled by unit-mean normalized $c_m e^(gamma_"model" z_m)$ with $gamma_"model" in {1, 2, 4}$ and $gamma_"item" = 0$ for standardized ability $z_m$ under Equation @eq:hetero, making stronger models noisier.],
    [Metric noise 0.5, 1.0, 2.0], [Automated proxy noise standard deviation $sigma_"metric" in {0.5, 1.0, 2.0}$ under Equation @eq:metric (base has $0.05$).],
    [Annot. strict 1, 2, 3], [Linear session strictness drift $beta_"strict" in {0.25, 0.5, 1.0}$ over dataset order $t_x in [0, 1]$ under Equation @eq:annotator.],
    [Annot. incons. 1, 2, 3], [Linear session noise growth $beta_"incons" in {0.5, 1.0, 2.0}$ over dataset order $t_x in [0, 1]$ under Equation @eq:annotator.],
    [Annot. repl. 1, 2, 3], [Pool of five initially calibrated annotators; at each item an annotator is replaced with probability $0.005, 0.02, 0.10$ by an uncalibrated annotator with bias $b_a tilde cal(N)(0, 0.25^2)$ and noise $sigma_"annot" tilde U(0.10, 0.40)$, assigned per item+model pair.],
    bottomrule(),
  ),
  placement: top,
  caption: [
    Summary of all #n_scenarios _EfficientEvalBench_ scenarios (the base scenario plus $25$ single-factor variations).
    In all annotator scenarios, five initially calibrated annotators with baseline noise $sigma_"annot" = 0.05$ and zero initial bias score items sequentially in dataset order.
  ],
)
<tab:scenarios>

*Number of models.*
Psychometric methods typically assume hundreds of test-takers @lord2012applications, whereas AI evaluations often compare only a few checkpoints or models.
These three scenarios sample $|cal(M)| in {4, 64, 256}$ models from Equation @eq:base_scenario while keeping $|cal(X)| = 500$ items and all noise scales unchanged.

*Multi-task structure.*
Benchmarks frequently bundle distinct capabilities such as coding, math, and knowledge, where models specialize unevenly across skills @srivastava2023beyond.
To introduce $K in {2, 4, 8, 16}$ subtasks without altering overall score variance, we assign each item $x$ to a balanced subtask $g_x in {1, dots, K}$ and draw zero-centered per-model specialization offsets $alpha_(m, k) tilde cal(N)(0, 1)$:
$
  v^*_(m,x) = clr(cmodel, theta_m + sqrt(1 - 1 / K) thin alpha_(m, g_x)) + clr(citem, sqrt(1 / K) thin d_x) + epsilon_(m,x).
$<eq:multitask>
Because $alpha_(m, g_x)$ and $d_x$ each have unit variance, the weights $sqrt(1 - 1 / K)$ and $sqrt(1 / K)$ preserve unit latent variance around $theta_m$ for every $K$, and $K = 1$ recovers Equation @eq:base_scenario.

*Item and model heteroscedasticity.*
Observation noise is rarely uniform across a benchmark: ambiguous or difficult prompts produce erratic scores across models @gema-etal-2025-done, while capable models can solve hard items yet fail unpredictably on simpler ones @dell2026navigating.
We capture uneven variance across items or models by scaling the noise standard deviation:
$
  epsilon_(m,x) ~ cal(N)(0, sigma_(m,x)^2),
  quad
  sigma_(m,x) = sigma_0
  dot clr(citem, underbrace(
    c_x e^(-gamma_"item" d_x),
    "item hetero."
  ))
  dot clr(cmodel, underbrace(
    c_m e^(gamma_"model" z_m),
    "model hetero."
  )),
$<eq:hetero>
where $z_m$ is model $m$'s ability standardized to zero mean and unit variance across $cal(M)$, and scalar constants $c_x, c_m > 0$ normalize each exponential multiplier to unit mean across $cal(X)$ and $cal(M)$ so total noise magnitude matches the base scenario.
_Item heteroscedasticity 1, 2, 3_ varies $gamma_"item" in {1, 2, 4}$ with $gamma_"model" = 0$, while _Model heteroscedasticity 1, 2, 3_ varies $gamma_"model" in {1, 2, 4}$ with $gamma_"item" = 0$.

*Faulty automated metrics.*
Learned metrics and LLM judges provide low-cost proxies for human evaluation while introducing varying degrees of proxy error @rei2020comet @zheng2023judging.
We perturb the uncorrupted score $v^*_(m,x)$ with adjustable Gaussian error before clipping to $[0, 1]$:
$
  v^"metric"_(m,x)
  = v^*_(m,x)
  + clr(cmetric, underbrace(
    cal(N)(0, sigma_"metric"^2),
    "metric noise"
  )),
$<eq:metric>
varying $sigma_"metric" in {0.5, 1.0, 2.0}$ so proxy-human Pearson correlation drops from $r = 1.00$ in the base scenario to $0.68$, $0.38$, and $0.19$ (@tab:metric_noise).

*Annotator bias and drift.*
Human evaluation sessions exhibit non-stationary rater effects over time, including growing strictness @wolfe1999detecting, fatigue-driven inconsistency, and replacement by uncalibrated raters @mccaffrey2022best.
Let $a_(m,x)$ denote the annotator assigned to pair $(m, x)$ from a pool of five initially calibrated annotators ($b_a = 0$, $sigma_"annot" = 0.05$), and let $t_x in [0, 1]$ denote normalized progress through the annotation session in dataset order ($t_x = 0$ on the first item to $t_x = 1$ on the last).
Before clipping to $[0, 1]$, the observed human score $tilde(v)_(m,x)$ perturbs the clean latent sum with rater bias $b_(a_(m,x))$, linear strictness drift $beta_"strict" t_x$, and time-varying Gaussian rater noise:
$
  tilde(v)_(m,x) =
    clr(cmodel, theta_m)
    + clr(citem, d_x)
    + epsilon_(m,x)
    + clr(cannot, underbrace(b_(a_(m,x)), "bias"))
    - clr(cannot, underbrace(beta_"strict" t_x, "strictness"))
    + clr(cannot, underbrace(cal(N)(0, (sigma_"annot" + beta_"incons" t_x)^2), "inconsistency")).
$<eq:annotator>
We test three separate triplets: _Annotator strictness 1, 2, 3_ varies $beta_"strict" in {0.25, 0.5, 1.0}$, _Annotator inconsistency 1, 2, 3_ varies $beta_"incons" in {0.5, 1.0, 2.0}$, and _Annotator replacement 1, 2, 3_ replaces an active annotator at each item step with probability $0.005, 0.02, 0.10$ by an uncalibrated rater drawing $b_a tilde cal(N)(0, 0.25^2)$ and $sigma_"annot" tilde U(0.10, 0.40)$.

== Additional Ablations and Sensitivity Checks

*Historical training-pool size.*
To verify that item-parametric failure at $|cal(M)| = 4$ (@sec:exp_few_models) stems from scarce observations per item rather than which target models are evaluated, @tab:abl_hist_pool holds four target models fixed and grows an auxiliary historical training pool $|cal(M)_"train"| in {4, 16, 64, 256}$ drawn from the same base distribution to pre-fit item parameters, clusters, or regressors.
Pre-fitting on $|cal(M)_"train"| >= 64$ historical models restores _IRT & Adaptive Testing_ to $0.03$ Model MAE.

*Debiased proxy estimation under metric noise.*
In @sec:exp_faulty_metrics, debiased proxy estimators combine model $m$'s full-benchmark mean proxy score $overline(v)^"metric"_(m, cal(X))$ across all items in $cal(X)$ with human scores on a uniform random sample $S subset.eq cal(X)$:
#math.equation(block: true, numbering: none)[$
  hat(mu)_m = beta overline(v)^"metric"_(m, cal(X)) + 1 / (|S|) sum_(x in S) (v_(m,x) - beta v^"metric"_(m,x)),
  quad
  "Var"(hat(mu)_m) approx (1 - r^2) sigma_v^2 / (|S|).
$]
Because the sample proxy mean equals $overline(v)^"metric"_(m, cal(X))$ in expectation for any scalar weight $beta$, the proxy adjustment introduces zero bias regardless of metric noise.
At the variance-minimizing weight $beta$, the sampling variance $(1 - r^2) sigma_v^2 / (|S|)$ depends on proxy-human correlation $r$ and item-score variance $sigma_v^2$, smoothly reverting to the uniform sample-mean variance $sigma_v^2 / (|S|)$ as $r arrow 0$.

*Scenario-group weighting sensitivity.*
Because the #n_scenarios scenarios span uneven group sizes across the base setting and the five stress-test categories, we check whether uniform scenario averaging skews global method comparisons.
Weighting the seven scenario groups (base, model count, multi-task, item heteroscedasticity, model heteroscedasticity, metric noise, and annotator drift) equally instead of averaging uniformly across all #n_scenarios scenarios shifts the share of methods behind uniform random sampling in @fig:dist_global by at most $2%$ on every objective.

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
      Per-seed distributions and paired statistical significance against _Random (uniform)_ on the _Base_ scenario across #data_stoch.n_seeds independent seeds (right is always better; dashed line marks the uniform-random mean; vertical tick marks each method's mean; left triangle flags seeds worse than the left display bound).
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
Most methods significantly outperform random sampling on item-level score estimation and roughly half outperform it on model ranking, whereas over half perform worse on model-level score estimation and very few win across all four objectives (@tab:stochasticity).


= Real Evaluation Benchmark Details
<sec:real_benchmarks_details>

@tab:real_benchmarks (@sec:real_benchmarks) profiles #data_real.n_matrices_total score matrices across #n_suites real evaluation suites covering human judgments (_MT-Bench_ @zheng2023judging, _SummEval_ @fabbri2021summeval, _BioMQM_ @zouhar-etal-2024-fine, and _WMT22_ through _WMT26 cESA_ @kocmi-etal-2022-findings @kocmi-etal-2023-findings @kocmi-etal-2024-findings @kocmi-etal-2024-error @kocmi-etal-2025-findings) and automated metrics (_HELM Lite_ @bommasani2023holistic, _OpenLLM_ @bee2023openllm @tinybenchmarks, _AlpacaEval v2_ @dubois2024length, _OpenVLM_ @duan2024vlmevalkit, _SWE-bench_ @jimenez2024swebench, _LiveBench_ @white2025livebench, _ICL Templates_ and _Desai et al._ @desai2025what, and _WILD_ @krumdick2026costefficientestimationgeneralabilities).
For each score matrix, we jointly estimate additive latent abilities, item easiness, and heteroscedasticity parameters ($hat(gamma)_"item"$, $hat(gamma)_"model"$) via censored or probit maximum likelihood under the generative model of @fig:synth_data_gen, compute multi-dimensionality via bi-cross-validated singular value decomposition @owen2009bi as the fraction of predictable variance beyond rank one, measure Pearson correlation $r$ between paired automated proxy and human scores where available, and estimate within-session strictness drift $hat(beta)_"strict"$ from temporal score trends across annotation order.

#pagebreak()

= Efficient Evaluation in Real World
<sec:real_world>

To measure how often efficient evaluation methods are adopted in practice, we survey all 8,850 main-conference papers from the International Conference on Machine Learning (ICML 2026; 6,554 papers) and the Association for Computational Linguistics (ACL 2026; 2,296 papers).
We use automated text searches over evaluation sections to classify how each paper selects test instances.
Each paper receives one of five labels: _full-set evaluation_ (evaluating on the entire test benchmark), _random sampling_ (drawing a uniform random subset of test items), _syntactic or semantic sampling_ (filtering items by surface or semantic attributes such as length or similarity to study a specific research question), _efficient evaluation_ (reducing evaluation cost via informed subset selection, adaptive testing, early stopping, or budget allocation), or _no original empirical evaluation_.

Across both venues, 8,579 papers report original empirical evaluations (@tab:eval-practices).
Of these, 7,285 evaluate on the full test set, 1,181 use random subsampling, and 74 apply syntactic or semantic filtering.
Only 39 papers (0.45%) adopt an efficient evaluation method.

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
  placement: none,
  caption: [
    Evaluation sampling methods in ACL and ICML 2026 main-conference papers containing original empirical evaluations.
  ],
)
<tab:eval-practices>
