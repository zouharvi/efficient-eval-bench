#import "@preview/tracl:0.8.1": *
#import "@preview/pergamon:0.8.0": *
#import "@preview/booktabs:0.0.4": *
#show: booktabs-default-table-style
#import "macros.typ": *
#show "https://": ""
#set math.equation(numbering: "(1)")
#show table.cell: text.with(size: 9pt)
#set footnote.entry(clearance: 0.4em)

#let ANONYMOUS = false

// additions in this revision are blue; use `#let changed(body) = body` to remove the highlighting
#let changed(body) = text(fill: blue, body)

#let data_meta = toml("assets/04-results_meta.toml")
#let data_abl_models = toml("assets/06-ablation_model_count.toml")
#let data_abl_difficulty = toml("assets/06-ablation_difficulty.toml")
#let data_abl_order = toml("assets/06-ablation_annotation_order.toml")
#let data_diag = toml("assets/06-diagnostics.toml").method
#let data_metric_r = toml("assets/06-metric_correlation.toml")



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


#show: acl.with(
  title: [
    // Some ideas:
    // - Efficient Evaluation, Really?
    // - Efficient Evaluation Isn't That Efficient
    // - False Idol of Efficient Evaluation
    // _Efficient Evaluation, Really?_\
    _EfficientEvalBench_:
    When and How Efficient Benchmarking Fails
  ],
  anonymous: ANONYMOUS,
  authors: make-authors(
    (
      name: TODO[],
      affiliation: [],
    ),
    // (
    //   name: TODO[],
    //   affiliation: [CMU],
    // ),
    // (
    //   name: "TODO",
    //   affiliation: [CMU],
    // ),
  )
)


#abstract[
  Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, yet practitioners still largely rely on exhaustive evaluation or uniform random sampling from large benchmarks.
  To test whether this skepticism is warranted, we unify diverse efficient evaluation approaches under a common scenario-based framework and benchmark them across four objectives: item-level score estimation, model-level score estimation, global model ranking, and top-weighted model ranking.
  We find that most methods outperform random sampling by only a slim margin and at times, can even increase estimation variance.
  Worse, they break predictably under realistic evaluation scenarios, such as evaluating only a few models, presence of heteroscedastic noise, use of flawed automated metrics, or annotator drift.
  By connecting these failure modes to the implicit assumptions of each method, we provide guidelines for when to use efficient evaluation in practice and which method to choose.
  #if ANONYMOUS { footnote[Anonymized code submitted, available for camera-ready.] } else {
    footnote[
      Correspondence: #link("mailto:vzouhar@ethz.ch") \
      #h(1.35em)Code: https://github.com/zouharvi/efficient-eval-bench \
      #h(1.35em)Public benchmark: https://efficient-eval-bench.vilda.net \
      #h(1.35em)Dataset: https://hf.co/datasets/zouhar/efficient-eval-bench
    ]
  }
]

#show figure: set text(size: 8pt)
#set enum(indent: 0pt)
#set list(indent: 0pt)
#set figure(gap: 0pt)
#show heading.where(level: 5): x => paragraph(x.body)

= Introduction

Evaluating frontier generative models at scale is expensive, whether the bottleneck is inference compute across massive benchmarks #cite("bommasani2023holistic", "mcfadyen2026inference") or the cost of human evaluation #cite("snow2008cheap").
To manage costs, methods for _efficient evaluation_ have been developed that work by estimating model scores and rankings from only a small fraction of overall possible evaluations.
However, despite promising budget reductions, these methods seem to have seen little adoption in practice, where evaluators still overwhelmingly rely on exhaustive evaluation or random subsampling .
This adoption gap likely stems from two concerns: 1) the engineering overhead of deploying complex efficient evaluation pipelines, and 2) a suspicion that the resulting estimates cannot be trusted.

#figure(
  caption: [Performance of 49 efficient evaluation methods on four objectives: item-level score MAE #sym.arrow.b, model-level score MAE #sym.arrow.b, model ranking (Kendall's $tau$ #sym.arrow.t), and top-weighted model ranking (weighted $tau$ #sym.arrow.t), each averaged over all _EfficientEvalBench_ scenarios. Green: methods better than uniform random sampling, red: worse. Most methods estimate scores worse than random sampling, and fewer than 40% rank models worse.],
  placement: top,
  image("assets/03-dist_global.svg")
)
<fig:dist_global>



//In this work, we show that practitioners' skepticism is well-founded.
Despite the wealth of efficient evaluation methods, they are rarely compared together against strong baselines from adjacent literature or tested outside favorable setups. We present *EfficientEvalBench*, a unified benchmark for efficient evaluation methods across four efficiency objectives: _item-level score estimation_, _model-level score estimation_, _global model ranking_, and _top-weighted model ranking_.
Through 26 controlled synthetic scenarios that emulate real-world evaluation constraints, we analyze 49 efficient evaluation methods, identify causal drivers of performance drops, and predict when each methods fails.

Our findings indicate that while the computational overhead for such methods is not significant, just 5/49 methods surpass random sampling across our tested efficiency objectives.
Worse, our controlled perturbations reveal that these methods overlook important real-world evaluation constraints that challenge their underlying modeling assumptions: evaluating only a handful of models, facing uneven item noise (heteroscedasticity), relying on flawed automated metrics, or encountering annotator drift. Luckily, the failure modes are predictable, and these practical assumptions can be made explicit into a set of recommendations when to use efficient evaluation and which one.
#block(inset: 4pt, fill: rgb("#def").darken(5%), width: 100%)[
*Recommendation for developers of efficient evaluation methods:*
Evaluated your methods broadly across many varying scenarios, rather than on handful of existing benchmarks.
]
#block(inset: 4pt, fill: rgb("#def").darken(5%), width: 100%)[
*Recommendation for users of efficient evaluation methods:*
Use uniform random sampling (or a simple bandit such as _UCB_) as a safe default across objectives.
For model ranking with a reliable automated metric, use _Metric Consistency_; for score estimation, use matrix completion (_CollabEval_) or linear score prediction (_100 Instances_).
]



#figure(
  caption: [Sketch of in-progress evaluation where some models have been evaluated on some items with item-level evaluations scores between 0% and 100%. Efficient evaluation method is a policy $pi$ that answers _which model to evaluate next and on which item?_],
  placement: top,
  image("assets/efficient_eval_intro.pdf", width: 90%)
)
<fig:efficient_eval_intro>


= Related Work

Most efficient evaluation methods optimize the evaluation process of models by selecting a subset of items (sometimes referred to as a _coreset_) from the full test set or benchmark #cite("pmlr-v139-kossen21a","hofmann2025fluid").

//(as shown in #ref(<fig:efficient_eval_intro>)).
Several studies empirically compare some efficient evaluation methods.
#citep("Ruan_Pu_Gao_Wan_Zhu_2024") show that micro-benchmarks often fail to preserve model rankings and that random sampling is often competitive.
#citep("Gusev_2026") compare dataset selection strategies and find that their advantages over random sampling depend on the domain.
Similarly, #citep("she2026efficientbenchmarkingproductionstudy") compare fixed and adaptive evaluation strategies in a production setting.
#citet("zhang2026benchmarkpredictionfewerdata") evaluate 11 benchmark prediction methods across 19 benchmarks and show that random sampling with regression outperforms most selectors and that all methods degrade when extrapolating to stronger models.
Closest to our goal, #citet("krumdick2026costefficientestimationgeneralabilities") introduce the WILD dataset, which is a collection of many existing datasets where efficient evaluation methods can be tested.

Different from these works, EfficientEvalBench relies on controlled evaluations to identify drivers of poor performance, such as model sample size, heteroscedasticity, and annotator drift.
Further, our meta-evaluation to 49 methods, while existing work considers just a handful.

= Problem

We consider the following problem statement, where sequentially a model is chosen to be evaluated on an item, as sketched in @fig:efficient_eval_intro.

#block(inset: 4pt, fill: rgb("#efe").darken(10%), width: 100%)[
Set of items $cal(X)$, set of participating models $m in cal(M)$, where each model is a function from inputs to outputs $m: cal(X) arrow cal(Y)$, which is possibly stochastic.
We also have evaluation function $"eval": cal(X) times cal(Y) arrow RR$, which can also be stochastic due to annotation noise.

At each step $i$ we select an item $x_i in cal(X)$ and model $m_i in cal(M)$  using $x_i, m_i = pi(chevron.l x_i, y_i, m_i, v_i chevron.r_(<i), cal(X), cal(M))$ from which we sample output $y_i tilde m_i (x_i)$ which is then evaluated $v_i tilde "eval"(x_i, y_i)$.

We wish to find an optimal policy $pi^*$ and estimator $delta^*$ that either satisfies some properties or optimizes some objective $"Utility"$ with budget $B$:
$
pi^star, delta^star = limits(arg max)_(pi, delta) #h(8pt)"Utility"(delta(D_B^pi))
$

where the $D_B$ is the collected data by $pi^*$:
$
D_B=chevron.l x_i, y_i, m_i, v_i chevron.r_(i <= B)
$
]

Some methods are not "online" or "active", meaning that they just do a single selection of evaluation items at the beginning.
This fits with this formulation, by having the policy simply ignore the ongoing evaluation results.

We focus on several use-cases of efficient evaluation, which are reflected in the choice of $"Utility"$:

#block(inset: 4pt, fill: rgb("#efe").darken(10%), width: 100%)[
Let $v_(m, x) = "eval"(x, m(x))$ and let $mu_m = 1 / (|cal(X)|) sum_(x in cal(X)) v_(m, x)$ be the true benchmark score of model $m$.
The estimator $delta(D_B)$ yields item-level predictions $hat(v)_(m, x)$ and aggregate scores $hat(mu)_m$.
We instantiate $"Utility"$ through four complementary criteria:

#noindent
*Item-level Score Estimation*:
Evaluates score estimation error across all model-item pairs using Item MAE:
$
limits("MAE")_"item" = 1 / (|cal(M)| |cal(X)|) sum_(m in cal(M)) sum_(x in cal(X)) |hat(v)_(m, x) -v_(m, x)|
#h(10pt)
$

#noindent
*Model-level Score Estimation*:
Evaluates point-estimation error on overall model capability across the whole benchmark using Model MAE:
$
limits("MAE")_"model" = 1 / (|cal(M)|) sum_(m in cal(M)) |hat(mu)_m - mu_m|
$

#noindent
*Global Model Ranking*:
Evaluates global pairwise ordering agreement between estimated and true model ranking using Kendall's $tau$ (akin to Spearman correlation)

#v(5pt)
#noindent
*Top-Weighted Model Ranking*:
Evaluates ranking quality using Weighted Kendall's $tau_w$, which gives greater weight to agreement near the top of the leaderboard with weight $1/"rank"^2$.
]

// #TODO[process this]
// Several related but distinct goals fall outside our formulation.

Related, but outside of our scope is finding difficult or adversarial examples.
Some works select items $x in cal(X)$ to maximally challenge models rather than to estimate rankings efficiently #citep("proietti-etal-2025-estimating", "xu2026searchinginternetchallengingbenchmarks").
These push evaluation into a specific capability territory and do not minimize cost under a ranking-quality constraint.
// - Metric and annotation design: We treat $"eval"$ as given questions of which metric to use, inter-annotator agreement, or human vs.\ automatic evaluation quality are orthogonal to the efficiency of the sampling policy $pi$.
// - Fixed-split benchmark design: Works that curate a single representative subset of $cal(X)$ once, before evaluation, are a degenerate case: the budget $B$ is fixed and $pi$ is non-adaptive. Representative coverage can be expressed as a specific instantiation of $"Utility"$, but the policy is not learned or optimized online.

#let data_papers = toml("assets/papers.toml").papers
#let data_results = toml("assets/01-results_all.toml")


===== Efficient Evaluation Methods $pi, delta$.
We consider #data_results.len() various methods from #data_papers.filter(x => x.Implemented).len() published papers, which vary across bandit algorithms, Item Response Theory models, or other competition modelling.
For example, a method may choose to evaluate models on most diverse items or prioritize evaluating models with highest ranking uncertainty.
See @sec:methods_description for full descriptions of all methods.

===== The _EfficientEvalBench_ scenarios.
We release a large dataset that can be used to meta-evaluate methods for efficient evaluation.
It consists of #data_results.at("Metric Variance").len() "scenarios" designed to stress-test common assumptions of efficient evaluation methods, such as noisy annotations, low model count, or reliable proxy metrics.
See @sec:scenarios_all for full descriptions of all EfficientEvalBench scenarios.

= Results

@fig:dist_global summarizes all methods, each averaged over the _EfficientEvalBench_ scenarios.
Most methods rank models better than uniform random sampling, 30 of 49 for Kendall's $tau$ and 32 for weighted $tau$.
// , but only five and three of them by more than 0.05.
Estimating scores is harder: only 14 methods have a lower item-level MAE than random sampling, and only 12 a lower model MAE.

Different objectives require different methods and there is no clear winner.
Indeed, there is a general tradeoff between methods good for item-level prediction and for methods that optimize finding model ranking, as per @tab:results_meta_meta.

#let objectives = (
  ("corr_tau", [Standard\ Ranking]),
  ("corr_wtau", [Weighted\ Ranking]),
  ("mae_model", [Model\ MAE]),
  ("mae_item", [Item\ MAE]),
)
#let cell_colored_spearman = x => cell(round(x), -0.2,  1.1)

#figure(
  {
    set par(leading: 0.1em)  
    table(
      columns: (auto, ) + (38pt, ) * 4,
      align: (right,) + (center+horizon,) * 4,
      row-gutter: 1pt,
      column-gutter: 1pt,
      inset: 2pt,
      toprule(),
      [], ..objectives.map(o => h(-2pt)+strong(o.at(1))+h(-2pt)),
      midrule(),
      ..objectives.map(a => (
        strong(a.at(1)),
        ..objectives.map(b => cell_colored_spearman(data_meta.spearman.at(a.at(0)).at(b.at(0)))),
      )).flatten(),
      bottomrule(),
    )
  },
  placement: top,
  caption: [Similarity of efficient evaluation method ranking (Spearman). Methods good for Item-MAE are not good for model ranking and vice versa.],
)
<tab:results_meta_meta>

Only five methods beat random sampling on all four objectives, all of them by at most 0.02: Adaptive-Arena, Arena-Lite, UCB, and Just Enough Data.
Gains in ranking therefore do not imply gains in scoring, and the following subsections show that which method wins depends on the scenario.

== Low model count breaks parametric methods

// Proposed template for each failure-mode subsection (to discuss with co-authors):
// (1) the promise of a family of methods and the assumption it rests on,
// (2) a microplot ("view") isolating this failure, always relative to uniform random sampling; full tables go to the appendix/website,
// (3) what this reveals (stated as a hypothesis where the experiments do not isolate the cause),
// (4) what a practitioner should take away. Keep it short and name few individual methods.

#figure(
  image("assets/02-dist_models.svg"),
  placement: top,
  caption: [Item MAE #sym.arrow.b with growing number of evaluated models.],
)
<fig:model_count>

Item-parametric methods draw from techniques in educational testing, estimating item properties such as difficulty and discrimination using hundreds or thousands of students #citep("lord2012applications").
But in practice, NLP benchmarks assess a handful of models, muddying how well these methods can reliably estimate item-level scores.

@fig:model_count directly shows the consequence.
With 5 models, item-parametric methods estimate the benchmark score with an average error of 0.086, five times that of random sampling.
The gap narrows with more models but does not close, while random sampling (not modelling items) stays flat.

We hypothesize that with few models, the estimated item properties largely reflect noise, so the selected subset looks informative to the method but is not representative of the benchmark.
Item-parametric methods thus inherit the reliability of the model population they are fitted on, and when only a few models are compared, uniform random sampling is the safer default.

#changed[
Formally, these methods assume that the item parameters fitted on $|cal(M)|$ models are close to their population values.
With joint maximum likelihood, each item parameter is estimated from only $|cal(M)|$ responses, and an item whose binarized responses perfectly separate the models has no finite estimate of its discrimination.
With only a few models, this is the case for most items.

To test this causally, we keep 4 evaluated models fixed and fit the item parameters of IRT Chatbots on increasingly many models from the same population (@tab:abl_model_count).
Ranking and score estimation recover once the parameters are fitted on a few dozen models.
Choosing items at random instead of by discrimination does not help, but replacing the 2PL predictions with the mean of the observed scores does, so the failure comes from the item parameters used to predict unobserved scores rather than from the choice of items.

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left,) + (center+horizon,) * 4,
    toprule(),
    [],
    table.cell(colspan: 4, strong[Train $|cal(M)|$]),
    strong[Method],
    ..("4", "16", "64", "256").map(strong),
    midrule(),
    ..(
      ("discrimination+irt", [Discrimination + 2PL]),
      ("discrimination+mean", [Discrimination + mean]),
      ("random+irt", [Random + 2PL]),
      ("random+mean", [Random + mean]),
    ).map(v => (
      v.at(1),
      ..("4", "16", "64", "256").map(n => {
        let r = data_abl_models.at(v.at(0)).at(n)
        cell_colored_model_mae(r.mae_model)
      }),
    )).flatten(),
    bottomrule(),
  ),
  placement: top,
  caption: [Ablation of IRT Chatbots with 4 evaluated models, as model MAE #sym.arrow.b. Item parameters are fitted on the metric scores of the 4 evaluated models plus additional models from the same population. _Discrimination + 2PL_ is the original method and _Random + mean_ is random sampling, which does not use the item parameters.]+TODO[Vilém: good idea but let's not introduce new methods variant. i.e. let's have different choices of methods in the rows and not selection+eestimator. Also #strike[Ablation].],
)
<tab:abl_model_count>
]

#TODO[*Nishant:* (Antonio should cross-check, as I'm not sure if I have the right results) There are only two methods that are much worse than random with N=4 models and better than random with N=256 models --> I think this is the gap we care about. They are IRT Chatbots and Tailored Benchmarks, which rely on predictions from other models, explaining why they are stronger at higher N. Interestingly, Atlas works the same way as IRT Chatbots, but digging into the differences of the methods: Atlas uses 3PL and IRT uses 2PL; and they use different posterior sampling methods (Newton updater vs Brent's method) --> adding the changes to IRT Chatbots improves performance
]



== Item and model heteroscedasticity break different objectives

#figure(
  image("assets/02-dist_item_hetero.svg", width: 100%)+v(-7pt)+
  image("assets/02-dist_model_hetero.svg", width: 100%),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasing item-dependent (top) and model-dependent (bottom) noise; _none_ is the homoscedastic base scenario.],
)
<fig:heterosc>

A common heuristic for item selection methods is _separability_: items with high variance or discrimination.
However, this heuristic buckles when separability reflects item-specific (e.g., ambiguous questions) or model-specific (e.g., LLMs sampled at high temperatures) noise, rather than variance in model ability.
To ioslate these effects, we systematically vary noise across items (_Item hetero._) and across models (_Model hetero._), while models and items stay the same as in the base scenario.

#paragraph[Item heteroscedasticity] breaks score estimation.
When harder items have noisier scores, 13 methods at least double their model MAE, while random sampling stays at 0.016 (@tab:res_bench_mae).
Ranking is not hurt: the average Kendall's $tau$ rises slightly, but so does that of random sampling.
// , which at the strongest noise level overtakes the average method (0.98 vs. 0.93).
We hypothesize that these methods select the noisy hard items because noise looks like informativeness, which makes the selected subset harder than the benchmark and biases the score, but shifts all models alike and so preserves their order.

#changed[
@tab:diagnostics dissects the methods whose model MAE grows the most.
They select items by metric spread, embedding diversity, or difficulty and average the observed scores without weights.
Noisy items have a larger metric spread and stand out in embedding space, so under item heteroscedasticity these methods move further towards hard items, and the bias of the selected subset grows accordingly.
Selecting hard items is not harmful by itself, though: Scales++ selects similarly hard items but weights each item by the size of its cluster, and its model MAE stays low.
The problem is therefore a skewed selection combined with an unweighted estimator.

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left,) + (center,) * 5,
    toprule(),
    table.cell(rowspan: 2, align: horizon, strong[Method]),
    table.cell(colspan: 2, strong[Item easiness]),
    table.cell(colspan: 2, strong[Model\ MAE]),
    table.cell(rowspan: 2, align: horizon, strong[Noisy $-$\ other]),
    strong[Base], strong[ItemH.], strong[Base], strong[ItemH.],
    midrule(),
    ..("Random (uniform)", "Metric Average (difficulty)", "DiffUse", "SMART Filtering", "Scales++", "Fluid Benchmarking (CAT)", "ATLAS (CAT)").map(m => {
      let d = data_diag.at(m)
      (
        m,
        fmt(d.at("base").lat_sel), fmt(d.at("Item heteroscedasticity 3").lat_sel),
        fmt(d.at("base").mae_model, digits: 3), fmt(d.at("Item heteroscedasticity 3").mae_model, digits: 3),
        fmt(d.at("Model heteroscedasticity 3").noisy_gap, digits: 3),
      )
    }).flatten(),
    bottomrule(),
  ),
  placement: top,
  caption: [Diagnostics for the strongest item heteroscedasticity (_Item h._) and model heteroscedasticity. _Easiness of selected items_ is the average item easiness $d_x$ of the evaluated items (0 for the whole benchmark; -- for methods that do not report their items). _Noisy $-$ other_ is the signed error of the benchmark score of models with above-average noise minus that of the other models under model heteroscedasticity. Budgets below 100%.],
)
<tab:diagnostics>
]

#paragraph[Model heteroscedasticity] breaks ranking estimation.
When some models have noisier scores, the average model MAE rises only slightly on average.
Instead, 24 methods lose more on Kendall's $tau$, compared to random sampling, and the share of methods ranking worse than random grows from 35% to 55% (@tab:res_tau).
Ranking the top models suffers most, with 30 methods worsening on weighted $tau$ (@tab:res_wtau).
The largest losses are for latent-ability methods, e.g., Fluid Benchmarking (CAT) drops from $tau$=0.83 to 0.42 and IRT Chatbots from weighted $tau$=0.91 to 0.64.
We hypothesize that zero-mean noise leaves average scores unbiased, but methods that fit a shared ability scale with a single noise level mistake the extra noise of some models for differences in ability, which reorders them.

#changed[
The methods that lose most evaluate models on items skewed in difficulty, either the same hard subset for all models (Metric Average, DiffUse) or a different adaptive subset for each model (Fluid Benchmarking, ATLAS).
This matters because noise changes how strongly a score reacts to item difficulty.
With $v_(m,x) = "clip"(theta_m + d_x + epsilon, 0, 1)$ and $epsilon tilde cal(N)(0, sigma_m^2)$, the sensitivity of the expected score to the item easiness is
$
(partial EE[v_(m,x)]) / (partial d_x) = P(0 < theta_m + d_x + epsilon < 1),
$
which shrinks as $sigma_m$ grows: a very noisy model scores close to 0.5 on every item.
A subset whose average easiness differs from the benchmark thus shifts the estimate of each model by an amount proportional to its sensitivity.
With homoscedastic noise all models shift by similar amounts and keep their order, but with model-dependent noise the clean models shift more than the noisy ones, which reorders them (last column of @tab:diagnostics).

To test this causally, we remove all method machinery and evaluate all models on the same random items drawn only from the hardest or the easiest half of the benchmark (@tab:abl_difficulty).
Difficulty skew alone reproduces the failure: it does not hurt ranking under homoscedastic noise, but it does under model heteroscedasticity, while random sampling does not degrade.

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left,) + (center,) * 5,
    toprule(),
    [], strong[Base], strong[ItemH. 3], strong[ModelH. 1], strong[ModelH. 2], strong[ModelH. 3],
    ..(("corr_wtau", [Weighted $tau$ #sym.arrow.t]), ("mae_model", [model MAE #sym.arrow.b])).map(k => (
      table.cell(colspan: 6, emph(k.at(1))),
      ..("random", "hardest half", "easiest half").map(sel => (
        h(5pt) + sel,
        ..("base", "Item heteroscedasticity 3", "Model heteroscedasticity 1", "Model heteroscedasticity 2", "Model heteroscedasticity 3").map(sc =>
          round(data_abl_difficulty.at(sc).at(sel).at(k.at(0)), digits: if k.at(0) == "mae_model" { 3 } else { 2 })
        ),
      )).flatten(),
    )).flatten(),
    bottomrule(),
  ),
  placement: top,
  caption: [Ablation with difficulty-skewed selection and no method machinery: all models are evaluated on the same random items drawn from all items (_random_), from the hardest half, or from the easiest half, and scored by the mean.],
)
<tab:abl_difficulty>
]

Robustness to heteroscedastic noise thus depends on the objective, and methods should be validated on data whose noise varies across both items and models, as is common when difficulty and annotation ambiguity go together, or when some models give less stable outputs #TODO[cite].

== Faulty automated metrics break methods

#figure(
  image("assets/02-dist_metric_noise.svg"),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasingly noisy automated metric; _none_ is the base scenario.],
)
<fig:metric_noise>



Many methods use an automated metric as a cheap proxy for human scores, either to select items or to correct the final estimate.
While methods assume that the metric is reliable, in practice, NLP benchmarks often rely on imperfect metrics like COMET #citep("rei2020comet") or LLM-as-a-judge #citep("zheng2023judging").
We study this effect by manipulating metric noise through a $sigma$  parameter, ranging from 0.05 (base) to 0.4.

In @fig:metric_noise, random sampling does not use the metric and stays constant.
// Thirteen methods lose more than 0.03 $tau$ between $sigma = 0.05$ and $sigma = 0.4$ (@tab:res_tau).
Even the strongest method in the base scenario, 100 Instances, worsens from $tau$=0.98 to 0.86, close to random sampling (@tab:res_tau).
Some methods that use the metric only for selection, such as ATLAS, even estimate the benchmark score more accurately with a noisier metric (@tab:res_bench_mae).
We hypothesize that a noisy metric makes their selection closer to random and thus less biased.

The gains reported for metric-based methods therefore largely reflect the quality of the metric, and should be read as an upper bound when the metric is less reliable on the target domain than where it was validated.

#changed[
How much a method suffers depends on how it uses the metric.
Consider estimating the benchmark score $mu_m$ from a random subset $S$ of items with a metric-based prediction $f$:
$
hat(mu)_m = underbrace(1/(|cal(X)|) sum_(x in cal(X)) f(x), "prediction") + underbrace(1/(|S|) sum_(x in S) (v_(m,x) - f(x)), "correction").
$
With the correction term, the estimator is unbiased for any $f$, and with the best linear $f$ its variance is about $(1 - r^2)$ times that of random sampling, where $r$ is the correlation between metric and human scores.
A worse metric thus makes it approach random sampling from below, but not fall behind it.
Without the correction term, any error of the metric passes directly into the estimate.
@tab:metric_noise shows this split: Misses the Mark uses the correction term and stays below random sampling at every noise level, while SparseEval predicts scores from the metric without a correction and falls behind random sampling once the metric is noisy.
Metric Variance uses the metric only to select items and becomes more accurate with a noisier metric, consistent with our hypothesis above.

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left,) + (center,) * 5,
    toprule(),
    strong[Method], strong[$sigma$ = 0.05], strong[0.5], strong[1], strong[2],
    [],
    midrule(),
    [$r$ (metric, human)], ..("base", "Metric noise 0.5", "Metric noise 1.0", "Metric noise 2.0").map(sc => round(data_metric_r.at(sc).r)), [],
    ..(
      ("Random (uniform)", [Random sampling]),
      ("Misses the Mark (AIPW)", [Misses the Mark]),
      ("SparseEval", [SparseEval]),
      ("Metric Variance", [Metric Variance]),
    ).map(m => (
      m.at(1),
      ..("base", "Metric noise 0.5", "Metric noise 1.0", "Metric noise 2.0").map(sc => round(data_results.at(m.at(0)).at(sc).mae_model, digits: 3)),
      [],
    )).flatten(),
    bottomrule(),
  ),
  placement: top,
  caption: [model MAE #sym.arrow.b with increasing metric noise $sigma$ for a method with a correction term (Misses the Mark), one without (SparseEval), and one that uses the metric only for selection (Metric Variance). The first row is the item-level Pearson correlation between metric and human scores.],
)
<tab:metric_noise>
]

== Annotator drift breaks methods

#figure(
  image("assets/02-dist_annot_strict.svg")+v(-7pt)+
  image("assets/02-dist_annot_inconsistency.svg")+v(-7pt)+
  image("assets/02-dist_annot_replacement.svg"),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasingly strict, inconsistent, and replaced annotators (left to right); _none_ is the base scenario.],
)
<fig:annot_drift>

Many efficient evaluation methods assume that annotators behave the same throughout an annotation session, but work shows annotator behavior can change over time #citep("kiritchenko-mohammad-2017-best", "abercrombie-etal-2023-temporal").#footnote[For example, due to priming effects #citep("vriezen1995priming")]
We simulate three such cases: annotators becoming stricter, less consistent, or replaced over time.

As @fig:annot_drift shows, stricter annotators worsens model MAE across all methods.
// of random sampling increases from 0.018 to 0.164, and the median across methods is 0.168.
Only two methods stay at low error: CollabEval, which relies on the automated metric that in our simulation is computed from the undrifted scores, and Scaling Law IRT Recovery.
Five arena-style and bandit methods (Adaptive-Arena and its A-optimality variant, Arena-Lite, UCB, and Just Enough Data) follow closely.
They are not robust to drift, though: they take items in dataset order, which in our simulation is also the annotation order, so they only see the early items annotated before annotators became much stricter.
Less consistent annotators instead degrade the ranking: $tau$ drops by 0.148 on average,, while replacing annotators has barely any effect.
#changed[This is a property of our scenario rather than robustness of the methods: each item is annotated by a single annotator for all models, so the annotator's bias shifts all models equally and does not change their order, and averaged over many items the biases cancel out.
The replacement rate only changes which annotator is drawn, not the distribution of biases, so all replacement levels are statistically almost identical.]

No method corrects for annotator drift, which is expected, as none models the annotation process; the methods that are least affected either benefit from a metric that does not drift or only see items annotated before the drift sets in.
Drift thus has to be handled when collecting annotations, for example by randomizing the order of items and models, rather than by the choice of efficient evaluation method.

#changed[
Drift is a time effect.
If item $x$ is annotated at time $t_x in [0, 1]$, the observed score is
$
tilde(v)_(m,x) &= "clip"(v_(m,x) + b_(a_x)- delta_"strict" t_x \
&#h(15pt)+ cal(N)(0, (tau + delta_"incons" t_x)^2), 0, 1),
$
so averaging the observed scores of items with average annotation time $overline(t)$ biases the benchmark score by about $-delta_"strict" overline(t)$, and adds noise that grows with $overline(t)$.
Methods that take items in dataset order mostly see early items with a small $overline(t)$, which explains why they look robust.
To test this, we rerun them with shuffled items (@tab:abl_order): their advantage disappears and they match random sampling.

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left,) + (center,) * 4,
    toprule(),
    table.cell(rowspan: 2, align: horizon, strong[Method]),
    table.cell(colspan: 2, strong[Strict: bench. MAE #sym.arrow.b]),
    table.cell(colspan: 2, strong[Incons.: $tau$ #sym.arrow.t]),
    strong[Dataset], strong[Shuffled], strong[Dataset], strong[Shuffled],
    midrule(),
    ..("UCB", "Arena-Lite", "Adaptive-Arena").map(m => (
      m,
      round(data_abl_order.at("Annotator strict 3").at(m).dataset.mae_model, digits: 3),
      round(data_abl_order.at("Annotator strict 3").at(m).shuffled.mae_model, digits: 3),
      round(data_abl_order.at("Annotator inconsistency 3").at(m).dataset.corr_tau),
      round(data_abl_order.at("Annotator inconsistency 3").at(m).shuffled.corr_tau),
    )).flatten(),
    [Random sampling],
    table.cell(colspan: 2, round(data_diag.at("Random (uniform)").at("Annotator strict 3").mae_model, digits: 3)),
    table.cell(colspan: 2, round(data_diag.at("Random (uniform)").at("Annotator inconsistency 3").corr_tau)),
    bottomrule(),
  ),
  placement: top,
  caption: [Methods that take items in dataset order (= annotation order) with the original and shuffled item order, under the strongest annotator strictness and inconsistency. Budgets below 100%.],
)
<tab:abl_order>
]

= Which Efficient Evaluation Method\ Should One Use?
<sec:which_to_use>

#changed[
The failure modes above follow from assumptions that can mostly be checked before the evaluation starts, often on a small pilot sample with full human annotation.
@tab:which_to_use turns them into a checklist, with uniform random sampling as the safe default.

#figure(
  table(
    columns: (1fr, 1.2fr, 1.2fr),
    align: left + horizon,
    toprule(),
    strong[Condition (how to check)], strong[Avoid], strong[Prefer],
    midrule(),
    [Few models, e.g. < 20 (count)],
    [Methods fitting item parameters on the evaluated models, e.g. IRT Chatbots, Tailored Benchmarks, ATLAS],
    [Random sampling, or item parameters fitted on a larger external population of models],

    [Unreliable metric (correlation with human scores on a pilot)],
    [Metric-based prediction without correction, e.g. SparseEval, mRMR, 100 Instances],
    [Estimators with a correction term, e.g. Misses the Mark; random sampling],

    [Reliable metric (same)],
    [],
    [Ranking: SparseEval, mRMR, Metric Consistency; item scores: 100 Instances, Cost-Efficient Estimation],

    [Noise varies across items (score variance per item on a pilot)],
    [Unweighted selection by spread, diversity, or difficulty, e.g. Metric Average, DiffUse, SMART Filtering],
    [Same random items for all models, or reweighted subsets, e.g. Scales++, Anchor Points],

    [Noise varies across models (score variance per model on a pilot)],
    [Difficulty-skewed or per-model adaptive subsets, e.g. Metric Average, DiffUse, Fluid Benchmarking, ATLAS],
    [Same random items for all models],

    [Human annotation over a long session (annotation logs)],
    [Taking items in dataset order],
    [Randomize the order of items and models; no method corrects drift],
    bottomrule(),
  ),
  placement: top,
  scope: "parent",
  caption: [Checklist for choosing an efficient evaluation method. Each condition corresponds to a failure mode in the previous section and can be checked before or early in the evaluation.],
)
<tab:which_to_use>
]

= Conclusion

#changed[
Efficient evaluation methods promise accurate scores and rankings at a fraction of the cost, but few of them beat uniform random sampling across objectives, and their failures are predictable.
Item-parametric methods break with few models because their item parameters cannot be estimated from a handful of responses.
Difficulty-skewed subsets bias scores under item-dependent noise and reorder models under model-dependent noise.
Metric-based prediction is only as good as the metric unless it is corrected with human scores.
No method handles annotator drift.
Since each failure traces back to an assumption that can be checked before the evaluation, practitioners can choose a method based on their setting, and method developers can test their methods against the scenarios that break them.
]

#heading(numbering: none)[Ethics and AI Use]

Conceptualization, paper writing, and experiment code was done solely by humans.
#TODO[update: the blue additions and the analysis scripts (`scripts/04-results_meta.py`, `scripts/06-*.py`) were drafted with an AI assistant]
Re-implementation of efficient evaluation methods was done by AI agents given access to the official papers' code, whenever available and is verified in @sec:reimplementation.
We foresee no ethical issues.

#heading(numbering: none)[Limitations]

EfficientEvalBench relies on synthetic scenarios to evaluate methods, which flaunts some ecological validity.
To ground the tested dimensions of our benchmark, we select axes that commonly appear in realistic evaluation constraints: model count, heteroscedasticity, imperfect metrics, and annotator drift.
We are excited about the possibility for future work to instantiate and analyze these dimensions in more ecologically valid settings (e.g., benchmarks, leaderboards) to establish their importance beyond our work.

Further, we acknowledge that there are likely other drivers of performance degradation that our work does not test, including diversity, model-item correlations, and saturation.
We release all of our code to facilitate these efforts#changed[.]

Finally, the authors of this work are also authors of some of the included works.
However, no special treatment was given to these methods when designing evaluation scenarios.

#{
  // pagebreak()
  add-bib-resource(read("bibliography.bib"))
  add-bib-resource(read("assets/papers.bib"))
  print-acl-bibliography()
}

#show: appendix
#set page(columns: 1)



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
    row-gutter: -3.2pt,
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
  caption: [Efficient evaluation for *top-model ranking* (weighted Kendall $tau$ #sym.arrow.t with weights $1/"rank"$).]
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
          x.Paper + " " + citep(x.bibtex),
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

#changed[
The base scenario has 16 models, 500 items, continuous scores in $[0, 1]$, homoscedastic noise, an automated metric with noise $sigma$ = 0.05, and no annotator effects.
Each other scenario changes one factor of the base scenario (@tab:scenarios); the _16 models_ scenario is identical to the base scenario.
Each scenario is generated with 5 data seeds, each method is run with budgets of 10%, 20%, ..., 100% of all model-item pairs, and reported numbers average over budgets and data seeds.

#figure(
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
    [Annot. repl. 1, 2, 3], [Pool of 5 annotators with bias $b tilde cal(N)(0, 0.15^2)$ and noise $tau tilde U(0.02, 0.2)$; each item replaces a random annotator with probability 0.05, 0.1, 0.2.],
    [Binary, Likert], [Scores rounded to $\{0, 1\}$ or $\{0, 0.25, 0.5, 0.75, 1\}$.],
    bottomrule(),
  ),
  placement: auto,
  caption: [All _EfficientEvalBench_ scenarios. In the annotator scenarios, 5 annotators with noise $tau$ = 0.05 and no bias annotate items in dataset order unless stated otherwise.],
)
<tab:scenarios>
]

= Method Description
<sec:methods_description>

#changed[
@tab:papers_overview summarizes the properties of all methods, and we briefly describe each below.

#list(
  ..data_papers
    .filter(x => x.at("Implemented", default: false))
    .map(x => [*#x.Methodname* #citep(x.bibtex). #x.Method])
)
]


= Data Generation

#changed[
@fig:synth_data_gen shows the generative process.
Model abilities are drawn as $theta_m tilde "clip"(cal(N)(0.7, 0.25^2), 0, 1)$ and item easiness as $d_x tilde cal(N)(0, 1)$.
The noise has standard deviation equal to the average ability, multiplied by the heteroscedasticity factors, which are normalized to an average of 1 so that heteroscedasticity changes how the noise is distributed but not its average level.
Scores and metric scores are clipped to $[0, 1]$.
Item embeddings are a fixed random projection of the vector of clean scores of all models plus small Gaussian noise.
In the annotator scenarios, items are annotated in dataset order, each by one annotator for all models; methods only see the observed scores, while meta-evaluation uses the clean scores.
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
        Generative process for synthetic _EfficientEvalBench_ scores of model $m$ on item $i$ at annotation time $t_i in [0, 1]$.
        Setting $gamma_"model" = gamma_"item" = 0$ recovers homoscedastic noise, and setting the annotator terms to $0$ yields the clean score $y_(m,i)^*$.
      ],
      block(width: 100%, inset: (y: 8pt))[
        #set text(size: 10.5pt)
        $
          y_(m,i)
          &= clr(cmodel, overbrace(theta_m, lbl("model ability")))
          + clr(citem, underbrace(d_i, lbl("item easiness")))
          + cal(N)(
            0,
            clr(cmodel, overbrace(e^(gamma_"model" theta_m), lbl("model hetero.")))
            dot clr(citem, underbrace(e^(-gamma_"item" d_i), lbl("item hetero.")))
          )
          + clr(cannot, overbrace(b_(a_i) - delta_"strict" t_i, lbl("annotator bias & strictness")))
          + clr(cannot, underbrace(cal(N)(0, (tau + delta_"incons" t_i)^2), lbl("annotator inconsistency")))
          \
          #v(6pt)
          hat(y)_(m,i)
          &= y_(m,i)^*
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
The full report, including the methods that could not be checked, is in the repository (`repro/REPORT.md`).
#TODO[short table of the verdicts per method]
]