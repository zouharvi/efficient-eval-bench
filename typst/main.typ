#import "lucky-icml/icml.typ": icml2027
#import "@preview/booktabs:0.0.4": *
#show: booktabs-default-table-style
#import "macros.typ": *
#show "https://": ""
#set math.equation(numbering: "(1)")
#show table.cell: text.with(size: 9pt)
#set footnote.entry(clearance: 0.4em)

#let ANONYMOUS = sys.inputs.at("preprint", default: "false") != "true"

#let data_meta = toml("assets/04-results_meta.toml")
#let data_abl_models = toml("assets/06-ablation_model_count.toml")
#let data_abl_difficulty = toml("assets/06-ablation_difficulty.toml")
#let data_abl_order = toml("assets/06-ablation_annotation_order.toml")
#let data_diag = toml("assets/06-diagnostics.toml").method
#let data_metric_r = toml("assets/06-metric_correlation.toml")

// Hofmann et al., (2025)
#let citet = cite.with(form: "prose")
// (Hofmann et al., 2025)
#let citep = cite.with()

#page(height: auto, margin: 1cm)[
  #set text(fill: red)
  = Writing
  - Write in textbook, not paper style. Don't add extra statements just to defend from reviewers.\ Remember to *#underline[KISSS]*: Keep it simple, short, and stupid. It's fine to sacrifice some accuracy in favor of enjoyable-to-read text.
  - Use one sentence per line in code.
  - Feel free to edit things directly if you're certain. When you make a change, make sure that the layout is not broken.
  - Don't use em-dash---I know, I miss it too #emoji.face.tear.smile.
  - Avoid abbreviations unless they occur many (>10) times in the paper. LLM is fine but spell out "machine translation" for easier reading experience.
  - Use "model" instead of "system"
  - Use e.g. without comma
  - Don't use contractions: don't $arrow$ do not
  - Don't use LLM for writing. People can tell.
]


#let affls = (
  todo: ("TODO",),
)
#let authors = (
  (
    name: "TODO",
    affl: ("todo",),
    email: "vzouhar@ethz.ch",
  ),
)

#show: icml2027.with(
  title: [_EfficientEvalBench_: When and How Efficient Benchmarking Fails],
  authors: (authors, affls),
  abstract: [
    Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, yet practitioners still largely rely on exhaustive evaluation or uniform random sampling from large benchmarks.
    To test whether this skepticism is warranted, we unify diverse efficient evaluation approaches under a common scenario-based framework and benchmark them across four objectives: item-level score estimation, model-level score estimation, global model ranking, and top-weighted model ranking.
    We find that most methods outperform random sampling by only a slim margin and at times, can even increase estimation variance.
    Worse, they break predictably under realistic evaluation scenarios, such as evaluating only a few models, presence of heteroscedastic noise, use of flawed automated metrics, or annotator drift.
    By connecting these failure modes to the implicit assumptions of each method, we provide guidelines for when to use efficient evaluation in practice and which method to choose.
  ],
  bibliography: bibliography(("bibliography.bib", "assets/papers.bib")),
  accepted: if ANONYMOUS { false } else { none },
  appendix: include "appendix.typ",
)

#show figure: set text(size: 8pt)
#set enum(indent: 0pt)
#set list(indent: 0pt)
#set figure(gap: 0pt)
#show heading.where(level: 5): x => paragraph(x.body)

= Introduction

Evaluating frontier generative models at scale is expensive, whether the bottleneck is inference compute across massive benchmarks @bommasani2023holistic @mcfadyen2026inference or the cost of human evaluation @snow2008cheap.#if not ANONYMOUS {
  footnote[
    Code: https://github.com/zouharvi/efficient-eval-bench \
    Public benchmark: https://efficient-eval-bench.vilda.net \
    Dataset: https://hf.co/datasets/zouhar/efficient-eval-bench
  ]
}
To manage costs, methods for _efficient evaluation_ have been developed that work by estimating model scores and rankings from only a small fraction of overall possible evaluations.
However, despite promising budget reductions, these methods seem to have seen little adoption in practice, where evaluators still overwhelmingly rely on exhaustive evaluation or random subsampling.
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
Evaluated your methods broadly across many varying scenarios, rather than on handful of existing benchmarks. #TODO[Nishant: Assuming this will become more specific anyway. This could be a good time to advocate for our synthetic/simulated scenarios since you can bake in priors, generate data at scale, etc.]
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

Most efficient evaluation methods optimize the evaluation process of models by selecting a subset of items (sometimes referred to as a _coreset_) from the full test set or benchmark @pmlr-v139-kossen21a @hofmann2025fluid. #changed[The goal is to cut evaluation cost while keeping the model scores and rankings close to those on the full benchmark @purificato2026selectlabelevaluateactive.]
#TODO[Nishant: Probably need to add why? Reducing costs while preserving XYZ]

//(as shown in #ref(<fig:efficient_eval_intro>)).

Several studies empirically compare some efficient evaluation methods.
#citet(<Ruan_Pu_Gao_Wan_Zhu_2024>) show that micro-benchmarks often fail to preserve model rankings and that random sampling is often competitive.
@Gusev_2026 compare dataset selection strategies and find that their advantages over random sampling depend on the domain.
Similarly, #citet(<she2026efficientbenchmarkingproductionstudy>) compare fixed and adaptive evaluation strategies in a production setting.
#citet(<zhang2026benchmarkpredictionfewerdata>) evaluate 11 benchmark prediction methods across 19 benchmarks and show that random sampling with regression outperforms most selectors and that all methods degrade when extrapolating to stronger models.
Closest to our goal, #citet(<krumdick2026costefficientestimationgeneralabilities>) introduce the WILD dataset, which is a collection of many existing datasets where efficient evaluation methods can be tested.

Different from these works, EfficientEvalBench relies on controlled evaluations to identify drivers of poor performance, such as model sample size, heteroscedasticity, and annotator drift.
Further, our meta-evaluation extends to 49 methods, while existing work considers just a handful.

= Problem

We consider the following problem statement for efficient evaluation, where sequentially a model is chosen to be evaluated on an item, as sketched in @fig:efficient_eval_intro.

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

#TODO[Nishant: Would be great to give an example of why we want to do this. Item-level score estimation for identifying benchmark splits, score/rank efficiency, etc.]

#noindent
*Item-level Score Estimation*:
Evaluates score estimation error across all model-item pairs using Item MAE:
$
limits("MAE")_"item" = 1 / (|cal(M)| |cal(X)|) sum_(m in cal(M)) sum_(x in cal(X)) |hat(v)_(m, x) -v_(m, x)|
#h(10pt)
$
#changed[Useful for finding which items a model fails on or for building a harder benchmark split.]

#noindent
*Model-level Score Estimation*:
Evaluates point-estimation error on overall model capability across the whole benchmark using Model MAE:
$
limits("MAE")_"model" = 1 / (|cal(M)|) sum_(m in cal(M)) |hat(mu)_m - mu_m|
$
#changed[Useful for reporting the accuracy of a model in a paper or for checking whether it passes a quality threshold for deployment.]

#noindent
*Global Model Ranking*:
Evaluates global pairwise ordering agreement between estimated and true model ranking using Kendall's $tau$ (akin to Spearman correlation)
#changed[.
Useful for ordering all submissions to a shared task.]

#v(5pt)
#noindent
*Top-Weighted Model Ranking*:
Evaluates ranking quality using Weighted Kendall's $tau_w$, which gives greater weight to agreement near the top of the leaderboard with weight $1/"rank"^2$.
#changed[Useful for picking the best model to deploy, where the order of the weak models does not matter.]
]


// #TODO[process this]
// Several related but distinct goals fall outside our formulation.

Related, but outside of our scope is finding difficult or adversarial examples.
Some works select items $x in cal(X)$ to maximally challenge models rather than to estimate rankings efficiently @proietti-etal-2025-estimating @xu2026searchinginternetchallengingbenchmarks.
These push evaluation into a specific capability territory and do not minimize cost under a ranking-quality constraint.
// - Metric and annotation design: We treat $"eval"$ as given questions of which metric to use, inter-annotator agreement, or human vs.\ automatic evaluation quality are orthogonal to the efficiency of the sampling policy $pi$.
// - Fixed-split benchmark design: Works that curate a single representative subset of $cal(X)$ once, before evaluation, are a degenerate case: the budget $B$ is fixed and $pi$ is non-adaptive. Representative coverage can be expressed as a specific instantiation of $"Utility"$, but the policy is not learned or optimized online.

#let data_papers = toml("assets/papers.toml").papers
#let data_results = toml("assets/01-results_all.toml")


===== Efficient Evaluation Methods $pi, delta$.
We consider #data_results.len() various methods from #data_papers.filter(x => x.Implemented).len() published papers, which vary across bandit algorithms, Item Response Theory models, or other competition modelling.
For example, a method may choose to evaluate models on most diverse items or prioritize evaluating models with highest ranking uncertainty.
See @sec:methods_description for full descriptions of all methods.

#TODO[Nishant: If we have space, it would be great to add a table with a categorization of the methods, a description, and representative citations (even if we can't show all 49)]

===== The _EfficientEvalBench_ scenarios.
We release a large dataset that can be used to meta-evaluate methods for efficient evaluation.
It consists of #data_results.at("Metric Variance").len() "scenarios" designed to stress-test common assumptions of efficient evaluation methods, such as noisy annotations, low model count, or reliable proxy metrics.
See @sec:scenarios_all for full descriptions of all EfficientEvalBench scenarios.

#TODO[Nishant: Slightly concerned that this is the main method/contribution of this paper and we aren't really describing it]

= Results

@fig:dist_global summarizes all methods, each averaged over the _EfficientEvalBench_ scenarios.
Most methods rank models better than uniform random sampling, 30 of 49 for Kendall's $tau$ and 32 for weighted $tau$.
// , but only five and three of them by more than 0.05.
Estimating scores is harder: only 14 methods have a lower item-level MAE than random sampling, and only 12 a lower model MAE.

Different objectives require different methods and there is no clear winner.
Indeed, there is a general tradeoff between methods good for item-level prediction and for methods that optimize finding model ranking, as per @tab:results_meta_meta.

#let objectives = (
  ("corr_tau", h(-1pt)+[Standard\ Ranking]),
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

Item-parametric methods draw from techniques in educational testing, estimating item properties such as difficulty and discrimination using hundreds or thousands of students @lord2012applications.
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
  image("assets/02-dist_item_hetero.svg", width: 100%)+v(-12pt)+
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

Robustness to heteroscedastic noise thus depends on the objective, and methods should be validated on data whose noise varies across both items and models, as is common when difficulty and annotation ambiguity go together, or when some models give less stable outputs#TODO[cite].

#TODO[Nishant: If I'm understanding this follow-up experiment/ablation correctly, you are basically showing how our sampling procedure connects noise to the difficulty of the item. Then when you do the evaluations on the easier/harder subsets, you are finding that the subsets without extra noise is better. But this seems to be attributing how our sampling procedure is breaking the methods, not why the methods break.

Can we connect it more strongly to the assumptions of the models you brought up? I think Metric Average and DiffUse already have the results there, since you are saying that they prioritize difficult items but we are showing difficulty is not the only metric you need to optimize for. Then for Atlas/Fluid Benchmarking, is there any evidence to show why difficulty noise would confuse these methods when they do model-specific sampling?
]

== Faulty automated metrics break methods

#figure(
  image("assets/02-dist_metric_noise.svg"),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasingly noisy automated metric; _none_ is the base scenario.],
)
<fig:metric_noise>



Many methods use an automated metric as a cheap proxy for human scores, either to select items or to correct the final estimate.
While methods assume that the metric is reliable, in practice, NLP benchmarks often rely on imperfect metrics like COMET @rei2020comet or LLM-as-a-judge @zheng2023judging.
We study this effect by manipulating metric noise through a $sigma$  parameter, ranging from 0.05 (base) to 0.4. #TODO[Nishant: higher means more noise? let's spell this out]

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

#TODO[Nishant: this equation is not clicking that well with me. can we spell out briefly how we derived this? or is this based on a prior paper someone can look at? | Vilém: it's actually just standard Prediction Powered Inference. So it *is* correct. I'm just not sure what its meaning is here.]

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
  image("assets/02-dist_annot_strict.svg")+v(-12pt)+
  image("assets/02-dist_annot_inconsistency.svg")+v(-12pt)+
  image("assets/02-dist_annot_replacement.svg"),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasingly strict, inconsistent, and replaced annotators (left to right); _none_ is the base scenario.],
)
<fig:annot_drift>

Many efficient evaluation methods assume that annotators behave the same throughout an annotation session, but work shows annotator behavior can change over time @kiritchenko-mohammad-2017-best @abercrombie-etal-2023-temporal.#footnote[For example, due to priming effects @vriezen1995priming]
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

#TODO[Nishant: This again seems like a property of our sampling procedure versus properties of the methods?]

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
  caption: [Checklist for choosing an efficient evaluation method. Each condition corresponds to a failure mode in the previous section and can be checked before or early in the evaluation.]+TODO[Vilém: this table is actually not that bad (if it's simplified and has 1/2 suggestions per node). But I wonder if it'd make sense to put it in a decision tree?],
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

#heading(numbering: none)[Limitations]

EfficientEvalBench relies on synthetic scenarios to evaluate methods, which flaunts some ecological validity.
To ground the tested dimensions of our benchmark, we select axes that commonly appear in realistic evaluation constraints: model count, heteroscedasticity, imperfect metrics, and annotator drift.
We are excited about the possibility for future work to instantiate and analyze these dimensions in more ecologically valid settings (e.g., benchmarks, leaderboards) to establish their importance beyond our work.

Further, we acknowledge that there are likely other drivers of performance degradation that our work does not test, including diversity, model-item correlations, and saturation.
We release all of our code to facilitate these efforts#changed[.]

Finally, the authors of this work are also authors of some of the included works.
However, no special treatment was given to these methods when designing evaluation scenarios.

#heading(numbering: none)[AI Disclosure Statement]

An AI assistant drafted portions of the manuscript and the analysis scripts.
AI agents re-implemented efficient evaluation methods using the original authors' code when available.
@sec:reimplementation describes the verification procedure.

#heading(numbering: none)[Impact Statement]

This paper presents work whose goal is to advance the field of Machine
Learning. There are many potential societal consequences of our work, none
which we feel must be specifically highlighted here.
