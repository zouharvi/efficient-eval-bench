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

#set enum(indent: 0pt)
#set list(indent: 0pt)
#set figure(gap: 0pt)
#show heading.where(level: 5): x => paragraph(x.body)

#abstract[
  Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, yet practitioners still largely rely on exhaustive evaluation or uniform random sampling from large benchmarks.
  To test whether this skepticism is warranted, we unify diverse efficient evaluation approaches under a common scenario-based framework and benchmark them across four objectives: item-level score estimation, benchmark-level score estimation, global model ranking, and top-weighted model ranking.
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



= Introduction

Evaluating frontier generative models at scale is expensive, whether the bottleneck is inference compute across massive benchmarks #cite("bommasani2023holistic", "mcfadyen2026inference") or the cost of human evaluation #cite("snow2008cheap").
To manage costs, methods for _efficient evaluation_ have been developed that work by estimating model scores and rankings from only a small fraction of overall possible evaluations.
However, despite promising budget reductions, these methods seem to have seen little adoption in practice, where evaluators still overwhelmingly rely on exhaustive evaluation or random subsampling .
This adoption gap likely stems from two concerns: 1) the engineering overhead of deploying complex efficient evaluation pipelines, and 2) a suspicion that the resulting estimates cannot be trusted.

#figure(
  caption: [Performance of 49 efficient evaluation methods on four objectives: item-level score MAE #sym.arrow.b, benchmark-level score MAE #sym.arrow.b, model ranking (Kendall's $tau$ #sym.arrow.t), and top-weighted model ranking (weighted $tau$ #sym.arrow.t), each averaged over all _EfficientEvalBench_ scenarios. Green: methods better than uniform random sampling, red: worse. Most methods estimate scores worse than random sampling, and fewer than 40% rank models worse.]+TODO[image "model ranking" subtitle -> correlation; "avg." full stop; what happened to tails? also make a bit more transparent and overlay "stacked dots" for each method]+TODO[Nishant: let's change red/green to other colors for color blind accessibility?],
  placement: top,
  image("assets/03-dist_global.svg")
)
<fig:dist_global>



//In this work, we show that practitioners' skepticism is well-founded.
Despite the wealth of efficient evaluation methods, they are rarely compared together against strong baselines from adjacent literature or tested outside favorable setups. We present *EfficientEvalBench*, a unified benchmark for efficient evaluation methods across four efficiency objectives: _item-level score estimation_, _benchmark-level score estimation_, _global model ranking_, and _top-weighted model ranking_.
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
*Benchmark-level Score Estimation*:
Evaluates point-estimation error on overall model capability across the whole benchmark using Benchmark MAE:
$
limits("MAE")_"benchmark" = 1 / (|cal(M)|) sum_(m in cal(M)) |hat(mu)_m - mu_m|
$

#noindent
*Global Model Ranking*:
Evaluates global pairwise ordering agreement between estimated and true model ranking using Kendall's $tau$ (akin to Spearman correlation)

#v(5pt)
#noindent
*Top-Weighted Model Ranking*:
Evaluates ranking quality using Weighted Kendall's $tau_w$, which gives greater weight to agreement near the top of the leaderboard.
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
Estimating scores is harder: only 14 methods have a lower item-level MAE than random sampling, and only 12 a lower benchmark MAE.

Performance also does not transfer between objectives.
#TODO[turn this into a 4x4 table so $rho$ is not in text. load automatically from `04-results_meta.toml`]
Across methods, the two ranking objectives agree almost perfectly (Spearman $rho = 0.96$) and the two scoring objectives moderately ($rho = 0.66$), but ranking quality is unrelated to benchmark MAE ($rho = -0.05$, with all objectives oriented so that higher is better), and methods with lower item-level MAE tend to rank worse ($rho = -0.36$).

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
  caption: [Item MAE #sym.arrow.b with growing number of evaluated models. Green: methods better than uniform random sampling, red: worse.],
)
<fig:model_count>

Item-parametric methods draw from techniques in educational testing, estimating item properties such as difficulty and discrimination using hundreds or thousands of students #citep("lord2012applications").
But in practice, NLP benchmarks assess a handful of models, muddying how well these methods can reliably estimate item-level scores.

@fig:model_count directly shows the consequence.
With 5 models, item-parametric methods estimate the benchmark score with an average error of 0.086, five times that of random sampling.
The gap narrows with more models but does not close, while random sampling (not modelling items) stays flat.

We hypothesize that with few models, the estimated item properties largely reflect noise, so the selected subset looks informative to the method but is not representative of the benchmark.
Item-parametric methods thus inherit the reliability of the model population they are fitted on, and when only a few models are compared, uniform random sampling is the safer default.

#TODO[assumption more formally? can we "prove" some link?]

#TODO[can we causally test the hypothesis by marking how "item-parametric" each method is?]

*Nishant:* (Antonio should cross-check, as I'm not sure if I have the right results) There are only two methods that are much worse than random with N=4 models and better than random with N=256 models --> I think this is the gap we care about. They are IRT Chatbots and Tailored Benchmarks, which rely on predictions from other models, explaining why they are stronger at higher N. Interestingly, Atlas works the same way as IRT Chatbots, but digging into the differences of the methods: Atlas uses 3PL and IRT uses 2PL; and they use different posterior sampling methods (Newton updater vs Brent's method) --> adding the changes to IRT Chatbots improves performance



== Item and model heteroscedasticity break different objectives

#figure(
  image("assets/02-dist_item_hetero.svg", width: 100%)+
  image("assets/02-dist_model_hetero.svg", width: 100%),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasing item-dependent (top) and model-dependent (bottom) noise; _none_ is the homoscedastic base scenario. Green: methods better than uniform random sampling, red: worse.]+TODO[shorter figures, fix out of bounds],
)
<fig:heterosc>

A common heuristic for item selection methods is _separability_: items with high variance or discrimination. 
However, this heuristic buckles when separability reflects item-specific (e.g., ambiguous questions) or model-specific (e.g., LLMs sampled at high temperatures) noise, rather than variance in model ability.
To ioslate these effects, we systematically vary noise across items (_Item hetero._) and across models (_Model hetero._), while models and items stay the same as in the base scenario.

#paragraph[Item heteroscedasticity] breaks score estimation.
When harder items have noisier scores, 13 methods at least double their benchmark MAE, while random sampling stays at 0.016 (@tab:res_bench_mae).
Ranking is not hurt: the average Kendall's $tau$ rises slightly, but so does that of random sampling.
// , which at the strongest noise level overtakes the average method (0.98 vs. 0.93).
We hypothesize that these methods select the noisy hard items because noise looks like informativeness, which makes the selected subset harder than the benchmark and biases the score, but shifts all models alike and so preserves their order.

#TODO[more rigor. can we dissect a specific method to show its suboptimality?]

#paragraph[Model heteroscedasticity] breaks ranking estimation.
When some models have noisier scores, the average benchmark MAE rises only slightly on average.
Instead, 24 methods lose more on Kendall's $tau$, compared to random sampling, and the share of methods ranking worse than random grows from 35% to 55% (@tab:res_tau).
Ranking the top models suffers most, with 30 methods worsening on weighted $tau$ (@tab:res_wtau).
The largest losses are for latent-ability methods, e.g., Fluid Benchmarking (CAT) drops from $tau$=0.83 to 0.42 and IRT Chatbots from weighted $tau$=0.91 to 0.64.
We hypothesize that zero-mean noise leaves average scores unbiased, but methods that fit a shared ability scale with a single noise level mistake the extra noise of some models for differences in ability, which reorders them.

#TODO[same; more rigor. can we dissect a specific method to show _why_ it fails?]

Robustness to heteroscedastic noise thus depends on the objective, and methods should be validated on data whose noise varies across both items and models, as is common when difficulty and annotation ambiguity go together, or when some models give less stable outputs #TODO[cite].

#TODO[let's have a "decision tree"-like advice in the next section @sec:which_to_use?]

== Faulty automated metrics break methods

#figure(
  image("assets/02-dist_metric_noise.svg"),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasingly noisy automated metric; _none_ is the base scenario. Green: methods better than uniform random sampling, red: worse.]+TODO[shorter figures],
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

#TODO[again, can we formalize this a bit and test the hypothesis rigorously? can we dissect a specific method to understand why it fails there? should be pretty straightforward here with expected error etc]

== Annotator drift breaks methods

#figure(
  image("assets/02-dist_annot_strict.svg")+
  image("assets/02-dist_annot_inconsistency.svg")+
  image("assets/02-dist_annot_replacement.svg"),
  placement: top,
  caption: [Item MAE #sym.arrow.b with increasingly strict, inconsistent, and replaced annotators (left to right); _none_ is the base scenario. Green: methods better than uniform random sampling, red: worse.]+TODO[shorter figures, fix out of bounds],
)
<fig:annot_drift>

Many efficient evaluation methods assume that annotators behave the same throughout an annotation session, but work shows annotator behavior can change over time #citep("kiritchenko-mohammad-2017-best", "abercrombie-etal-2023-temporal").#footnote[For example, due to priming effects #citep("vriezen1995priming")]
We simulate three such cases: annotators becoming stricter, less consistent, or replaced over time.

As @fig:annot_drift shows, stricter annotators worsens benchmark MAE across all methods.
// of random sampling increases from 0.018 to 0.164, and the median across methods is 0.168.
Only two methods stay at low error: CollabEval, which relies on the automated metric that in our simulation is computed from the undrifted scores, and Scaling Law IRT Recovery.
Five arena-style and bandit methods (Adaptive-Arena and its A-optimality variant, Arena-Lite, UCB, and Just Enough Data) follow closely.
They are not robust to drift, though: they take items in dataset order, which in our simulation is also the annotation order, so they only see the early items annotated before annotators became much stricter.
Less consistent annotators instead degrade the ranking: $tau$ drops by 0.148 on average,, while replacing annotators has barely any effect. #TODO[this is strange..]

No method corrects for annotator drift, which is expected, as none models the annotation process; the methods that are least affected either benefit from a metric that does not drift or only see items annotated before the drift sets in.
Drift thus has to be handled when collecting annotations, for example by randomizing the order of items and models, rather than by the choice of efficient evaluation method.

#TODO[we need to rethink this somehow so that it's easier to reason about it mathematically. in some sense it's time effect]

#TODO[then, same as others. try to formulate this hypothesis more so that we can show a causal link; dissect a method]

= Which Efficient Evaluation Method\ Should One Use?
<sec:which_to_use>

#TODO[Not necessarily decision tree but based on asssumptions that we can observe before the evaluation starts (e.g. do we expect heteroscedasticity, annotator drift, etc), select best method?]

= Conclusion
#TODO[]

#heading(numbering: none)[Ethics and AI Use]

Conceptualization, paper writing, and experiment code was done solely by humans.
Re-implementation of efficient evaluation methods was done by AI agents given access to the official papers' code, whenever available and is verified in @sec:reimplementation.
We foresee no ethical issues.

#heading(numbering: none)[Limitations]

#TODO[ecological validity etc]

EfficientEvalBench relies on synthetic scenarios to evaluate methods, which risks...
To ground the tested dimensions of our benchmark, we select axes that commonly appear in realistic evaluation constraints: model count, heteroscedasticity, imperfect metrics, and annotator drift.
We are excited about the possibility for future work to instantiate and analyze these dimensions in more ecologically valid settings (e.g., benchmarks, leaderboards) to establish their importance beyond our work.

Further, we acknowledge that there are likely other drivers of performance degradation that our work does not test, including diversity, model-item correlations, and saturation.
We release all of our code  to facilitate these efforts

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

// #let round = x => str(calc.round(x, digits: 2))
#let round(x, digits: 2) = {
  if digits == 0 { return str(calc.round(x, digits: 0)) }
  
  let s = str(calc.round(x, digits: digits))
  let parts = s.split(".")
  
  if parts.len() == 1 {
    parts.push("")
  }
  
  parts.at(0) + "." + parts.at(1) + "0" * (digits - parts.at(1).len())
}

#let cell = (x, min, max) => if x == none { [] } else { table.cell(
  inset: 0pt,
  fill: white.mix(
    (green, calc.max(0%, (float(x) - min)/(max - min) * 100%)),
    (red, 40% - calc.max(0%, (float(x) - min)/(max - min) * 20%)),
  ),
  x
)}
#let cell_colored_tau = x => cell(round(x), 0.80,  0.99)
#let cell_colored_wtau = x => cell(round(x), 0.80,  0.99)
#let cell_colored_item_mae = x => cell(round(x), 0.5,  0.1)
#let cell_colored_model_mae = x => cell(round(x), 0.05,  0.0)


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
  caption: [Efficient evaluation for *benchmark-level model score* prediction (mean absolute error #sym.arrow.b).]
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

#TODO[]

= Method Description
<sec:methods_description>

#TODO[reference the big table?]


= Data Generation

#TODO[]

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

#TODO[have a reproducibility check that the re-implemnetation fulfills the paper's goal to make sure it's correct]

= Statistical Testing

#TODO[think more about this. obviously just slapping some statistical tests on top of our current setup is pointless. we have a data generator so we can estimate the effect of stochasticity]