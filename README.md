
# Do LLM personas behave like the people they are built from?

A benchmark of LLM "digital twins" against real people, a logistic regression and the people's own test-retest consistency, on two economic decisions from the public [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) dataset.

*Ashwini Natraj, December 2026*

**Studies**
- Study 1 (this page): do LLM personas behave like the people they are built from?
- [Study 2](study2_persuasion/): can persona panels stand in for people in persuasion tests? *(preliminary)*

## Summary

Synthetic users are only useful where they behave like the people they stand in for. I built LLM personas for 300 real survey respondents from their own earlier answers, asked each persona the questions those people answered two weeks later, and compared the answers with what the people actually said.

**Main finding: personas reproduce the direction of known effects when given the inputs that drive them, but get the levels wrong, and do not predict individuals.** Fidelity can be checked at four levels, each harder than the last:

| Level | Question | Result |
|---|---|---|
| 1. Direction | Does the effect go the right way? | **Yes, if the driving inputs are present.** All personas buy less as price rises. The gap between asking price (WTA) and paying price (WTP) for a health risk appears only once risk and loss preferences are included: 0.7 brackets with demographics alone, 3.0–3.7 with preferences, against 5 for people. |
| 2. Centre | Is the average right? | **No.** Personas' WTA is about right (median bracket 6.7–9.3 against 8 for people) but their WTP is far too high (5–7 against 3): they overvalue buying safety. They take 99–100% of free products (people: 82%) and buy 30–50% at the highest prices (people: 21%). |
| 3. Spread | Do answers vary as much as people's? | **No.** Even with preferences, persona answers to the WTA question are 2.5 to 3.5 times less spread out than people's (standard deviation 0.8–1.2 brackets against 2.9). |
| 4. Individuals | Is each person placed correctly? | **No better than a regression, and far below people's own consistency.** Ranking people who answered the same WTA/WTP question: best persona AUC 0.62 (95% interval 0.53–0.71), best regression 0.56 (0.48–0.65), the same people answering again 0.84. On purchases the regression is clearly better (0.82 against at most 0.71). |

Two further results:
- **Preferences improve the shape of price response more than its level.** Purchases at the top price as a share of purchases when free: people 0.25, preference persona 0.30, demographics persona 0.51. Most of what remains wrong is the overall level.
- **Prompt length is not the bottleneck.** Replacing 253 questionnaire items with 18 one-line scale scores left accuracy unchanged for the full persona (AUC difference −0.02, interval −0.11 to +0.07).

**Implication:** a correction fitted on a small human sample could plausibly address levels 2 and 3, but not level 4. Synthetic users can be a guide to which way a change moves people; their absolute numbers, and their picture of who will respond, need checking against real people.

## Data and design

**Data.** Twin-2K-500 (Toubia et al., 2025): 2,058 US adults answered about 500 questions over four waves. Wave 4, two weeks after wave 3, repeated the heuristics-and-biases tasks and a pricing study, which gives a test-retest ceiling. I use a random sample of 300 people (fixed seed) for the LLM runs; the regression is also reported on all 2,058.

**Targets (wave 4).**
- *WTA/WTP for a health risk* (Thaler's problem): each person answered one of three questions on a 10-point price list from $10 to $5M+ — the most they would pay to remove a 1-in-1,000 risk of a fatal disease (WTP, n = 97), the least they would accept to take it on (WTA, n = 109), or the most they would pay to cut it from 4 to 3 in 1,000 (n = 94). Outcome: answer at or above the pooled median bracket.
- *Grocery purchases*: 40 products, each shown at a price randomised per person (free, or 10%–100% of a top price); yes/no.

**Personas (nested; built only from waves 1–3).**
| | Contents |
|---|---|
| Demographics | 14 questions: region, sex, age, education, race, citizenship, marital status, religion, attendance, party, income, ideology, household size, employment |
| + traits | Big Five (44 items), need for cognition, values, conscientiousness, minimalism, empathy |
| + preferences | lotteries for gains, losses and mixed gambles (risk and loss aversion), mental accounting, tightwad–spendthrift, need for closure, maximising |

Each trait or preference persona comes in two forms: the person's item-by-item answers as question-and-answer text, or one line per scale giving their percentile among all 2,058 respondents (the authors' scale scores; risk and loss attitudes built from the lottery answers).

**Models.**
- *LLM personas*: Claude Haiku 5.5, given the persona as a system prompt and each target exactly as the respondent saw it; three independent answers per item, averaged.
- *Regression*: L2-regularised logistic regression on the same waves 1–3 answers, with condition, price and product terms left almost unpenalised; tuned and scored by 5-fold cross-validation grouped by person.
- *Human retest*: the same person's answer to the same question two weeks earlier.

**Measures.** AUC: the chance that a randomly chosen person who gave the higher answer is ranked above one who gave the lower. For WTA/WTP it is computed within each question, because which question a person was asked explains most of the overall AUC (0.79 for a model that knows only the question). 95% intervals from a percentile bootstrap over people.

## Results

### 1. Ranking individuals

![How well each model ranks individuals](figures/fig1_ranking_auc.png)

**Figure 1.** AUC with 95% bootstrap intervals for 300 people. (a) WTA/WTP, ranking people who answered the same question. (b) Grocery purchases, all 40 decisions per person. Dashed line: chance.

| Model | WTA/WTP, within question | Grocery purchases |
|---|---|---|
| Human retest (same person, two weeks earlier) | 0.835 (0.78–0.89) | 0.833 (0.82–0.84) |
| Regression: demographics | 0.511 (0.41–0.60) | 0.818 (0.81–0.83) |
| Regression: + traits | 0.564 (0.48–0.65) | 0.817 (0.81–0.83) |
| Regression: + preferences | 0.562 (0.48–0.64) | 0.818 (0.81–0.83) |
| LLM persona: demographics | 0.620 (0.53–0.71) | 0.670 (0.66–0.68) |
| LLM persona: + traits (items) | 0.535 (0.44–0.63) | 0.696 (0.68–0.71) |
| LLM persona: + traits (scale scores) | 0.597 (0.51–0.68) | 0.688 (0.67–0.70) |
| LLM persona: + preferences (items) | 0.531 (0.46–0.61) | 0.709 (0.69–0.72) |
| LLM persona: + preferences (scale scores) | 0.512 (0.44–0.60) | 0.707 (0.69–0.72) |

Every model, regression or LLM, is far below the human retest on WTA/WTP: people are consistent, but nothing in their earlier answers predicts who names a high price. On purchases the regression, which sees each person's earlier answers to *other* questions, nearly reaches the retest ceiling; the personas do not.

### 2. Reproducing the WTA–WTP gap

![The WTA–WTP gap](figures/fig2_wta_wtp_gap.png)

**Figure 2.** Median price bracket named for WTP (open rings) and WTA (filled dots). Gap = difference in brackets on the 10-point list. The third question (WTP to reduce the risk from 4 to 3 in 1,000) is not shown.

The gap appears in proportion to the preference information a persona carries, in either format. Answers also vary less than people's: on the WTA question the spread (standard deviation) is 0.5–1.3 brackets for personas against 2.9 for people.

### 3. Response to price

![Purchase rate by price](figures/fig3_demand_curve.png)

**Figure 3.** Share of decisions answered "would buy", by price band. Persona versions with scale scores lie close to their item versions and are not shown.

Personas get the direction right but buy too much at every price; adding preferences brings them closer at high prices.

## What this means for synthetic users

- **Check fidelity level by level.** Direction, centre, spread and individual placement fail independently; a persona can pass the first and fail the rest.
- **Population effects need the right inputs.** A persona built from demographics will not show loss aversion or an endowment gap just because people do; those effects appear only when the persona carries measured preferences.
- **Validate distributions, not just averages.** Personas that land near the right mean can still be far too uniform, which hides the very heterogeneity product teams need to see.
- **Benchmark against a regression and a retest ceiling.** A persona that cannot beat a logistic regression on the same inputs adds no predictive value at the individual level, and the retest ceiling shows how much is predictable at all.

## Limitations

- One model (Claude Haiku 5.5) and one prompt design; larger models, other prompts or calibration may do better.
- 300 people, so individual-level differences between models of 0.05 AUC or less are within the noise.
- Two task types, both stated (hypothetical) choices.
- Percentiles are one way to present scale scores; raw scores with anchors might behave differently.
- 79 of 2,058 people were excluded from the purchase task, because page refreshes re-drew their prices and their display order could not be recovered.

## Data handling notes

- **Leakage guard.** The target questions' wave 1–3 answers are excluded from every persona and from the regression; the scripts stop if one slips in.
- **Purchase columns are display positions.** `QID9_k` is the k-th product *shown*, not product k: each person's price string lists products in display order. Matching by product number instead makes free and paid products look equally popular (46% vs 44%); matching by position gives 82% vs 40%.
- **Duplicate question IDs.** The catalog reuses QID276–279 for both syllogisms and lotteries; the scripts keep the lottery block.

## Reproduce

1. Download from the Hugging Face dataset into `data/`: `question_catalog_and_human_response_csv/question_catalog.json`, `wave1_3_response.csv`, `wave4_response.csv`, and from `raw_data/`: `wave_3_numbers_anonymized.csv` and the three `wave N scores.csv` files.
2. `pip install numpy pandas scikit-learn anthropic`
3. Regression baseline: `python persona_logit.py --catalog data/question_catalog.json --w13 data/wave1_3_response.csv --w4 data/wave4_response.csv --raw3 data/wave_3_numbers_anonymized.csv --out results`
4. LLM personas (needs `ANTHROPIC_API_KEY`):
   - `python persona_sim.py simulate --n 300 --draws 3 --concurrency 3`
   - `python persona_sim.py simulate --n 300 --draws 3 --concurrency 3 --personas c2_traits,c3_preferences`
   - `python persona_sim.py score`

`results/` holds the tables behind this page; `regression_all_2058.csv` is the regression on all respondents and all four bias tasks.

## Data source and licence

Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A. and Chen, H. (2025). *Twin-2K-500: A dataset for building digital twins of over 2,000 people based on their answers to over 500 questions.* [arXiv:2505.17479](https://arxiv.org/abs/2505.17479). Dataset licensed CC BY 4.0; not redistributed here.
