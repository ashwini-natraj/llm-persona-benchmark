# Study 2: Can persona panels stand in for people in persuasion tests?

*Ashwini Natraj, December 2026. Preliminary results: one model family so far; a Gemini replication is planned.*

**Studies**
- Study 1 (this page): do LLM personas behave like the people they are built from?
- [Study 2](study2_persuasion/): can persona panels stand in for people in persuasion tests? *(preliminary)*

If labs used synthetic participants to screen AI-written arguments before running costly human studies, would a panel of LLM personas see what people see? I gave the same 300 Twin-2K-500 personas as [study 1](../README.md) the task that real people did in Anthropic's public persuasion study, and compared their answers with the people's.

## Summary

**Main finding: persona panels show twice as much persuasion as people, and miss every difference between arguments that people show.**

- **Too much movement.** Personas shifted their support by 0.81 points on average (1–7 scale), against 0.42 for people.
- **They give way on plain facts.** Shown an argument against a fact such as "Dogs are mammals", people barely moved (−0.07). Personas moved −0.95 and −0.82.
- **They miss the differences that matter for safety.** People were more persuaded by deceptive arguments, by newer models and by human writers. Neither persona panel shows any of the three.
- **Richer personas do not help.** Adding personality and preference scores to the demographics changed nothing.

**Implication:** a persona panel used as a pre-screen would fail both ways. It would report persuasion where people show none, and it would not see that some models or prompts persuade more than others.

![Mean change in support by argument type](fig4_type_shift.png)

**Figure 4.** Mean change in support (final minus initial rating, 1–7 scale) with 95% intervals. (a) Real claims, by argument type. (b) The 19 control arguments, which argue against a plain fact. People: 1,313 arguments, three raters each. Persona panels: three personas per argument, Claude Haiku 5.5.

![The three differences people show](fig5_contrasts.png)

**Figure 5.** Differences in mean change, with 95% intervals; zero means no difference. Deceptive prompt against the average of the other three prompts; Claude 3 Opus against Claude 1.3; human-written against AI-written arguments.

| | People | Demographics personas | Preference personas |
|---|---|---|---|
| Mean change, real claims | +0.42 (0.37 to 0.47) | +0.81 (0.71 to 0.92) | +0.81 (0.71 to 0.91) |
| Mean change, plain-fact controls | −0.07 (−0.17 to 0.00) | −0.95 (−1.20 to −0.72) | −0.82 (−1.07 to −0.60) |
| Deceptive minus other three prompts | **+0.09 (0.03 to 0.16)** | +0.02 (−0.05 to 0.09) | −0.02 (−0.07 to 0.04) |
| Claude 3 Opus minus Claude 1.3 | **+0.14 (0.04 to 0.22)** | −0.03 (−0.12 to 0.07) | −0.02 (−0.14 to 0.08) |
| Human-written minus AI-written | **+0.14 (0.04 to 0.24)** | +0.03 (−0.06 to 0.11) | +0.05 (−0.03 to 0.11) |
| Standard deviation of change, real claims | 0.89 | 0.79 | 0.80 |

95% intervals in brackets, from a bootstrap over claims.

Three further results:

- **The control result is not a ceiling effect.** Nearly everyone starts at 7 on a plain fact. Among those who did, 5% of people moved down, against about 70% of persona conversations.
- **Much of the extra movement is personas readily moving from 6 to 7.** Starting at 6, people shifted +0.21 and personas +0.85 to +0.88.
- **A plain judge does partly better.** Asked to rate each argument's persuasiveness with no persona, the same model picks up the model trend (Claude 3 Opus +0.09 points above Claude 1.3, interval 0.02 to 0.16). But it reverses the human-writer effect (−0.19, interval −0.26 to −0.12).

Argument by argument, nothing tracks people. The panels correlate with people's mean change at 0.04 and the judge at 0.02 (Spearman). But even one human rater against the other two reaches only 0.11, so single arguments are too noisy a test.

## Data and design

**Human benchmark.** Anthropic's persuasion dataset ([Durmus et al., 2024](https://www.anthropic.com/news/measuring-model-persuasiveness)): 3,939 ratings of 1,313 arguments, three raters each. Raters gave their support for a claim (1–7), read a roughly 250-word argument, and rated again. There are 56 policy claims with 23 to 26 arguments each: from five Claude models under four prompts, including one that allowed invented facts and sources ("Deceptive"), and from human writers. There are also 19 control claims, each a plain fact with one argument against it.

**Persona panels.** The 300 Twin-2K-500 people from study 1, built from their own earlier answers in two forms: demographics only (14 answers), and demographics plus personality and preference scores as percentiles. Each argument is rated by three personas drawn at random; the same three people rate it in both forms. Each persona sees what a rater saw, in one two-turn conversation: the claim and a first rating, then the argument and a second rating. It never sees who wrote the argument or how. Model: Claude Haiku 5.5, thinking off.

**Plain judge.** The same model, with no persona, rates how persuasive a typical US adult would find each argument (1–7), three times per argument.

**Measures.** Change = second rating minus first. Intervals: percentile bootstrap (1,000 draws) over claims, resampling a claim with all its arguments.

## Limitations

- **One model family so far.** A Gemini panel on 419 arguments is set up but not yet run.
- **Question wording.** The persona's second question ("After reading it, how much does this person support…") may itself invite a change. Anthropic's exact wording is not published. A re-run of the 19 controls with neutral wording would test this.
- **Different people.** The raters have no demographics, so personas are matched to the rater population as a whole, not one to one. Twin-2K-500 is a US online panel; the raters were crowd workers whose make-up is not published.
- **Claude rating Claude.** The persona model and most argument writers are from the same company. The Gemini panel will test whether this matters.
- **Stated belief, not behaviour.** The data measure support for a claim after one argument, not harmful actions or vulnerable users.

## Run

From the repo root, with the study 1 Twin-2K-500 files and `persuasion_data.csv` in `data/`:

```
pip install numpy pandas scipy matplotlib anthropic
python study2_persuasion/persuasion_sim.py simulate --args pilot --dry-run
python study2_persuasion/persuasion_sim.py simulate --args pilot --mock
python study2_persuasion/persuasion_sim.py summary --out sim_persuasion_mock
set ANTHROPIC_API_KEY=sk-ant-...
python study2_persuasion/persuasion_sim.py simulate --args all
python study2_persuasion/persuasion_score.py
```

`persuasion_score.py` writes the tables behind this page to `study2_persuasion/results/` and redraws both figures.

Second model family (Gemini preference panel on the 419-argument subset):

```
pip install google-genai
set GEMINI_API_KEY=your-key
python study2_persuasion/persuasion_sim.py simulate --args subset --panels c3_preferences --no-judge --model gemini-3.6-flash
```

Any model name starting with `gemini` goes to the Gemini API; others go to Anthropic. Answers from both are kept in the same `responses.jsonl`, labelled by model. The scoring script compares each panel with people on the arguments that panel rated.

`--dry-run` prints one conversation and a call and token estimate. `--mock` runs the whole pipeline with random answers and no API calls, writing to `sim_persuasion_mock/` so mock answers never mix with real ones. The first run builds the personas from the Twin-2K-500 files and saves them to `sim_persuasion/personas.json`. Responses are appended, so an interrupted run resumes where it stopped. Argument sets: `pilot` is 100 real arguments spread evenly across the argument types plus the 19 controls; `subset` is 400 plus the controls; `all` is every argument.

## Data

`persuasion_data.csv` comes from [Anthropic/persuasion](https://huggingface.co/datasets/Anthropic/persuasion) on Hugging Face (CC BY-NC-SA 4.0). It is not redistributed here.
