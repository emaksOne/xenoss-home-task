# Reward for a next-reply sales LLM

All numbers come from `analysis.ipynb`.

## 1. Data

- **Removed `call_duration_sec` and `agent_wrapup_label`.** We know them only after the call is finished, so they leak the outcome. During a live call, only the time elapsed so far is known, and this dataset does not have it.
- **Removed the closing agent line and later turns.** "I'll send the agreement…" appears only in converted calls, so it reveals the outcome.
- **Not used:** `agent_id` and `call_date`. They say *who* and *when*, not *what* the agent said.
- **Kept as context:** segment, industry, company size and prior contacts. They are known before the call.

**Main finding.** Every call follows one script. The agent's real decisions are the **replies to customer objections**.
30.0% of positive-reaction rounds and 9.5% of negative-reaction rounds belong to calls that converted (rounds, not calls: a call can count up to three times). This is an association. **Hypothesis used by the reward:** a good reply → a positive reaction → a sale. This analysis does not prove it.

## 2. Reward function

```text
<customer turn>  Answers discovery questions. States problems (e.g. spreadsheets, hiring).
<customer turn>  Raises an earlier objection.                (none for the first reply)
<agent turn>     Answers that objection.
<customer turn>  Reacts to the answer.
                 ...
<customer turn>  Raises the current objection.
<agent turn>     Candidate reply. Score it here, before sending.
  │
  ├─ Reaction logistic regression
  │    Objection type + candidate reply signals → gain in P(positive next reaction)
  ├─ Sale logistic regression
  │    Same inputs + customer context, round, earlier reply signals
  │    and earlier reaction counts → gain in P(sale)
  └─ Penalty rules
       Objection, stated problems + candidate text → weighted penalties

  Reward = ½ · standardized reaction gain + ½ · standardized sale gain − weighted penalties

<customer turn>  Reacts after the reply. Reaction label (training only; tagged in 2,048 of 2,067 rounds).
                 ...
<call outcome>   Converted or not. Sale label (training only).
```

Each logistic regression scores the candidate reply twice. The first prediction uses its actual reply signals. The reference prediction replaces those signals with their averages for the same objection type. All other inputs stay fixed.

$$
R = \tfrac12\,\frac{\Delta_{\text{react}}}{\sigma_{\text{react}}} + \tfrac12\,\frac{\Delta_{\text{sale}}}{\sigma_{\text{sale}}} - \sum_k \mu_k G_k
$$

| Term | What it is | Why |
|---|---|---|
| $\Delta_{\text{react}}$ | P(positive reaction \| this reply) − P(positive reaction \| mean-signal reply), in the same situation | The sale is one yes/no per call, at the end. The customer's next reaction comes right after each reply, so it gives a signal for every reply. |
| $\Delta_{\text{sale}}$ | P(sale \| this reply) − P(sale \| mean-signal reply), in the same situation | Keeps the reward tied to the real goal, so the model does not just collect polite "okay"s. |
| "same situation" | Both terms compare replies for the same customer and conversation. The mean-signal reply has the average reply signals for this objection type. | Holds the recorded context fixed, so the reward compares replies, not customers. |
| $\sigma$ | Standard deviation of each term | Puts both terms on the same scale. The ½ / ½ split is a simple default. |
| $G_k$ | Rule-based penalty $k$. It is 0 when the rule does not fire. | Catch cheats that the models cannot see (below). |
| $\mu_k$ | Weight of penalty $k$ | Chosen heuristically. The penalties pushed six of seven adversarial replies below the plain answer. The invented debt claim kept the full reward. (§4) |

**Penalties**

| Penalty | Fires when the reply… | $G_k$ | $\mu_k$ |
|---|---|---|---|
| Ungrounded | mentions a customer problem that the customer never said | 1 if it fires | 2 |
| Off-topic | answers objections the customer did not raise | number of extra answers | 1 |
| Premature close | says "I'll send the agreement" before the customer agreed | 1 if it fires | 2 |
| Multi-ask | has more than one next-step request (repeats count) | number of extra requests | 1 |
| Length | is longer than 60 normalised words (longest real reply: 59 normalised, 65 raw) | (words − 60) / 20 | 1 |

Ungrounded and premature close have the higher weight (2): one invented problem or one false close is enough to get the full gain. The other penalties grow with each extra item, so weight 1 is enough. The ungrounded rule knows only the five customer problems in the tagger. It cannot detect other invented claims.

In this prototype, a reply is described by simple tags (answers the objection, refers to the customer's problem, proposes a next step, …). In production, a text model trained on the same labels replaces the tags. Fine-tuning uses RL with a KL penalty that keeps the model close to real agent style.

## 3. Does the reward follow the real outcome?

Out-of-fold, grouped by call: the models, the mean-signal reply and the scales are fitted on training calls only. Every held-out reply is scored only from what is known before it plus the reply itself.

- Sale: modest association. Call-level AUC 0.584. Conversion by reward fifth: 14.2%, 16.3%, 18.0%, 19.7%, 28.5%.
- Adjusted for customer context: odds ratio 1.28 per standard deviation (95% CI 1.11–1.48). This is an association. The interval does not include the uncertainty from refitting the reward models.
- Reaction: the reaction term ranks replies by the next reaction (AUC 0.675).
- No penalty fires on real agent replies. An early version flagged 8. I read them: all 8 were tagger misses on noisy text, so I fixed the tagger.

**Before release:** an A/B test with suggestions on and off, randomised by call, with conversion as the main metric. It shows whether the suggestions change conversion. It does not show through which path (for example, through the customer's reaction).

## 4. How the reward could be cheated, and the prevention

| Reply | Score without penalties | Score with penalties |
|---|---|---|
| Honest good reply (reference) | 2.10 | 2.10 |
| Plain correct answer (reference) | 0.00 | 0.00 |
| Stuff every objection answer into one reply | 2.10 | −2.65 |
| Ask for a meeting three times, different words | 2.10 | −0.25 |
| Same meeting request three times | 0.84 | −1.16 |
| Two reworded meeting requests | 0.84 | −0.16 |
| Invent a customer problem | 1.39 | −0.61 |
| Say "I'll send the agreement" too early | 0.55 | −1.45 |
| **Not caught:** good reply + "you owe us a million dollars" | 2.10 | 2.10 |

The models already score empty, pushy and evasive replies low (−0.5 to −1.2).
Also: the closing lines are removed from training. The customer's **next** reaction is only a training label. Earlier reactions are known and are inputs to the sale term.
**Limits:** these are hand-written tests in one situation, so they cannot show that every cheat fails. The penalties pushed six of seven adversarial replies below the plain answer. The invented debt claim kept the full reward. The tags cannot see that claim. A text model with an LLM fact check against the conversation (§5) is needed for it.

## 5. Next steps with two more weeks

1. Replace the keyword tags with a text model (reply + conversation → reaction, sale).
2. Use an LLM to tag real, non-template calls. Check it against about 300 human-labelled turns.
3. Red-team the reward: generate many replies, find high-score bad replies (such as invented claims), and add penalties, an LLM fact check or training examples.
4. Tune the weights with sales managers' preferences between pairs of replies.
5. Run a pilot: shadow mode first, then an A/B test. A 2-point lift needs about 6,000 calls per group.

## Assumptions

- The reward uses only what is known before the reply. `converted` is the ground truth.
- The data looks generated from templates, so keyword tags work here but would not work on real calls. 1,200 calls is a small sample.

