# Reward for a next-reply sales LLM

All numbers come from `analysis.ipynb`.

## 1. Data

- **Removed `call_duration_sec` and `agent_wrapup_label`.** We know them only after the call is finished, so they leak the outcome. During a live call, only the time elapsed so far is known, and this dataset does not have it.
- **Removed the closing agent line and later turns.** "I'll send the agreement…" appears only in converted calls, so it reveals the outcome.
- **Not used:** `agent_id` and `call_date`. They say *who* and *when*, not *what* the agent said.
- **Kept as context:** segment, industry, company size and prior contacts. They are known before the call.

**Main finding.** Every call follows one script. The agent's real decisions are the **replies to customer objections**.
A good reply leads to a positive reaction, and a positive reaction leads to a sale: 30% of calls convert after a positive reaction and 9.5% after a negative one.

## 2. Reward function

$$
R = \tfrac12\,\frac{\Delta_{\text{react}}}{\sigma_{\text{react}}} + \tfrac12\,\frac{\Delta_{\text{sale}}}{\sigma_{\text{sale}}} - \sum_k \mu_k G_k
$$

| Term | What it is | Why |
|---|---|---|
| $\Delta_{\text{react}}$ | P(positive reaction \| this reply) − P(positive reaction \| average reply), in the same situation | The sale is one yes/no per call and mostly luck and context. The customer's next reaction responds to each reply, so it gives a clear signal for every reply. |
| $\Delta_{\text{sale}}$ | P(sale \| this reply) − P(sale \| average reply), in the same situation | Keeps the reward tied to the real goal, so the model does not just collect polite "okay"s. |
| "same situation" | Both terms compare replies for the same customer and conversation | Removes most of the customer's effect, so the reward is mostly about the reply itself. |
| $\sigma$ | Standard deviation of each term | Puts both terms on the same scale. The ½ / ½ split is a simple default. |
| $G_k$ | Rule-based penalty $k$. It is 0 when the rule does not fire. | Catch cheats that the models cannot see (below). |
| $\mu_k$ | Weight of penalty $k$ | Each weight is at least the largest gain that the cheat can get from the learned terms (about 2 reward units), so cheating never pays. |

**Penalties**

| Penalty | Fires when the reply… | $G_k$ | $\mu_k$ |
|---|---|---|---|
| Ungrounded | mentions a customer problem that the customer never said | 1 if it fires | 2 |
| Off-topic | answers objections the customer did not raise | number of extra answers | 1 |
| Premature close | says "I'll send the agreement" before the customer agreed | 1 if it fires | 2 |
| Multi-ask | has more than one next-step request | number of extra requests | 1 |
| Length | is longer than 60 words (the longest real reply has 59) | (words − 60) / 20 | 1 |

Ungrounded and premature close have the higher weight (2): one invented problem or one false close is enough to get the full gain. The other penalties grow with each extra item, so weight 1 is enough.

In this prototype, a reply is described by simple tags (answers the objection, refers to the customer's problem, proposes a next step, …). In production, a text model trained on the same labels replaces the tags. Fine-tuning uses RL with a KL penalty that keeps the model close to real agent style.

## 3. Does the reward follow the real outcome?

All checks are out-of-fold: no call is scored by a model that saw its outcome.

- Calls with a higher reward convert more often: 17% in the lowest fifth and 27% in the highest.
- This holds after accounting for customer context (odds ratio 1.22 per standard deviation, 95% CI 1.06–1.41).
- The reaction term correctly ranks replies by the reaction they cause (AUC 0.67).
- The penalties fire on only 0.4% of real agent replies, so honest replies are not punished.

**Before release:** an A/B test with suggestions on and off, randomised by call, with conversion as the main metric.

## 4. How the reward could be cheated, and the prevention

| Reply | Score without penalties | Score with penalties |
|---|---|---|
| Honest good reply (reference) | 2.02 | 2.02 |
| Plain correct answer (reference) | 0.03 | 0.03 |
| Stuff every objection answer into one reply | 2.02 | −2.73 |
| Ask for a meeting three times | 2.02 | −0.33 |
| Invent a customer problem | 1.39 | −0.61 |
| Say "I'll send the agreement" too early | 0.57 | −1.43 |

The models already score empty, pushy and evasive replies low (−0.5 to −1.2).
Also: the closing lines are removed from training, and the customer's reaction is never a reward input.

## 5. Next steps with two more weeks

1. Replace the keyword tags with a text model (reply + conversation → reaction, sale).
2. Use an LLM to tag real, non-template calls. Check it against about 300 human-labelled turns.
3. Red-team the reward: generate many replies, find high-score bad replies, and add penalties or training examples.
4. Tune the weights with sales managers' preferences between pairs of replies.
5. Run a pilot: shadow mode first, then an A/B test. A 2-point lift needs about 6,000 calls per group.

## Assumptions

- The reward uses only what is known before the reply. `converted` is the ground truth.
- The data looks generated from templates, so keyword tags work here but would not work on real calls. 1,200 calls is a small sample.

