# Mathematical and statistical notes

This document connects the implemented objectives to familiar statistical models. The task is schema-conditioned routing, not token generation: for query $q$ and candidate tool schema $s$, estimate whether $s$ is relevant and then either select a tool from the supplied candidate set or return `NO_TOOL`.

## 1. Unit of prediction and estimand

Let request $i$ contain query $q_i$, candidate schemas $\mathcal C_i=\{s_{i1},\ldots,s_{im_i}\}$, and target decision $a_i^*\in\mathcal C_i\cup\{\texttt{NO\_TOOL}\}$.

For policy stage $g$, define exact decision correctness

\[
Y_{gi}=\mathbf 1[\widehat a_{gi}=a_i^*].
\]

The primary paired comparison between a refined policy $B$ and reference policy $A$ is

\[
\Delta_{B-A}=E[Y_{Bi}-Y_{Ai}],
\]

where the expectation is over the pinned BFCL-derived development-test population, which is isolated from fitting and calibration in code under the constructed grouping rule documented below. It is not an expectation over production traffic, the full BFCL suite, or unseen tools.

## 2. Dynamic query–schema representation

The same scorer is applied to every query–schema pair. A deterministic feature map $\phi(q,s)\in\mathbb R^d$ represents lexical evidence from the request and the schema's name, description, parameter names, types, required fields, and parameter descriptions. Tool names are therefore inputs, not fixed output classes.

This matters operationally: a fixed $K$-class intent model cannot score a new tool without changing its output layer; a shared relevance function can score any schema that can be serialized into the documented input representation. It is still lexical generalization, not proof of semantic understanding.

The checked-in reference configuration uses $d=4096$ signed-hashing coordinates for query and schema unigrams, within-query and within-schema bigrams, exact overlap features, capped query×schema lexical crosses, and a small set of scalar features. Every pair vector is normalized to unit Euclidean length. This keeps memory bounded and exposes the representation without building a vocabulary on the full corpus.

The learned compatibility score is

\[
f_\theta(q,s)=\theta^\top\phi(q,s).
\]

Because signed feature hashing can map multiple tokens to one coordinate, the representation is memory-bounded but lossy. Collision risk and exact dimensionality are experiment configuration, not hidden tuning details.

### Concrete query–schema example

Suppose the query and one offered schema are:

```text
q = "weather forecast for Boston"

name        = "get_weather"
description = "Get the weather forecast for a city."
properties  = {"city": {"type": "string"}}
required    = ["city"]
```

`tooluse_lab/schema_policy.py:tokenize()` produces query tokens `weather`, `forecast`, `for`, and `boston`. `schema_text()` serializes the name, description, property name, property type, and required field; tokenization then produces a schema sequence such as `get`, `weather`, `get`, `the`, `weather`, `forecast`, `for`, `a`, `city`, `city`, `string`, `city`.

`SchemaPairVectorizer.transform_pair()` emits a multiset of named feature events before hashing. Let $Q_{\mathrm{seq}}$, $N_{\mathrm{seq}}$, and $D_{\mathrm{seq}}$ be the token sequences for the query, tool name, and serialized full schema, and let $Q$, $N$, and $D$ be their corresponding sets of distinct tokens. Under the default options, `schema_text()` serializes the function name, description, each property in sorted-name order, each property's type and description, and the names listed under `required`.

For every emitted occurrence of event $e$, the vectorizer assigns the following nonnegative raw amplitude $a_e$:

| Event family | Exact emission rule | Raw amplitude $a_e$ | Consequence in the concrete example |
| --- | --- | ---: | --- |
| `bias` | Emit once for every query–candidate pair. | $1.0$ | One shared intercept-like event. |
| `tool:q:<t>` | For a real tool, emit once for every occurrence of token $t$ in $Q_{\mathrm{seq}}$. | $1.0$ per occurrence | `tool:q:weather`, `tool:q:forecast`, `tool:q:for`, and `tool:q:boston` each occur once. |
| `none:q:<t>` | For the `NO_TOOL` sentinel, replace the `tool:q:` prefix and emit once for every occurrence of $t$ in $Q_{\mathrm{seq}}$. | $1.0$ per occurrence | Not emitted for `get_weather`; it is used when scoring the sentinel. |
| `s:<t>` | Emit once for every occurrence of token $t$ in $D_{\mathrm{seq}}$. | $1.0$ per occurrence | `s:weather` occurs twice and therefore contributes twice with the same coordinate and sign. |
| `overlap:<t>` | Emit once for every distinct $t\in Q\cap D$. | $1.5$ | The distinct overlaps are `weather`, `forecast`, and `for`, so each receives one event. |
| `name_overlap:<t>` | Emit once for every distinct $t\in Q\cap N$. | $2.0$ | Only `weather` overlaps the tool name, so `name_overlap:weather` is emitted once. |
| `qb:<t_1>\|<t_2>` | Emit for every adjacent pair in $Q_{\mathrm{seq}}$; repeated identical bigrams are repeated events. | $0.6$ per occurrence | Includes `qb:weather\|forecast`, `qb:forecast\|for`, and `qb:for\|boston`. |
| `sb:<t_1>\|<t_2>` | Emit for every adjacent pair in $D_{\mathrm{seq}}$; repeated identical bigrams are repeated events. | $0.4$ per occurrence | Includes schema-sequence bigrams such as `sb:weather\|forecast`. |
| `cross:<q>\|<d>` | Form the Cartesian product of the lexicographically first 40 tokens in sorted $Q$ and the first 60 tokens in sorted $D$; emit once for every resulting distinct-token pair. | $0.18$ | Includes `cross:boston\|city` and `cross:weather\|forecast`; the caps bound long-schema runtime. |
| `scalar:overlap_count` | Emit once with the number of distinct query–schema overlaps capped at eight. | $\min(\lvert Q\cap D\rvert,8)/8$ | $3/8=0.375$. |
| `scalar:jaccard` | Emit once with distinct-token Jaccard similarity; the denominator is floored at one. | $\lvert Q\cap D\rvert/\max(\lvert Q\cup D\rvert,1)$ | $3/9\approx0.333$. |
| `scalar:name_overlap` | Emit once with the fraction of distinct name tokens found in the query. | $\lvert Q\cap N\rvert/\max(\lvert N\rvert,1)$ | $1/2=0.5$. |
| `scalar:no_tool` | Emit once as an indicator that the candidate name is exactly `__NO_TOOL__`. | $\mathbf 1[s=\texttt{NO\_TOOL}]$ | $0.0$ for `get_weather`; $1.0$ for the sentinel. |
| `scalar:has_required` | Emit once as an indicator that the schema's parameter dictionary contains the key `required`. | $\mathbf 1[\texttt{"required"}\in s.\text{parameters}]$ | $1.0$ because the example schema contains that key. This tests key presence, not whether the list is nonempty. |

The constants $1.0$, $1.5$, $2.0$, $0.6$, $0.4$, and $0.18$ are fixed feature-engineering choices, not learned parameters, probabilities, or empirically established optimal values. They encode a heuristic ordering in which direct name overlap is strongest, general overlap is next, ordinary unigrams have unit amplitude, bigrams are smaller, and the potentially numerous query×schema crosses are smallest. The scalar amplitudes are calculated from the current pair and bounded in $[0,1]$; a zero-valued scalar is still constructed in code but makes no numerical update. Because the final vector is normalized, multiplying every amplitude by one common constant would not change $\phi$; only their relative magnitudes and event multiplicities matter. Raw amplitude is not the learned importance or direction of an event: the fitted coordinate weight $\theta_{k(e)}$, hashing sign, collisions, and normalization jointly determine its eventual score contribution.

Repeated event occurrences are retained. For example, two occurrences of `s:weather` produce two copies of the same event, each with $a_e=1$, and therefore add like a count. In contrast, `overlap:<t>` and `name_overlap:<t>` are constructed from sets and are emitted at most once per distinct token.

Each event name $e$ is encoded as UTF-8 and hashed to an unsigned 64-bit integer

\[
h(e)=\operatorname{int}_{\mathrm{little}}\!\left(\operatorname{BLAKE2b}_{8\text{ bytes}}(e)\right).
\]

The low-order remainder selects the coordinate, while the highest bit selects a deterministic sign:

\[
k(e)=h(e)\bmod 4096,
\qquad
\eta(e)=
\begin{cases}
+1,&h(e)<2^{63},\\
-1,&h(e)\ge 2^{63}.
\end{cases}
\]

The sign is a property of the hash, not a judgment that the event is favorable or unfavorable, and it is never trained. Using the event multiset $\mathcal E(q,s)$, the complete pre-normalization value of coordinate $r$ is

\[
v_r=\sum_{e\in\mathcal E(q,s):\,k(e)=r}\eta(e)a_e.
\]

Consequently, repeated identical events always share a coordinate and sign and reinforce one another, while different events that collide at the same coordinate can add or cancel. For example, if `name_overlap:weather` has sign $+1$ and raw amplitude $2.0$, while a colliding `qb:weather|forecast` has sign $-1$ and amplitude $0.6$, their combined coordinate value is $2.0-0.6=1.4$. The learned model has only one weight for that combined coordinate and cannot recover the two original event identities after hashing.

Finally, when $\lVert v\rVert_2>0$, the vectorizer returns

\[
\phi(q,s)=\frac{v}{\lVert v\rVert_2}.
\]

Thus $\phi(q,s)$ is a 4,096-dimensional numerical vector, but only coordinates reached by emitted events are normally nonzero. The implementation does not maintain a vocabulary and does not use word embeddings. New tokens can still be hashed into the fixed vector, but without learned evidence attached to their resulting feature interactions they may generalize poorly; collisions are another explicit source of information loss.

When the candidate is the artificial `NO_TOOL` sentinel, query events use the prefix `none:q:` instead of `tool:q:`, and `scalar:no_tool` equals 1. The sentinel is therefore a scored alternative in the menu, not a real callable function.

## 3. Lexical baseline

Let $Q$, $N_j$, and $D_j$ be the unique tokens in the query, candidate name, and full serialized schema. For a real tool, the unfitted overlap score is

\[
b(q,s_j)=
1.6\frac{|Q\cap N_j|}{\max(|N_j|,1)}
+\frac{|Q\cap D_j|}{\max(\sqrt{|Q||D_j|},1)}.
\]

The `NO_TOOL` sentinel receives one constant bias. The bias and one temperature are selected jointly by validation negative log-likelihood. This baseline establishes how much of the benchmark can be solved by surface overlap before any query–schema weights are fitted.

It is intentionally simple but not deliberately crippled: it sees names, descriptions, and parameters, and it receives the same observed candidate menu as the learned policies.

## 4. Supervised conditional maximum likelihood (internal key: `sft`)

Append one `NO_TOOL` sentinel schema to every observed menu. For $j\in\{1,\ldots,m_i+1\}$, the schema-conditioned choice probability is

\[
P_\theta(a_i=j\mid q_i,\mathcal C_i)=
\frac{\exp\{f_\theta(q_i,s_{ij})\}}
{\sum_{k=1}^{m_i+1}\exp\{f_\theta(q_i,s_{ik})\}}.
\]

Supervised fitting minimizes regularized conditional negative log-likelihood:

\[
\mathcal L_{\mathrm{MLE}}(\theta)=
-\frac1N\sum_i\log P_\theta(a_i=a_i^*\mid q_i,\mathcal C_i)
+\frac\lambda2\lVert\theta\rVert_2^2.
\]

For one menu, the gradient before regularization is

\[
\nabla_\theta\ell_i=
\sum_j P_\theta(a_i=j\mid q_i,\mathcal C_i)\phi(q_i,s_{ij})
-\phi(q_i,s_{ia_i^*}).
\]

Thus this stage is a linear conditional-logit/discrete-choice model over each request's actual menu. Its 4,096 weights are initialized randomly and fitted from scratch on the derived benchmark records. It is not a pretrained language model; no checkpoint is loaded, fine-tuned, or post-trained. The internal result key `sft` is retained as historical shorthand for this supervised MLE stage.

## 5. DPO-style pairwise refinement

For a positive schema $s_i^+$ and a hard negative $s_i^-$, freeze the supervised-MLE policy as $f_{\mathrm{ref}}$. Define the change in positive-versus-negative margin:

\[
\delta_i=
\left[f_\theta(q_i,s_i^+)-f_\theta(q_i,s_i^-)\right]
-\left[f_{\mathrm{ref}}(q_i,s_i^+)-f_{\mathrm{ref}}(q_i,s_i^-)\right].
\]

The DPO-style Bradley–Terry loss is

\[
\mathcal L_{\mathrm{pref}}(\theta)=
-\frac1M\sum_i\log\sigma(\beta\delta_i),
\]

plus a disclosed quadratic anchor $\lambda_{\mathrm{ref}}\lVert\theta-\theta_{\mathrm{ref}}\rVert_2^2/2$. The inverse-temperature $\beta$ controls how aggressively the new policy is rewarded for increasing the chosen–rejected margin relative to the supervised reference.

For $v_i=\phi(q_i,s_i^+)-\phi(q_i,s_i^-)$, the unregularized gradient is

\[
\nabla_\theta\ell_i=-\beta\sigma(-\beta\delta_i)v_i.
\]

These pairs come from benchmark labels and hard-negative construction. They are not observations of human preference, so “DPO-style” is more precise than claiming reinforcement learning from human feedback.

Preference rows come from a complete constructed-group partition inside the outer training split; they do not reuse supervised-MLE, validation, or development-test groups. For each preference request, the rejected choice is the highest-scoring non-target decision under the frozen supervised policy among that request's observed menu plus `NO_TOOL`.

The raw preference update is not automatically reported as the final policy. For declared blend coefficients $\alpha\in\{0,.25,.5,.75,1\}$, the candidate weights are

\[
\theta_\alpha=(1-\alpha)\theta_{\mathrm{MLE}}
+\alpha\theta_{\mathrm{raw\ preference}}.
\]

Validation exact routing accuracy selects $\alpha$; conditional NLL and then smaller $\alpha$ break ties. Thus $\alpha=0$ is an exact rollback to the supervised-MLE policy. Temperature is fitted after selecting the blend. Development-test labels have no role in this guard.

## 6. From pair scores to a routing decision

For each request, append `NO_TOOL`, score every choice, and select the largest:

\[
s_{ij}=f_\theta(q_i,s_{ij}),
\qquad
j^*=\arg\max_j s_{ij}.
\]

Here $s_{ij}$ denotes a score, while the selected action is the associated schema name. Abstention is not a post-hoc probability threshold: `NO_TOOL` competes in the same conditional choice set. The lexical baseline's sentinel bias is selected on validation; the learned policy represents the sentinel using the same hashed feature pipeline.

## 7. Temperature calibration

For validation menu-score vectors $z_i$, temperature scaling estimates one positive scalar:

\[
T^*=\arg\min_{T>0}
-\sum_i\log\operatorname{softmax}(z_i/T)_{a_i^*}.
\]

Positive temperature scaling preserves score ordering. It changes confidence, not which candidate—including the sentinel—has the largest score.

For menu probabilities $p_{ij}$, the multiclass Brier score is

\[
\mathrm{Brier}=\frac1n\sum_i\sum_j
\left(p_{ij}-\mathbf 1[j=a_i^*]\right)^2.
\]

Expected calibration error (ECE) is

\[
\mathrm{ECE}=\sum_b\frac{|B_b|}{n}
\left|\operatorname{acc}(B_b)-\operatorname{conf}(B_b)\right|.
\]

ECE is descriptive and bin-dependent; it is not a proper loss and should not be treated as a universal calibration certificate.

## 8. Metrics answer different questions

The report separates metrics that are easy to conflate:

- **Exact decision accuracy:** correct tool name on call cases and `NO_TOOL` on abstention cases. This is the primary endpoint.
- **Positive tool-selection accuracy:** conditional on a tool truly being needed, whether the selected name is correct.
- **No-tool accuracy:** conditional on an irrelevance case, whether the policy abstains.
- **Mean reciprocal rank (MRR):** for positive cases, average reciprocal position of the target schema,

  \[
  \mathrm{MRR}=\frac1{n_+}\sum_{i:y_i=1}\frac1{\operatorname{rank}_i}.
  \]

- **Top-$k$ recall:** proportion of positive cases whose target schema is among the first $k$ candidates.
- **NLL/Brier/ECE:** probabilistic fit and calibration, not routing utility.

Ranking metrics can improve while exact decisions do not—for example, if the target moves upward but the abstention rule remains poorly calibrated. The report therefore keeps the primary endpoint visible.

## 9. Wilson interval for one proportion

For $x$ correct decisions among $n$, with $\hat p=x/n$, the 95% Wilson interval is

\[
\frac{\hat p+z^2/(2n)\ \pm\
z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n},
\qquad z=1.96.
\]

It behaves better than the Wald interval near zero or one and for moderate sample sizes. In this report it is a descriptive item-level interval: it treats requests as Bernoulli observations and does not adjust for dependence within the documented constructed groups. The paired group bootstrap is primary for stage comparisons.

## 10. Paired group bootstrap

All policy stages predict the same code-isolated development-test requests, so differences are paired. For each bootstrap replicate:

1. sample the documented test groups with replacement, preserving paired stage predictions;
2. include all requests belonging to each sampled group;
3. compute $\Delta_b=\bar Y_{B,b}-\bar Y_{A,b}$;
4. take the 2.5th and 97.5th percentiles of $\{\Delta_b\}_{b=1}^B$.

Grouping avoids pretending that related records are independent. The interval is still conditional on the benchmark construction and fitted policies; it does not cover deployment shift or specification uncertainty.

The report also gives the empirical fraction of bootstrap replicates for which $\Delta_b>0$. This **bootstrap fraction** is a descriptive resampling diagnostic; it is neither a posterior probability that the effect is positive nor a frequentist p-value.

## 11. Exact McNemar diagnostic

Let $n_{01}$ count requests that policy $A$ misses and $B$ gets right, and $n_{10}$ the reverse. Conditional on $n=n_{01}+n_{10}$, the null reference is

\[
n_{01}\sim\operatorname{Binomial}(n,1/2).
\]

The exact two-sided McNemar p-value doubles the smaller binomial tail. It is a secondary paired diagnostic; the grouped bootstrap is primary because benchmark records may share structure.

## 12. Leakage contract

Data construction must complete before fitting. Integrity checks establish that task IDs, normalized queries, and the configured **label-bearing** grouping keys do not cross splits. For positive records the grouping family is the target tool; for irrelevance records it includes all offered tools. Non-target candidates in positive multi-tool menus are not grouping keys: the reference audit found 69 candidate tool names shared by outer train and development test, with each recurrence involving a positive-menu non-target in at least one partition. This is therefore not an unseen-tool evaluation, and the checks do not establish schema independence. Exact normalized-query matching also does not detect paraphrases, near-duplicate templates, or other shared structure within the source benchmark.

Supervised-MLE and preference fitting use only their outer-training partitions; calibration and routing-rule selection use validation only. The development-test partition is excluded from those choices in code, but its results have been inspected during development, so this is not a preregistered confirmatory study. Because all records originate in one public benchmark family, the absence of overlap under the configured keys does not imply semantic independence or external validity.

## 13. Interpretation discipline

A favorable paired interval would support only a statement of this form:

> On the pinned BFCL-derived routing study, isolated from fitting and calibration under the documented constructed-group rule, the refined compact policy improved exact tool/`NO_TOOL` decisions relative to the named reference.

It would not establish an official BFCL score, argument-generation accuracy, successful tool execution, general language-model improvement, production safety, or value under a real application's error costs. See [README.md](README.md) for the concise claim boundary.
