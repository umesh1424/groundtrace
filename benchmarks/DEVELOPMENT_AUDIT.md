# Development error audit

The review used only development predictions. Counts are descriptive of the selected development sources. The manual examples below are useful for regression tests, but the reviewed cases do not establish the prevalence of each cause across the benchmark.

## HaluEval QA

The development run evaluated 100 pairs. At the existing 0.70 threshold, it flagged 83 of 100 hallucinated answers and 82 of 100 faithful answers. Of the 82 false positives, all were single-sentence outputs, 61 were labeled PARTIAL, and 21 were labeled CONTRADICTED. Twenty had a supporting span. Each of the 17 false negatives contained only supported or partially supported sentences and had a maximum entailment score of at least 0.85. Fourteen had at least one supporting span. I reviewed eight seeded errors of each type against their questions and evidence.

| Priority | Observed failure | Development examples |
|---|---|---|
| 1 | Short answers are checked as standalone text. The verifier sees a name, number, or yes/no token with no relation from the question. A faithful answer can receive neutral NLI or strong entailment with too little lexical overlap to pass. | qa-2831 (Dan Quayle), qa-8253 (The Seldom Scene), qa-7018 and qa-8967 (yes). In qa-7018, entailment was about 0.99 and lexical overlap was zero, so trust was about 0.68. |
| 2 | High entailment can survive a wrong entity or a reversed relation. An evidence span can be attached to a sentence that copies enough correct background despite changing the answer. | qa-145 substitutes an incorrect park name. qa-8253 changes The Seldom Scene to Seldom Blues. qa-9106 reverses the age comparison implied by the two birth dates. |
| 3 | The benchmark label sometimes measures answer specificity or completeness beyond factual grounding. Some labels are hard to adjudicate with the available evidence. | qa-9033 gives the US where the reference expects New York City. The candidate in qa-564 repeats supported facts about the Kansas City Chiefs. The cited source for qa-3996 gives one filmmaker's first film date and the other filmmaker's birth date, making the ordering plausible but less explicit. |

These observations support question-aware claim construction and relation checks as the first changes to test. They also show why a threshold adjustment on its own is unlikely to separate the classes. Many faithful answers score below the threshold while the missed hallucinations already have high entailment. Track an adjudicated development subset separately from the official-label metrics so label ambiguity is visible.

## RAGTruth QA smoke review

The development smoke run covered six responses to one question. The verifier flagged all six, including three reference-faithful responses. In responses 13392 and 13393 it placed faithful paraphrases of the Farkle scoring rule in the lowest trust band even though the matching passage stated the rule. In 13397 it also put a conversational opener in the lowest trust band. These examples support explicit distinction between factual claims, conversational text, and genuine contradictions. The smoke run had no false negatives to review. A broader development sample is needed to estimate how often these failures occur on RAGTruth.
