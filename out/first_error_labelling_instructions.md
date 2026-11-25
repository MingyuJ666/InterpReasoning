# Labelling task

Your batch file holds up to 20 items. Each item starts with a line `=== ITEM <key> ===` and gives an exam problem, its
reference answer, and a solution whose final answer is WRONG. The solution is split into numbered parts [1], [2], ...

For every item give two labels.

## 1. part
The number of the FIRST part that contains the decisive mistake, the one that makes the final answer wrong: a wrong
claim, a wrong calculation or count, a misreading of the problem, an unjustified assumption, or a wrong plan that the
rest merely follows. Parts before it must be correct and on a workable path. If the only mistake is in stating the
final answer, give that part. Use 0 only if you cannot tell.

## 2. type
Classify that first mistake with this test:
- knowledge: the solver believes something false about the subject matter, or lacks a needed piece of it. This covers a
  wrong or missing fact, definition, theorem, formula, legal rule, statute content, drug property, diagnostic criterion
  or guideline, and also judging a statement true or false wrongly because of what the solver believes the law, the
  medicine or the mathematics says. Test: a correct textbook or statute lookup of one item would have prevented it.
- reasoning: every fact and rule the solver relies on is correct and sufficient, but the solver goes wrong in working
  with them: a derivation, calculation, counting or case analysis, an unjustified assumption or leap, a logical slip, or
  contradicting its own earlier analysis. Test: no lookup would help; the solver had what it needed.
- other: the question is misread, the solution is incomplete or cut off, or you cannot tell.
Do not default to reasoning. Decide by the test.

## How to work
- Actually check the mathematics or the law in each part against the problem and the reference answer; do not guess
  from the position of the final answer. Work the problem yourself where needed.
- Judge each item on its own. Do not look at any other file in this folder tree than your batch file and this one.
- Do not run code that calls any API or the network.

## Output
Write one JSON object per line to your output file, one line per item, in the order of the batch:
{"key": "<key exactly as in the ITEM line>", "part": <integer>, "type": "knowledge" | "reasoning" | "other", "reason": "<one sentence naming the mistake>"}
Then reply with one line: how many items you labelled and how many got part 0.
