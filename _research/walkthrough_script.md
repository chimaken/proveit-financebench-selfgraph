# Walkthrough script — SelfGraph vs vector RAG on FinanceBench

Target length: 75-90 seconds. Recorded over the live app.

## Beat 1 — title (0:00-0:12)

"This is Prove It: a SelfGraph knowledge graph against vector RAG, on
FinanceBench. The industry is financial research, and the question is simple.
When an analyst asks about a company's working capital, which system actually
finds the right page of the right filing?"

## Beat 2 — headline (0:12-0:32)

"Here is the answer. On twenty-four questions over six real SEC filings, the
graph retrieves the supporting evidence more often. Recall at ten: zero point
six one eight, against the vector baseline's zero point five five three.

But look at the second number, because it is the more interesting one. Page
accuracy — did the system land on the actual gold page of the filing? The
graph reaches zero point three two six. The baseline reaches zero point two
zero eight. A fifty-seven percent relative gain."

## Beat 3 — the paired table (0:32-0:45)

"Paired over the same questions, the graph is better on six, worse on one,
tied on seventeen. And here is the part we want to be honest about: the
confidence interval still crosses zero at twenty-four questions. The direction
holds across every k, and the page accuracy gain is the clearest signal, but
this sample does not separate the recall difference from noise yet. We say so
on the page."

## Beat 4 — per question (0:45-1:05)

"Click any question and you see what each system actually retrieved. Here is
the failure mode this whole project is about. For a question about AMD's quick
ratio, the dense baseline put six American Express passages in its top ten, and
missed the gold page entirely. Two filings with near-identical balance sheet
wording is exactly what cosine similarity cannot separate — and exactly what a
graph that knows which filing a number came from can."

## Beat 5 — close (1:05-1:20)

"One more thing worth saying. Everything here runs offline. No API key, no
judge model, nothing paid for. The metric is retrieval recall — the same
metric HydraDB publishes for FinanceBench — so a judge can reproduce the whole
thing from a clean checkout in minutes.

The code, the full results, and the five bugs we found along the way are on
GitHub. Thank you."
