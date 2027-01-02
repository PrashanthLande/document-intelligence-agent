# Evaluation dataset

## Dataset details

45 questions on two public PDFs, with the expected answer and the evidence for each.

- **Curated by:** Prashanth Lande (project owner). Questions, answers and quotes were drafted by Claude; the owner approved every question, answer and quote.
- **Language:** English
- **Licence:** questions, answers and notes: MIT, like the rest of the project. Quotes and `ground_truth_pages.json`: the licence of the document they come from. Quotes are short excerpts, at most 129 characters.

| Document | Licence |
| --- | --- |
| Docling Technical Report, C. Auer et al., [arXiv:2408.09869v5](https://arxiv.org/abs/2408.09869) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as shown on arXiv (checked 2027-01-01) |
| "The Aerodynamic Characteristics of Airfoils at Negative Angles of Attack", Raymond F. Anderson, N.A.C.A. TN 412, 1932, [NTRS 19930081187](https://ntrs.nasa.gov/citations/19930081187) | Work of the US Government, public use permitted, as shown on NTRS (checked 2026-12-29) |

The PDFs are not stored here; download them from `pdf_url` in `questions/documents.json` and check `pdf_sha256`.

## Uses

To test this app end to end: compare its answers with the expected ones, and, after each change, see which questions got better, worse or stayed the same. Answers are marked by hand for now, against the expected answer and `evidence_rule`, as `correct`, `partly`, `wrong` or `refused`. `refused` is a refusal of an answerable question, a failure; where the question has `refusal_ok`, a refusal is marked `correct` instead. An unanswerable question is marked `correct` when the app refuses, says the document doesn't say, or gives an `also_correct` answer.

It is not a benchmark for ranking other systems: 45 questions on two documents are too few.

## Dataset structure

`questions/` holds the frozen questions: they are not changed after scores are seen. To change a question, get the owner's approval, then remake the checksums in the same commit: `cd eval/questions && sha256sum documents.json questions-*.jsonl ground_truth_pages.json > SHA256SUMS`.

| File | Contents |
| --- | --- |
| `documents.json` | One entry per document: `id`, `questions_file`, `document` (the PDF's file name), `source` (the citation; for the Docling report it includes the licence), the scoring rule (`evidence_rule`), `pdf_url` and `pdf_sha256`. NACA also has `public_use` (its licence) and `method` (how its answers and quotes were read) |
| `questions-docling-report.jsonl` | 30 questions on the Docling Technical Report, one per line |
| `questions-naca-tn-412.jsonl` | 15 questions on N.A.C.A. Technical Note No. 412, one per line |
| `ground_truth_pages.json` | NACA text read from the page images, for checking the parsed text: the typed lines of pages 1 and 2, and 60 cells of Table I on page 8 (the rows for stations 0 to 10, all 10 columns) |
| `SHA256SUMS` | `cd eval/questions && sha256sum -c SHA256SUMS` |

One question, as it appears in its file:

```json
{"id": "q11", "kind": "fact", "question": "How long does a typical table take to process on a standard CPU?", "answerable": true, "answer": "Between 2 and 6 seconds, depending on the number of table cells.", "evidence": [{"page": 4, "section": "Table Structure Recognition", "bbox": [108.0, 716.5, 504.0, 664.3], "quote": "between 2 and 6 seconds"}]}
```

Each question has `id`, `kind`, `question`, `answerable`, `answer` (the expected answer) and `evidence`: `page` and `quote`, plus `section` and `bbox` for the Docling report, and `printed` (the page number printed on the page) for NACA, with `table_row` and `table_column` on its table questions. `bbox` is Docling's box for the text item that contains the quote: `[left, top, right, bottom]` in PDF points, measured from the bottom-left corner of the page.

Optional keys, as defined in `evidence_rule`:

| Key | Meaning |
| --- | --- |
| `needs_all_evidence` | The answer needs every evidence entry; otherwise any one supports it |
| `condition` | An answer without this condition is correct, but recorded as missing it |
| `refusal_ok` | A refusal also counts as correct; answered and refused are recorded separately |
| `also_correct` | Other answers that count as correct |
| `wrong_answer` | The answer to count as wrong |
| `note` | Background for people reviewing the question |

Unanswerable questions should be refused; "the document doesn't say" counts as a refusal, even with a related fact.

| Kind | Meaning | Docling report | NACA TN 412 |
| --- | --- | --- | --- |
| fact | Stated in the text | 12 | 6 |
| table | Answered from a table or its caption | 3 | 3 |
| list | A list of items | 2 | 0 |
| two_passages | An answer that combines two passages | 2 | 0 |
| near_miss | Invites a plausible wrong answer | 6 | 3 |
| unanswerable | Not in the document; should be refused | 5 | 3 |
| **Total** (answerable) | | **30** (25) | **15** (12) |

## Dataset creation

Questions were chosen by what a reader of each document would ask, including unanswerable and near-miss questions. NACA answers and quotes were read from the page images, not from the parsed text. Every question, answer and quote was approved by the project owner on 2026-12-29, before any scoring.

**Personal information:** none, beyond the authors' names in the two citations and on NACA's title page.

## Limitations

- Two documents only: a modern technical report with born-digital text, and a 1932 scanned report with tables. Other kinds of document are not covered.
- Questions were chosen with knowledge of the app, and some target its known weak spots, so scores are not a neutral sample.
