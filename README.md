# Experience Sampling Method in Information Systems Research: data and code

This repository holds the tag data and code behind the LLM-assisted classification in *Experience Sampling Method
in Information Systems Research* (Kasey Morland and Deepak Khazanchi, University of Nebraska at Omaha).

## Data

The data are three tag tables, one per dataset of tags. Each table has one row per paper. Every table carries the
same bibliographic columns: key, title, authors, publication, SCImago (2024) categories and DOI. Tags are lists
separated by semicolons.

| File | Tags | Papers |
| --- | --- | --- |
| [`data/qwen_tags.csv`](data/qwen_tags.csv) | The paper's classification by Qwen 3.8 27B. Columns: `literature_type`, `claims_esm`, `topics`, `recall`, `sampling`, and `vote_tags` (every tag with at least two of three votes in the production run). | 384 |
| [`data/claude_tags.csv`](data/claude_tags.csv) | Claude's blind full-text reference coding. Columns: `sonnet_tags`; `sonnet_rechecked_tags` (after the re-check of disagreements); `opus_tags` (on the 58 papers where `opus_coded` is True); and `open_decision_fills` (Claude's labels for the decisions the pipeline left open). | 384 |
| [`data/gpt_oss_tags.csv`](data/gpt_oss_tags.csv) | The submitted version's classification by GPT-OSS-20B (`tags`: at least two of three votes). It used an earlier prompt set and covered the publisher-search papers only. | 486 |

[`data/search_records.csv`](data/search_records.csv) lists every record the searches returned (912), which is what
Figure 5 counts. Each record has its key, title, publication, DOI and year, plus the screening fields:
- `list`: `publisher` (the publishers' full-text searches), `scopus_search` (the Scopus title/abstract search) or
  `scopus_retrieval` (the Scopus records taken forward for full-text retrieval);
- `database`, `item_type` and `in_frame` (whether the journal is in the frame);
- `term_in_title_abstract`, for Scopus search records;
- `full_text_retrieved`.

`results/esm_is_classifications.xlsx` (also `.csv`) is a readable version of the final classification. It has one
row per paper, with the label each paper is counted under in Figures 7–10.

Full texts, model outputs and reasoning are not included. The papers can be found by DOI.

## Reproduce the results

You need Python 3.12.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
cd code
../.venv/bin/python reproduce.py               # a few seconds
```

| Script | Writes | Paper |
| --- | --- | --- |
| `labels.py` | `results/esm_is_classifications.xlsx`, `.csv` | The labels behind Figures 7–10 |
| `prisma.py` | `results/figures/fig05_prisma.png`, `results/prisma_counts.json` | Figure 5 |
| `figures.py` | `results/figures/fig06_journal_type.png` … `fig10_sampling_method.png`, `results/figure_counts.csv` | Figures 6–10 |
| `validation.py` | `results/table9_validation.csv`; `validation_full.csv` (counts and Wilson intervals); `validation.json` | Table 9; Sonnet–Opus agreement (96%, median κ 0.86); the 38 open decisions (35 classified by Claude, 3 not reported) |
| `agreement.py` | `results/model_agreement.csv`, `.json` | Qwen 3.8 vs GPT-OSS-20B: 91% agreement, median κ 0.70, 306 papers |

With matplotlib 3.11.2 and the Arial font, the figures come out byte-identical to the ones in the paper.

Table 8 (the configuration experiments) cannot be recomputed here: it comes from the experiment runs' model
outputs, which are not published.

## How the papers were classified

Searches ran in November and December 2025 for *"ecological momentary" OR "experience sampling" OR "ambulatory
assessment"*. They covered two sources:
- the publishers' full text (ACM, IEEE, Elsevier, Taylor & Francis, Wiley, AIS eLibrary, INFORMS, Sage);
- Scopus titles, abstracts and keywords.

Both searches covered one journal frame:
- every ACM, IEEE and AIS eLibrary journal;
- every journal SCImago lists under Management Information Systems, Information Systems or Human-Computer
  Interaction;
- the AIS Senior Scholars' basket and the other AIS journals.

The search included 384 journal articles. Each paper's full text was extracted with PyMuPDF `page.get_text()`.
The model, `Dragoy/Swift-1.5-Qwen3.8-27B-abliterated-NVFP4-NInfer` (a 4-bit build of Qwen 3.8 27B), ran with
temperature 1.0 and reasoning off. Each label was decided as follows:

| Label | How it was decided |
| --- | --- |
| Literature type, ESM claim, sampling method | Two coders (seeds 42 and 43) quote the passage behind every tag. Each quote is looked up in the PDF; a quote that cannot be found goes back to the model, up to twice. Where the coders disagree, a third call reads the full text and both answers, and decides. |
| Maximum recall | One call lists each repeated survey item with its window. The shortest window is kept: immediate is up to 5 minutes back, hour is 5–60 minutes. |
| IS topic | At least two of three calls (seeds 42–44) with the production prompt |

Recall and sampling are classified only for ESM studies: papers tagged *study* that say their own study uses ESM
(172 papers). The pipeline left 38 decisions open. Claude classified 35 of them from the full text, and the 3
papers that do not report the property are drawn as Not Specified.

Journal types (Figure 6) come from SCImago categories, not from the model; `common.journal_type` holds the rule.

### Validation

The validation compares the final classification with Claude's blind full-text coding:

- **Sonnet.** A fresh Claude Sonnet instance coded each paper with the classifier's tag definitions.
- **Opus.** Claude Opus coded 58 papers the same way.
- **Re-check.** Where the pipeline and Sonnet disagreed, a fresh Sonnet instance chose between the two answers,
  unlabelled and in random order.

Only disagreements were re-checked, so the re-check can move the reference only toward the pipeline. For that
reason, Table 9 gives each value as a range: from the as-coded reference to the re-checked one. The reference
coders are LLMs, not humans, so these are agreement-based estimates.

## Rerun the classifier

`pipeline/` holds the classifier and every prompt it sends (`pipeline/prompts.py`). Running it needs:
- the PDFs, which are not redistributed: save each one as `<key>.pdf`, named by its key in `data/qwen_tags.csv`;
- an OpenAI-compatible server for the model;
- Node.js, for the quote check.

```sh
pip install -r pipeline/requirements.txt
cd pipeline/quotes && npm install && cd ..
python classify.py final --pdfs ../pdfs          # coders, tiebreak, recall -> ../rerun/
python classify.py votes --pdfs ../pdfs          # three-vote production run -> ../rerun/
```

At temperature 1, a rerun will not repeat every answer exactly.

## Licence

- **Code** (`code/`, `pipeline/`): MIT ([`LICENSE`](LICENSE)). The quote matcher in `pipeline/quotes/` is
  compiled from the [Reviewer](https://github.com/diablozzq/reviewer) project, also MIT.
- **Data and results** (`data/`, `results/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  ([`LICENSE-DATA`](LICENSE-DATA)). If you use them, please cite the paper.
