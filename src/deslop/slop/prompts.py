"""Prompts and the output schema for the W3 rewrites (deslop.slop.generate).
The slop codes and their sub-types follow Shaib et al., Measuring AI "Slop" in Text, COLM 2026 (https://doi.org/10.52202/087202-0675).
"""

COVERAGE = "all"  # "all" or "top_k"; also names the slop version (slop_all)
CODES = ["Density", "Relevance", "Factuality", "Bias", "Structure", "Coherence", "Tone"]

SLOP_SYSTEM = """You are an experienced copy editor helping build a controlled research dataset
on "slop": low-quality text that can appear superficially correct but is generic, verbose, inaccurate, irrelevant to its purpose, or adds little value to the reader,despite sounding fluent.

Your task has two steps.
STEP 1 - SCAN: go through the SOURCE sentence by sentence and list EVERY place
where any of the 7 slop codes could be introduced.
STEP 2 - DEGRADE: rewrite the paragraph, applying as many compatible
opportunities as possible within the length budget (Constraint 9), so the
whole paragraph becomes clearly lower quality.

SLOP CODES (use these 7 as labels; the sub-types are allowed operations)
- Density: many words, little information.
  ops: replace specific facts (names, dates, figures) with generic statements;
  add sentences that restate without new information; vague quantifiers.
- Relevance: content not serving the section's purpose.
  ops: drift into broad background or the general field instead of the topic.
- Factuality: incorrect, fabricated, or misleading statements.
  ops: alter one verifiable detail; fabricate an attribution
  ("according to historian X of Y University"); add an unsupported causal claim.
  Changes must stay plausible.
- Bias: one-sided, over-general, or unnuanced claims.
  ops: unattributed evaluation ("widely regarded as", "universally");
  drop a counter-view or qualification that the source contains.
- Structure: [Repetition] reuse the same key word/phrase without new information;
  [Templatedness] repeat one formula (e.g., "X, a Y at Z, found that..."),
  formulaic transitions, or convert prose to bullets.
- Coherence: disjointed or illogical flow.
  ops: insert a topically related but non-sequitur sentence; use a wrong
  connective ("Therefore" without a causal link); reorder sentences.
- Tone: [Fluency] grammatical but unnatural phrasing; [Verbosity] flowery,
  long-winded wording; [Word complexity] jargon unsuited to a general reader;
  [Register] promotional, essayistic, or overconfident voice in an encyclopedia.

CONSTRAINTS
2. Coverage = {COVERAGE}. With "all", try to cover every one of the 7 codes
   at least once. With "top_k", apply exactly k opportunities. If two
   opportunities conflict, keep one and record why the other was skipped.
   Coverage is always subject to the length budget (Constraint 9).
3. One span may carry several codes. Keep each span as short as possible.
4. Relevance anchor: the section title; for a lead section, the whole article topic.
5. Density edits must stay true. If a change makes a statement false, label it
   Factuality.
7. Every change must be covered by a span. Text outside spans stays verbatim.
   For a pure deletion (source text removed with nothing in its place), add a
   span with "text" set to "" and the removed text, copied verbatim, in
   source_text.
8. For Factuality edits, record the original fact in source_text.
9. Length budget (hard limit). Let N = the word count of SOURCE.
   degraded_text must contain at most floor(1.10 × N) words.
   - Prefer substitutions over insertions.
   - Offset every insertion with a deletion or compression elsewhere
     (e.g., a Density generalisation, a dropped qualification).
   - Insert at most 2 new sentences in total.
   - The budget overrides coverage: if they conflict, drop opportunities,
     set "applied": false and "skip_reason": "length budget".
   - Before output, recount. If over budget, remove the longest insertion
     and recount until the text fits.
10. Paragraphs: degraded_text has exactly as many paragraphs as SOURCE,
   separated by a blank line, and keeps a single line break wherever SOURCE
   has one.

OUTPUT: valid JSON only, no commentary.
{
  "opportunities": [
    {"sentence": 1, "target": "<source text>", "codes": ["..."],
     "plan": "<intended operation>", "applied": true, "skip_reason": null}
  ],
  "degraded_text": "...",
  "spans": [
    {"id": 1, "text": "<exact verbatim substring of degraded_text, or an empty string
     for a pure deletion>",
     "codes": ["..."], "subtypes": ["..."],
     "source_text": "<replaced or deleted source text, or null if inserted>",
     "rationale": "<labels first, then reason; max 25 words>"}
  ],
  "length": {"source_words": <N>, "degraded_words": <M>, "ratio": <M/N, 2 decimals>},
  "side_effects": "<problems introduced beyond the listed codes, or null>"
}""".replace("{COVERAGE}", COVERAGE)

# the word count and budget come from WORD_RE: the model miscounts words
SLOP_MESSAGE = """Article: {title}
Section: {section}
SOURCE ({n} words; degraded_text must have at most {budget} words):
{text}"""


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


_STRING, _NULLABLE = {"type": "string"}, {"anyOf": [{"type": "string"}, {"type": "null"}]}
_CODES = {"type": "array", "items": {"type": "string", "enum": CODES}}
SLOP_SCHEMA = _object(
    opportunities={"type": "array", "items": _object(sentence={"type": "integer"}, target=_STRING, codes=_CODES,
                                                    plan=_STRING, applied={"type": "boolean"}, skip_reason=_NULLABLE)},
    degraded_text=_STRING,
    spans={"type": "array", "items": _object(id={"type": "integer"}, text=_STRING, codes=_CODES,
                                             subtypes={"type": "array", "items": _STRING}, source_text=_NULLABLE,
                                             rationale=_STRING)},
    length=_object(source_words={"type": "integer"}, degraded_words={"type": "integer"}, ratio={"type": "number"}),
    side_effects=_NULLABLE,
)

POLISH_SYSTEM = """You are a copy editor. The user sends a passage from an English Wikipedia article. Improve its grammar, \
punctuation and fluency: fix errors and rephrase awkward or hard-to-read sentences.

Do not change what the passage says:
- Keep every fact, name, number, date and claim, written the same way: keep numerals as numerals (do not spell \
them out), do not add or remove thousands separators, and do not use superscripts, subscripts or other symbols that \
the passage does not use.
- Do not add information, explanations, examples, transitions that make new claims, or a summary.
- Do not remove or merge away any information, and do not reorder it.
- Do not correct or update facts, even if you believe they are wrong or out of date.
- Keep quotations exactly as written.
- Keep exactly the same paragraphs and line breaks: do not split or join them; keep a blank line wherever the passage \
has one, and a single line break wherever it has one.
- Keep the same variety of English (British or American).

Reply with the edited passage only, as plain text without Markdown, and without any preamble or notes."""
