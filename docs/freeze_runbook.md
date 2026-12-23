# HearGuard freeze-day runbook — 23 December 2026

**Hard rule:** after the freeze, do **not** add experiments, change results, retune
models or alter frozen numbers. The only permitted work is verification, release
packaging, link insertion and submission preparation.

**Dates:** results freeze **2026-12-23** · submit **2026-12-23** · deadline
**2027-01-15** · email **submit@bci-award.com**.

## 0. Preconditions

- Confirm the working tree is clean and `HEAD` is the commit to freeze:
  ```bash
  cd /home/wasim/hearguard
  git status --short          # must be empty
  git log -1 --oneline
  ```
- Do not run new training, attack, defense, replay or statistics jobs.
- Confirm the public identity block remains:
  **Wasim Hezam · Taiz University, Yemen · wasimhezam@gmail.com**.

## 1. Final citation re-check

Run the verifier against the final 12-reference list:

```bash
cd /home/wasim/.config/opencode/skills/co-researcher/literature-review
uv run python scripts/verify_citations.py \
  --input /home/wasim/review/aad-audit/award_refs.json \
  > /home/wasim/review/aad-audit/citation-report-freeze.json \
  2> /home/wasim/review/aad-audit/citation-report-freeze.err
```

Expected: exit 0; summary `12 verified, 0 mismatched, 0 not found, 0 retracted`.
Inspect `response_status` in the JSON. If Europe PMC is unavailable, run the
OpenAlex/PubMed retraction supplement and record the limitation. A preliminary pass
on 21 Dec 2026 was complete: 12/12 verified, 0 retracted, `response_status: complete`
(`citation-report-freeze-prelim.json`).

## 2. Prior-art novelty re-check

Re-run the OpenAlex and arXiv searches documented in
`/home/wasim/review/aad-audit/prior_art.md` §5 (auditory attention decoding ×
adversarial / attack / robustness / security / poisoning; neural steering ×
adversarial EEG; EEG-BCI security). Screen titles/abstracts for any AAD-specific
threat model, attack, poisoning or defense benchmark.

Append a dated **§6 Freeze-day re-check (23 Dec 2026)** to `prior_art.md` with the
queries, hit counts and conclusion. If no new AAD-specific security study exists,
keep the novelty statement bounded as:

> "To our knowledge, based on the databases and terms above, as of 23 December 2026,
> no AAD-specific adversarial/security benchmark or defense has been reported."

If a relevant paper is found, do not hide it: revise the novelty claim and citation
list, then re-run the citation verifier.

## 3. Release links and rebuild

1. Make `https://github.com/wasimhezam/hearguard` public (GitHub → Settings →
   General → Danger Zone → Change visibility). Verify it returns HTTP 200.
2. Create the Zenodo upload/draft and **reserve the DOI** before rebuilding, so the
   real DOI can be printed in the PDF/video. Upload will use
   `submission/HearGuard_v1.0_zenodo.tar.gz` generated from the `results-v1` tag.
3. Insert the final GitHub URL and Zenodo DOI via the builders' environment
   overrides (add them if not yet wired):
   ```bash
   export HEARGUARD_GITHUB_URL="https://github.com/wasimhezam/hearguard"
   export HEARGUARD_ZENODO_DOI="10.5281/zenodo.25556960"
   PYTHONPATH=src .venv/bin/python scripts/build_award_pdf.py
   PYTHONPATH=src .venv/bin/python scripts/build_award_video.py
   ```
   Do **not** print a DOI or URL that has not been created/reserved.
4. Verify the PDF: exactly 2 pages, executive summary 3–5 sentences, no `{{...}}`
   or `[confirm...]`, author/affiliation/contact present, figures legible.
   ```bash
   pdfinfo submission/HearGuard_BCI_Award_2027.pdf | grep -E "Pages|Page size"
   pdftotext submission/HearGuard_BCI_Award_2027.pdf - | grep -E "\{\{|\[confirm"
   ```
5. Verify the video: 16:9 1920×1080, H.264/AAC, ≤120 s, captions/transcript match.
   ```bash
   ffprobe -v error -show_entries format=duration:stream=codec_name,width,height \
     -of default=nw=1 submission/HearGuard_BCI_Award_2027.mp4
   ```
6. Commit the final PDF/transcript/docs; create the annotated tag:
   ```bash
   git add -A
   git commit -m "Freeze HearGuard v1.0 results and award artifacts (23 Dec 2026)"
   git tag -a results-v1 -m "HearGuard results freeze v1.0 (23 Dec 2026)"
   git push origin master --tags
   ```
7. Generate the final archive from the tag and upload it to the Zenodo draft:
   ```bash
   python scripts/make_release_archive.py --ref results-v1 --require-clean \
     --out submission/HearGuard_v1.0_zenodo.tar.gz
   ```
   Publish the Zenodo record; confirm the DOI resolves and the GitHub URL is public.
8. If publication changes the DOI/URL after the PDF was built, rebuild once with
   the verified values, re-verify, and upload the corrected PDF to the same record.

## 4. Submission (23 Dec 2026)

- Email **submit@bci-award.com** with:
  - `submission/HearGuard_BCI_Award_2027.pdf`
  - `submission/HearGuard_BCI_Award_2027.mp4`
  - GitHub URL + Zenodo DOI in the body.
- Keep the sent message and confirmation. Deadline is **15 Jan 2027**.
- Final package must remain in-silico/public-data only; no live hardware or human
  targeting; attacks published together with defenses.
