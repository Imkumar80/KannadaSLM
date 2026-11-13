# Kannada Speech Embedding Evaluation — Dataset Card (development)

## Status

**Not ready for publication or model-quality claims.** No new public dataset
has been collected or released. The current local manual prosody collection
contains 30 candidate files from two filename-identified speakers, one named
dialect, and five filename-derived emotion tags. The pilot builder decoded 27
files; three failed audio decoding. All 27 decoded files are 48 kHz stereo,
with durations from 1.056 to 6.744 seconds (about 0.0323 hours total). It has
no transcripts, semantic-pair labels, recording-condition labels, consent
documentation, or verified redistribution rights. Names in filenames are
technical IDs, not verified demographics.

The IndicVoices Kannada preparation already in the repository is a separate
speech/transcript resource. Its manifest records 313,221 train and 4,126
validation examples; 218 speakers overlap between splits and 205 validation
transcripts recur in training. The SraVaani fine-tuning run used the full train
partition. Therefore its existing validation metrics cannot establish
speaker-disjoint generalization or independent semantic understanding.

## Intended research use

When a rights-cleared, reviewed corpus exists, this dataset should support:

- Speech/text retrieval against a declared frozen text representation.
- Human-reviewed same-meaning, related, unrelated, similar-wording/different-
  meaning, and negation/contrast pairs.
- Speaker-disjoint generalization and documented dialect/condition slices.
- Robustness by duration, speaking style, recording device and environment.

Retrieval against transcripts alone is a paired-text proxy, not proof of
semantic understanding. Keep emotion/prosody annotations separate from
semantic annotation.

## Collection and annotation requirements

Before collecting or publishing:

1. Establish an approved protocol, informed consent, withdrawal process,
   retention policy, and license for each source.
2. Record only attributes that are justified, optional, consented, and safe to
   publish. Do not infer demographic attributes from a voice.
3. Use native/qualified Kannada annotators for transcript normalization and
   semantic descriptions. Double-review semantic pairs and report agreement.
4. Record source provenance, license URL/version, consent status, sample rate,
   channels, duration, checksum, speaker ID, dialect, and recording condition.
5. Detect corrupt/empty files and exact audio duplicates; review transcript
   alignment and Kannada orthography.
6. Create reproducible speaker- and semantic-group-disjoint splits, with a
   protected held-out test set.
7. Release only after privacy, rights, consent, and annotation review pass.

The proposed version-one scale (10k–15k utterances, 100+ speakers, 30–50
hours, 30–50 semantic categories) is a target, not a current fact. The schema
is defined in `annotation_schema.json`; no target count is fabricated.

## Ethical and licensing notes

Current manual audio has unknown consent and license status and must not be
redistributed. `redistribution_allowed=false` and `consent_status=unknown`
are intentionally recorded by the pilot manifest builder. A real release
requires explicit approval for each source and appropriate handling of
withdrawal requests.

## Known limitations

- The 27-file pilot integrity/latency run is not evidence of semantic quality:
  no transcripts or reviewed semantic labels are present. Its local output is
  `data/first_module_embedding_evaluation/runs/pilot-baseline-vs-finetuned-smoke/`.
- Two speakers and one dialect cannot support population or dialect claims.
- Emotion labels in filenames are not independently validated.
- No local human-reviewed semantic pairs exist.
- The existing fine-tuned SraVaani checkpoint has no speaker-disjoint
  evaluation split from its training data.
- Hardware-specific live latency and synchronized consumer coverage must be
  measured with the final capture device and software stack.

## Citation

No citation is assigned to this development dataset. A citation and release
version must only be added after a reviewed, rights-cleared public release.
