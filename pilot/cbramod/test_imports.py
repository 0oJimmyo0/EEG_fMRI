"""Batch-environment import smoke, run before requesting an A6000."""
import extract_frozen
import preflight

assert callable(extract_frozen.preprocess)
assert callable(preflight.main)
print('CBraMod preflight imports passed')
