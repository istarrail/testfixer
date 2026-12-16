# Repair case · Mixed numeric input

Recorded in the 50-task experiment, task `synthetic-numeric-conversion`, mode `L2`, run `394133029816453bbd634585f185af97`. The input list mixed numeric strings and integers. Sorting it directly raised `TypeError`. The agent converted every element to an integer before sorting.

[Applied unified diff](evidence/numeric-conversion.patch) · [Run verification record](evidence/numeric-conversion.json)

| Check | Before | After |
| --- | --- | --- |
| Target · `test_numeric_strings_are_converted_before_sorting` | Failed | Passed |
| Full fixture suite | 6 failures | 5 failures |
| New failures in `C − B` | — | 0 |

The five remaining failures were present in the baseline and cover other defects in the fixture. The agent used one model request and 2,764 tokens. Final status was `verified`, with full-suite validation.
