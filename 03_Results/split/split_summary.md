# Split summary (mode: image)

Original images: 150, excluded: 1, used: 149

| class | train | val | test | excluded | total used |
|---|---|---|---|---|---|
| circle | 28 | 6 | 6 | 0 | 40 |
| square | 25 | 5 | 6 | 0 | 36 |
| triangle | 25 | 5 | 6 | 1 | 36 |
| star | 26 | 6 | 5 | 0 | 37 |
| **total** | 104 (70%) | 22 (15%) | 23 (15%) | 1 | 149 |

Split by drawing (only 1 session(s): a session-level split is impossible, splitting by drawing): stratified per class, random with seed 42. Every image is a different drawing; near-duplicates are excluded beforehand.
