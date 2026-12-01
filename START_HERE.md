# Start here (for both of us)

Plain-language guide to the project: what it is, what is already done, what we still have to do, and how to draw.
Deadline: **Friday 4 December 2026**.

## 1. What the project is, in one minute

We teach a small neural network (a CNN) to look at a **photo of a hand-drawn shape** and say which of four it is:
**circle, square, triangle, star**.

The assignment asks for a comparison:

- **Run A:** the CNN learns only from our real photos.
- **Run B:** the *same* CNN with the *same* settings learns from our real photos **plus extra fake drawings** made by a
  second network (a cVAE, a small generative model that learns to draw new shapes after seeing ours).
- Both are tested on the **same set of real photos that neither model ever saw**. Did the fake drawings help, hurt,
  or change nothing? Any of these answers is fine; it just has to be measured honestly.

Then there is a small website (Gradio app): you upload a photo or draw with the mouse, and it shows what Run A and
Run B think, side by side, plus a gallery of drawings the cVAE invented.

## 2. What is already done

All the code is written and tested on **computer-generated fake photos** (only to prove the code runs; those numbers
mean nothing). One command does everything once the real photos exist:

1. check the photos (blurry? duplicates? wrong counts?)
2. clean them up: cut out the shape, make it white on black, resize to 32x32 pixels
3. split them into train / validation / test **by session** (explained below)
4. train Run A, train the cVAE, generate and filter fake drawings, train Run B (each 5 times with different seeds)
5. evaluate on the test photos: accuracy, confusion matrices, examples of mistakes, comparison table
6. write the report draft with all numbers filled in, and build the 01-05 submission folders

**What is missing is only our photos**, and then a few parts of the report that only we can write.

## 3. What we do, step by step

| # | what | who | when |
|---|---|---|---|
| 1 | Read this file and section 4 (drawing rules) | both | now |
| 2 | Draw and photograph **4 sessions** (sizes below) | both | as soon as possible |
| 3 | Send photos to Kanan's laptop, sorted into folders per session and shape (e.g. `s1/circle/`) | both | after each session |
| 4 | Import photos, run the quality check, look at the flagged photos together, decide which to drop | Kanan runs, both decide | after the last session |
| 5 | Run the whole pipeline (`bash run_all.sh`, ~15 min) | Kanan | |
| 6 | Look at the mistakes the model made and write why (report TODO) | both | |
| 7 | Fill in `01_Dataset/CAPTURE_NOTES.md` (paper, pens, light, phone, who drew, per session) | both | right after each session, while we remember |
| 8 | Write "individual contributions" in the report, read the whole report, check the numbers | both | |
| 9 | Try the app, upload to Google Drive, submit | both | before 4 Dec |

### Why "sessions" matter

A **session** = one sitting where we draw and photograph a batch, under the same conditions (same day/room/light).
The test photos must come from a session the model never trained on. Otherwise it could recognise "the yellow
sticky note from Tuesday" instead of the shape, and the score would be fake-good. The file name starts with the
session number: `s3_star_07.jpg` = session 3, star, photo 7.

**Per shape, per session, take this many photos:**

| | s1 | s2 | s3 | s4 | total per shape |
|---|---|---|---|---|---|
| photos | 32 | 32 | 13 | 13 | 90 |
| used for | training | training | validation | **test** | |

4 shapes x 90 = **360 photos**. The hard limit is 400 (we keep 40 spare for retakes). If it is a few more or fewer,
that's fine.

Sessions should feel *different* from each other: a different room or time of day (daylight vs lamp), a different
phone, or a different person drawing. With the deadline close, two sessions on the same day are OK if the setting
changes (e.g. s1 Kanan at home in daylight, s2 Sakina in the evening under a lamp, s3/s4 in another room).

## 4. How to draw (the important part)

**Basics**

- **One shape per sheet / sticky note, one photo per drawing.** No other marks, text, or second shape in the photo.
- **Every photo is a new drawing.** Never take two photos of the same drawing (the model would see the same drawing in
  training and test, which counts as cheating).
- Draw by hand, quickly and naturally, like you would on a whiteboard. Not with a ruler or a stencil.

**Mix things up inside every session.** This is what makes the model good:

- paper: white paper, yellow / green / pink sticky notes, maybe lined or squared paper
- pen: ballpoint, gel pen, marker, pencil (dark enough to see), different colours (black, blue, red...)
- size: small and large shapes; not always in the middle of the page
- slightly rotated shapes (a square tilted a bit, a triangle pointing a bit left), but **not upside-down tricks**:
  keep the rotation small (about up to 15-20 degrees)
- thin and thick lines; some neat, some messy

**But keep the mix the same for all four shapes.** If all stars are on yellow notes and all circles in blue pen, the
model learns "yellow = star" instead of the shape. So in each session, use every paper and pen for every shape. An easy
way: grab a paper + pen, draw all four shapes on four sheets, photograph them, switch paper/pen, repeat.

**What each shape should look like**

| shape | OK | avoid |
|---|---|---|
| circle | round or a bit oval, small gap or overlap where the line closes | very flat ellipses, spirals |
| square | four roughly equal sides, roughly right angles, can be tilted a bit | long rectangles, very rounded corners that look like a circle |
| triangle | three corners, any type (equal sides, right-angled, slightly lopsided) | very thin/needle triangles |
| star | the classic **five-point** star, drawn in one line (crossing lines inside) or as an outline | 4- or 6-point stars, asterisks (*) |

Wobbly lines, corners that don't quite meet, and lines that overshoot a little are **good**: real drawings look like
that. Only drop a drawing if even a person would hesitate what it is.

**Outline only, don't fill the shape in.** Do not colour it in.

**Taking the photo**

- Phone roughly above the paper (a little tilt is fine), whole shape in the frame with some space around it.
- No flash glare, no strong shadow of the phone or hand over the drawing.
- A bit of table visible around the paper is fine; the code ignores it.
- Normal phone camera settings; HEIC (iPhone) is fine, the import tool converts it.

## 5. Sending the photos

Put them into folders like this (any file names, the tool renames them):

```
s1/circle/  s1/square/  s1/triangle/  s1/star/
s2/circle/  ...
```

Kanan imports them with `tools/import_photos.py`, which renames to `sX_<class>_NN.jpg`, skips accidental duplicates,
and refuses to go over 400 photos. Write the session details in `01_Dataset/CAPTURE_NOTES.md`.

## 6. Where things are

| folder | what |
|---|---|
| `01_Dataset/` | photos (after import), split list, `CAPTURE_PLAN.md` (more detailed photo rules), `CAPTURE_NOTES.md` (we fill in) |
| `02_Model_training/` | the training code, steps 1-8 (`README.md` explains each) |
| `03_Results/` | all figures and numbers (appears after the real run) |
| `04_Demo_app/` | the website: `app.py` |
| `05_Report/` | the report (appears after the real run) |
| `Project_Assignment_2026.pdf` | the assignment |

Technical setup and commands: `README.md`.
