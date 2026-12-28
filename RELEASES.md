# Release notes

Downloader started as a download manager and grew its own recommender, one rung at a time. Each
recommender step (v1 to v8) is a new way of ranking the **For you** page, all written by hand in plain
Python, with no ML library and no pretrained model.

| App version | Date | Recommender step |
|---|---|---|
| [1.0.0](#100--2026-12-28) | 2026-12-28 | first public release, with a Windows installer |
| [0.9.0](#090--2026-11-21) | 2026-11-21 | **v8** sequence ranker (SASRec, attention) |
| [0.8.0](#080--2026-11-17) | 2026-11-17 | **v7** two-tower ranker |
| — | — | **v6** matrix factorization, studied outside the app (see 0.8.0) |
| [0.7.0](#070--2026-11-16) | 2026-11-16 | **v5** bandits for the discovery card |
| [0.6.0](#060--2026-11-15) | 2026-11-15 | **v4** word embeddings, "match by meaning" |
| [0.5.0](#050--2026-11-14) | 2026-11-14 | **v3** small neural network |
| [0.4.0](#040--2026-11-10) | 2026-11-10 | **v2** logistic regression |
| [0.3.1](#031--2026-11-10) | 2026-11-10 | groundwork for learning |
| [0.3.0](#030--2026-11-07) | 2026-11-07 | **v1** TF-IDF, the For you page |
| [0.2.1](#021--2026-10-31) | 2026-10-31 | — |
| [0.2.0](#020--2026-10-27) | 2026-10-27 | — |
| [0.1.0](#010--2026-10-26) | 2026-10-26 | — |

---

## 1.0.0 · 2026-12-28

**The first public release, with a Windows installer.**

- `Downloader-Setup-1.0.0.exe` installs the app for 64-bit Windows 10 and 11. No Python needed, and FFmpeg
  is included.
- The features are the same as in 0.9.0: files, YouTube videos and playlists, clips, the queue and scheduler,
  checksums, and the **For you** page with every ranker up to v8.
- Uninstalling keeps your downloads list and settings.
- The installed app has a `licenses` folder with the licences of everything it includes.
- Earlier versions were development steps and are numbered 0.1.0 to 0.9.0.

## 0.9.0 · 2026-11-21

**Recommender v8: a sequence ranker that reads your downloads in order.**

- New setting **Try the sequence ranker (v8, experimental)**, off by default. With it off, none of its
  code runs.
- It reads your last 20 downloads oldest first through one SASRec block (self-attention), so each step
  looks back at the earlier downloads that matter for it, and what you got yesterday can count for more
  than what you got last month.
- Each download is turned into a vector from its title, the same way the two-tower ranker does it.
- It ranks For you only when it beats whichever ranker would rank otherwise, the two-tower one included.
- **Why this order?** names the past download it leaned on most for each card.

Fixes in this release:
- v7 and v8 train after the list is on screen, so a refresh never waits for them.
- A title with no usable words is never picked as a wrong answer during training.
- The history is read in one pass, and saved v7/v8 models are parsed once instead of on every list.
- "Leaned most on" is worked out fresh for every list, never left over from an older one.
- v7 and v8 results are saved together, so the ranker in charge changes at most once per training.

## 0.8.0 · 2026-11-17

**Recommender v7: a two-tower ranker.**

- New setting **Try the two-tower ranker (v7, experimental)**, off by default. With it off, none of its
  code runs.
- One tower turns a video's title into a vector, the other turns your recent downloads into a vector, and
  the score is how well the two line up.
- The word vectors from v4 stay fixed; only the two small layers on top learn, and only from your own
  lists.
- It ranks For you only when it beats the current ranker on your newest lists.

Fixes in this release:
- v7 cards show a score, not a chance (it is not a probability).
- A saved v7 model remembers which word vectors it was trained on, so it never ranks with different ones.
- Another video you downloaded is never used as a "no" while training.

**About v6.** Matrix factorization (ALS and BPR) was built and measured in a separate lab, not in the app.
It learns one vector per video ID, and a fresh YouTube search is full of videos nobody has an ID vector
for yet, so it can't rank them. It lost to plain word matching for the same reason, which is what led to
v7 working from titles instead of IDs.

## 0.7.0 · 2026-11-16

**Recommender v5: bandits pick the discovery card.**

Card 5, "something a little different", comes from further down the list (ranks 11 to 30). A new
**Discovery card** setting decides who picks it:

- **Random**: any card from that range, as before.
- **Learn which search works** (the default): Thompson sampling keeps a guess for each kind of search
  (your channels, newest uploads, title words) of how often its discovery card gets downloaded, and draws
  from those guesses each refresh. Little-known kinds still get tried; ones that keep missing get tried
  less. Old results fade over a month.
- **Learn from every input**: a Bayesian logistic regression (Laplace approximation, Newton's method and
  a Cholesky solve, all by hand) keeps a belief over how much each input matters, draws one set of weights
  per refresh and lets them pick.

The pick is saved, so restarting the app neither redraws it nor counts it twice. **Why this order?** shows
what the chosen method has learned so far.

Fixes in this release:
- The bandit's state is cached between redraws of the page.
- The logged chance of each pick is never zero, so later evaluation never divides by zero.

## 0.6.0 · 2026-11-15

**Recommender v4: match by meaning, with word embeddings trained by hand.**

- A hand-written word2vec (skip-gram) gives every word 32 numbers, learned from which words appear
  together in video titles. "Piano cover" and "acoustic version" now end up close.
- A suggestion is scored by how close it is to your three nearest downloads.
- The app ships with starter vectors trained on about 21,800 public YouTube titles, and retrains them on
  the titles you see every 300 new ones, all on your PC.
- Meaning ranks the page only when it beats word matching in a test. A banner says when it starts, and
  **Why this order?** shows the nearest words it learned (`lion → leopard, hunt, …`).
- Meaning is also the 9th input of the v2 and v3 models; older log rows are recomputed when they train.
- New setting **Match by meaning** to turn it off.
- Programs, archives and course videos you download now count toward suggestions at half the weight of a
  video. Only the cleaned name is used, and documents and pictures never count. New setting **Use file
  downloads for suggestions** to turn it off.

Fixes in this release:
- A file name is never sent to YouTube as a search (it can carry a person's name).
- The newest-download search goes by date, so a program fetched today gets its own search.
- Word vectors retrain as their own task after a refresh, never in the middle of one.
- The meaning index is reused between draws, and scoring is a plain dot product, so it's faster.

## 0.5.0 · 2026-11-14

**Recommender v3: a small neural network.**

- A 8 → 8 → 1 network with ReLU, trained by hand with backpropagation, mini-batches, momentum and early
  stopping. It can learn combinations v2 can't, like "long videos are fine from this channel".
- It needs more data, so it ranks only when it beats both v1 and v2 on your lists. With equal results the
  simpler model stays on.
- A starter ranker trained on simulated months was tried as a head start; it ships only if it beats v1
  across those months, and so far it doesn't, so v1 ranks until your own log is big enough.
- Learning now starts sooner: after 100 suggestions and 10 downloads (was 200 and 15).
- **Why this order?** names v3 and the starter when they are in use.
- `scripts/rec_eval.py --activation tanh` compares activations on the same data.

## 0.4.0 · 2026-11-10

**Recommender v2: it learns from what you do.**

- Every suggestion you download, dismiss or scroll past becomes a training row. A logistic regression,
  written by hand with gradient descent, learns from eight inputs per suggestion.
- It is tested against the hand-tuned ranking on your most recent lists and takes over only if it does at
  least as well.
- **Why this order?** says which ranking is on, how far learning has got, and what the model learned.
- Running from source with `pip install -e .[ml]` adds scikit-learn as a second trainer, so the two sets
  of weights can be compared. The .exe uses the hand-written trainer only.
- `scripts/rec_eval.py` compares rankers on a log.

## 0.3.1 · 2026-11-10

- Each suggestion shown is logged with the refresh it came from and the kind of search that found it, so
  the learning steps that follow have the data they need.

## 0.3.0 · 2026-11-07

**Recommender v1: the For you page.**

- After a few video downloads, **For you** suggests YouTube videos ranked by the app's own code, not
  YouTube's.
- It builds a profile from your downloads (channels and title words) that fades with age and is pushed
  away by what you dismiss, searches YouTube with it, and scores what it finds with a hand-written TF-IDF.
- The list stays varied: at most two cards per channel, one search can't fill the page, and card 5 is
  "something a little different".
- Every card says why it's there (**Because you downloaded … · shared words**), and **Why this order?**
  shows the score behind it.
- **Dismiss** and **Not this channel** teach it what you don't want. It follows a change of taste, and
  ignores numbering and filler words (part, episode, ii, …).
- It searches only when you open the page or press **Refresh**, and nothing leaves your PC except that
  search. A setting turns it off.
- Video downloads now remember their channel and tags.

Fixes in this release:
- A late background result can't attach itself to a newer link in the paste bar.

## 0.2.1 · 2026-10-31

- **Clip** gets a bar with two handles; From and To follow it as you drag.
- Pasting a video you downloaded before says so, even under a different link or as a clip of it.
- A file that's already in the folder is spotted before downloading.
- A clip of the whole video is downloaded as a normal video.
- The checksum box is always shown for files.
- Sums files are looked up over `https://` only, the card says whose checksum matched, and MD5 and SHA-1
  are marked as weak checks.

## 0.2.0 · 2026-10-27

- **Clip**: download only part of a YouTube video, with exact cuts. The file is named
  `Title (1-00 to 2-30).mp4`.
- **Checksums**: paste a SHA-256, SHA-1 or MD5, or let the app find the `SHA256SUMS` a site publishes next
  to the file. A file that fails stays a `.part` and is never saved under its real name.
- **Knows what you already have**: a link you downloaded before is pointed out, with **Open folder**.
- **Identical copies**: a finished file that matches one already in the folder is pointed out, with
  **Delete this copy** or **Keep both**.
- Older download lists upgrade in place.

## 0.1.0 · 2026-10-26

The first release: a rewrite of a small PyQt5 downloader from 2018.

- One smart paste bar that works out whether a link is a file, a YouTube video or a playlist, and picks up
  links you copy anywhere.
- Fast downloads over 1, 4, 8 or 16 connections, with resume after a pause, a crash or a restart, and a
  fallback to one connection for servers that refuse more.
- YouTube videos and whole playlists through yt-dlp, saved as H.264 MP4 with sound, plus subtitles,
  every other format, M4A and MP3.
- A queue with a limit on downloads at once, **Start now**, a speed limit, and an action when everything
  is done (notify or sleep).
- A scheduler for night-time downloads, and a tray icon so downloads carry on with the window closed.
- Light and dark themes, title bar included.
- Safe file names: taken names get ` (2)`, and invisible characters and Windows' reserved names in server
  file names are removed.
