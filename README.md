<div align="center">

<img src="downloader/ui/assets/app.png" width="96" alt="Downloader icon">

# Downloader

**A download manager for Windows with its own recommender, from TF-IDF to SASRec, written from scratch.**<br>
Paste any link (a file, a YouTube video or a whole playlist) and Downloader works out what it is.<br>
Then **For you** suggests what to watch next, ranked by models built by hand, up to self-attention.

[![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-2563EB?logo=windows&logoColor=white)](#install)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#run-from-source)
[![Qt](https://img.shields.io/badge/Qt-6%20(PySide6)-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![License: MIT](https://img.shields.io/badge/License-MIT-6EA8FE)](LICENSE)

[**The recommender**](#for-you-a-recommender-built-by-hand) · [Features](#features) · [Release notes](RELEASES.md) · [Run from source](#run-from-source)

<br>

<img src="screenshots/dark.png" width="860" alt="Downloader in the dark theme: a smart paste bar showing a YouTube video's quality options above a list of downloads">

</div>

<br>

## For you: a recommender built by hand

Most download managers just download. This one also learns what you like. The **For you** page
suggests YouTube videos ranked by the app's own recommender, not YouTube's, and every model behind it
was written from scratch in plain Python: **no ML library, no pretrained model, no cloud.** It trains on
your PC, from what you download, dismiss and scroll past, and every card says why it's there.

It grew one rung at a time, from simple word counting to attention, and each new ranker has to *beat the
one in charge on your own lists* before it gets to rank anything:

| Step | What it adds | Written by hand |
|---|---|---|
| **v1** | Suggestions with reasons | TF-IDF, a taste profile that fades with age |
| **v2** | Learns from what you do | Logistic regression, gradient descent |
| **v3** | Learns combinations ("long videos are fine from this channel") | Neural network, backpropagation |
| **v4** | Matches by meaning, not just words | word2vec embeddings |
| **v5** | Tries something different, wisely | Thompson sampling, Bayesian logistic regression |
| **v6** | *(studied outside the app)* | Matrix factorization (ALS, BPR) |
| **v7** | Matches your taste to a title, vector to vector | Two-tower network |
| **v8** | Reads your downloads *in order* | SASRec (self-attention) |

**Why this order?** opens the box: which ranker is on, how far learning has got, the weights it learned,
the nearest words it found (`lion → leopard, hunt, …`) and, with v8, the past download it leaned on most.
See the [release notes](RELEASES.md) for when each step landed.

### How For you works

After a few video downloads, the **For you** page suggests YouTube videos picked by the app's own
ranking, not YouTube's: it searches for your favourite channels and title words, scores what it
finds with TF-IDF against what you've downloaded, and keeps the list varied (at most two per
channel, plus one "something a little different"). Every card says why it's there
(**Because you downloaded … · shared words**), and **Why this order?** shows the score behind it.
**Dismiss** and **Not this channel** teach it what you don't want. It only searches when you open
the page or press **Refresh**, and nothing leaves your PC except that search. Turn it off in
Settings.

It also learns from what you do. Every suggestion you download, dismiss or scroll past trains a
small logistic-regression model on your PC, written by hand with gradient descent. Once it has
enough to go on (100 suggestions and 10 downloads), it is tested against the hand-tuned ranking on
your most recent lists, and it takes over only if it does at least as well. **Why this order?** says
which ranking is on, how far learning has got, and what the model learned. Running from source with
`pip install -e .[ml]` adds scikit-learn as a second trainer, so you can compare its weights with
the hand-written one; the .exe uses the hand-written trainer only.

Next to it trains a small neural network (9 inputs → 8 hidden neurons → 1, ReLU), also by hand with
backpropagation. It can learn combinations the first model can't ("long videos are fine from this
channel"), but it needs more data, so it takes over only when it beats both other rankings on your
lists. With equal results, the simpler model stays on. `scripts/rec_eval.py --activation tanh`
compares activations on the same data.

**Match by meaning.** Word matching thinks "piano cover" and "acoustic version" have nothing in
common. So the app also has its own word embeddings: every word gets 32 numbers, learned by a
hand-written word2vec from which words appear together in video titles. Words used the same way end
up close, and a suggestion is scored by how close it is to your three nearest downloads. The app
ships with vectors trained on about 21,800 public YouTube titles, and retrains them on the titles
you see every 300 new ones, all on your PC. Meaning only ranks the page when it beats word matching
in a test; a banner says when it starts, and **Why this order?** shows the nearest words it learned
(`lion → leopard, hunt, …`). Turn it off with **Match by meaning** in Settings.

Programs, archives and course videos you download count too, at half the weight of a video: after
`blender-4.2-windows-x64.msi`, Blender videos that turn up rank higher. Only the cleaned name is used
("blender"), it is never sent to YouTube (a file name can carry a person's name), and documents and
pictures never count. **Use file downloads for suggestions** in Settings turns this off.

**Discovery card.** Card 5, "something a little different", comes from further down the list
(ranks 11–30). **Discovery card** in Settings picks who chooses it:
- **Random**: any card from that range, as before.
- **Learn which search works** (the default): a hand-written Thompson-sampling bandit keeps a guess
  for each kind of search (your channels, newest uploads, title words) of how often its discovery
  card gets downloaded. Each refresh it draws from those guesses, so a kind it knows little about
  still gets tried, and one that keeps missing gets tried less. Old results fade over a month.
- **Learn from every input**: a Bayesian logistic regression, also by hand (Laplace approximation,
  Newton's method, Cholesky), keeps a belief over how much each input matters, draws one set of
  weights per refresh, and lets them pick the card.

**Why this order?** shows what the chosen one has learned so far.

**Two-tower ranker (experimental, off by default).** **Try the two-tower ranker (v7, experimental)** in
Settings turns on a small two-tower network: one tower turns a video's title into a vector, the other turns
your recent downloads into a vector, and the score is how well the two line up. It learns only from your
own lists (the word vectors from **Match by meaning** stay fixed, and only the two small layers on top
learn), and it ranks For you only when it beats the current ranker on your newest lists. With the setting
off, none of its code runs.

**Sequence ranker (experimental, off by default).** **Try the sequence ranker (v8, experimental)** reads your
recent downloads *in order*, oldest first, with a small attention network (one SASRec block): each step looks
back at the earlier downloads that matter for it, so what you got yesterday can count for more than what you
got last month. It turns titles into vectors the same way as the two-tower ranker, learns only from your own
lists, and ranks For you only when it beats whichever ranker would rank otherwise, the two-tower one included.
**Why this order?** then also names the past download it leaned on most. With the setting off, none of its
code runs.

## Light or dark, your choice

The whole window follows the theme, title bar included. Switch with the sun/moon button on the left.

<table>
  <tr>
    <td><img src="screenshots/dark.png" alt="Dark theme"></td>
    <td><img src="screenshots/light.png" alt="Light theme"></td>
  </tr>
  <tr>
    <td align="center"><sub>Dark</sub></td>
    <td align="center"><sub>Light</sub></td>
  </tr>
</table>

## Features

<table>
  <tr>
    <td width="50%" valign="top">

### One smart paste bar
Paste anything. A **file** starts right away. A **YouTube video** shows quality buttons
(1080p · 720p · 480p · Audio) with the size of each. A **playlist** shows how many videos,
how long, and how big. Links you copy anywhere appear here by themselves.

### Fast, and it picks up where it stopped
Each file is split into parts fetched over **1, 4, 8 or 16 connections** at once. Pause, close
the app, come back tomorrow: it resumes from the bytes it already has. Servers that refuse many
connections are handled by backing off to one at a time.

### Never loses or overwrites your files
A name that's taken gets ` (2)`. Network drops are retried by themselves. Errors are written for
people: *"server refused (403) · link may have expired"*, with a **Retry** button.

  </td>
  <td width="50%" valign="top">
    <img src="screenshots/formats.png" alt="The full list of formats for a video, with sizes">
  </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
    <img src="screenshots/playlist.png" alt="Choosing which videos of a playlist to download">
  </td>
    <td width="50%" valign="top">

### YouTube videos and whole playlists
Pick the quality once for a whole playlist, or tick just the videos you want. Files are
numbered (`01 - Title.mp4`) into a folder named after the playlist. Videos are saved as **H.264
MP4 with sound**, so they play in any player. "More formats" offers every quality, sound-only
M4A, and MP3.

### Subtitles, too
Turn them on in Settings and they're saved next to each video.

  </td>
  </tr>
  <tr>
    <td colspan="2" valign="top">

### Just the part you want
Switch on **Clip** and drag the two handles on the bar to keep only the part you want, say
1:00 to 2:30 of a long video, or type the times. The size updates as you drag. Cuts are exact,
and the file is named `Title (1-00 to 2-30).mp4`.

<img src="screenshots/clip.png" alt="A YouTube video with Clip on: a bar with two handles selects 1:00 to 2:30, and the size shows the clip's estimate">

  </td>
  </tr>
  <tr>
    <td width="50%" valign="top">

### Knows what you already have
Paste a link you downloaded before and it says so, with **Open folder** right there, even when
it's the same YouTube video under a different link, or a clip of it. A file that's already in
the folder is spotted too, and one that turns out identical to another is pointed out, with
**Delete this copy** or **Keep both**.

### Checks the file arrived intact
Paste a checksum (SHA-256, SHA-1 or MD5) in the optional box, or, on `https://` links, let the
app find the `SHA256SUMS` a site publishes next to the file. Once downloaded, the card says
**✓ matches the site's SHA-256**, or warns that the file may be damaged and keeps it aside,
never under its real name. MD5 and SHA-1 are marked as weak checks. A checksum proves the file
arrived intact, not that the site itself is trustworthy.

  </td>
  <td width="50%" valign="top">
    <img src="screenshots/checks.png" alt="Cards being checked, verified, failing their checksum, and identical to a file already in the folder; the paste bar found the site's SHA256SUMS">
  </td>
  </tr>
  <tr>
    <td width="50%" valign="top">

### A queue that runs itself
Choose how many downloads run at once; the rest wait their turn, and **Start now** jumps the
line. Set a **speed limit** to keep the connection usable, and decide what happens when
everything's done: nothing, a notification, or **put the PC to sleep**.

### Scheduler
Start the queue at night and stop it in the morning, on the days you choose.

### Lives in the tray
Close the window and downloads carry on. You get a note when something finishes or fails.

  </td>
  <td width="50%" valign="top">
    <img src="screenshots/queue.png" alt="The Queue page: downloads at the same time, connections per file, speed limit, when the queue finishes">
  </td>
  </tr>
</table>

## Install

Download **`Downloader-Setup-1.0.0.exe`** from the
[latest release](https://github.com/mohamed-ibrahim47/downloader/releases/latest) or from
[SourceForge](https://sourceforge.net/projects/downloader-for-you/), run it, and open Downloader from the
Start menu. It needs 64-bit Windows 10 or 11. No Python needed, and FFmpeg is included.

The installer isn't code-signed, so Windows may say "Windows protected your PC": click **More info → Run anyway**.
The release page lists its SHA-256 if you want to check the file first.

Your downloads list and settings are kept in `%LOCALAPPDATA%\Downloader`. Uninstalling, from Windows
Settings → Apps, leaves them there.

## Run from source

Python 3.10 or newer on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
python -m downloader
```

Set `DOWNLOADER_HOME` to keep the downloads list and settings somewhere other than
`%LOCALAPPDATA%\Downloader`.

### Tests

```bash
pip install -e .[dev,ml]         # ml is optional: it adds scikit-learn's trainer and its tests
python -m pytest                 # add RUN_NETWORK=1 to include the tests that talk to YouTube
```

The download engine is tested against a local test server that can refuse partial downloads,
hide the file size, drop connections, redirect, and limit connections.

### Build the .exe

```powershell
powershell -File scripts\build_exe.ps1   # set DOWNLOADER_BUILD to choose the output folder
```

## How it's built

| Part | What it does |
|---|---|
| `downloader/engine` | Plain Python, no Qt: link detection, multi-connection HTTP downloads with resume, the queue, the scheduler, YouTube through yt-dlp, and a SQLite store. |
| `downloader/engine/recommend` | The For you recommender, plain Python with no ML library: words, hand-written TF-IDF, a profile that fades with age, YouTube search queries, ranking with reasons, a SQLite log of what was shown and what you did with it, two learned rankers trained on that log (logistic regression and a small neural network), hand-written word2vec embeddings for matching by meaning, two bandits for the discovery card (Thompson sampling by search kind, and a Bayesian logistic regression), an optional two-tower ranker, and an optional sequence ranker (SASRec). |
| `downloader/ui` | PySide6 window. A controller turns the engine's background-thread events into Qt signals, so the window never waits on the network. |
| `scripts/` | Building the `.exe` (PyInstaller) and drawing the app icon. |

## Please note

Downloader is for downloading content you have the right to download. Respect the terms of the
sites you use and the rights of the people who made the content.

## Credits

- [yt-dlp](https://github.com/yt-dlp/yt-dlp) (Unlicense) for YouTube.
- [FFmpeg](https://ffmpeg.org), via [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg), for joining video and sound.
- [Qt for Python (PySide6)](https://doc.qt.io/qtforpython-6/) (LGPLv3) for the interface.
- [Inter](https://rsms.me/inter/) by Rasmus Andersson (SIL Open Font License 1.1, see `downloader/ui/assets/fonts/OFL.txt`).

<div align="center">
<sub>MIT License · [licences of the bundled parts](licenses/THIRD-PARTY.md) · A rewrite of a little PyQt5 downloader I made back in 2018.</sub>
</div>
