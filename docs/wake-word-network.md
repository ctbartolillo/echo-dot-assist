# How the wake word network was made and tested

When you say "Alexa, turn on the light", the Echo should only send "turn on the light" to Home Assistant. So it has to
figure out where "Alexa" ends and your command starts. If it starts too late, the command loses its first sound. If it
starts too early, a piece of "Alexa" ends up in front of it.

This page compares two ways of doing that:

- **The old way: a statistical model.** This is what the project has used so far. It knows which sounds "Alexa" is made
  of and lines them up with what the microphone heard. It comes from a free tool called the Montreal Forced Aligner, so
  other pages here call it "the aligner".
- **The new way: a small neural network.** I trained it on thousands of examples in English, German, French and Spanish
  to spot where the wake word ends. The Echo uses it for every language by default — it also works on Japanese
  (10 of 10 right vs 5 of 10 for the old aligner on a very small test), though it wasn't trained on Japanese so your
  mileage may vary. You can switch it off on the settings page to go back to the old way.

Here's how I built it, what it learned from and how I tested it. The other pages about this:
[The start of a request after the wake word](wiki/Wake-word-end.md) explains it for users, and
[Where the request starts after the wake word](wake-word-end.md) has the measurements of the old way.

## The short version

How often each one found the right spot, give or take 40 ms (0.04 seconds), on the test clips that came with this project:

| Language | Clips | Old statistical model | New neural network |
|---|---|---|---|
| English | 1,866 | 76 % | **91 %** |
| German | 1,661 | 75 % | **86 %** |
| French | 570 | 75 % | **93 %** |
| Spanish | 489 | 69 % | **90 %** |

The network never trained on any of these clips. They're all computer generated voices. On recordings of real people
speaking English it got about 99 % right, but that's an easier test (see [below](#real-people-speaking-english)).

If you say the wake word and the command in one breath, expect more misses: 86 % in English, 79 % in German, 90 % in French
and 86 % in Spanish. I can only try it on a real Echo in English.

This is the second network I put here. The first one could only be used non-commercially, because of some of the speech it
learned from. I trained this one from scratch without that speech, so it's CC BY 4.0. It does about as well as the first
one, with a few differences that I list [below](#compared-to-the-first-network).

## What it looks at

The Echo has a wake word detector made by Amazon that listens for "Alexa" all the time. It tells the Echo that it heard
the word, but it's often a bit off about when the word ended. The network takes it from there:

- It gets 2 seconds of sound: 1.5 s before the detector went off and 0.5 s after.
- That gets turned into a picture of the sound (a spectrogram): 40 bands from low to high pitch, one column every 10 ms.
  The average is taken out, so how loud you are overall doesn't change the picture.
- It also gets told how far each column is from the spot where the detector said the word ended.

That's it. It isn't told the language or the wake word, and it doesn't learn your voice. One file does all of it.

For each 10 ms from 0.6 s before the detector's spot to 0.5 s after, it gives the chance that this is where the command
should start. The Echo takes the 50 ms stretch with the highest total, starts 20 ms past the middle of it (to offset
the 5x clipping penalty's slight early lean), and falls back to the old way if that lands nowhere near the detector's
spot.

You can also switch the network off on the settings page ([where](wiki/Wake-words.md#the-neural-network)). The Echo then
uses the old way for every request.

## The network

| | |
|---|---|
| Layers | 5 convolutions, 5 columns wide, spaced 1, 2, 4, 8 and 16 apart, each one added to the one before |
| How much it sees around each spot | about 1.2 s |
| Size | 80 units a layer, about 165,000 trained numbers |
| File | `wakealign/wordend.wae`, 0.66 MB (80 units fits the firmware's blocks of 16 natively, with no padding) |
| Speed on an Echo 2 | 18 to 67 ms a request, 21 ms is typical (timed with the first network, which is the same size) |

The code is `src/hassmic/wordend.c`. `tools/wakealign/wordend.py` has the same thing in Python and the file format.

## What it learned from

22,022 short clips of a person or a computer voice saying a wake word, nearly always with a command after it.

| Where the clips came from | Voices | Language | Clips |
|---|---|---|---|
| Made with Kokoro, a free text to speech program (86 voices and blends) | computer | English | 7,473 |
| Made with Qwen3-TTS, another text to speech program (27 voices for each language) | computer | German 3,456, French 3,037, Spanish 3,925, English 2,345 | 12,763 |
| University of Rochester smart speaker recordings (7 people) | real | English | 1,708 |
| My own Echo recordings from home | real | English | 78 |

The wake words are Alexa, Hey Alexa, Amazon, Computer, Echo, Ziggy, Hey Jarvis, Hey Mycroft and Okay Nabu.

Some things worth knowing about them:

- **Most of the training clips are computer voices**, about 9 out of 10. There just aren't many free recordings of people
  talking to a smart speaker. All the German, French and Spanish ones are.
- **I checked the Qwen3-TTS clips** with speech recognition, and only kept the ones where the right words came out and the
  timing was clear: 11,018 out of 12,941.
- 2,907 of the Qwen3-TTS clips are a wake word and a command said separately and joined together with a short gap.
- **I never trained on the test clips that came with this project**, in any language, so I could use them for testing.
- **I included 78 of my own Echo recordings** (16 versions of each with small time shifts, volume changes, speed changes
  and room hiss, making up about 5 % of each training batch). I marked where the wake word ends by ear in 50 of them. An AI
  model that can listen to audio (Gemini) marked the other 28. The recordings are private, so I can't share them.

The licences are in [`wakealign/README.md`](../wakealign/README.md).

### Making it sound like a real room

Clean recordings don't sound like an Echo across the kitchen. So I used each clip in 10 versions: 4 with the echo of real
rooms that somebody measured, 5 with simulated rooms and 1 with no room. The rooms and noises are from
[OpenSLR 28](https://www.openslr.org/28/), a free collection.

- Each version got a random loudness, from very quiet to normal (-46 to -26 dB below full scale), plus 3 extra
  quiet and soft-voiced versions per clip (-66 to -48 dB below full scale, with realistic room hiss down to -78 dB).
- All of them got some hiss, 18 to 40 dB under the voice (down to 6 dB under on the quiet versions).
- 45 % got a recorded noise too, usually about 12 dB under the voice.
- 20 % got four other people talking in the background, usually about 14 dB under the voice.

I kept 7 of the 21 measured rooms, 40 of the 200 simulated ones and 178 of the 888 noises out while I was testing. The
final network then trained on everything, those rooms included (see [How I tested it](#how-i-tested-it)).

### Where the right answers came from

To learn, the network needs to be told the right answer for each clip. Those came from the full Montreal Forced Aligner
on a PC. It gets the sound and the exact words, and marks where each word starts and ends. The old way on the Echo is a
cut-down version of the same tool, and it has to work without knowing what you're going to say.

I ran it on the clips as they came, before adding any room. At first I ran it on the versions with a room, and the echo
pushed the marks 40 to 70 ms late, which taught the network to cut into commands. I threw out clips where two runs of the
tool were more than 40 ms apart.

## Training settings

| | |
|---|---|
| Steps | 20,000, with 64 clips in each (weights averaged over the last 35 % of training) |
| Learning rate | up to 0.002 over the first 200 steps, then cosine decay down to 0.00001 |
| Optimizer | Adam (0.9, 0.999) with weight decay 0.001, gradients capped at 1 |
| Dropout | 0.2 |
| Hidden on purpose | 2 random strips of time (up to 120 ms) and 2 of pitch (up to 6 of the 40 bands) in each clip, so it can't lean on one detail |
| Timing jitter | Amazon's reported end time is shifted randomly by up to ±40 ms during training |
| What counts as right | anywhere from the end of the wake word to the start of the command, with a gentle pull toward the middle of a pause |
| What a miss costs | grows out to 160 ms off (not capped at 40 ms). Cutting into the command costs 5 times as much as leaving some wake word in |
| Time | about 13 minutes for three networks at once, on a laptop RTX 4070 |

I went with 5 times because a leftover "-xa" is annoying, but a command missing its first word is worse.

I trained three copies of each design, with different random starts, to see how much was luck.

## How I ended up with this one

1. I trained the first version on English only, and it cut into commands in echoey rooms. Better marks (see above) and
   more rooms helped with that.
2. English only wasn't good enough for the other languages. German "Computer" got worse than the old way. Training on all
   four languages fixed that, and one network for all of them did about as well as one for each.
3. I tried every mix of four changes: hiding strips, making it 1.5 times wider, a bigger cost for cutting into commands,
   and more English. Wider was the clear winner. Hiding strips helped on real recordings, so I kept that too.
4. Then I tried stricter ideas of what counts as right, with cutting into the command costing 2 to 5 times as much. Only
   counting the exact end of the wake word left a lot more of it in. Counting anything from the end of the wake word to
   the start of the command, with no slack and at 5 times the cost, cut into commands the least.
5. Then I added quiet and soft-voiced training copies, let the miss penalty keep growing out to 160 ms, moved to 80 units
   with weight averaging, and mixed in 78 of my own Echo recordings at about 5 % of each batch. That fixed 2 of the 5
   hardest recordings from my Echo that the network before it missed.
6. Finally, I kept those settings and replaced the training clips, so the licence could be open. Everything that was
   non-commercial went out, and new clips made with Qwen3-TTS came in. The one here is the copy out of three that did
   best on this project's English and Spanish test clips. The copies were within 2 % of each other, but it means the
   scores below look slightly better than they should.

After that I tried 13 more training runs with other settings, like more weight on my own clips or on quiet ones. None of them
was clearly better.

## How I tested it

"Right" means the request starts no more than 40 ms before the wake word ends and no more than 40 ms after the command
starts. The old way can learn the voices in a home over time, and I had that turned on so the comparison is fair. Unless it
says otherwise, the new one is the exact file that ships here.

### The test clips that came with this project

These are 4,586 clips of computer generated voices. They went through Amazon's real wake word detector first, like on an Echo.
The network never trained on any of them.

| Right | Clips | Old statistical model | New neural network |
|---|---|---|---|
| English | 1,866 | 75.9 % | **91.1 %** |
| German | 1,661 | 74.7 % | **86.2 %** |
| French | 570 | 75.3 % | **93.3 %** |
| Spanish | 489 | 68.9 % | **90.4 %** |

The same, but only the clips where the command follows in one breath:

| Right, in one breath | Clips | Old statistical model | New neural network |
|---|---|---|---|
| English | 1,095 | 63.5 % | **85.8 %** |
| German | 1,022 | 68.4 % | **79.3 %** |
| French | 337 | 66.5 % | **89.6 %** |
| Spanish | 322 | 55.9 % | **85.7 %** |

And what went wrong when it wasn't right, over all the clips:

| | Cut more than 40 ms off the command: old | New | Left more than 40 ms of the wake word in: old | New |
|---|---|---|---|---|
| English | 18.4 % | **7.1 %** | 5.7 % | **1.8 %** |
| German | 15.3 % | **6.6 %** | 10.0 % | **7.2 %** |
| French | 14.0 % | **4.9 %** | 10.7 % | **1.8 %** |
| Spanish | 20.9 % | **6.3 %** | 10.2 % | **3.3 %** |

### Real people speaking English

The final network trained on all the Rochester recordings, so I can't test it on them. But I also trained the same thing with
213 of those recordings, some of the Qwen3-TTS voices and some of the rooms and noises left out. That's what these numbers
are from, as the average of three copies. Each clip was tested 6 times with different rooms and noises.

| Real people (1,278 tests) | Old statistical model | Network, those clips left out |
|---|---|---|
| **Right** | 89.0 % | **99.0 %** |
| Cut more than 40 ms off the command | 0.5 % | 0.1 % |
| Left more than 40 ms of the wake word in | 10.5 % | 0.9 % |

That score is on the high side, for two reasons:

- **The same 7 people are in the training data**, just not with these recordings.
- **Almost all of them paused for a moment after the wake word**, usually about a quarter of a second. Starting anywhere in
  that pause counts as right, so it's an easy test. Only 5 of the 213 clips had no real pause.

On the Qwen3-TTS voices that were left out it got 94.6 % in English, 94.5 % in German, 92.7 % in French and 94.6 % in Spanish
(1,054 clips, 6 tests each). I didn't run the old way on those.

### Real people speaking German, French and Spanish

I only have 38 clips for this, from Speech-MASSIVE, a public set of voice assistant commands. They were only used for testing
here. Each was tested 6 times: 76 % right in German, 90 % in French and 83 % in Spanish. When it was wrong in German or
French, it mostly cut into the command. With 12 to 14 clips in each language, these are rough numbers.

### Compared to the first network

| Right | First network (non-commercial) | This one |
|---|---|---|
| English test clips | 93.9 % (it trained on these) | 91.1 % |
| German test clips | 87.5 % | 86.2 % |
| French test clips | 93.9 % | 93.3 % |
| Spanish test clips | 88.5 % | **90.4 %** |
| Real people, German, French and Spanish | 83.3 % | 83.3 % |
| 122 requests from my Echos that neither trained on | **98.4 %** | 95.1 % |
| Japanese, 10 clips | 8 of 10 | **10 of 10** |

So it's about the same, but not better at everything. It cuts into commands a little more often in English, German and French
(5 to 7 % of the clips instead of 4 to 5 %). The difference on my own requests is 4 clips, all of them my household's, and
their times were read off pictures of the sound by an AI model instead of by ear, so I see that as a hint and not as proof.

### Wake words and people it never heard

I wanted to know if it really learned to find the end of a word, or if it just remembered these words. So I trained
early English versions with one wake word left out on purpose, and then tested them on that word:

| Right | Old statistical model | Network that trained on the word | Network that never heard it |
|---|---|---|---|
| "Computer" | 72.1 % | 86.9 % | 83.6 % |
| "Echo" | 59.5 % | 83.4 % | 84.2 % |

I did the same with the 7 Rochester people, leaving out one at a time. It got 99.3 % right on the person it never heard,
where the old way got 90.6 %. The others had said the same commands in training though.

So it isn't just remembering the words. I didn't repeat this with the final version though.

### On a real Echo

The first network has been running on my Echos at home, in English. This one is the same size and uses the same code, but I
only just put it in, so I don't have any real use to report yet. The code gives the same answers as the Python version I
trained, and `make unit-wordend` checks that. `tests/fake_ha_wakealign.py` checks that the network runs for every
language (and falls back to the old way when switched off). It doesn't check how good the answers are, that's what the
tests above are for.

## What I don't know yet

- I can only try it on real devices in English, in one home. German, French and Spanish were only tested
  with recordings on a PC, most of them computer generated voices.
- I'm still testing edge cases, like really quiet commands.
- I haven't timed it on the other Echos.
- Sometimes Amazon's detector goes off well before the word is over. When the word ended more than 300 ms after that,
  an earlier version left some of it in more often: right 81 % of the time in English and 50 % in the other three. That's
  only 7 English clips and a handful of others, so it's a rough number. I didn't repeat it with this version.
- 78 of the training clips are from my own Echos, so other homes and other voices could do a bit worse than mine.
- Short questions said in one breath, like "Alexa, what time is it", are its weakest spot. There are few of those in the
  training clips.

## AI use

This was heavily made with AI. Claude (through Claude Code) wrote most of the code, the training and test scripts and
these notes, and ran the tests. I decided what to build and what to keep, and tried it on my own Echo. Please read the
code with that in mind.
