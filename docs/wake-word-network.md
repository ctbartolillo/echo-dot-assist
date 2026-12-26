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
  (8 of 10 right vs 5 of 10 for the old aligner on a small test), though it wasn't trained on Japanese so your mileage
  may vary. You can switch it off on the settings page to go back to the old way.

Here's how I built it, what it learned from and how I tested it. The other pages about this:
[The start of a request after the wake word](wiki/Wake-word-end.md) explains it for users, and
[Where the request starts after the wake word](wake-word-end.md) has the measurements of the old way.

## The short version

How often each one found the right spot, give or take 40 ms (0.04 seconds):

| Language | Voices in the test | Clips | Old statistical model | New neural network |
|---|---|---|---|---|
| English | real people | 213 | 89 % | **99.8 %** |
| English | computer generated | 161 | 72 % | **88 %** |
| German | computer generated | 1,661 | 75 % | **87 %** |
| French | computer generated | 570 | 75 % | **95 %** |
| Spanish | computer generated | 489 | 69 % | **91 %** |

The real people score is probably better than what you'd get at home. The same 7 people are also in the training data. Not
with these exact recordings, but the network already knew their voices. Almost all of them also paused for a moment after
the wake word, which makes it easier. If you say it all in one breath, expect more misses: on the English computer clips with no pause, the old model got 62 % and the new one 79 %.

None of these clips were used to train the network. I could only try it on a real Echo in English.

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
| Speed on an Echo 2 | 18 to 67 ms a request, 21 ms is typical |

The code is `src/hassmic/wordend.c`. `tools/wakealign/wordend.py` has the same thing in Python and the file format.

## What it learned from

19,766 short clips of a person or a computer voice saying a wake word, nearly always with a command after it. These are
the clips used for training. The ones used for testing are further down.

| Where the clips came from | Voices | Language | Clips |
|---|---|---|---|
| Made with Kokoro, a free text to speech program (86 voices and blends) | computer | English | 7,473 |
| The test clips that already came with this project | computer | English | 2,146 |
| University of Rochester smart speaker recordings (7 people) | real | English | 1,495 |
| SLURP, a public set of voice assistant commands | real | English | 144 |
| Made with OmniVoice, another text to speech program | computer | German 2,599, French 2,139, Spanish 2,630 | 7,368 |
| Made with Piper, another text to speech program | computer | German 165, French 92, Spanish 698 | 955 |
| Speech-MASSIVE, a public set of voice assistant commands | real | German 53, French 54 | 107 |
| My own Echo recordings from home (labelled by hand) | real | English | 78 |

The wake words are Alexa, Hey Alexa, Amazon, Computer, Echo, Ziggy, Hey Jarvis, Hey Mycroft and Okay Nabu.

Some things worth knowing about them:

- **Most of the training clips are computer voices**, about 9 out of 10. There just aren't many free recordings of people
  talking to a smart speaker.
- **I checked the German, French and Spanish clips I made** with speech recognition, and only kept the ones where the
  right words came out and the timing was clear: 7,823 out of 14,051. Most of the Piper clips didn't make it.
- 1,670 of the German, French and Spanish clips are a wake word and a command said separately and joined together with a
  short gap.
- **This project also came with German, French and Spanish test clips. I never trained on those**, so I could use them
  for testing.
- **I included 78 of my own Echo recordings in training** (16 augmented versions of each with small time shifts, volume
  changes, speed changes and room hiss, making up about 5 % of each training batch). I held out 5 of the hardest
  recordings that the previous model got wrong so I could still test on clips it had never heard.

The licences are in [`wakealign/README.md`](../wakealign/README.md). Some are non-commercial, so the network is too.

### Making it sound like a real room

Clean recordings don't sound like an Echo across the kitchen. So I used each clip in 10 versions: 4 with the echo of real
rooms that somebody measured, 5 with simulated rooms and 1 with no room. The rooms and noises are from
[OpenSLR 28](https://www.openslr.org/28/), a free collection.

- Each version got a random loudness, from very quiet to normal (-46 to -26 dB below full scale), plus 3 extra
  quiet and soft-voiced versions per clip (-66 to -48 dB below full scale, with realistic room hiss down to -78 dB).
- All of them got some hiss, 18 to 40 dB under the voice (down to 6 dB under on the quiet versions).
- 45 % got a recorded noise too, usually about 12 dB under the voice.
- 20 % got four other people talking in the background, usually about 14 dB under the voice.

I kept 7 of the 21 measured rooms, 40 of the 200 simulated ones and 178 of the 888 noises out of training, so I could
test with rooms and noises it had never heard.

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
5. Finally, I added quiet and soft-voiced training copies, let the miss penalty keep growing out to 160 ms, moved to 80
   units natively with weight averaging, and mixed in 78 of my own Echo recordings at about 5 % of each batch. On the 5
   hardest unseen Echo recordings that the previous network missed, this fixed 2 of 5 on every seed (including a very
   quiet -69 dB clip and a tight one-breath clip) while cutting English one-breath clipping down to 0.6 % and keeping
   French, Spanish and quiet multilingual scores level or slightly better. That's the one here.

## How I tested it

Every test clip went through both the old statistical model and the new neural network, and I counted how often each one
got it right. "Right" means the request starts no more than 40 ms before the wake word ends and no more than 40 ms after
the command starts.

The old way can learn the voices in a home over time, and I had that turned on so the comparison is fair. The new one is
the exact file that ships here.

### English

I used 374 clips that weren't in the training. A bit more than half are real people:

- 213 clips are real people, from the Rochester recordings
- 161 clips are computer generated voices saying "Amazon" and "Ziggy"

Each clip was tested 6 times, with different rooms and noises the network never heard either. That's 1,278 tests with real
people and 966 with computer voices:

| Real people | Old statistical model | New neural network |
|---|---|---|
| **Right** | 89.0 % | **99.8 %** |
| Cut more than 40 ms off the command | 0.5 % | 0.0 % |
| Left more than 40 ms of the wake word in | 10.5 % | 0.2 % |

| Computer generated voices | Old statistical model | New neural network |
|---|---|---|
| **Right** | 72.2 % | **87.9 %** |
| Cut more than 40 ms off the command | 9.1 % | 1.7 % |
| Left more than 40 ms of the wake word in | 18.7 % | 10.5 % |

The real people score is on the high side, for two reasons:

- **The same 7 people are in the training data.** None of these exact recordings are, but the network had heard the same
  voices say other commands. That skews the score in its favor. To see how much, I also tested an earlier version on
  people it had never heard, and it still got 99.3 % (see [below](#wake-words-and-people-it-never-heard)).
- **Almost all of them paused for a moment after the wake word**, usually about a quarter of a second. Starting anywhere in
  that pause counts as right, so it's an easy test.

The computer voices are harder, because half of those clips go straight from the wake word into the command:

| Right, computer generated voices | Clips | Old statistical model | New neural network |
|---|---|---|---|
| No real pause (under 50 ms) | 81 | 61.7 % | **78.8 %** |
| Longer pause | 80 | 82.7 % | **97.1 %** |

So if you say it all in one breath, expect it to miss more often. Only 5 of the real people clips had no real pause, so I
can't say much about real people doing that. The network had also heard 3 of the 4 computer voices say other wake words
in training.

### German, French and Spanish

These are the 2,720 test clips that came with this project. They're all computer generated voices, no real people. They
went through Amazon's real wake word detector first, like on an Echo.

| Right | Clips | Old statistical model | New neural network |
|---|---|---|---|
| German | 1,661 | 74.7 % | **86.7 %** |
| French | 570 | 75.3 % | **94.6 %** |
| Spanish | 489 | 68.9 % | **91.0 %** |

It also cuts into commands a lot less. More than 40 ms got cut off in 1.9 % of the German tests (15.3 % the old way), 1.9 %
of the French (14.0 %) and 2.4 % of the Spanish (20.9 %). Those three are the average of the three copies I trained.
German does leave a bit more of the wake word in than before, 11.4 % instead of 10.0 %. German "Amazon" got the least out
of it: 71.7 % to 77.4 %.

I also did a harder test, where the voices, commands, rooms and noises were all kept out of training. Each clip was
tested in 6 versions. Most of these are computer voices too, with a few clips of real people:

| Right | Clips | Of those, real people | Old statistical model | New neural network |
|---|---|---|---|---|
| German | 43 | 12 | 57.8 % | **76.0 %** |
| French | 42 | 12 | 55.6 % | **85.3 %** |
| Spanish | 403 | 14 | 67.7 % | **86.8 %** |

German and French are small tests, so don't read too much into the exact numbers. French "Hey Jarvis" is the weak spot:
only about half right, on just 5 clips.

### Wake words and people it never heard

I wanted to know if it really learned to find the end of a word, or if it just remembered these words. So I trained
earlier English versions with one wake word left out on purpose, and then tested them on that word:

| Right | Old statistical model | Network that trained on the word | Network that never heard it |
|---|---|---|---|
| "Computer" | 72.1 % | 86.9 % | 83.6 % |
| "Echo" | 59.5 % | 83.4 % | 84.2 % |

I did the same with the 7 Rochester people, leaving out one at a time. It got 99.3 % right on the person it never heard,
where the old way got 90.6 %. The others had said the same commands in training though.

So it isn't just remembering the words. I didn't repeat this with the final version though.

### On a real Echo

It's running on my Echo 2 at home, in English. The code on the Echo gives the same answers as the Python version I
trained, and `make unit-wordend` checks that. `tests/fake_ha_wakealign.py` checks that the network runs for every
language (and falls back to the old way when switched off). It doesn't check how good the answers are, that's what the
tests above are for.

## What I don't know yet

- I could only test on a real device in English: one Echo 2, in one home. German, French and Spanish were only tested
  with recordings on a PC, most of them computer generated voices.
- I'm still testing edge cases, like really quiet commands. Using it for real looks promising so far.
- I haven't timed it on the other Echos.
- Sometimes Amazon's detector goes off well before the word is over. When the word ended more than 300 ms after that,
  the network left some of it in more often: right 81 % of the time in English and 50 % in the other three. That's
  only 7 English clips and a handful of others, so it's a rough number. It didn't cut into any commands there.
- I included 78 of my own Echo recordings in training (at about 5 % of each batch), so real-world performance on other
  homes and other voices could be a bit lower than on my own Echos, though kept-out English, French and Spanish tests
  stayed within ~1 % of the non-personal model (German kept-out dipped from 76 % to about 73 %, with severe >100 ms
  leftovers dropping from 6.6 % to 3.9 %).
- The English test clips that came with this project can't be used to test the network, because it trained on them.

## AI use

This was heavily made with AI. Claude (through Claude Code) wrote most of the code, the training and test scripts and
these notes, and ran the tests. I decided what to build and what to keep, and tried it on my own Echo. Please read the
code with that in mind.
