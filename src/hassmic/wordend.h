/* The wake word's end by a small network that looks at a spectrogram of the window around it (main.c align_thread).  It
 * needs no aligner, no list of sounds and no model of the word: one file covers every wake word in every language it was
 * trained on.  The picture is 40 mel bands by 10 ms, the only other input is where Pryon said the word ended; five
 * layers of convolutions see 1.2 s around each frame, and the softmax over the frames from 600 ms before Pryon's end on
 * is the chance that the command starts there.  The answer is the middle of the 90 ms with the most of it.
 *
 * The file is wordend.wae beside the aligners (its licence: wakealign/README.md), used for English, German, French and
 * Spanish (main.c align_ahead) unless the setting wake_word_network is off.  Then, in another language, or without the
 * file: the aligner (wakealign.h) as before.  How it was made and
 * tested: docs/wake-word-network.md. */
#ifndef WORDEND_H
#define WORDEND_H
#include <stddef.h>
#include <stdint.h>
#include "wakealign.h"

struct wordend;

/* NULL if the file is missing or not one (why on stderr) */
struct wordend *wordend_load(const char *path);
void wordend_free(struct wordend *we);
/* pcm: n samples, the window [Pryon's end - WAKEALIGN_BEFORE, + WAKEALIGN_AFTER].  Returns the sample of it where the
 * command starts, -1: another length (just after the start), or no memory */
long wordend_at(const struct wordend *we, const int16_t *pcm, size_t n);
#endif
