/* wordend.c on raw windows, for tests/unit/wordend_ref.py:
 *   wordend_test <net.wae> <window.raw>...   the sample each window's command starts at, one a line
 * exit 2 when the network does not load */
#include <stdio.h>
#include "wordend.h"

int main(int argc, char **argv)
{
    static int16_t pcm[WAKEALIGN_BEFORE + WAKEALIGN_AFTER + 1];
    if (argc < 3) return 1;
    struct wordend *net = wordend_load(argv[1]);
    if (!net) return 2;
    for (int i = 2; i < argc; i++) {
        FILE *f = fopen(argv[i], "rb");
        if (!f) return 1;
        size_t n = fread(pcm, 2, sizeof pcm / 2, f); fclose(f);
        printf("%ld\n", wordend_at(net, pcm, n));
    }
    wordend_free(net);
    return 0;
}
