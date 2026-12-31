// Installed SDK consumer: public C header, shipped library, no external database.
#include "arabic_morph.h"
#include <stdio.h>
int main(void) {
    char error[256] = { 0 };
    const uint32_t abi = crispembed_ar_morph_abi_version();
    if (abi < 4 || abi != CRISPEMBED_AR_MORPH_ABI_VERSION) return 1;
    if (crispembed_ar_morph_open_db("/nonexistent/crispembed-ar-morph-sdk.db", "", 0, error, sizeof(error))) return 2;
    if (!error[0]) return 3;
    crispembed_ar_morph_free(NULL);
    crispembed_ar_morph_string_free(NULL);
    crispembed_ar_morph_buffer_free(NULL);
    printf("arabic-morph installed C ABI%u consumer: OK\n", (unsigned)abi);
    return 0;
}
