#include "model.h"
#include <math.h>

int main(int argc, char **argv) {
    model_t model;
    if (argc != 2 || model_load(&model, argv[1], 2) != 0) return 1;
    for (int position = 0; position < 2; position++) {
        const float *logits = model_forward(&model, 0, position);
        for (int token = 0; token < model.config.vocab_size; token++) {
            if (!isfinite(logits[token])) {
                model_free(&model);
                return 2;
            }
        }
    }
    model_free(&model);
    return 0;
}
