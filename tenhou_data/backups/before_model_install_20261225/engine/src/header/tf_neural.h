#include <stdlib.h>
#include <stdio.h>
#include <vector>

#if TF_MODE || IIG_MODE

#include "tensorflow/c/c_api.h"

typedef struct tf_neural {
  TF_Graph* Graph;
  TF_Session* Session;
} TF_neural;

void load_model(TF_neural *tf,  const char*);
//void run_model(TF_neural* tf, float *input, float *output, int width, int height, int num_output);
void run_model(TF_neural* tf, float* data, std::vector<float>& output, int width, int height, int num_output);
void run_model(TF_neural* tf, float* data, std::vector<vector<float>>& output, int width, int height, int num_output, int input_size);


#endif