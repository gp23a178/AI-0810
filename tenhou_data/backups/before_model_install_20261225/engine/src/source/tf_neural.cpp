#include <stdlib.h>
#include <stdio.h>

#include "tf_neural.h"

#include "OVERALL.h"

#if TF_MODE || IIG_MODE

void NoOpDeallocator(void* data, size_t a, void* b) {}

void load_model(TF_neural* tf, const char *model_dir)
{
    //********* Read model
    tf->Graph = TF_NewGraph();
    TF_Status* Status = TF_NewStatus();

    TF_SessionOptions* SessionOpts = TF_NewSessionOptions();
    TF_Buffer* RunOpts = NULL;

//    const char* saved_model_dir = "model/";
//    const char* saved_model_dir = "id40/";
    const char* tags = "serve"; // default model serving tag; can change in future
    int ntags = 1;

    tf->Session = TF_LoadSessionFromSavedModel(SessionOpts, RunOpts, model_dir, &tags, ntags, tf->Graph, NULL, Status);
    if(TF_GetCode(Status) != TF_OK)
    {
      printf("%s", TF_Message(Status));
    }
//    TF_DeleteSession(Session, Status);
    TF_DeleteSessionOptions(SessionOpts);
    TF_DeleteStatus(Status);
}

//void run_model(TF_neural* tf, float *data, float* output, int width, int height, int num_output)
void run_model(TF_neural* tf, float *data, std::vector<float>& output, int width, int height, int num_output)
{

    TF_Status* Status = TF_NewStatus();
//    TF_SessionOptions* SessionOpts = TF_NewSessionOptions();
//    TF_Session* Session = TF_NewSession(Graph, SessionOpts, Status);
  
    //****** Get input tensor
    //TODO : need to use saved_model_cli to read saved_model arch
    int NumInputs = 1;
    TF_Output* Input = (TF_Output*)malloc(sizeof(TF_Output) * NumInputs);

//    TF_Output t0 = {TF_GraphOperationByName(Graph, "serving_default_input_1"), 0};
    TF_Output t0 = {TF_GraphOperationByName(tf->Graph, "serving_default_input_1"), 0};
    if(t0.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName serving_default_input_1\n");
    
    Input[0] = t0;
    
    //********* Get Output tensor
    int NumOutputs = 2;
    TF_Output* Output = (TF_Output*)malloc(sizeof(TF_Output) * NumOutputs);

    for (int idx = 0; idx < NumOutputs; idx++) {
      Output[idx].oper = TF_GraphOperationByName(tf->Graph, "StatefulPartitionedCall");
      Output[idx].index = idx;
      if (Output[idx].oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall\n");
    }
    /*
    TF_Output t1 = {TF_GraphOperationByName(tf->Graph, "StatefulPartitionedCall"), 0};

    if(t1.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall\n");
    
    Output[0] = t1;

    
    TF_Output t2 = { TF_GraphOperationByName(tf->Graph, "StatefulPartitionedCall"), 1 };
    if (t2.oper == NULL)
      printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall:1\n");

    Output[1] = t2;
    */

    //********* Allocate data for inputs & outputs
    TF_Tensor** InputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*)*NumInputs);
    TF_Tensor** OutputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*)*NumOutputs);

    int ndims = 3;
    int64_t dims[] = {1, width, height };
    int ndata = sizeof(float)* 1 *width*height;// This is tricky, it number of bytes not number of element

    TF_Tensor* int_tensor = TF_NewTensor(TF_FLOAT, dims, ndims, data, ndata, &NoOpDeallocator, 0);
    if (int_tensor == NULL)
    {
      printf("ERROR: Failed TF_NewTensor int_tensor\n");
    }


    InputValues[0] = int_tensor;

    /*
    ndims = 2;
    int64_t dims_o0[] = { 1, num_output };
    ndata = sizeof(float) * 1 * num_output;// This is tricky, it number of bytes not number of element

    TF_Tensor* out0t_tensor = TF_NewTensor(TF_FLOAT, dims_o0, ndims, NULL, ndata, &NoOpDeallocator, 0);
    //TF_Tensor* out0t_tensor = TF_NewTensor(TF_FLOAT, dims_o0, ndims, output, ndata, &NoOpDeallocator, 0);
    //TF_Tensor* out0t_tensor = TF_AllocateTensor(TF_FLOAT, dims_o0, ndims, ndata);
    if (out0t_tensor == NULL)
    {
      printf("ERROR: Failed TF_NewTensor out0t_tensor\n");
    }

    int64_t dims_o1[] = { 1, 1 };
    ndata = sizeof(float) * 1 * 1;// This is tricky, it number of bytes not number of element

    TF_Tensor* out1t_tensor = TF_NewTensor(TF_FLOAT, dims_o1, ndims, NULL, ndata, &NoOpDeallocator, 0);
    //TF_Tensor* out1t_tensor = TF_NewTensor(TF_FLOAT, dims_o1, ndims, &output[num_output], ndata, &NoOpDeallocator, 0);
    //TF_Tensor* out1t_tensor = TF_AllocateTensor(TF_FLOAT, dims_o1, ndims, ndata);
    if (out1t_tensor == NULL)
    {
      printf("ERROR: Failed TF_NewTensor out1t_tensor\n");
    }

    OutputValues[0] = out0t_tensor;
    OutputValues[1] = out1t_tensor;
    */


    // //Run the Session
    TF_SessionRun(tf->Session, NULL, Input, InputValues, NumInputs, Output, OutputValues, NumOutputs, NULL, 0,NULL , Status);

    if(TF_GetCode(Status) != TF_OK)
    {
      printf("%s", TF_Message(Status));
    }

    // //Free memory
    //TF_DeleteGraph(tf->Graph);
    //TF_DeleteSession(tf->Session, Status);
    //TF_DeleteSessionOptions(SessionOpts);
    TF_DeleteStatus(Status);

    void* buff = TF_TensorData(OutputValues[0]);
    float *offsets = (float*)buff;

    for (int i = 0; i < num_output; i++)
    {
      output[i] = offsets[i];
    }

    buff = TF_TensorData(OutputValues[1]);
    offsets = (float*)buff;
    output[num_output] = offsets[0];

    /*
    TF_DeleteTensor(out0t_tensor);
    TF_DeleteTensor(out1t_tensor);
    */
}

void run_model(TF_neural* tf, float* data, std::vector<vector<float>>& output, int width, int height, int num_output, int input_size)
{

  TF_Status* Status = TF_NewStatus();
  //    TF_SessionOptions* SessionOpts = TF_NewSessionOptions();
  //    TF_Session* Session = TF_NewSession(Graph, SessionOpts, Status);

      //****** Get input tensor
      //TODO : need to use saved_model_cli to read saved_model arch
  int NumInputs = 1;
  TF_Output* Input = (TF_Output*)malloc(sizeof(TF_Output) * NumInputs);

  //    TF_Output t0 = {TF_GraphOperationByName(Graph, "serving_default_input_1"), 0};
  TF_Output t0 = { TF_GraphOperationByName(tf->Graph, "serving_default_input_1"), 0 };
  if (t0.oper == NULL)
    printf("ERROR: Failed TF_GraphOperationByName serving_default_input_1\n");

  Input[0] = t0;

  //********* Get Output tensor
  int NumOutputs = 2;
  TF_Output* Output = (TF_Output*)malloc(sizeof(TF_Output) * NumOutputs);

  for (int idx = 0; idx < NumOutputs; idx++) {
    Output[idx].oper = TF_GraphOperationByName(tf->Graph, "StatefulPartitionedCall");
    Output[idx].index = idx;
    if (Output[idx].oper == NULL)
      printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall\n");
  }
  /*
  TF_Output t1 = {TF_GraphOperationByName(tf->Graph, "StatefulPartitionedCall"), 0};

  if(t1.oper == NULL)
      printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall\n");

  Output[0] = t1;


  TF_Output t2 = { TF_GraphOperationByName(tf->Graph, "StatefulPartitionedCall"), 1 };
  if (t2.oper == NULL)
    printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall:1\n");

  Output[1] = t2;
  */

  //********* Allocate data for inputs & outputs
  TF_Tensor** InputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*) * NumInputs);
  TF_Tensor** OutputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*) * NumOutputs);

  int ndims = 3;
  int64_t dims[] = { input_size, width, height };
  int ndata = sizeof(float) * input_size * width * height;// This is tricky, it number of bytes not number of element

  TF_Tensor* int_tensor = TF_NewTensor(TF_FLOAT, dims, ndims, data, ndata, &NoOpDeallocator, 0);
  if (int_tensor == NULL)
  {
    printf("ERROR: Failed TF_NewTensor int_tensor\n");
  }


  InputValues[0] = int_tensor;

  ndims = 2;
  int64_t dims_o0[] = { input_size, num_output };
  ndata = sizeof(float) * input_size * num_output;// This is tricky, it number of bytes not number of element

  TF_Tensor* out0t_tensor = TF_NewTensor(TF_FLOAT, dims_o0, ndims, NULL, ndata, &NoOpDeallocator, 0);
  //TF_Tensor* out0t_tensor = TF_NewTensor(TF_FLOAT, dims_o0, ndims, output, ndata, &NoOpDeallocator, 0);
  //TF_Tensor* out0t_tensor = TF_AllocateTensor(TF_FLOAT, dims_o0, ndims, ndata);
  if (out0t_tensor == NULL)
  {
    printf("ERROR: Failed TF_NewTensor out0t_tensor\n");
  }

  int64_t dims_o1[] = { input_size, 1 };
  ndata = sizeof(float) * input_size * 1;// This is tricky, it number of bytes not number of element

  TF_Tensor* out1t_tensor = TF_NewTensor(TF_FLOAT, dims_o1, ndims, NULL, ndata, &NoOpDeallocator, 0);
  //TF_Tensor* out1t_tensor = TF_NewTensor(TF_FLOAT, dims_o1, ndims, &output[num_output], ndata, &NoOpDeallocator, 0);
  //TF_Tensor* out1t_tensor = TF_AllocateTensor(TF_FLOAT, dims_o1, ndims, ndata);
  if (out1t_tensor == NULL)
  {
    printf("ERROR: Failed TF_NewTensor out1t_tensor\n");
  }

  OutputValues[0] = out0t_tensor;
  OutputValues[1] = out1t_tensor;


  // //Run the Session
  TF_SessionRun(tf->Session, NULL, Input, InputValues, NumInputs, Output, OutputValues, NumOutputs, NULL, 0, NULL, Status);

  if (TF_GetCode(Status) != TF_OK)
  {
    printf("%s", TF_Message(Status));
  }

  // //Free memory
  //TF_DeleteGraph(tf->Graph);
  //TF_DeleteSession(tf->Session, Status);
  //TF_DeleteSessionOptions(SessionOpts);
  TF_DeleteStatus(Status);

  void* buff0 = TF_TensorData(OutputValues[0]);
  float* offsets0 = (float*)buff0;

  void* buff1 = TF_TensorData(OutputValues[1]);
  float* offsets1 = (float*)buff1;


  for (int idx = 0; idx < input_size; idx++) {
    for (int i = 0; i < num_output; i++)
    {
      output[idx][i] = offsets0[idx * (num_output)+i];
    }

    output[idx][num_output] = offsets1[idx];
  }

  /*
  TF_DeleteTensor(out0t_tensor);
  TF_DeleteTensor(out1t_tensor);
  */
}

#endif