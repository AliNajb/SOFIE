// Host checks for quantized unary math/activations, normalizations (BatchNorm, GroupNorm,
// RMSNorm), pooling (MaxPool, AveragePool, GlobalAveragePool), and reductions (ReduceSum,
// ReduceMean, ReduceMax, ReduceProd, ReduceL2, ReduceSumSquare): lowering, boundary elimination,
// device-safe math emission, and clean fallback on dynamic/constant/empty tensors.

#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/ROperator_BasicUnary.hxx"
#include "SOFIE/ROperator_BatchNormalization.hxx"
#include "SOFIE/ROperator_Cast.hxx"
#include "SOFIE/ROperator_Elu.hxx"
#include "SOFIE/ROperator_GroupNorm.hxx"
#include "SOFIE/ROperator_LeakyRelu.hxx"
#include "SOFIE/ROperator_ONNXQuantizeLinear.hxx"
#include "SOFIE/ROperator_Pool.hxx"
#include "SOFIE/ROperator_RMSNorm.hxx"
#include "SOFIE/ROperator_Reduce.hxx"
#include "SOFIE/ROperator_Selu.hxx"
#include "SOFIE/ROperator_Sigmoid.hxx"
#include "SOFIE/ROperator_Tanh.hxx"
#include "SOFIE/quantization/handlers/RQuantization_Handlers.hxx"
#include "SOFIE/quantization/integration/RQuantization_Workflow.hxx"
#include "SOFIE/quantization/spec/RQuantization_Codec.hxx"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace {

std::string Fixture(const std::string &name)
{
   return std::string(SOFIE_QUANTIZED_FIXTURES) + "/" + name + ".onnx";
}

std::string GenerateFixture(const std::string &name)
{
   SOFIE::RModelParser_ONNX parser;
   SOFIE::RModel model = parser.Parse(Fixture(name));
   model.GenerateGPU_ALPAKA();
   return model.ReturnGenerated();
}

void AddInt8Params(SOFIE::RModel &model, float scale = 0.25f, std::int8_t zp = 0)
{
   std::shared_ptr<void> scaleBuf(new float[1]{scale}, std::default_delete<float[]>());
   std::shared_ptr<void> zpBuf(new std::int8_t[1]{zp}, std::default_delete<std::int8_t[]>());
   model.AddInitializedTensor("scale", SOFIE::ETensorType::FLOAT, {1}, scaleBuf);
   model.AddInitializedTensor("zero", SOFIE::ETensorType::INT8, {1}, zpBuf);
}

std::string GenerateQdqSingleInput(const std::string &modelName, const std::vector<std::size_t> &shape,
                                   std::unique_ptr<SOFIE::ROperator> op, bool snapOutput = false,
                                   std::int8_t zp = 0)
{
   SOFIE::RModel model(modelName, "");
   AddInt8Params(model, 0.25f, zp);
   model.AddInputTensorInfo("x_q", SOFIE::ETensorType::INT8, shape);
   model.AddInputTensorName("x_q");
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "x_q", "scale", "zero", "x_f", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::move(op));
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
      "y_f", "scale", "zero", "y_q", SOFIE::ETensorType::INT8, 1));
   if (snapOutput) {
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "y_q", "scale", "zero", "y_out", SOFIE::ETensorType::INT8, 1));
      model.AddOutputTensorNameList({"y_out"});
   } else {
      model.AddOutputTensorNameList({"y_q"});
   }
   model.GenerateGPU_ALPAKA();
   return model.ReturnGenerated();
}

} // namespace

TEST(QuantizedOperators, LowersAllElevenBasicUnaryOps)
{
   auto check = [](const char *name, std::unique_ptr<SOFIE::ROperator> op, const char *expr, bool needsCmath) {
      const std::string code = GenerateQdqSingleInput(name, {4, 8}, std::move(op), false, /*zp=*/3);
      EXPECT_NE(code.find("QuantizedUnaryKernel_"), std::string::npos) << name;
      EXPECT_NE(code.find(expr), std::string::npos) << name;
      EXPECT_NE(code.find("QuantCodec::DecodeInteger("), std::string::npos) << name;
      EXPECT_NE(code.find("QuantCodec::EncodeInteger("), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos) << name;
      if (needsCmath)
         EXPECT_NE(code.find("#include <cmath>"), std::string::npos) << name;
   };

   using U = SOFIE::EBasicUnaryOperator;
   check("UAbs", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kAbs>>("x_f", "y_f"),
         "SOFIE_DEVICE_abs(acc, vx)", true);
   check("UNeg", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kNeg>>("x_f", "y_f"),
         "static_cast<double>(static_cast<float>(-vx))", false);
   check("USqrt", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kSqrt>>("x_f", "y_f"),
         "SOFIE_DEVICE_sqrt(acc, vx)", true);
   check("URecip", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kReciprocal>>("x_f", "y_f"),
         "static_cast<double>(static_cast<float>(1.0 / vx))", false);
   check("UExp", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kExp>>("x_f", "y_f"),
         "SOFIE_DEVICE_exp(acc, vx)", true);
   check("ULog", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kLog>>("x_f", "y_f"),
         "SOFIE_DEVICE_log(acc, vx)", true);
   check("USin", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kSin>>("x_f", "y_f"),
         "SOFIE_DEVICE_sin(acc, vx)", true);
   check("UCos", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kCos>>("x_f", "y_f"),
         "SOFIE_DEVICE_cos(acc, vx)", true);
   check("UAtan", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kAtan>>("x_f", "y_f"),
         "SOFIE_DEVICE_atan(acc, vx)", true);
   check("UFloor", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kFloor>>("x_f", "y_f"),
         "SOFIE_DEVICE_floor(acc, vx)", true);
   check("USoftplus", std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kSoftplus>>("x_f", "y_f"),
         "(sp_s == 1.0 ? sp_u : SOFIE_DEVICE_log(acc, sp_s) * (sp_u / (sp_s - 1.0)))", true);
}

// Preserving FP32 DequantizeLinear output avoids Floor(100 * 0.01f) == 0, and Goldberg's log1p
// form preserves tiny positive Softplus outputs such as Softplus(-40) ~ 4.25e-18.
TEST(QuantizedOperators, PreservesFp32FloorAndSmallSoftplusPrecision)
{
   using U = SOFIE::EBasicUnaryOperator;
   const std::string floorCode =
      GenerateQdqSingleInput("UFloorFp32", {4}, std::make_unique<SOFIE::ROperator_BasicUnary<float, U::kFloor>>("x_f", "y_f"));
   EXPECT_NE(floorCode.find("double const vx = static_cast<double>(static_cast<float>("), std::string::npos);

   const double vxFloor =
      static_cast<double>(static_cast<float>(SOFIE::QuantCodec::DecodeInteger(100.0, static_cast<double>(0.01f), 0.0)));
   EXPECT_EQ(std::floor(vxFloor), 1.0);

   const double vxSp = -40.0;
   const double sp_u = std::exp(vxSp > 0.0 ? -vxSp : vxSp);
   const double sp_s = 1.0 + sp_u;
   const double sp_l = (sp_s == 1.0 ? sp_u : std::log(sp_s) * (sp_u / (sp_s - 1.0)));
   const double vSp = static_cast<double>(static_cast<float>(vxSp > 0.0 ? vxSp + sp_l : sp_l));
   EXPECT_EQ(SOFIE::QuantCodec::EncodeInteger(vSp, 1e-18, 0.0, -128.0, 127.0), 4.0);
}

TEST(QuantizedOperators, LowersAllFiveActivationsWithAttributesAndSnap)
{
   auto check = [](const char *name, std::unique_ptr<SOFIE::ROperator> op, const char *expr, bool snap) {
      const std::string code = GenerateQdqSingleInput(name, {4, 8}, std::move(op), snap);
      EXPECT_NE(code.find("QuantizedUnaryKernel_"), std::string::npos) << name;
      EXPECT_NE(code.find(expr), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos) << name;
   };

   check("ActLeaky", std::make_unique<SOFIE::ROperator_LeakyRelu<float>>(0.25f, "x_f", "y_f"), "0.25 * vx", false);
   check("ActSigmoid", std::make_unique<SOFIE::ROperator_Sigmoid<float>>("x_f", "y_f"),
         "1.0 / (1.0 + SOFIE_DEVICE_exp(acc, -vx))", true);
   check("ActTanh", std::make_unique<SOFIE::ROperator_Tanh<float>>("x_f", "y_f"), "SOFIE_DEVICE_tanh(acc, vx)", false);
   check("ActElu", std::make_unique<SOFIE::ROperator_Elu<float>>(1.5f, "x_f", "y_f"),
         "1.5 * (SOFIE_DEVICE_exp(acc, vx) - 1.0)", false);
   check("ActSelu", std::make_unique<SOFIE::ROperator_Selu<float>>(1.5f, 1.25f, "x_f", "y_f"),
         "(1.25 * (vx > 0.0 ? vx : 1.5 * (SOFIE_DEVICE_exp(acc, vx) - 1.0)))", true);
}

TEST(QuantizedOperators, UnaryDeclinesDynamicShapeCleanly)
{
   SOFIE::RModel model("DynamicSigmoid", "");
   AddInt8Params(model);
   model.AddInputTensorInfo("q_in", SOFIE::ETensorType::INT8, std::vector<std::size_t>{4});
   model.AddInputTensorInfo("a", SOFIE::ETensorType::FLOAT,
                            std::vector<SOFIE::Dim>{SOFIE::Dim{"N"}, SOFIE::Dim{4}});
   model.AddInputTensorName("q_in");
   model.AddInputTensorName("a");
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "q_in", "scale", "zero", "q_out", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::make_unique<SOFIE::ROperator_Sigmoid<float>>("a", "y"));
   model.AddOutputTensorNameList({"q_out", "y"});
   EXPECT_NO_THROW(model.Initialize());
   const auto *ext = SOFIE::QuantWorkflowExtension::Find(model);
   ASSERT_NE(ext, nullptr);
   ASSERT_NE(ext->workflow, nullptr);

   // Directly query UnaryHandler on the dynamic Sigmoid with an annotated per-tensor grid so
   // CanLowerUnary's dynamic-shape guard is exercised even without a dynamic QuantDecode.
   auto &wf = *ext->workflow;
   const auto spec = SOFIE::MakeIntegerQuantSpec(8, true, false, {0.25}, {0}, -1, SOFIE::EQuantRounding::NearestEven);
   wf.States()["a"] = SOFIE::TensorQuantState{spec, SOFIE::EQuantForm::Codes, false};
   const auto view = wf.View();
   std::size_t sigIdx = view.OperatorCount();
   for (std::size_t i = 0; i < view.OperatorCount(); ++i)
      if (dynamic_cast<const SOFIE::ROperator_Sigmoid<float> *>(view.Op(i)) != nullptr)
         sigIdx = i;
   ASSERT_LT(sigIdx, view.OperatorCount());
   const SOFIE::QuantContext ctx{SOFIE::QuantOpView{*view.Op(sigIdx), sigIdx, view}, nullptr, wf.Report()};
   const SOFIE::UnaryHandler handler(SOFIE::UnaryHandler::EOp::Sigmoid);
   EXPECT_EQ(handler.AcceptedInputForms(ctx, 0), SOFIE::QuantForms{SOFIE::EQuantForm::Float});
   EXPECT_EQ(handler.OfferedOutputForms(ctx, 0, spec), SOFIE::QuantForms{SOFIE::EQuantForm::Float});
   SOFIE::LoweringDecision decision;
   decision.inputs = {SOFIE::QuantBinding{"a", SOFIE::EQuantForm::Codes, spec}};
   decision.outputs = {SOFIE::QuantBinding{"y", SOFIE::EQuantForm::Codes, spec}};
   SOFIE::QuantRewriter rewriter;
   EXPECT_FALSE(handler.Lower(ctx, decision, rewriter));
   wf.States().erase("a");

   EXPECT_NO_THROW(model.GenerateGPU_ALPAKA());
   EXPECT_TRUE(wf.Plan().decisions.empty());
   EXPECT_EQ(model.ReturnGenerated().find("QuantizedUnaryKernel_"), std::string::npos);
}

TEST(QuantizedOperators, BatchNormHonorsEpsilonAndFp16Params)
{
   // 1. Verify ParseBatchNormalization honors epsilon=0.25 in QDQ_BatchNorm.onnx:
   //    bn_s = 2.0 / sqrt(3.75 + 0.25) = 1.0f (would be ~1.0328f if epsilon defaulted to 1e-5).
   {
      SOFIE::RModelParser_ONNX parser;
      SOFIE::RModel model = parser.Parse(Fixture("QDQ_BatchNorm"));
      model.Initialize();
      const auto foldedScale = model.GetTensorData<float>("bn_s");
      ASSERT_FALSE(foldedScale.empty());
      EXPECT_NEAR(foldedScale[0], 1.0f, 1e-5f);
   }

   // 2. Pure-FP16 BatchNormalization: FLOAT16 parameters must be decoded to FLOAT before
   //    BatchNormalization::Initialize reads them, and kept alive through FinalizePass.
   {
      SOFIE::RModel model("FP16BatchNorm", "");
      auto makeFp16 = [](std::initializer_list<double> vals) {
         auto *buf = new std::uint16_t[vals.size()];
         std::size_t i = 0;
         for (double v : vals)
            buf[i++] = SOFIE::QuantCodec::EncodeFp16Scaled(v, 1.0);
         return std::shared_ptr<void>(buf, std::default_delete<std::uint16_t[]>());
      };
      model.AddInitializedTensor("bn_s", SOFIE::ETensorType::FLOAT16, {4}, makeFp16({2.0, 2.0, 2.0, 2.0}));
      model.AddInitializedTensor("bn_b", SOFIE::ETensorType::FLOAT16, {4}, makeFp16({-0.5, 0.0, 0.5, 1.0}));
      model.AddInitializedTensor("bn_m", SOFIE::ETensorType::FLOAT16, {4}, makeFp16({0.0, 0.5, -0.5, 1.0}));
      model.AddInitializedTensor("bn_v", SOFIE::ETensorType::FLOAT16, {4}, makeFp16({3.75, 3.75, 3.75, 3.75}));
      model.AddInputTensorInfo("x", SOFIE::ETensorType::FLOAT16, std::vector<std::size_t>{2, 4, 2, 2});
      model.AddInputTensorName("x");
      model.AddOperator(std::make_unique<SOFIE::ROperator_BatchNormalization<float>>(
         0.25f, 0.9f, 0, "x", "bn_s", "bn_b", "bn_m", "bn_v", "y_f"));
      model.AddOperator(std::make_unique<SOFIE::ROperator_Cast>(SOFIE::ETensorType::FLOAT16, "y_f", "y"));
      model.AddOutputTensorNameList({"y"});
      EXPECT_NO_THROW(model.GenerateGPU_ALPAKA());
      EXPECT_EQ(model.GetTensorType("bn_s"), SOFIE::ETensorType::FLOAT);
      EXPECT_NEAR(model.GetTensorData<float>("bn_s")[0], 1.0f, 1e-5f);
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("BatchNormKernel_"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeFp16("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeFp16Scaled("), std::string::npos);
      EXPECT_NE(code.find("deviceBuf_bn_s"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
}

TEST(QuantizedOperators, FusesBatchNormGroupNormAndRmsNorm)
{
   // 1. BatchNormalization with fused ReLU on INT8 codes in/out.
   {
      SOFIE::RModel model("QBatchNormRelu", "");
      AddInt8Params(model);
      auto makeVec = [](float v) {
         return std::shared_ptr<void>(new float[4]{v, v, v, v}, std::default_delete<float[]>());
      };
      model.AddInitializedTensor("bn_s", SOFIE::ETensorType::FLOAT, {4}, makeVec(2.0f));
      model.AddInitializedTensor("bn_b", SOFIE::ETensorType::FLOAT, {4}, makeVec(0.5f));
      model.AddInitializedTensor("bn_m", SOFIE::ETensorType::FLOAT, {4}, makeVec(0.0f));
      model.AddInitializedTensor("bn_v", SOFIE::ETensorType::FLOAT, {4}, makeVec(3.75f));
      model.AddInputTensorInfo("x_q", SOFIE::ETensorType::INT8, std::vector<std::size_t>{2, 4, 2, 2});
      model.AddInputTensorName("x_q");
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "x_q", "scale", "zero", "x_f", SOFIE::ETensorType::INT8, 1));
      model.AddOperator(std::make_unique<SOFIE::ROperator_BatchNormalization<float>>(
         0.25f, 0.9f, 0, "x_f", "bn_s", "bn_b", "bn_m", "bn_v", "y_f", SOFIE::EActivationType::RELU));
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
         "y_f", "scale", "zero", "y_q", SOFIE::ETensorType::INT8, 1));
      model.AddOutputTensorNameList({"y_q"});
      model.GenerateGPU_ALPAKA();
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("BatchNormKernel_"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeInteger("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeInteger("), std::string::npos);
      EXPECT_NE(code.find("val = val > static_cast<T>(0)"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }

   // 2. GroupNorm (with and without bias, plus fake-quant snap).
   for (bool withBias : {true, false}) {
      SOFIE::RModel model(withBias ? "QGroupNormBias" : "QGroupNormNoBias", "");
      AddInt8Params(model);
      std::shared_ptr<void> sBuf(new float[4]{1.0f, 1.0f, 1.0f, 1.0f}, std::default_delete<float[]>());
      model.AddInitializedTensor("gn_s", SOFIE::ETensorType::FLOAT, {4}, sBuf);
      if (withBias) {
         std::shared_ptr<void> bBuf(new float[4]{0.0f, 0.5f, -0.5f, 0.5f}, std::default_delete<float[]>());
         model.AddInitializedTensor("gn_b", SOFIE::ETensorType::FLOAT, {4}, bBuf);
      }
      model.AddInputTensorInfo("x_q", SOFIE::ETensorType::INT8, std::vector<std::size_t>{2, 4, 2, 2});
      model.AddInputTensorName("x_q");
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "x_q", "scale", "zero", "x_f", SOFIE::ETensorType::INT8, 1));
      model.AddOperator(std::make_unique<SOFIE::ROperator_GroupNorm<float>>(
         2, 1e-5f, "x_f", "gn_s", withBias ? "gn_b" : "", "y_f"));
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
         "y_f", "scale", "zero", "y_q", SOFIE::ETensorType::INT8, 1));
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "y_q", "scale", "zero", "y_out", SOFIE::ETensorType::INT8, 1));
      model.AddOutputTensorNameList({"y_out"});
      model.GenerateGPU_ALPAKA();
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("GroupNormKernel_"), std::string::npos);
      EXPECT_NE(code.find("SOFIE_DEVICE_sqrt(acc,"), std::string::npos);
      EXPECT_NE(code.find("val_snapped"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }

   // 3. RMSNorm: both block-parallel (normLen=16) and serial fallback (normLen=1200).
   for (std::size_t normLen : {std::size_t{16}, std::size_t{1200}}) {
      SOFIE::RModel model(normLen <= 1024 ? "QRmsNormPar" : "QRmsNormSer", "");
      AddInt8Params(model);
      auto *sArr = new float[normLen];
      std::fill(sArr, sArr + normLen, 1.0f);
      std::shared_ptr<void> sBuf(sArr, std::default_delete<float[]>());
      model.AddInitializedTensor("rms_s", SOFIE::ETensorType::FLOAT, {normLen}, sBuf);
      model.AddInputTensorInfo("x_q", SOFIE::ETensorType::INT8, std::vector<std::size_t>{2, normLen});
      model.AddInputTensorName("x_q");
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "x_q", "scale", "zero", "x_f", SOFIE::ETensorType::INT8, 1));
      model.AddOperator(std::make_unique<SOFIE::ROperator_RMSNorm<float>>(-1, 1e-5f, "x_f", "rms_s", "y_f"));
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
         "y_f", "scale", "zero", "y_q", SOFIE::ETensorType::INT8, 1));
      model.AddOutputTensorNameList({"y_q"});
      model.GenerateGPU_ALPAKA();
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("RMSNormKernel_"), std::string::npos);
      EXPECT_NE(code.find("SOFIE_DEVICE_sqrt(acc,"), std::string::npos);
      EXPECT_EQ(code.find(" / sqrt(acc,"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeInteger("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeInteger("), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
}

TEST(QuantizedOperators, FusesMaxAvgAndGlobalAvgPool)
{
   // 1D/2D/3D MaxPool, 2D AveragePool, and 2D GlobalAveragePool.
   {
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2};
      attr.strides = {2};
      const std::string code = GenerateQdqSingleInput(
         "QMaxPool1D", {2, 2, 4},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::MaxPool, attr, "x_f", "y_f"));
      EXPECT_NE(code.find("MaxPoolKernel_"), std::string::npos);
      EXPECT_NE(code.find("using T = float;"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
   {
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2, 2};
      attr.strides = {2, 2};
      const std::string code = GenerateQdqSingleInput(
         "QAvgPool2D", {2, 2, 4, 4},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::AveragePool, attr, "x_f", "y_f"), /*snap=*/true);
      EXPECT_NE(code.find("AvgPoolKernel_"), std::string::npos);
      EXPECT_NE(code.find("val_snapped"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
   {
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2, 2, 2};
      attr.strides = {2, 2, 2};
      const std::string code = GenerateQdqSingleInput(
         "QMaxPool3D", {1, 2, 2, 2, 2},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::MaxPool, attr, "x_f", "y_f"));
      EXPECT_NE(code.find("MaxPoolKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
   {
      SOFIE::RAttributes_Pool attr;
      const std::string code = GenerateQdqSingleInput(
         "QGlobalAvgPool", {2, 4, 2, 2},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::GlobalAveragePool, attr, "x_f", "y_f"));
      EXPECT_NE(code.find("AvgPoolKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
}

TEST(QuantizedOperators, FusesAllSixReduceModes)
{
   auto check = [](const char *name, std::unique_ptr<SOFIE::ROperator> op, const char *kernelPrefix, bool isL2) {
      const std::string code = GenerateQdqSingleInput(name, {4, 8}, std::move(op));
      EXPECT_NE(code.find(kernelPrefix), std::string::npos) << name;
      EXPECT_NE(code.find("using T = float;"), std::string::npos) << name;
      EXPECT_NE(code.find("T const in_val = "), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos) << name;
      if (isL2) {
         EXPECT_NE(code.find("SOFIE_DEVICE_sqrt(acc, result)"), std::string::npos) << name;
         EXPECT_EQ(code.find("std::sqrt(result)"), std::string::npos) << name;
      }
   };

   using R = SOFIE::EReduceOpMode;
   const std::vector<std::int64_t> axes{1};
   check("RMean", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceMean>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceMean_", false);
   check("RSum", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceSum>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceSum_", false);
   check("RSumSq", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceSumSquare>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceSumSquare_", false);
   check("RProd", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceProd>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceProd_", false);
   check("RL2", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceL2>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceL2_", true);
   check("RMax", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceMax>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceMax_", false);
}

TEST(QuantizedOperators, ParsesAndFusesAllEightOnnxFixtures)
{
   struct Case {
      const char *fixture;
      const char *kernel;
   };
   const Case cases[] = {
      {"QDQ_UnaryLeakyRelu", "QuantizedUnaryKernel_"},
      {"FP16_UnarySigmoid", "QuantizedUnaryKernel_"},
      {"QDQ_BatchNorm", "BatchNormKernel_"},
      {"QDQ_GroupNorm", "GroupNormKernel_"},
      {"QDQ_MaxPool", "MaxPoolKernel_"},
      {"QDQ_GlobalAvgPool", "AvgPoolKernel_"},
      {"QDQ_ReduceMean", "ReduceKernel_ReduceMean_"},
      {"FP16_ReduceL2", "ReduceKernel_ReduceL2_"},
   };
   for (const auto &c : cases) {
      const std::string code = GenerateFixture(c.fixture);
      EXPECT_NE(code.find(c.kernel), std::string::npos) << c.fixture;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << c.fixture;
      // Only the graph-input quantizer (float x -> codes) may remain; the trailing output encode must fuse.
      const auto firstEnc = code.find("struct QuantEncodeKernel_");
      if (firstEnc != std::string::npos)
         EXPECT_EQ(code.find("struct QuantEncodeKernel_", firstEnc + 1), std::string::npos) << c.fixture;
   }
}
