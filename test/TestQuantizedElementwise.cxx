// Host checks of quantized binary elementwise lowering (Add, Sub, Mul, Div, Pow): ONNX parsing,
// Alpaka code generation, boundary elimination, device-safe Pow emission, and clean fallback for
// dynamic shapes, constant-folded outputs, and rank > 8.

#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/ROperator_BasicBinary.hxx"
#include "SOFIE/ROperator_ONNXQuantizeLinear.hxx"
#include "SOFIE/quantization/integration/RQuantization_Workflow.hxx"
#include "SOFIE/quantization/spec/RQuantization_Codec.hxx"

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

void AddInt8ScalarParams(SOFIE::RModel &model)
{
   std::shared_ptr<void> scaleBuf(new float[1]{0.5f}, std::default_delete<float[]>());
   std::shared_ptr<void> zpBuf(new std::int8_t[1]{0}, std::default_delete<std::int8_t[]>());
   model.AddInitializedTensor("scale", SOFIE::ETensorType::FLOAT, {1}, scaleBuf);
   model.AddInitializedTensor("zero", SOFIE::ETensorType::INT8, {1}, zpBuf);
}

} // namespace

TEST(QuantizedElementwise, LowersInt8SubDivPowFixtures)
{
   struct Case {
      const char *fixture;
      const char *expr;
      bool needsCmath;
   };
   const Case cases[] = {
      {"ONNX_QDQ_AsymmetricElementwiseSub", "static_cast<double>(static_cast<float>(va - vb))", false},
      {"QDQ_SymmetricElementwiseDiv", "static_cast<double>(static_cast<float>(va / vb))", false},
      {"QDQ_SymmetricElementwisePow", "static_cast<double>(static_cast<float>(SOFIE_DEVICE_pow(acc, va, vb)))", true},
   };
   for (const auto &c : cases) {
      const std::string code = GenerateFixture(c.fixture);
      EXPECT_NE(code.find("QuantizedElementwiseKernel_"), std::string::npos) << c.fixture;
      EXPECT_NE(code.find(c.expr), std::string::npos) << c.fixture;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << c.fixture;
      EXPECT_EQ(code.find("Binaryop_"), std::string::npos) << c.fixture;
      if (c.needsCmath)
         EXPECT_NE(code.find("#include <cmath>"), std::string::npos) << c.fixture;
   }
}

TEST(QuantizedElementwise, LowersNativeFp8AndFp16SubDivPowFixtures)
{
   struct Case {
      const char *fixture;
      const char *expr;
   };
   const Case cases[] = {
      {"FP8_NativeElementwiseSub", "static_cast<double>(static_cast<float>(va - vb))"},
      {"FP8_NativeElementwiseDiv", "static_cast<double>(static_cast<float>(va / vb))"},
      {"FP8_NativeElementwisePow", "static_cast<double>(static_cast<float>(SOFIE_DEVICE_pow(acc, va, vb)))"},
      {"FP8_QDQ_ElementwiseSub", "static_cast<double>(static_cast<float>(va - vb))"},
      {"FP8_QDQ_ElementwiseDiv", "static_cast<double>(static_cast<float>(va / vb))"},
      {"FP8_QDQ_ElementwisePow", "static_cast<double>(static_cast<float>(SOFIE_DEVICE_pow(acc, va, vb)))"},
      {"FP16_NativeElementwiseSub", "static_cast<double>(static_cast<float>(va - vb))"},
      {"FP16_NativeElementwiseDiv", "static_cast<double>(static_cast<float>(va / vb))"},
      {"FP16_NativeElementwisePow", "static_cast<double>(static_cast<float>(SOFIE_DEVICE_pow(acc, va, vb)))"},
   };
   for (const auto &c : cases) {
      const std::string code = GenerateFixture(c.fixture);
      EXPECT_NE(code.find("QuantizedElementwiseKernel_"), std::string::npos) << c.fixture;
      EXPECT_NE(code.find(c.expr), std::string::npos) << c.fixture;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << c.fixture;
      EXPECT_EQ(code.find("Binaryop_"), std::string::npos) << c.fixture;
   }
}

TEST(QuantizedElementwise, LeftOperandBroadcastUsesOffsetOnA)
{
   const std::string code = GenerateFixture("ONNX_QDQ_AsymmetricElementwiseSub");
   // Operand A is [1, 16] broadcast to [8, 16], while operand B is contiguous [8, 16].
   EXPECT_NE(code.find("a[(0 + ((idx / 1) % 16) * 1)]"), std::string::npos);
   EXPECT_NE(code.find("b[idx]"), std::string::npos);
}

// A hybrid quantized model with a dynamic-shaped binary op must decline to float cleanly instead
// of throwing in GetTensorShape during DecidePass.
TEST(QuantizedElementwise, DeclinesDynamicShapeCleanly)
{
   SOFIE::RModel model("DynamicSub", "");
   AddInt8ScalarParams(model);
   model.AddInputTensorInfo("q_in", SOFIE::ETensorType::INT8, std::vector<std::size_t>{1});
   model.AddInputTensorInfo("a", SOFIE::ETensorType::FLOAT,
                            std::vector<SOFIE::Dim>{SOFIE::Dim{"N"}, SOFIE::Dim{4}});
   model.AddInputTensorName("q_in");
   model.AddInputTensorName("a");
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "q_in", "scale", "zero", "q_out", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::make_unique<SOFIE::ROperator_BasicBinary<float, SOFIE::EBasicBinaryOperator::Sub>>("a", "q_out", "y"));
   model.AddOutputTensorNameList({"y"});
   EXPECT_NO_THROW(model.GenerateGPU_ALPAKA());
   const auto *ext = SOFIE::QuantWorkflowExtension::Find(model);
   ASSERT_NE(ext, nullptr);
   ASSERT_NE(ext->workflow, nullptr);
   EXPECT_TRUE(ext->workflow->Plan().decisions.empty());
   EXPECT_EQ(model.ReturnGenerated().find("QuantizedElementwiseKernel_"), std::string::npos);
}

// Rank > 8 and constant-folded binary ops stay on the float path; declined Pow still emits
// SOFIE_DEVICE_pow on Alpaka GPU kernels.
TEST(QuantizedElementwise, DeclinesRankAboveEightAndEmitsDeviceSafePow)
{
   SOFIE::RModel model("Rank9Pow", "");
   AddInt8ScalarParams(model);
   const std::vector<std::size_t> shape(9, 1);
   model.AddInputTensorInfo("a_q", SOFIE::ETensorType::INT8, shape);
   model.AddInputTensorInfo("b_q", SOFIE::ETensorType::INT8, shape);
   model.AddInputTensorName("a_q");
   model.AddInputTensorName("b_q");
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "a_q", "scale", "zero", "a_f", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "b_q", "scale", "zero", "b_f", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::make_unique<SOFIE::ROperator_BasicBinary<float, SOFIE::EBasicBinaryOperator::Pow>>("a_f", "b_f", "y"));
   model.AddOutputTensorNameList({"y"});
   EXPECT_NO_THROW(model.GenerateGPU_ALPAKA());
   const auto *ext = SOFIE::QuantWorkflowExtension::Find(model);
   ASSERT_NE(ext, nullptr);
   ASSERT_NE(ext->workflow, nullptr);
   const auto &code = model.ReturnGenerated();
   EXPECT_EQ(code.find("QuantizedElementwiseKernel_"), std::string::npos);
   EXPECT_NE(code.find("SOFIE_DEVICE_pow(acc,"), std::string::npos);
   EXPECT_EQ(code.find("std::pow("), std::string::npos);
}

TEST(QuantizedElementwise, ConstantFoldedBinaryOpStaysFolded)
{
   SOFIE::RModel model("FoldedDiv", "");
   AddInt8ScalarParams(model);
   std::shared_ptr<void> aBuf(new std::int8_t[4]{4, 6, 8, 10}, std::default_delete<std::int8_t[]>());
   std::shared_ptr<void> bBuf(new std::int8_t[4]{2, 2, 4, 4}, std::default_delete<std::int8_t[]>());
   model.AddInitializedTensor("a_q", SOFIE::ETensorType::INT8, {4}, aBuf);
   model.AddInitializedTensor("b_q", SOFIE::ETensorType::INT8, {4}, bBuf);
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "a_q", "scale", "zero", "a_f", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "b_q", "scale", "zero", "b_f", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::make_unique<SOFIE::ROperator_BasicBinary<float, SOFIE::EBasicBinaryOperator::Div>>("a_f", "b_f", "y"));
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
      "y", "scale", "zero", "y_q", SOFIE::ETensorType::INT8, 1));
   model.AddOutputTensorNameList({"y_q"});
   EXPECT_NO_THROW(model.GenerateGPU_ALPAKA());
   const auto *ext = SOFIE::QuantWorkflowExtension::Find(model);
   ASSERT_NE(ext, nullptr);
   ASSERT_NE(ext->workflow, nullptr);
   EXPECT_TRUE(ext->workflow->Plan().decisions.empty());
   const auto &code = model.ReturnGenerated();
   EXPECT_EQ(code.find("QuantizedElementwiseKernel_"), std::string::npos);
}

TEST(QuantizedElementwise, Int64PowCastsOperandsForDevicePow)
{
   SOFIE::RModel model("Int64Pow", "");
   model.AddInputTensorInfo("a", SOFIE::ETensorType::INT64, std::vector<std::size_t>{4});
   model.AddInputTensorInfo("b", SOFIE::ETensorType::INT64, std::vector<std::size_t>{4});
   model.AddInputTensorName("a");
   model.AddInputTensorName("b");
   model.AddOperator(std::make_unique<SOFIE::ROperator_BasicBinary<std::int64_t, SOFIE::EBasicBinaryOperator::Pow>>("a", "b", "y"));
   model.AddOutputTensorNameList({"y"});
   EXPECT_NO_THROW(model.GenerateGPU_ALPAKA());
   const auto &code = model.ReturnGenerated();
   EXPECT_NE(code.find("static_cast<T>(SOFIE_DEVICE_pow(acc, static_cast<double>("), std::string::npos);
}

// Preserving the FP32 intermediate boundary matters for Div: 0.7f / 0.2f rounds to 3.5f in FP32
// (code 4 at scale 1), whereas unrounded double division gives 3.499999888... (code 3).
TEST(QuantizedElementwise, PreservesFp32BoundaryForDivRounding)
{
   const std::string code = GenerateFixture("QDQ_SymmetricElementwiseDiv");
   EXPECT_NE(code.find("double const va = static_cast<double>(static_cast<float>("), std::string::npos);
   EXPECT_NE(code.find("double const vb = static_cast<double>(static_cast<float>("), std::string::npos);
   EXPECT_NE(code.find("double v = static_cast<double>(static_cast<float>(va / vb));"), std::string::npos);

   // Evaluate the exact emitted arithmetic on the audit counterexample (1*0.7f / 1*0.2f -> 4).
   const double va = static_cast<double>(static_cast<float>(SOFIE::QuantCodec::DecodeInteger(1.0, static_cast<double>(0.7f), 0.0)));
   const double vb = static_cast<double>(static_cast<float>(SOFIE::QuantCodec::DecodeInteger(1.0, static_cast<double>(0.2f), 0.0)));
   const double v = static_cast<double>(static_cast<float>(va / vb));
   EXPECT_EQ(SOFIE::QuantCodec::EncodeInteger(v, 1.0, 0.0, -128.0, 127.0), 4.0);
}
