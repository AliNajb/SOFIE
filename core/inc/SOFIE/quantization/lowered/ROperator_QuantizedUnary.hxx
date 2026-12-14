#ifndef SOFIE_ROPERATOR_QUANTIZEDUNARY
#define SOFIE_ROPERATOR_QUANTIZEDUNARY

// Quantized unary math and activation ops on an operand in any decided form (int8/uint8/float8/fp16
// codes decoded on its grid, or plain float), computed in double with device-safe math macros and
// stored per a QuantStorePlan.

#include "SOFIE/RQuantization.hxx"
#include "SOFIE/quantization/lowered/ROperator_QuantLowered.hxx"

namespace SOFIE {

class ROperator_QuantizedUnary final : public ROperator_QuantLowered {
public:
   enum class EOp {
      Abs,
      Neg,
      Sqrt,
      Reciprocal,
      Exp,
      Log,
      Sin,
      Cos,
      Atan,
      Floor,
      Softplus,
      LeakyRelu,
      Sigmoid,
      Tanh,
      Elu,
      Selu
   };

private:
   // Emits statements assigning the FP32-rounded result to `double v` (preserving ONNX's float
   // tensor boundary before requantizing).
   std::string OpStatements(const std::string &indent) const
   {
      if (fOp == EOp::Softplus) {
         // Goldberg's log1p identity via log + exp (Alpaka has no log1p): preserves tiny outputs
         // such as Softplus(-40) ~ 4.25e-18 without losing precision to 1.0 + exp(x) == 1.0.
         return indent + "double const sp_u = SOFIE_DEVICE_exp(acc, vx > 0.0 ? -vx : vx);\n" +
                indent + "double const sp_s = 1.0 + sp_u;\n" +
                indent + "double const sp_l = (sp_s == 1.0 ? sp_u : SOFIE_DEVICE_log(acc, sp_s) * (sp_u / (sp_s - 1.0)));\n" +
                indent + "double v = static_cast<double>(static_cast<float>(vx > 0.0 ? vx + sp_l : sp_l));\n";
      }
      return indent + "double v = static_cast<double>(static_cast<float>(" + OpExpression() + "));\n";
   }

   std::string OpExpression() const
   {
      switch (fOp) {
      case EOp::Abs: return "SOFIE_DEVICE_abs(acc, vx)";
      case EOp::Neg: return "-vx";
      case EOp::Sqrt: return "SOFIE_DEVICE_sqrt(acc, vx)";
      case EOp::Reciprocal: return "1.0 / vx";
      case EOp::Exp: return "SOFIE_DEVICE_exp(acc, vx)";
      case EOp::Log: return "SOFIE_DEVICE_log(acc, vx)";
      case EOp::Sin: return "SOFIE_DEVICE_sin(acc, vx)";
      case EOp::Cos: return "SOFIE_DEVICE_cos(acc, vx)";
      case EOp::Atan: return "SOFIE_DEVICE_atan(acc, vx)";
      case EOp::Floor: return "SOFIE_DEVICE_floor(acc, vx)";
      case EOp::Softplus: return "vx";   // handled by OpStatements
      case EOp::LeakyRelu: return "(vx >= 0.0 ? vx : " + ExactDoubleLiteral(fAlpha) + " * vx)";
      case EOp::Sigmoid:
         return "(vx >= 0.0 ? 1.0 / (1.0 + SOFIE_DEVICE_exp(acc, -vx)) : "
                "SOFIE_DEVICE_exp(acc, vx) / (1.0 + SOFIE_DEVICE_exp(acc, vx)))";
      case EOp::Tanh: return "SOFIE_DEVICE_tanh(acc, vx)";
      case EOp::Elu:
         return "(vx >= 0.0 ? vx : " + ExactDoubleLiteral(fAlpha) + " * (SOFIE_DEVICE_exp(acc, vx) - 1.0))";
      case EOp::Selu:
         return "(" + ExactDoubleLiteral(fGamma) + " * (vx > 0.0 ? vx : " + ExactDoubleLiteral(fAlpha) +
                " * (SOFIE_DEVICE_exp(acc, vx) - 1.0)))";
      }
      return "vx";
   }

   EOp fOp;
   QuantBinding fX;
   std::string fY;
   QuantStorePlan fStore;
   std::size_t fLength;
   double fAlpha;
   double fGamma;

public:
   ROperator_QuantizedUnary(EOp op, QuantBinding x, std::string y, QuantStorePlan store, std::size_t length,
                            double alpha = 0.0, double gamma = 1.0)
      : fOp(op), fX(std::move(x)), fY(std::move(y)), fStore(std::move(store)), fLength(length), fAlpha(alpha),
        fGamma(gamma)
   {
      fInputTensorNames = {fX.tensor};
      fOutputTensorNames = {fY};
   }

   std::string Generate_GPU_Kernel_ALPAKA(std::string opName) override
   {
      opName = "op_" + opName;
      std::string op = "\n//------ QUANTIZED_UNARY_KERNEL_ALPAKA " + opName + "\n";
      op += SP + "struct QuantizedUnaryKernel_" + opName + " {\n";
      op += SP + SP + "template<typename TAcc, typename TX, typename TOut>\n";
      op += SP + SP + "ALPAKA_FN_ACC void operator()(TAcc const & acc, TX const * x, TOut * y, "
                      "std::size_t const n) const {\n";
      op += SP + SP + SP + "auto const idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += SP + SP + SP + "if (idx >= n) return;\n";
      op += SP + SP + SP + "double const vx = static_cast<double>(static_cast<float>(" +
            QuantLoadExpression(fX, "x[idx]") + "));\n";
      op += OpStatements(SP + SP + SP);
      op += fStore.Statements("v", "y[idx]", SP + SP + SP);
      op += SP + SP + "}\n" + SP + "};\n";
      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string opName) override
   {
      opName = "op_" + opName;
      return SP + "QuantizedUnaryKernel_" + opName + " quantizedUnaryKernel_" + opName + ";\n";
   }

   std::string Generate_GPU_ALPAKA(std::string opName) override
   {
      opName = "op_" + opName;
      return "\n//------ QUANTIZED_UNARY " + opName + "\n" +
             Launch1D(opName, "quantizedUnaryKernel_" + opName, fLength, Ptr(fX.tensor) + ", " + Ptr(fY));
   }

   std::vector<std::string> GetStdLibs() override
   {
      if (fOp == EOp::Neg || fOp == EOp::Reciprocal || fOp == EOp::LeakyRelu)
         return {};
      return {"cmath"};
   }
};

} // namespace SOFIE

#endif // SOFIE_ROPERATOR_QUANTIZEDUNARY
