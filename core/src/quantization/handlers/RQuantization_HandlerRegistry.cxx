#include "SOFIE/quantization/handlers/RQuantization_Handlers.hxx"

#include "SOFIE/ROperator_BasicBinary.hxx"
#include "SOFIE/ROperator_BasicUnary.hxx"
#include "SOFIE/ROperator_BatchNormalization.hxx"
#include "SOFIE/ROperator_Clip.hxx"
#include "SOFIE/ROperator_Conv.hxx"
#include "SOFIE/ROperator_Elu.hxx"
#include "SOFIE/ROperator_Gather.hxx"
#include "SOFIE/ROperator_Gemm.hxx"
#include "SOFIE/ROperator_GroupNorm.hxx"
#include "SOFIE/ROperator_Identity.hxx"
#include "SOFIE/ROperator_LayerNormalization.hxx"
#include "SOFIE/ROperator_LeakyRelu.hxx"
#include "SOFIE/ROperator_Pool.hxx"
#include "SOFIE/ROperator_RMSNorm.hxx"
#include "SOFIE/ROperator_Reduce.hxx"
#include "SOFIE/ROperator_Relu.hxx"
#include "SOFIE/ROperator_Reshape.hxx"
#include "SOFIE/ROperator_Selu.hxx"
#include "SOFIE/ROperator_Sigmoid.hxx"
#include "SOFIE/ROperator_Softmax.hxx"
#include "SOFIE/ROperator_Tanh.hxx"
#include "SOFIE/ROperator_Transpose.hxx"

namespace SOFIE {

const IQuantOpHandler &QuantOpHandlerRegistry::For(const ROperator &op) const
{
   static const FloatOnlyHandler kFloatOnly;
   auto it = fHandlers.find(std::type_index(typeid(op)));
   return it == fHandlers.end() ? kFloatOnly : *it->second;
}

// Returns the built-in registry, the single mapping from operator types to their handlers.
const QuantOpHandlerRegistry &QuantOpHandlerRegistry::Default()
{
   static const QuantOpHandlerRegistry registry = [] {
      QuantOpHandlerRegistry r;

      // Movement: codes pass through unchanged on the same grid.
      auto movesCodes = std::make_shared<ValuePreservingHandler>(true);
      r.Register<ROperator_Reshape>(movesCodes);   // Reshape, Flatten, Squeeze, Unsqueeze
      r.Register<ROperator_Transpose<float>>(movesCodes);
      r.Register<ROperator_Identity<float>>(std::make_shared<ValuePreservingHandler>(false));

      // Grid-preserving: candidates for absorption into an arithmetic producer.
      auto keepsGrid = std::make_shared<GridPreservingHandler>();
      r.Register<ROperator_Relu<float>>(keepsGrid);
      r.Register<ROperator_Clip<float>>(keepsGrid);

      // Float operators that decode a carrier operand at their load or encode at their store.
      auto fusible = std::make_shared<FusibleFloatHandler>();
      r.Register<ROperator_Softmax>(fusible);
      r.Register<ROperator_LayerNormalization<float>>(fusible);
      r.Register<ROperator_BatchNormalization<float>>(fusible);
      r.Register<ROperator_GroupNorm<float>>(fusible);
      r.Register<ROperator_RMSNorm<float>>(fusible);
      r.Register<ROperator_Pool<float>>(fusible);
      r.Register<ROperator_Reduce<float, EReduceOpMode::ReduceMean>>(fusible);
      r.Register<ROperator_Reduce<float, EReduceOpMode::ReduceSum>>(fusible);
      r.Register<ROperator_Reduce<float, EReduceOpMode::ReduceSumSquare>>(fusible);
      r.Register<ROperator_Reduce<float, EReduceOpMode::ReduceProd>>(fusible);
      r.Register<ROperator_Reduce<float, EReduceOpMode::ReduceL2>>(fusible);
      r.Register<ROperator_Reduce<float, EReduceOpMode::ReduceMax>>(fusible);

      // Arithmetic families, lowered to quantized operators.
      r.Register<ROperator_Gemm<float>>(std::make_shared<DenseLinearHandler>());
      r.Register<ROperator_Conv<float>>(std::make_shared<ConvHandler>());
      r.Register<ROperator_BasicBinary<float, EBasicBinaryOperator::Add>>(
         std::make_shared<ElementwiseHandler>(ElementwiseHandler::EOp::Add));
      r.Register<ROperator_BasicBinary<float, EBasicBinaryOperator::Sub>>(
         std::make_shared<ElementwiseHandler>(ElementwiseHandler::EOp::Sub));
      r.Register<ROperator_BasicBinary<float, EBasicBinaryOperator::Mul>>(
         std::make_shared<ElementwiseHandler>(ElementwiseHandler::EOp::Mul));
      r.Register<ROperator_BasicBinary<float, EBasicBinaryOperator::Div>>(
         std::make_shared<ElementwiseHandler>(ElementwiseHandler::EOp::Div));
      r.Register<ROperator_BasicBinary<float, EBasicBinaryOperator::Pow>>(
         std::make_shared<ElementwiseHandler>(ElementwiseHandler::EOp::Pow));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kAbs>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Abs));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kNeg>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Neg));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kSqrt>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Sqrt));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kReciprocal>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Reciprocal));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kExp>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Exp));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kLog>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Log));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kSin>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Sin));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kCos>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Cos));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kAtan>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Atan));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kFloor>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Floor));
      r.Register<ROperator_BasicUnary<float, EBasicUnaryOperator::kSoftplus>>(
         std::make_shared<UnaryHandler>(UnaryHandler::EOp::Softplus));
      r.Register<ROperator_LeakyRelu<float>>(std::make_shared<UnaryHandler>(UnaryHandler::EOp::LeakyRelu));
      r.Register<ROperator_Sigmoid<float>>(std::make_shared<UnaryHandler>(UnaryHandler::EOp::Sigmoid));
      r.Register<ROperator_Tanh<float>>(std::make_shared<UnaryHandler>(UnaryHandler::EOp::Tanh));
      r.Register<ROperator_Elu<float>>(std::make_shared<UnaryHandler>(UnaryHandler::EOp::Elu));
      r.Register<ROperator_Selu<float>>(std::make_shared<UnaryHandler>(UnaryHandler::EOp::Selu));
      r.Register<ROperator_Gather>(std::make_shared<GatherTableHandler>());
      return r;
   }();
   return registry;
}

} // namespace SOFIE
